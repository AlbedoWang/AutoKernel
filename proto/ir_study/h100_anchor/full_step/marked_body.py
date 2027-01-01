import gzip, pickle, torch
from autokernel.compiler.physical.transfers import _boundary_transfers
from autokernel.runtime.stack import Stack
from autokernel.price.machine import load as machine
from autokernel.compiler.cost import Blocks
from autokernel.compiler.ir.geometry import make_box
from proto.ir_study.common.cases import leaves
from autokernel.runtime.executor import Executor
from autokernel.compiler.artifacts import load
from proto.ir_study.h100_anchor.training import _log


def edge(ex,t):
    places=ex.plan.outputs if t in ex.plan.outputs else ex.plan.inputs
    return make_box(ex.g,dict(dict(places[t])[ex.rank].ranges))


def connect(src,a,dst,b):
    x=src.output(a,edge(src,a))
    box=edge(dst,b)
    if list(x.shape)!=dst.dense_shape(b,box) or dst.dtypes[b]!=x.dtype:
        raise ValueError((a,b,x.shape,dst.dense_shape(b,box)))
    for tile,part in dst.L.meeting(dst.rank,b,box):
        dst.write(tile,part,dst.restrict(b,x,box,part))


def layer_values(case,layers,names,rot):
    g=case.traced
    def view(t,x):
        return x.reshape([g.axes[a].size for a in g.tensors[t].axes])
    fixed={k:view(k,rot[k]) for k in ('cos','sin')}
    fixed.update(g.meta['torch']['consts'])
    for k in ('X0','dX1'):
        fixed[k]=torch.full([g.axes[a].size for a in g.tensors[k].axes],float('nan'),dtype=torch.bfloat16)
    return [dict(fixed,**{k:view(k,layer[n]) for k,n in names.items()}) for layer in layers]


class Exterior(Executor):
    def allocate(self,symm):
        # AOTAutograd requires mutated aliased views to have the same dtype.
        # Keep partial fields in the original contiguous CE arena.
        from collections import Counter
        offsets=Counter()
        self.typed={}
        for (d,t),tiles in sorted(self.L.tiles.items()):
            for tile in tiles:
                key=tile.dtype,d
                self.typed[id(tile)]=offsets[key]
                offsets[key]+=(tile.nbytes+255)//256*256
        self.buffers={}
        for dt in sorted({dt for dt,_ in offsets},key=str):
            size=max(n for (a,d),n in offsets.items() if a==dt)
            self.buffers[dt]=symm.tensor((size,),torch.uint8)
            self.buffers[dt][0].fill_(255)
        fields={id(t): (t,p.dev) for ps in self.rp.writes.values() for p in ps for t in (p.buf or [])}
        bases={d:min((t.offset for t,r in fields.values() if r==d),default=0) for d in range(self.world)}
        for t,d in fields.values():
            t.offset-=bases[d]
        n=max((t.offset+t.nbytes for t,d in fields.values()),default=256)
        self.bind(*symm.tensor((n,),torch.uint8),symm)

    def tensor(self,tl,dev):
        if id(tl) not in self.typed:
            return super().tensor(tl,dev)
        a,others=self.buffers[tl.dtype]
        x=a if dev==self.rank else others[dev]
        return x.narrow(0,self.typed[id(tl)],tl.nbytes).view(tl.dtype).view(tl.shape)


def build(case,layers,names,rot,ends,tok,labels,symm,rank):
    with gzip.open('exterior.pkl.gz') as f:
        ext,ep,es,bindings=pickle.load(f)
    m,tab=machine('h100x8')
    p,s,_=load('full8.json')
    ex=Stack(case,p,s,Blocks(case,m,tab),rank,torch.distributed.get_world_size())
    arenas=ex.storage_pool(symm,len(layers))
    values=layer_values(case,layers,names,rot)
    ex.build_stack(values,symm,arenas)
    _log('AK decoder',torch.cuda.mem_get_info())
    out=Exterior(ext,ep,es,Blocks(ext,m,tab),rank,torch.distributed.get_world_size())
    out.pairing={o.inputs[1]:o.inputs[0] for o in ext.g.ops if o.phase=='opt' and o.inputs[0] in ext.params}
    assert len(out.pairing)==len(ends)
    out.build(symm)
    out.allocate(symm)
    out.arena.fill_(255)
    v=dict(tok=tok,labels=labels)
    v.update(ext.traced.meta['torch']['consts'])
    keys={k:ext.traced.meta['torch']['sources'][k][1].removeprefix('causal_lm.') for k in ext.params}
    v.update({k:ends[n] for k,n in keys.items()})
    for t in ext.inputs:
        if t not in v:
            shape=[ext.g.axes[a].size for a in leaves(ext.g,t)]
            if t in ext.g.inputs:
                assert ext.traced.meta['torch']['sources'][t][0]=='arange'
                v[t]=torch.arange(shape[0],dtype=torch.long)
            else:
                v[t]=torch.full(shape,float('nan'),dtype=torch.bfloat16)
    out.place_inputs(v)
    out.warm_fused()
    _log('AK ends',torch.cuda.mem_get_info())
    first,last=bindings[-1],bindings[0]
    emb,dy=first['X0'],first['dX0']
    x,dx=last['X1'],last['dX1']
    roots={k for i,k in out.node_of.items() if any(p.tensor==emb for p in out.rp.writes[i])}
    final={k for i,k in out.node_of.items() if any(p.tensor==dy for p,_ in out.rp.reads[i])}
    while True:
        r=roots.union(*(out.deps[k] for k in roots))
        f=final | {k for k,ds in out.deps.items() if ds & final}
        if (r,f)==(roots,final):
            break
        roots,final=r,f
    assert roots and final and roots.isdisjoint(final)
    sections=[[item for item in out.order if (0 if item[1] in roots else 2 if item[1] in final else 1)==j] for j in range(3)]
    early,late=_boundary_transfers(out,set(out.deps)-roots-final)
    before=[item for item in sections[1] if item[1] in early]
    after=[item for item in sections[1] if item[1] in late]
    sections[1]=[item for item in sections[1] if item[1] not in early | late]

    def transfer(order):
        if order:
            stream=out.nccl_stream
            stream.wait_stream(torch.cuda.current_stream())
            out._submit(order,{"nccl":stream,"compute":stream},False)

    loss_nodes={k for i,k in out.node_of.items() if any(p.tensor=="loss" for p in out.rp.writes[i])}
    cut,=[i+1 for i,(queue,k) in enumerate(sections[1]) if queue=="compute" and k in loss_nodes]
    _log("loss boundary",out.s1["nodes"][sections[1][cut-1][1]]["name"])
    def section(j):
        comp=torch.cuda.current_stream()
        streams=out._streams(comp)
        for st in (*streams.values(),out.signal_stream):
            if st!=comp:
                st.wait_stream(comp)
        if j==1:
            from measure import loss_end
            out._submit(sections[j][:cut],streams,False)
            loss_end.record()
            out._submit(sections[j][cut:],streams,False)
        else:
            out._submit(sections[j],streams,False)
        for st in (*streams.values(),out.signal_stream):
            if st!=comp:
                comp.wait_stream(st)
        symm.barrier()
        if j==2:
            out.flags.zero_()
            symm.barrier()
    def head():
        connect(ex,'X1',out,x)
        symm.barrier()
        section(1)
        connect(out,dx,ex,'dX1')
        transfer(after)
    ex.head=head
    def step():
        out.place_input("tok",tok)
        out.place_input("labels",labels)
        section(0)
        ex.bind(*arenas[0],symm)
        connect(out,emb,ex,'X0')
        symm.barrier()
        transfer(before)
        ex.stack()
        ex.bind(*arenas[0],symm)
        connect(ex,'dX0',out,dy)
        symm.barrier()
        # Join all exterior streams before the optimizer reads its gradients.
        section(2)
        return out.output('loss',edge(out,'loss'))
    ex.exterior=out
    ex.exterior_keys=keys
    return ex,out,step,keys
