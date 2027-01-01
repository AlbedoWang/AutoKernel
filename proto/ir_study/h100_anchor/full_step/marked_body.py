import gzip, pickle, torch
from autokernel.compiler.physical.exterior import sections as exterior_sections
from autokernel.runtime.stack import Stack
from autokernel.price.machine import load as machine
from autokernel.compiler.cost import Blocks
from autokernel.compiler.ir.geometry import make_box
from proto.ir_study.common.cases import leaves
from autokernel.runtime.exterior import Exterior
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
    sections, before, after, cut = exterior_sections(out.physical, emb, dy, "loss", out.pairing)

    def transfer(order):
        if order:
            stream=out.nccl_stream
            stream.wait_stream(torch.cuda.current_stream())
            out._submit(order,{"nccl":stream,"compute":stream},False)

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
