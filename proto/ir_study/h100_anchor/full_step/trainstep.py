"""Two consecutive, stateful steps of the H100 training anchor."""
import os
from pathlib import Path
import torch
import torch.distributed as dist
from proto.ir_study.h100_anchor.training import _log
from proto.ir_study.h100_anchor.execute import capture


def local(p):
    return p.to_local() if hasattr(p,'to_local') else p


def native_params(model):
    for k,p in model.named_parameters():
        w=local(p)
        if p.ndim>=2 and w.numel()*dist.get_world_size()!=p.numel():
            raise ValueError(('matrix replica',k,w.shape,p.shape))
        def grad(p=p,k=k):
            if p.grad is None or getattr(p.grad,'placements',None)!=getattr(p,'placements',None):
                raise ValueError(('layout',k))
            return local(p.grad)
        yield k,w,grad


def planned_params(ex,out,keys,names):
    from marked_body import edge
    def view(owner,t,d):
        places = owner.plan.inputs[t]
        if sorted(places) != sorted(owner.plan.outputs[d]):
            raise ValueError(("gradient placement", t, d))
        count = len({box for _,box in places})
        if len(owner.g.tensors[t].axes) > 1 and count != owner.world:
            raise ValueError(("parameter sharding", t, count))
        b=edge(owner,t)
        x=owner.view(owner.L.tile(owner.rank,t,b),owner.rank,b)
        if x is None:
            raise ValueError(('update is not a single view',t))
        return x
    for i,arena in enumerate(ex.arenas):
        ex.bind(*arena,ex.symm)
        for d,w in ex.case.paired.items():
            param=view(ex,w,d)
            def grad(arena=arena,d=d):
                ex.bind(*arena,ex.symm)
                return ex.output(d,edge(ex,d))
            yield f'model.layers.{i}.{names[w]}',param,grad
    for d,w in out.pairing.items():
        param=view(out,w,d)
        yield keys[w],param,lambda d=d:out.output(d,edge(out,d))


class Adam:
    def __init__(self,items):
        self.items=[]
        for key,w,grad in items:
            assert w.dtype==torch.bfloat16
            master=w.float().contiguous()
            self.items.append((key,w,grad,w.cpu(),master,torch.zeros_like(master),torch.zeros_like(master),
                               torch.zeros((),device='cuda')))
        _log('Adam',len(self.items),sum(x[1].numel() for x in self.items),torch.cuda.mem_get_info())

    def update(self):
        # All paired gradients are ready at the step boundary. Use the same fused
        # Adam equations and per-weight counters on the complete tensor list.
        grads=[]
        for k,w,d,*_ in self.items:
            g=d()
            if g.dtype!=w.dtype or g.shape!=w.shape:
                raise ValueError((k,w.shape,g.shape,g.dtype))
            grads.append(g.contiguous().float())
        _,weights,_,_,masters,moments,variances,steps=map(list,zip(*self.items))
        torch._foreach_add_(steps,1.)
        torch._fused_adam_(masters,grads,moments,variances,[],steps,lr=.001,beta1=.9,beta2=.95,
                           weight_decay=0.,eps=1e-8,amsgrad=False,maximize=False)
        for w,master in zip(weights,masters,strict=True):
            w.copy_(master)

    def reset(self):
        for k,w,d,x,master,m,v,n in self.items:
            w.copy_(x)
            master.copy_(w)
            m.zero_()
            v.zero_()
            n.zero_()

    def verify(self,index,prior):
        # Compare the actual update against the unfused Adam equations, on each local shard.
        errors=[]
        for k,w,d,x,master,m,v,n in self.items:
            g=d().float()
            if index==1:
                base=x.cuda().float()
                em,ev=.1*g,.05*g.square()
            else:
                a,b,c=prior[k]
                base=a.cuda()
                em=.9*b.cuda()+.1*g
                ev=.95*c.cuda()+.05*g.square()
            new=base-.001*(em/(1-.9**index))/((ev/(1-.95**index)).sqrt()+1e-8)
            errors.append(torch.stack([(a-b).norm()/(b.norm()+1e-30) for a,b in
                                       ((master,new),(m,em),(v,ev),(w.float(),master.bfloat16().float()))]+[abs(n-index)]))
            if index==1:
                prior[k]=(master.cpu(),m.cpu(),v.cpu())
        err=torch.stack(errors).amax(0)
        dist.all_reduce(err,op=dist.ReduceOp.MAX)
        _log("Adam check",index,err.tolist())
        if not torch.isfinite(err).all() or err.max()>1e-5:
            raise ValueError(('Adam',err))


def save_exterior(ex, path):
    from marked_body import edge
    from proto.ir_study.h100_anchor.stack import _assemble
    out=ex.exterior
    values={}
    for t,w in out.pairing.items():
        x=out.output(t,edge(out,t)).contiguous()
        blocks=x.new_empty((out.world*x.shape[0],*x.shape[1:]))
        dist.all_gather_into_tensor(blocks,x)
        if dist.get_rank()==0:
            values[ex.exterior_keys[w]]=_assemble(out,t,out.plan.outputs[t],blocks).cpu()
    if dist.get_rank()==0:
        torch.save(values,path)

def snapshot(label,phase,index,loss,adam,read):
    rank=dist.get_rank()
    path=Path('verification')/label
    path.mkdir(parents=True,exist_ok=True)
    if read:
        for i in range(len(read.__self__.arenas)):
            block=read(i)
            if i%int(os.environ["LOCAL_WORLD_SIZE"])==int(os.environ["LOCAL_RANK"]):
                value={t:v.contiguous().cpu() for t,v in block.items()}
                torch.save(value,path/f'{phase}{index}-L{i}.pt')
            del block
        if phase=="eager":
            save_exterior(read.__self__,path/f"ends{index}.pt")
    if phase=='eager':
        torch.save({k:d().cpu() for k,w,d,*_ in adam.items},path/f'grad{index}-{rank}.pt')
    else:
        prior=torch.load(path/f'grad{index}-{rank}.pt',mmap=True,weights_only=True)
        err=[]
        for k,w,d,*_ in adam.items:
            g=d().float()
            v=prior[k].cuda().float()
            err.append((g-v).norm()/(v.norm()+1e-30))
        e=torch.stack(err).max()
        dist.all_reduce(e,op=dist.ReduceOp.MAX)
        _log('grad replay',index,e.item())
        if not e<=.025:
            raise ValueError(('eager graph',index,e.item()))
    dist.barrier()
    _log('step',label,phase,index,loss.item(),torch.cuda.mem_get_info())
    assert torch.isfinite(loss).all()


def verify(label,body,items,read,ids,tok,labels,symm):
    S=tok.numel()
    def feed(i):
        tok.copy_(ids[i*S:i*S+S])
        labels.copy_(ids[i*S+1:i*S+S+1])
    loss=body()
    torch.cuda.synchronize()
    _log("loss",loss.item(),torch.cuda.mem_get_info())
    if symm.check_err() or not torch.isfinite(loss).all():
        raise ValueError('invalid initial step')
    torch.cuda.empty_cache()
    adam=Adam(items)
    prior={}
    # Inspect only in the validation process. The graph and timers contain no readback.
    if label == "ak":
        ex = read.__self__
        out = ex.exterior
        places = [ex.plan.inputs[w] for _ in ex.arenas for w in ex.case.paired.values()]
        places.extend(out.plan.inputs[w] for w in out.pairing.values())
    elif label != "ap" or read is not None:
        raise ValueError(label)

    def check_copies():
        count = 0
        for layout, item in zip(places,adam.items,strict=True):
            by_rank = dict(layout)
            if len(set(by_rank.values())) == dist.get_world_size():
                continue
            name, w, grad, _, master, m, v, step = item
            local = torch.cat([a.flatten().float() for a in (w,grad(),master,m,v,step)])
            data = local.new_empty((dist.get_world_size(),local.numel()))
            dist.all_gather_into_tensor(data.flatten(),local)
            seen = {}
            for rank,box in by_rank.items():
                first = seen.setdefault(box,rank)
                if first != rank and not torch.equal(data[first],data[rank]):
                    raise ValueError(("unequal update copies",name,first,rank))
            count += 1
        _log("checked partial replicas",count)

    def check_inputs(index):
        from marked_body import edge
        local = int(os.environ["LOCAL_WORLD_SIZE"])
        length = S // (dist.get_world_size() // local)
        first = (index - 1) * S + (dist.get_rank() // local) * length
        for offset,t in enumerate(("tok","labels")):
            x = out.output(t,edge(out,t)).flatten()
            if not torch.equal(x, ids[first+offset:first+offset+length]):
                raise ValueError(("CP inputs",dist.get_rank(),t,index))
        print("CP inputs",dist.get_rank(),index,first,first+length,flush=True)
    for i in range(2):
        feed(i)
        if i:
            loss=body()
        if label == "ak":
            check_inputs(i+1)
        snapshot(label,'eager',i+1,loss,adam,read)
        adam.update()
        adam.verify(i+1,prior)
        if label == "ak":
            check_copies()
        if symm.check_err():
            raise ValueError('synchronization')
    prior.clear()
    adam.reset()
    feed(0)
    torch.cuda.empty_cache()
    result=torch.empty((),device='cuda')
    def run():
        loss=body()
        result.copy_(loss.reshape(()))
        adam.update()
    dist.barrier()
    graph=capture(run)
    adam.reset()
    dist.barrier()
    for i in range(2):
        feed(i)
        graph.replay()
        torch.cuda.synchronize()
        if symm.check_err():
            raise ValueError('synchronization')
        if label == "ak":
            check_inputs(i+1)
        snapshot(label,'graph',i+1,result,adam,read)
        adam.verify(i+1,prior)
        if label == "ak":
            check_copies()
    _log("PASS stateful",label)
