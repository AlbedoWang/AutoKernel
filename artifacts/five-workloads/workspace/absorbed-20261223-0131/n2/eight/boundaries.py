"""Independent FP32 check of the unclustered sections on actual boundary activations."""
import torch
from pathlib import Path
from proto.ir_study.h100_anchor.execute import rel_error

def verify(mode,j,weights,ids,rot,load,updated):
    root=Path('verification/absorbed-n2')/mode
    S=rot['config']['max_position_embeddings']
    wte,wn,wh='model.embed_tokens.weight','model.norm.weight','lm_head.weight'
    def grads(idx):
        parts=[torch.load(root/f'grad{idx}-{i}.pt',weights_only=True,mmap=True) for i in range(2)]
        def join(name,dim):
            if name in weights and weights[name].ndim == 1 and parts[0][name].shape == weights[name].shape:
                assert all(torch.equal(parts[0][name],p[name]) for p in parts)
                return parts[0][name]
            return torch.cat([p[name] for p in parts],dim)
        if mode=='tt':
            assert all(torch.equal(parts[0]['norm.weight'],p['norm.weight']) for p in parts)
            return {wh:join(wh,0),wn:parts[0]['norm.weight'],wte:join('tok_embeddings.weight',0)}
        return {wh:join(wh,0),wn:join(wn,0),wte:join(wte,1)}
    current={k:weights[k] for k in (wte,wn,wh)}
    if j==2:
        old=grads(1)
        current={k:updated(x,old[k]) for k,x in current.items()}
    grad=grads(j)
    tokens=ids[(j-1)*S:j*S].cuda()
    targets=ids[(j-1)*S+1:j*S+1].cuda()
    first=load(mode,f'eager{j}',0)
    last=load(mode,f'eager{j}',31)
    table=current[wte].cuda().float().requires_grad_()
    with torch.enable_grad():
        x=torch.nn.functional.embedding(tokens,table)
        x.backward(first['dX0'].cuda().float())
    errors={'embedding':rel_error(first['X0'].cuda(),x.detach()),wte:rel_error(grad[wte].cuda(),table.grad)}
    del x,table
    head=current[wh].cuda().float().requires_grad_()
    norm=current[wn].cuda().float().requires_grad_()
    h=last['X1'].cuda().float().requires_grad_()
    loss=0.
    for i in range(0,S,512):
        with torch.enable_grad():
            v=h[i:i+512]
            z=v*torch.rsqrt(v.square().mean(-1,keepdim=True)+rot['config']['rms_norm_eps'])*norm
            cost=torch.nn.functional.cross_entropy(z@head.T,targets[i:i+512],reduction='sum')/S
            cost.backward()
            loss+=cost.item()
    errors.update({wn:rel_error(grad[wn].cuda(),norm.grad),wh:rel_error(grad[wh].cuda(),head.grad),
                   'dX1':rel_error(last['dX1'].cuda(),h.grad)})
    print('endpoints',mode,j,loss,errors,flush=True)
    return dict(loss=loss,errors=errors)
