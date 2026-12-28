"""Validate stored real training outputs independently of the measured training process."""
import copy,gzip,pickle,sys,os,json
from pathlib import Path
import torch
from autokernel.runtime import lib
from proto.ir_study.h100_anchor.execute import rel_error
from proto.ir_study.h100_anchor.training import _Check
from marked_body import layer_values
rank=int(os.environ['LOCAL_RANK'])
torch.cuda.set_device(rank)
torch.distributed.init_process_group('gloo')
torch.set_grad_enabled(False)
mode=sys.argv[1]
with gzip.open('case.pkl.gz') as f:
    case=pickle.load(f)
weights=torch.load('../weights.pt',map_location='cpu',mmap=True,weights_only=True)
rot=torch.load('../rotary.pt',weights_only=True)
ids=torch.load('../tokens.pt',weights_only=True)
names={k:case.traced.meta['torch']['sources'][k][1].removeprefix('layer.layer.') for k in case.params}
depth = rot["config"]["num_hidden_layers"]
local = int(os.environ["LOCAL_WORLD_SIZE"])
layers=[{n:weights[f'model.layers.{i}.{n}'] for n in names.values()} for i in range(depth)]
g=case.traced
values=layer_values(case,layers,names,rot)
joint=copy.copy(g)
joint.ops=[o for o in g.ops if o.phase!='opt']
grads={o.inputs[0]:o.inputs[1] for o in g.ops if o.phase=='opt'}
class Check(_Check):
    def __init__(self):
        self.values,self.joint=values,joint
        self.names=dict(X1='X1',dX0='dX0',**{t:grads[t] for t in names})
check=Check()
def load(arm,stage,i):
    return torch.load(f'verification/{arm}/{stage}-L{i}.pt',mmap=True,weights_only=True)
def updated(w,g):
    v=w.cuda()
    p=v.float()
    lib.adam_step(v,g.cuda().view_as(v),p,torch.zeros_like(p),torch.zeros_like(p))
    return v.cpu()
def err(x,y):
    return rel_error(x.cuda(),y.cuda().reshape(x.shape))
rows=[]
for i in range(rank,depth,local):
    check.i=i
    base=dict(values[i])
    for j in (1,2):
        got=load(mode,f'eager{j}',i)
        for phase in ('eager','graph'):
            if j==2:
                first=load(mode,phase+'1',i)
                for k in names:
                    values[i][k]=updated(base[k],first[k])
            data=load(mode,f'{phase}{j}',i)
            if i:
                prev=load(mode,f'{phase}{j}',i-1)
                if not torch.equal(data['X0'].view(-1),prev['X1'].view(-1)) or not torch.equal(data['dX0'].view(-1),prev['dX1'].view(-1)):
                    raise ValueError(('boundary',i,j,phase))
            ref=check.reference(data['X0'].reshape_as(values[i]['X0']),data['dX1'].reshape_as(values[i]['dX1']),torch.float32)
            errors={k:err(data[k],v) for k,v in ref.items()}
            replay={k:err(data[k],got[k]) for k in got}
            row=dict(layer=i,step=j,phase=phase,local=errors,replay=replay)
            rows.append(row)
            print('checks',mode,i,j,phase,max(errors.items(),key=lambda x:x[1]),max(replay.values()),flush=True)
Path(f'{mode}-reference-{rank}.json').write_text(json.dumps(rows))
endpoint_ok=True
if rank<2:
    from boundaries import verify
    endpoints=verify(mode,rank+1,weights,ids,rot,load,updated)
    Path(f'{mode}-ends-{rank+1}.json').write_text(json.dumps(endpoints))
    endpoint_ok=max(endpoints["errors"].values())<=.025
torch.distributed.barrier()
torch.distributed.destroy_process_group()
assert endpoint_ok
assert len(rows)==4*len(range(rank,depth,local)) and all(0<=v<=.025 for row in rows for kind in ['local','replay'] for v in row[kind].values())
