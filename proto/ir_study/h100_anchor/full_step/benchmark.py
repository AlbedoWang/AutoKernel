import sys, os, gzip, pickle, time, torch
import torch.distributed as dist
from autokernel.runtime.nccl_env import configure_nccl
from autokernel.workloads.llama_torch import LAYERS
from proto.ir_study.common.cases import CONFIGS
from proto.ir_study.h100_anchor.mesh import symmetric_group
from proto.ir_study.h100_anchor.training import _log

rank = int(os.environ['LOCAL_RANK'])
label=sys.argv[1]
torch.cuda.set_device(rank)
torch.manual_seed(0)
configure_nccl()
dist.init_process_group('nccl',device_id=torch.device("cuda",rank))
torch.autograd.set_multithreading_enabled(False)
torch.set_grad_enabled(False)
torch.nn.attention.activate_flash_attention_impl("FA3")
assert torch.nn.attention.current_flash_attention_impl()=="FA3"
rank=dist.get_rank()
symm=symmetric_group()
with gzip.open('case.pkl.gz') as f:
    case=pickle.load(f)
weights=torch.load('../weights.pt',map_location='cpu',mmap=True,weights_only=True)
rot=torch.load('../rotary.pt',weights_only=True)
ids=torch.load('../tokens.pt',weights_only=True).cuda()
S=rot['config']['max_position_embeddings']
N=rot['config']['num_hidden_layers']
config = CONFIGS["llama_layer_train"]["full"]
if (N != LAYERS or any(rot["config"][k] != v for k, v in config.items())
        or len(weights) != 9*N + (2 if config.get("tie_word_embeddings") else 3)
        or case.g.mesh.world != dist.get_world_size()):
    raise ValueError("wrong model, input or mesh for this freeze")
tok,labels=ids[:S].clone(),ids[1:S+1].clone()
names={k:case.traced.meta['torch']['sources'][k][1].removeprefix('layer.layer.') for k in case.params}
layers=[{n:weights[f'model.layers.{i}.{n}'] for n in names.values()} for i in range(N)]
ends={k:w for k,w in weights.items() if not k.startswith('model.layers.')}

_log('launch',label,'FA3',time.time())
from trainstep import verify,planned_params,native_params
if label=='ak':
    from marked_body import build
    ex,out,body,keys=build(case,layers,names,rot,ends,tok,labels,symm,rank)
    read=ex.layer_outputs
    items=planned_params(ex,out,keys,names)
elif label=='ap':
    import meta
    model,body=meta.build(weights,rot,tok,labels)
    read=None
    items=native_params(model)
else:
    raise ValueError(label)
from measure import measure
runner={"time":measure, "verify":verify}[sys.argv[2]]
runner(label,body,items,read,ids,tok,labels,symm)
dist.barrier()
if label == 'ak' and ex.rma is not None:
    ex.rma.close()
dist.destroy_process_group()
