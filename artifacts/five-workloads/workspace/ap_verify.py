import json
from pathlib import Path
import torch
import torch.distributed as dist
from torch.distributed.tensor import Shard
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset
from autoparallel import AutoParallel, autoparallel_backend
from transformers import LlamaConfig, LlamaModel
from autokernel.workloads.llama_torch import _Layer
from four_inputs import _log, _full

class Four(torch.nn.Module):
    def __init__(self, config, lora):
        super().__init__()
        cfg=LlamaConfig(**dict(config,num_hidden_layers=4))
        cfg._attn_implementation="sdpa"
        model=LlamaModel(cfg).bfloat16()
        self.layers=torch.nn.ModuleList()
        for layer in model.layers:
            if lora:
                from torchtitan.config.transform import LoRATransform
                from torchtitan.models.common.linear import Linear
                layer.requires_grad_(False)
                for name,p in list(layer.named_modules()):
                    if isinstance(p,torch.nn.Linear):
                        assert p.bias is None
                        spec=Linear.Config(in_features=p.in_features,out_features=p.out_features,
                                           bias=False,inplace_wgrad_accum=False)
                        adapted=LoRATransform(rank=8,alpha=16.).transform(spec).build().bfloat16()
                        adapted.weight=p.weight
                        layer.set_submodule(name,adapted)
            self.layers.append(_Layer(layer,cfg))

    def forward(self,x,cos,sin):
        positions=torch.arange(x.shape[1],device=x.device)[None]
        for layer in self.layers:
            x=layer.layer(x,attention_mask=None,position_ids=positions,position_embeddings=(cos,sin),use_cache=False)
        return x

def run(export,dest,check,names,frozen):
    rank=dist.get_rank()
    mesh=dist.device_mesh.init_device_mesh("cuda",(8,),mesh_dim_names=("u",))
    lora=any(k.endswith(".lora_a.weight") for k in export["layers"][0])
    with torch.device("meta"):
        model=Four(export["config"],lora).train()
    args=tuple(export[t].reshape(1,export["seq"],-1) for t in ("x","cos","sin"))
    def inputs():
        return tuple(torch.empty(t.shape,dtype=t.dtype,device='cuda',requires_grad=i==0) for i,t in enumerate(args))
    total=sum(p.numel()*p.element_size() for p in model.parameters())
    small=sum(p.numel()*p.element_size() for p in model.parameters() if p.ndim<2)
    budget=((total-small)/mesh.size()+small)/total
    _log("AP",model,"inputs",[(t.shape,t.dtype) for t in args],budget)
    with torch.enable_grad(),torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.FLASH_ATTENTION),AutoParallel(
            model,inputs,mesh,repeated_subgraphs=True,solver_time_limit_seconds=120) as ap:
        if not rank:
            (dest/"trace.txt").write_text(ap.gm.code)
        ap.add_parameter_memory_constraint(high=budget)
        ap.add_input_constraints([(Shard(1),)]*3)
        ap.add_output_constraints([(Shard(1),)])
        placement=ap.sharding_optimizer.load_placements(str(frozen))
        _log("AP restored",frozen,len(placement))
        pm=ap.apply_placement(placement)
        if not rank:
            (dest/"parallel.txt").write_text(ap.parallel_gm.code)
    pm.to_empty(device="cuda")
    state={f"layers.{i}.layer.{k}":v for i,layer in enumerate(export["layers"]) for k,v in layer.items()}
    assert set(dict(pm.named_parameters()))==set(state)
    layout={}
    for key,p in pm.named_parameters():
        v=p.to_local()
        shape,off=compute_local_shape_and_global_offset(p.shape,p.device_mesh,p.placements)
        layout[key]=[tuple(p.shape),tuple(shape),tuple(off),str(p.placements),p.requires_grad]
        value=state[key].reshape(p.shape)[tuple(slice(o,o+n) for o,n in zip(off,shape))]
        assert value.dtype==p.dtype
        v.copy_(value)
        assert torch.equal(v,value.cuda())
    layouts=[None]*8
    dist.all_gather_object(layouts,layout)
    if not rank:
        (dest/"layout.json").write_text(json.dumps(layouts))
    for k,p in pm.named_parameters():
        if p.ndim>=2 and (p.to_local().numel()*8!=p.numel() or len({item[k][2] for item in layouts})!=8):
            raise ValueError(("persistent matrix layout",k,layout[k]))
    compiled=torch.compile(pm,backend=autoparallel_backend(enable_ac=False))
    def shard(t):
        return t.chunk(8,1)[rank].contiguous().cuda()
    x,cos,sin=map(shard,args)
    x.requires_grad_(True)
    dy=shard(export["dX1"].reshape_as(args[0]))
    from proto.ir_study.h100_anchor.execute import rel_error, _Timed
    from autokernel.runtime import harness
    def step():
        nonlocal y
        x.grad=None
        pm.zero_grad(set_to_none=True)
        with torch.enable_grad(),torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.FLASH_ATTENTION):
            y=compiled(x,cos,sin)
            y.backward(dy)
            y=y.detach()
    y=None
    previous={}
    def verify(stage):
        torch.cuda.synchronize()
        errors={}
        def compare(index,k,value):
            if index!=rank:
                return
            v=value.detach().contiguous().view(-1)
            assert v.dtype==torch.bfloat16
            ref=check.stacks[torch.float32][k].cuda().reshape_as(v)
            if not ref.count_nonzero():
                assert not v.count_nonzero(), (k,"expected exact zero")
            if stage=="eager":
                previous[k]=v.cpu()
            errors[k]=(rel_error(v,ref),rel_error(v,previous[k].cuda()))
        compare(3,"X1",_full(y.squeeze(0)))
        compare(0,"dX0",_full(x.grad.squeeze(0)))
        params=dict(pm.named_parameters())
        for i in range(4):
            for k,name in names.items():
                p=params[f"layers.{i}.layer.{name}"]
                if not p.requires_grad:
                    assert p.grad is None
                    continue
                assert p.grad.placements==p.placements
                compare(i,k,p.grad.full_tensor())
        rows=[None]*8
        dist.all_gather_object(rows,errors)
        _log("AP continuous, replay",stage,json.dumps(rows[:4]))
        assert all(torch.isfinite(torch.tensor(pair[0])) and 0<=pair[1]<=.025 for row in rows for pair in row.values())
    step()
    verify("eager")
    from ap_boundaries import inspect_layers
    inspect_layers(ap,pm,x,cos,sin,dy,y,check,names)
import gzip,os,pickle,sys
from pathlib import Path
from dataclasses import replace
import torch
import torch.distributed as dist
from autokernel.runtime.nccl_env import configure_nccl
from autokernel.runtime.sync import Symm
from autokernel.price.machine import load as machine
from autokernel.runtime.expression import DefinedValues
from four_inputs import _inputs, _Check, _log, Stack, Blocks, capture, load

rank=int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(rank)
torch.manual_seed(0)
configure_nccl()
dist.init_process_group("nccl",device_id=torch.device("cuda",rank))
torch.set_grad_enabled(False)
torch.autograd.set_multithreading_enabled(False)
torch.nn.attention.activate_flash_attention_impl("FA3")
dest=Path(sys.argv[1])
with gzip.open("case.pkl.gz") as f:
    cs=pickle.load(f)
if Path.cwd().name=="four":
    from native_inputs import _inputs
values,names,export=_inputs(cs,"../c8-rotary.pt",4,dest)
run(export,dest,_Check(cs,values),names,Path(sys.argv[2])/"placement.json")
dist.barrier()
dist.destroy_process_group()
