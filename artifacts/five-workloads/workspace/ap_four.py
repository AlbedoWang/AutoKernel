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

def run(export,dest):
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
        placement=ap.optimize_placement(verbose=True)
        if not rank:
            ap.sharding_optimizer.save_placements(str(dest/"placement.json"))
            sol=ap.sharding_optimizer.get_json()
            (dest/"solve.json").write_text(json.dumps(sol,default=str))
            _log("AP solution",sol["summary"])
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
    with torch.enable_grad(), torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.FLASH_ATTENTION):
        y=compiled(x,cos,sin)
        y.backward(dy)
    torch.cuda.synchronize()
    for k,p in pm.named_parameters():
        if p.requires_grad:
            if p.grad is None or p.grad.placements!=p.placements: raise ValueError(("gradient layout",k))
            if k.endswith(".lora_a.weight") and torch.count_nonzero(p.grad.to_local()): raise ValueError(k)
        elif p.grad is not None: raise ValueError(("frozen",k))
    _log("AP F+B",y.shape,x.grad.shape,sum(p.grad is not None for p in pm.parameters()))
