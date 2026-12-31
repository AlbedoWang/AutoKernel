import json
import torch
import torch.distributed as dist
from torch.distributed.tensor import Shard
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset
import graph_trainer
from transformers import LlamaConfig, LlamaModel
from autokernel.workloads.llama_torch import _Layer
from native_inputs import _log, _full

class Four(torch.nn.Module):
    def __init__(self, config, lora, mesh=None):
        super().__init__()
        cfg=LlamaConfig(**dict(config,num_hidden_layers=4))
        if mesh is None:
            cfg._attn_implementation="sdpa"
        else:
            graph_trainer.attention(cfg,mesh)
        model=LlamaModel(cfg).bfloat16()
        self.layers=torch.nn.ModuleList()
        for layer in model.layers:
            if lora:
                if mesh is None:
                    from torchtitan.config.transform import LoRATransform
                    convert=LoRATransform(rank=8,alpha=16.).transform
                else:
                    from torchtitan.components.lora import LoRAConverter
                    convert=LoRAConverter(LoRAConverter.Config(rank=8,alpha=16.)).convert
                from torchtitan.models.common.linear import Linear
                layer.requires_grad_(False)
                for name,p in list(layer.named_modules()):
                    if isinstance(p,torch.nn.Linear):
                        assert p.bias is None
                        spec=Linear.Config(in_features=p.in_features,out_features=p.out_features,
                                           bias=False,**({"inplace_wgrad_accum":False} if mesh is None else {}))
                        adapted=convert(spec).build().bfloat16()
                        adapted.weight=p.weight
                        layer.set_submodule(name,adapted)
            self.layers.append(_Layer(layer,cfg))

    def forward(self,x,cos,sin):
        positions=torch.arange(x.shape[1],device=x.device)[None]
        for layer in self.layers:
            x=layer.layer(x,attention_mask=None,position_ids=positions,position_embeddings=(cos,sin),use_cache=False)
        return x

def run(export,dest,check,names):
    rank, world = dist.get_rank(), dist.get_world_size()
    mesh=graph_trainer.cp_mesh()
    lora=any(k.endswith(".lora_a.weight") for k in export["layers"][0])
    with torch.device("meta"):
        model=Four(export["config"],lora,mesh).train()
    args=tuple(export[t].reshape(1,export["seq"],-1) for t in ("x","cos","sin"))
    def inputs():
        return tuple(torch.empty(t.shape,dtype=t.dtype,device='cuda',requires_grad=i==0) for i,t in enumerate(args))
    total=sum(p.numel()*p.element_size() for p in model.parameters())
    vectors=[p.numel()*p.element_size() for p in model.parameters() if p.ndim<2]
    small=sum(vectors)
    budget=((total-small)/world+small)/total
    _log("AP",model,"inputs",[(t.shape,t.dtype) for t in args],budget)
    if mesh is not None:
        pl=(Shard(1),Shard(1))
        with torch.enable_grad(),torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.FLASH_ATTENTION):
            pm,_=graph_trainer.place(model,inputs,mesh,dest,[pl]*3,[pl])
    else:
        from autoparallel import AutoParallel
        mesh=dist.device_mesh.init_device_mesh("cuda",(world,),mesh_dim_names=("u",))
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
    layouts=[None]*world
    dist.all_gather_object(layouts,layout)
    if not rank:
        (dest/"layout.json").write_text(json.dumps(layouts))
    # AP may shard vectors and spend the same byte budget on vector-sized adapters.
    local=sum(p.to_local().numel()*p.element_size() for p in pm.parameters())
    if local*world > total+(world-1)*small:
        raise ValueError(("persistent parameter bytes",local,budget*total))
    for k,p in pm.named_parameters():
        if any(d.is_replicate() for d in p.placements) and p.numel()*p.element_size() <= max(vectors,default=0):
            continue
        if p.to_local().numel()*world!=p.numel() or len({item[k][2] for item in layouts})!=world:
            raise ValueError(("persistent matrix layout",k,layout[k]))
    compiled=None
    if mesh.ndim==1:
        from autoparallel import autoparallel_backend
        compiled=torch.compile(pm,backend=autoparallel_backend(enable_ac=False))
    def shard(t):
        return t.chunk(world,1)[rank].contiguous().cuda()
    _measure(pm,compiled,args,export,check,names,shard,_full)


def run_tp(export,dest,check,names):
    from tensor_parallel import parallelize

    lora=any(k.endswith(".lora_a.weight") for k in export["layers"][0])
    with torch.device("meta"):
        model=Four(export["config"],lora).train()
    state={f"layers.{i}.layer.{k}":v for i,layer in enumerate(export["layers"]) for k,v in layer.items()}
    axes=parallelize(model,model.layers[0].config,state)
    args=tuple(export[t].reshape(1,export["seq"],-1) for t in ("x","cos","sin"))
    _measure(model,model,args,export,check,names,lambda t:t.contiguous().cuda(),lambda t:t,axes)


def _measure(pm,compiled,args,export,check,names,load,assemble,axes=None):
    rank,world=dist.get_rank(),dist.get_world_size()
    x,cos,sin=map(load,args)
    x.requires_grad_(True)
    dy=load(export["dX1"].reshape_as(args[0]))
    from proto.ir_study.h100_anchor.execute import rel_error, _Timed
    from autokernel.runtime import harness
    if compiled is None:
        with torch.enable_grad(),torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.FLASH_ATTENTION):
            joint=graph_trainer.compile_step(pm,(x,cos,sin),dy)
    def step():
        nonlocal y
        if compiled is None:
            y=joint().detach()
            return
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
            if index%world!=rank:
                return
            v=value.detach().contiguous().view(-1)
            assert v.dtype==torch.bfloat16
            ref=check.stacks[index,torch.float32][k].cuda().reshape_as(v)
            if not ref.count_nonzero():
                assert not v.count_nonzero(), (k,"expected exact zero")
            if stage=="eager":
                previous[index,k]=v.cpu()
            errors[str(index)+"."+k]=(rel_error(v,ref),rel_error(v,previous[index,k].cuda()))
        compare(3,"X1",assemble(y.squeeze(0)))
        compare(0,"dX0",assemble(x.grad.squeeze(0)))
        params=dict(pm.named_parameters())
        for i in range(4):
            for k,name in names.items():
                p=params[f"layers.{i}.layer.{name}"]
                if not p.requires_grad:
                    assert p.grad is None
                    continue
                if axes is None:
                    assert p.grad.placements==p.placements
                    grad=p.grad.full_tensor()
                else:
                    from tensor_parallel import full_gradient
                    grad=full_gradient(p,axes[f"layers.{i}.layer.{name}"])
                compare(i,k,grad)
                del grad
        rows=[None]*world
        dist.all_gather_object(rows,errors)
        _log("AP" if axes is None else "TP","continuous, replay",stage,json.dumps(rows[:4]))
        assert all(torch.isfinite(torch.tensor(pair[0])) and 0<=pair[1]<=.025 for row in rows for pair in row.values())
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3): step()
        verify('eager')
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph,stream=stream):
        step()
    torch.cuda.current_stream().wait_stream(stream)
    for _ in range(3): graph.replay()
    verify('graph')
    samples=[]
    harness.time_graph(_Timed(graph,0),n_replays=8,trials=12,warm=3,samples=samples)
    _log("samples_ms",samples)
    verify('post')
    del graph
