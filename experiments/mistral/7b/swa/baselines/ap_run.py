"""AutoParallel forward pass for the first Mistral block with sliding-window attention."""
import json,os,sys,time
from pathlib import Path
import torch
import torch.distributed as dist
from torch.distributed.tensor import Shard,Replicate
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset
from autoparallel import AutoParallel,autoparallel_backend
from autokernel.workloads import deepseek_torch,llama_torch
from proto.ir_study.common.cases import CONFIGS,CASES
from proto.ir_study.h100_anchor.native_baselines.export import hf_module
from proto.ir_study.h100_anchor.native_baselines import gate


def plan(ex, dest):
    decode = ex["case"] == "C7"
    name,part=CASES[ex["case"]]
    assert part=="whole"
    with torch.device("meta"):
        from transformers import MistralModel, MistralConfig, AttentionInterface
        from autoparallel.ops import doc_packed_attn
        def packed(module,query,key,value,attention_mask,scaling,sliding_window,**kwargs):
            q,k,v = (x.transpose(1,2) for x in (query,key,value))
            cu = torch.arange(2,dtype=torch.int32,device=q.device).view(1,2)*q.shape[1]
            return doc_packed_attn(q,k,v,cu,1,scale=scaling,window_size=(sliding_window-1,0),enable_gqa=True),None
        AttentionInterface.register("ap_varlen",packed)
        cfg=MistralConfig.from_dict(ex['config'])
        cfg._attn_implementation="ap_varlen"
        hf=MistralModel(cfg)
        layer=hf.layers[0]
        model=(deepseek_torch._Decode(layer,cfg,ex["seq"]) if decode else llama_torch._Layer(layer,cfg))
        model=model.to(torch.bfloat16).eval().requires_grad_(False)
    x=ex['x']
    b=1
    shapes=[(b,x.size(0) if decode else ex['seq'],cfg.hidden_size),*(tuple(ex[t].reshape(1,-1,cfg.hidden_size//cfg.num_attention_heads).shape) for t in ('cos','sin'))]
    if decode:
        shapes.extend([(b,1,ex['seq'],d) for d in (cfg.kv_lora_rank,cfg.hidden_size//cfg.num_attention_heads)])
    def input_fn():
        return tuple(torch.empty(shape,device="cuda",dtype=torch.bfloat16) for shape in shapes)
    pl=(Replicate(),) if decode else (Shard(1),)
    mesh=dist.device_mesh.init_device_mesh("cuda",(dist.get_world_size(),),mesh_dim_names=("u",))
    t0=time.perf_counter()
    if not dist.get_rank():
        print("trace",name,shapes,pl,flush=True)
    with AutoParallel(model,input_fn,mesh,repeated_subgraphs=True,solver_time_limit_seconds=120) as autop:
        if not dist.get_rank():
            (dest/"raw.py").write_text(autop.gm.code)
        weights = tuple(ex["hf"].values())
        matrices = sum(w.numel() for w in weights if w.ndim >= 2)
        vectors = sum(w.numel() for w in weights if w.ndim < 2)
        budget = (matrices / dist.get_world_size() + vectors)/(matrices + vectors)
        autop.add_parameter_memory_constraint(low=None,high=budget)
        autop.add_input_constraints([pl]*len(shapes))
        autop.add_output_constraints([pl]*(3 if decode else 1))
        t1=time.perf_counter()
        placement=autop.optimize_placement(verbose=False)
        t2=time.perf_counter()
        if not dist.get_rank():
            sol=autop.sharding_optimizer.get_json()
            (dest/"solution.json").write_text(json.dumps(sol,default=str,indent=1))
            print('AP solved',sol['summary'],flush=True)
        t3=time.perf_counter()
        pmod=autop.apply_placement(placement)
        t4=time.perf_counter()
        if not dist.get_rank():
            (dest/"parallel.py").write_text(autop.parallel_gm.code)
    return pmod,dict(trace_s=t1-t0,solve_s=t2-t1,apply_s=t4-t3)


def prepare(ex,pmod,dest):
    rank,world=dist.get_rank(),dist.get_world_size()
    pmod.to_empty(device="cuda")
    params=dict(pmod.named_parameters())
    assert set(params)=={"layer."+k for k in ex["hf"]},list(params)
    layout={}
    for k,p in params.items():
        w=ex["hf"][k.removeprefix("layer.")]
        size,off=compute_local_shape_and_global_offset(p.shape,p.device_mesh,p.placements)
        value=w[tuple(slice(i,i+n) for i,n in zip(off,size,strict=True))]
        local=p.to_local()
        layout[k]=dict(shape=list(w.shape),local=list(local.shape),off=list(off),placement=str(p.placements),dtype=str(p.dtype))
        assert p.shape==w.shape and p.dtype==torch.bfloat16 and local.shape==value.shape,(k,p.shape,w.shape)
        local.copy_(value.to("cuda",p.dtype))
    for k,buf in pmod.named_buffers():
        assert k=="positions",k
        dst=buf.to_local() if hasattr(buf,'to_local') else buf
        dst.copy_(torch.arange(ex['seq']-ex['x'].size(0),ex['seq'],device='cuda'))
    layouts=[None]*world
    dist.all_gather_object(layouts,layout)
    if not rank:
        (dest/"layouts.json").write_text(json.dumps(layouts,indent=1))
    for k,p in params.items():
        if p.ndim>=2:
            assert p.to_local().numel()*world==p.numel(),(k,layout[k])
            assert len({tuple(l[k]["off"]) for l in layouts})==world,(k,layout[k])
    def cuda(x):
        return x.contiguous().to('cuda',torch.bfloat16)
    if ex['case']=="C4":
        args=tuple(cuda(ex[t].chunk(world,0)[rank].unsqueeze(0)) for t in ("x","cos","sin"))
        return args,None
    cache=torch.load("cache.pt",weights_only=True,mmap=True)
    args=(cuda(ex['x'].unsqueeze(0)),*(cuda(ex[t].view(1,ex['x'].size(0),-1)) for t in ('cos','sin')),
          *(cuda(cache[t].view(1,1,ex["seq"],-1)) for t in ("Kcbefore_0","Vcbefore_0")))
    return args,cache


def check(ex,ys,cache,dest,stage):
    rank,world=dist.get_rank(),dist.get_world_size()
    if cache is None:
        y,=ys
        assert y.dtype==torch.bfloat16 and y.numel()*world==ex["ref"].numel()
        err=gate.gathered_error(y,ex["ref"],rank,world)
        values=[dict(X1=err)]
        dist.broadcast_object_list(values,src=0)
    else:
        e={}
        nq=ex["x"].size(0)
        for t,y in zip(("X1","Kc_0","Vc_0"),ys,strict=True):
            assert y.dtype==torch.bfloat16
            ref=ex['refs'][t]
            actual=y.reshape_as(ref).float().cpu()
            e[t]=gate.rel_error(actual,ref)
            xx, yy = actual[-nq:].float(), ref[-nq:].float()
            e[t+'_worst_position'] = float(((xx-yy).norm(dim=1)/(yy.norm(dim=1)+1e-30)).max())
            if t!='X1':
                orig=cache[t.replace("c_","cbefore_")][:-nq].bfloat16().float()
                assert torch.equal(actual[:-nq],orig),(t,rank)
                e[t+"_last"]=gate.rel_error(actual[-nq:],ref[-nq:])
        values=[None]*world
        dist.all_gather_object(values,e)
    if not rank:
        (dest/(stage+".json")).write_text(json.dumps(values,indent=1))
        print(stage,values[0],flush=True)
    assert all(0<=v<=0.025 for row in values for v in row.values()),values
    return max(v for row in values for v in row.values())


def main():
    torch.set_grad_enabled(False)
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    from autokernel.runtime.nccl_env import configure_nccl
    configure_nccl()
    dist.init_process_group('nccl',device_id=torch.device("cuda",torch.cuda.current_device()))
    torch.nn.attention.activate_flash_attention_impl("FA3")
    out=Path(sys.argv[1])
    ex=torch.load("rotary.pt",weights_only=True,mmap=True)
    try:
        pmod,times=plan(ex,out)
    except Exception as err:
        import traceback
        if not dist.get_rank():
            for frame,_ in traceback.walk_tb(err.__traceback__):
                if frame.f_code.co_name=="propagate_tensor_meta":
                    v=frame.f_locals
                    print("metadata failure",v["op"],v.get("tm"),getattr(v.get("ospec"),"tensor_meta",None),flush=True)
                if frame.f_code.co_name=="build_sharding_metadata":
                    print("node",frame.f_locals["node"].format_node(),flush=True)
                    (out/"failed.py").write_text(frame.f_locals["node"].graph.python_code("self").src)
        raise
    args,cache=prepare(ex,pmod,out)
    t=time.perf_counter()
    compiled=torch.compile(pmod,backend=autoparallel_backend(enable_ac=False),fullgraph=True)
    def run():
        ys=compiled(*args)
        return (ys,) if isinstance(ys,torch.Tensor) else tuple(ys)
    ys=run()
    torch.cuda.synchronize()
    times["compile_first_forward_s"]=time.perf_counter()-t
    eager=check(ex,ys,cache,out,"eager")
    for _ in range(3):
        run()
    torch.cuda.synchronize()
    dist.barrier()
    outputs=[]
    def step():
        outputs[:]=run()
    graph=gate.capture(step)
    graph.replay()
    torch.cuda.synchronize()
    graph_err=check(ex,outputs,cache,out,"graph")
    names=gate.profiled_names(run)
    timing=gate.measure(graph,step,replays=20,trials=7)
    timing.update(names)
    graph.replay()
    torch.cuda.synchronize()
    check(ex,outputs,cache,out,"post")
    if not dist.get_rank():
        row=dict(case=ex["case"],rel_err_eager=eager,rel_err_graph=graph_err,err=False,**times,**timing)
        (out/"results.jsonl").write_text(json.dumps(row)+"\n")
        print(row,flush=True)
    dist.barrier()
    torch.cuda.synchronize()
    del graph
    dist.barrier()
    sys.stdout.flush()
    os._exit(0)


if __name__=="__main__":
    from torch.nn.attention import SDPBackend,sdpa_kernel
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        main()
