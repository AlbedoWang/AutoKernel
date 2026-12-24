import gzip,os,pickle,sys
from pathlib import Path
from dataclasses import replace
import torch
import torch.distributed as dist
from autokernel.runtime.nccl_env import configure_nccl
from autokernel.runtime.sync import Symm
from autokernel.price.machine import load as machine
from autokernel.runtime.expression import DefinedValues
from native_inputs import _inputs, _Check, _log, Stack, Blocks, capture, load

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
values,names,export=_inputs(cs,"../c8-rotary.pt",4,dest)
if sys.argv[2]=="tt":
    from native_inputs import check_native
    check_native(cs,values,names)
elif sys.argv[2]=="ap":
    from ap_measure import run
    run(export,dest,_Check(cs,values),names,Path(sys.argv[3])/"placement.json")
else:
    p,s,record=load("winner.json")
    cs=replace(cs,params=tuple(w for w in cs.params if w in p.inputs))
    for layer in values:
        defined=DefinedValues(cs.g,layer,"cpu")
        layer.update({k:defined[k] for k in cs.params if k not in layer})
    check=_Check(cs,values)
    symm=Symm()
    ex=Stack(cs,p,s,Blocks(cs,*machine("h100x8")),rank,2)
    size=max(ex.L.size.values())
    _log("AK stack",size,len(values),len(cs.paired),record["name"])
    ex.build_stack(values,symm,[symm.tensor((size,),torch.uint8) for _ in values])
    for _ in range(3): ex.stack()
    check.check("ak","eager",ex.layer_outputs)
    ex.reset_stack(values)
    graph=capture(ex.stack)
    for _ in range(3): graph.replay()
    torch.cuda.synchronize()
    check.check("ak","graph",ex.layer_outputs)
    if symm.check_err(): raise ValueError("synchronization")
    _log("AK passed eager and captured")
    from autokernel.runtime import harness
    from proto.ir_study.h100_anchor.execute import _Timed
    samples=[]
    harness.time_graph(_Timed(graph,0),n_replays=8,trials=12,warm=3,samples=samples)
    _log("samples_ms",samples)
    from central import record
    record(ex,symm)
    check.check("ak","post",ex.layer_outputs)
    if symm.check_err(): raise ValueError("synchronization")
dist.barrier()
dist.destroy_process_group()
