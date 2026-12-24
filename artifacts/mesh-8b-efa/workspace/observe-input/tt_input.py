"""Observe native inputs after CP preparation, outside performance runs."""
import inspect
import sys
import torch
import torch.distributed as dist
from torchtitan.training_engine import TrainingEngine
from torchtitan.models.llama3.model import Llama3TransformerBlock
import flash_cases

def observe(config):
    ids=torch.load(flash_cases.root/"eight/tokens.pt",weights_only=True)
    microbatch=inspect.unwrap(TrainingEngine._non_pp_forward_backward_microbatch).__code__
    block=inspect.unwrap(Llama3TransformerBlock.forward).__code__
    steps=0
    shapes=[]
    def enter(code,offset):
        nonlocal steps
        args=inspect.currentframe().f_back.f_locals
        if code is block:
            shapes.append(tuple(args["x"].shape))
            return
        rank=dist.get_rank()
        cp=config.parallelism.context_parallel_degree
        tp=config.parallelism.tensor_parallel_degree
        n=flash_cases.length//cp
        base=steps*flash_cases.length+n*(rank//tp)
        steps+=1
        for key,delta in (("inputs",0),("labels",1)):
            x=args[key]
            own=x.to_local() if hasattr(x,"to_local") else x
            ok=torch.equal(own.detach().cpu().flatten(),ids[base+delta:base+delta+n])
            print('CP value',rank,steps,key,type(x).__name__,tuple(own.shape),base,base+n,ok,flush=True)
            assert ok
    def leave(code,offset,result):
        print('block inputs',dist.get_rank(),steps,len(shapes),set(shapes),flush=True)
        shapes.clear()
    mon=sys.monitoring
    tool=mon.PROFILER_ID
    mon.use_tool_id(tool,'native input layout')
    mon.register_callback(tool,mon.events.PY_START,enter)
    mon.register_callback(tool,mon.events.PY_RETURN,leave)
    mon.set_local_events(tool,microbatch,mon.events.PY_START|mon.events.PY_RETURN)
    mon.set_local_events(tool,block,mon.events.PY_START)
    return config

def eight_tp(): return observe(flash_cases.eight_tp())
def eight_async(): return observe(flash_cases.eight_async())
