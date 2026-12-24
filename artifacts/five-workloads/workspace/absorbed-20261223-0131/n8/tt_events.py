"""Observe native layer boundaries and parameter gradient readiness without changing Trainer computation."""
import inspect
import json
import os
import sys
import time
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
import torch
import torch.distributed as dist
from torchtitan.components.checkpointer import CheckpointManager
from torchtitan.components.data import ConcatThenSplitPackingConfig
from torchtitan.components.data.dataset import SingleDatasetConfig
from torchtitan.training_engine import TrainingEngine
import tt_cases as cases

folder=Path(__file__).resolve().parent

@dataclass(frozen=True)
class FirstWindow:
    def build(self):
        return cases._Windows().build()[:1]

def timed(cfg):
    cfg.training.steps=1+3+12*8+1
    cfg.debug.seed=0
    cfg.dataloader.dataset=ConcatThenSplitPackingConfig(dataset=SingleDatasetConfig(source=FirstWindow()))
    cfg.dump_folder=str(folder/"runs"/os.environ["CONFIG"])
    cfg.checkpointer=CheckpointManager.Config(load_only=True,initial_load_in_hf=True,
        initial_load_path=str(folder/"weights"),initial_load_model_only=True)
    ids=torch.load(cases.root/"eight/tokens.pt",weights_only=True)
    initial=None
    seen=set()
    marks={}
    saved={}
    rows=[]
    def record(name):
        marks[name].record()
        seen.add(name)
    def dx(name,t):
        record(name)
        if name=="dX4":
            saved[name]=t.detach()
    def before(layer,inputs):
        record("F0")
        inputs[0].register_hook(lambda g: dx("dX0",g))
        saved["X0"]=inputs[0].detach()
    def after(layer,inputs,y):
        record("F4")
        y.register_hook(lambda g: dx("dX4",g))
    def begin(code,offset):
        nonlocal initial,verify,wall
        args=inspect.currentframe().f_back.f_locals
        engine=args["self"]
        (sample,),=args["microbatch_groups"]
        length=cases.length
        assert torch.equal(sample.input.flatten(),ids[:length])
        assert torch.equal(sample.labels.flatten(),ids[1:length+1])
        assert torch.equal(sample.positions.flatten(),torch.arange(length)) and not sample.padding_mask.any()
        verify=engine.num_completed_steps in (0,cfg.training.steps-1)
        model,=engine.model_parts
        if initial is None:
            initial=deepcopy(model.state_dict())
            layers=list(model.layers.values())
            assert len(layers)==4
            layers[0].register_forward_pre_hook(before,prepend=True)
            layers[-1].register_forward_hook(after)
            names=["start","end","F0","F4","dX4","dX0"]
            for name,p in model.layers.named_parameters():
                names.append(name)
                p.register_post_accumulate_grad_hook(lambda param,key=name:record(key))
            marks.update({k:torch.cuda.Event(enable_timing=True,external=True) for k in names})
            if not dist.get_rank():
                print("gradient marks",names[6:],flush=True)
        else:
            model.load_state_dict(initial)
        seen.clear()
        torch.cuda.synchronize()
        dist.barrier()
        wall=time.perf_counter()
        record("start")
    def finish(code,offset,result):
        record("end")
        torch.cuda.synchronize()
        elapsed=(time.perf_counter()-wall)*1000
        # After capture only the two engine callbacks execute on the host.
        assert seen==marks.keys() or seen=={"start","end"},marks.keys()-seen
        delta={k:marks["start"].elapsed_time(v) for k,v in marks.items() if k!="start"}
        f=delta["F4"]-delta["F0"]
        dx_ready=delta["dX0"]-delta["dX4"]
        dw_ready=max(delta[k] for k in list(marks)[6:])-delta["dX4"]
        assert 0<=delta["F0"]<delta["F4"]<=delta["dX4"]<delta["dX0"]<=delta["end"]
        assert all(delta["dX4"]<=delta[k]<=delta["end"] for k in list(marks)[6:])
        rows.append([f+max(dx_ready,dw_ready),f,dx_ready,dw_ready,delta["end"],elapsed])
        rank=dist.get_rank()
        if verify:
            errs={}
            for k,v in saved.items():
                ref=torch.cat([torch.load(cases.root/"tt-raw"/f"{k}-{i}.pt",map_location="cpu",weights_only=True) for i in range(rank*1,(rank+1)*1)])
                v=v.cpu().reshape_as(ref)
                errs[k]=[torch.equal(v,ref),float((v.float()-ref.float()).norm()/ref.float().norm())]
            print("TT verify",len(rows),rank,torch.nn.attention.current_flash_attention_impl(),result.loss.item(),errs,flush=True)
            assert saved.keys()=={"X0","dX4"}
        if len(rows)==cfg.training.steps:
            all_rows=[None]*8
            dist.all_gather_object(all_rows,rows)
            if not rank:
                print("TT events",json.dumps(all_rows),flush=True)

    verify=False
    wall=0.
    mon=sys.monitoring
    tool=mon.PROFILER_ID
    mon.use_tool_id(tool,"native four layer timings")
    mon.register_callback(tool,mon.events.PY_START,begin)
    mon.register_callback(tool,mon.events.PY_RETURN,finish)
    mon.set_local_events(tool,inspect.unwrap(TrainingEngine.forward_backward).__code__,
                         mon.events.PY_START|mon.events.PY_RETURN)
    return cfg

def four_tp(): return timed(cases.four_tp())
def four_async(): return timed(cases.four_async())
def four_cp2(): return timed(cases.four_cp2())
def four_cp8(): return timed(cases.four_cp8())
