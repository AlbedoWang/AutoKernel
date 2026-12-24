"""Observe two public TrainingEngine boundaries in the unmodified Trainer."""
import inspect
import json
import os
import sys
import time
from copy import deepcopy

import torch
import torch.distributed as dist
from torchtitan.training_engine import TrainingEngine
from flash_cases import eight_async as async_recipe, eight_tp as tp_recipe, length, root


def timing(config):
    config.training.steps = 2 * (3 + 9)
    config.dump_folder = str(root / "tt-output" / os.environ["TORCHELASTIC_RUN_ID"] / os.environ["CONFIG"])
    ids = torch.load(root / "eight/tokens.pt", weights_only=True)
    start, split, end = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    fb = inspect.unwrap(TrainingEngine.forward_backward).__code__
    update = inspect.unwrap(TrainingEngine.optim_step).__code__
    assert fb is not update
    initial = None
    begin = 0.

    def enter(code, offset):
        nonlocal initial, begin
        if code is update:
            split.record()
            return
        args = inspect.currentframe().f_back.f_locals
        engine = args["self"]
        (sample,), = args["microbatch_groups"]
        i = (engine.num_completed_steps % 2) * length
        assert torch.equal(sample.input.flatten(), ids[i:i+length])
        assert torch.equal(sample.labels.flatten(), ids[i+1:i+length+1])
        assert torch.equal(sample.positions.flatten(), torch.arange(length))
        assert not sample.padding_mask.any()
        if i == 0:
            model, = engine.model_parts
            opt, = engine.optim.optimizers
            components = (model, opt, engine.optim.lr_schedulers)
            if initial is None:
                initial = [deepcopy(c.state_dict()) for c in components]
            else:
                model.load_state_dict(initial[0])
                opt.load_state_dict(deepcopy(initial[1]))
                engine.optim.lr_schedulers.load_state_dict(initial[2])
        torch.cuda.synchronize()
        dist.barrier()
        if engine.num_completed_steps == 6:
            torch.cuda.cudart().cudaProfilerStart()
            torch.cuda.nvtx.range_push("full training step")
        begin = time.perf_counter()
        start.record()

    def leave(code, offset, result):
        end.record()
        torch.cuda.synchronize()
        wall = (time.perf_counter() - begin) * 1000
        engine = inspect.currentframe().f_back.f_locals["self"]
        step = engine.num_completed_steps
        if step == 7:
            torch.cuda.nvtx.range_pop()
            torch.cuda.cudart().cudaProfilerStop()
        opt, = engine.optim.optimizers
        counts = {int(state["step"]) for state in opt.state.values()}
        assert counts == {1 + (step-1) % 2}, counts
        row = [start.elapsed_time(end), start.elapsed_time(split), split.elapsed_time(end), wall]
        ranks = [None] * dist.get_world_size()
        dist.all_gather_object(ranks, row)
        if dist.get_rank() == 0:
            print("TT timing", json.dumps(dict(step=step, loss=engine.loss.item(), ranks_ms=ranks,
                  adam_step=counts.pop(), states=len(opt.state), lr=float(opt.param_groups[0]["lr"]),
                  flash=torch.nn.attention.current_flash_attention_impl())), flush=True)

    mon = sys.monitoring
    tool = mon.PROFILER_ID
    mon.use_tool_id(tool, "training time")
    mon.register_callback(tool, mon.events.PY_START, enter)
    mon.register_callback(tool, mon.events.PY_RETURN, leave)
    mon.set_local_events(tool, fb, mon.events.PY_START)
    mon.set_local_events(tool, update, mon.events.PY_START | mon.events.PY_RETURN)
    return config


def eight_tp():
    return timing(tp_recipe())


def eight_async():
    return timing(async_recipe())

def eight_lora():
    from flash_cases import eight_lora as recipe
    return timing(recipe())

def eight_lora_async():
    from flash_cases import eight_lora_async as recipe
    return timing(recipe())
