"""Time the same four Llama blocks and gradient boundary for all three systems."""
import gzip
import os
import pickle
import sys
from pathlib import Path

import torch
import torch.distributed as dist

from autokernel.runtime import harness
from autokernel.runtime.nccl_env import configure_nccl
from proto.ir_study.h100_anchor.mesh import symmetric_group
from central import record
from native_inputs import _Check, _log
from proto.ir_study.h100_anchor.execute import _Timed, capture


def evaluate(task, engine):
    if task == "lora":
        from four_inputs import _inputs
    else:
        from native_inputs import _inputs

    with gzip.open("case.pkl.gz") as f:
        cs = pickle.load(f)
    if len(cs.paired) != (14 if task == "lora" else 9):
        raise ValueError("wrong training graph for this workload")
    values, names, export = _inputs(cs, "../c8-rotary.pt", 4, Path.cwd())
    if engine in ("ap", "ap_fixed"):
        from ap_measure import run
        run(export, Path.cwd(), _Check(cs, values), names, frozen=engine == "ap_fixed")
        return

    world = dist.get_world_size()
    local = int(os.environ["LOCAL_WORLD_SIZE"])
    symm = symmetric_group()

    if engine == "tt":
        from proto.ir_study.h100_anchor.training import _native
        check = _Check(cs, values)
        trainable = {w: n for w, n in names.items() if w in cs.paired.values()}
        asynchronous = world == local and task == "training"
        step, read, _ = _native(export, trainable, world // local, local, asynchronous, False, symm, {})
        required = {"x", "dx"}
    elif engine in ("ak", "late", "serial", "ap_replay", "tt_replay"):
        if engine in ("ak", "late"):
            from proto.ir_study.h100_anchor.training import _build_stack
            ex = _build_stack(cs, values, symm, "winner.json")
            if engine == "late":
                from direct import late_fetch
                late_fetch(ex)
        else:
            from direct import build
            ex = build(cs, values, symm, engine.removesuffix("_replay"))
        check = _Check(ex.case, values)
        step, read = ex.stack, ex.layer_outputs
        required = {"X1", "dX0", *cs.paired}
    else:
        raise ValueError(engine)

    direct = engine in ("serial", "ap_replay", "tt_replay")
    for i in range(3):
        step()
        if direct and i == 0 and symm.check_err():
            # Match harness.run's bounded first-launch recovery. The failed
            # warmup is discarded and every layer starts from its inputs again.
            _log("first eager synchronization failed, restoring all inputs", engine)
            ex.reset_stack(values)
            step()
            if symm.check_err():
                raise ValueError("synchronization on restored eager replay")
    if direct and symm.check_err():
        raise ValueError("synchronization during eager warmup")
    check.check(engine, "eager", read)
    if engine != "tt":
        ex.reset_stack(values)
    graph = capture(step)
    if direct:
        dist.barrier()
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()
    check.check(engine, "graph", read)
    if symm.check_err():
        raise ValueError("synchronization")
    samples = []
    harness.time_graph(_Timed(graph, 0), n_replays=8, trials=12, warm=3, samples=samples)
    _log("samples_ms", samples)
    # The outputs belong to the stack. Free graph scratch before the full FP32 reference.
    graph.reset()
    torch.cuda.empty_cache()
    check.check(engine, "post", read)
    if symm.check_err():
        raise ValueError("synchronization")
    record(step, symm, len(values), required)


if __name__ == "__main__":
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    torch.manual_seed(0)
    configure_nccl()
    dist.init_process_group("nccl", device_id=torch.device("cuda", local_rank))
    torch.set_grad_enabled(False)
    torch.autograd.set_multithreading_enabled(False)
    torch.nn.attention.activate_flash_attention_impl("FA3")
    evaluate(*sys.argv[1:])
    dist.barrier()
    dist.destroy_process_group()
