"""Time the same four Llama blocks and gradient boundary for all three systems."""
import gzip
import os
import pickle
import sys
from dataclasses import replace
from pathlib import Path

import torch
import torch.distributed as dist

from autokernel.price.machine import load as machine
from autokernel.runtime import harness
from autokernel.runtime.expression import DefinedValues
from autokernel.runtime.nccl_env import configure_nccl
from autokernel.runtime.sync import Symm
from central import record
from native_inputs import Blocks, _Check, _log, capture, load
from proto.ir_study.h100_anchor.execute import _Timed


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
    if engine == "ap":
        from ap_measure import run
        run(export, Path.cwd(), _Check(cs, values), names)
        return

    world = dist.get_world_size()
    local = int(os.environ["LOCAL_WORLD_SIZE"])
    if world > local:
        from mesh import symmetric_group
        from decoder import Stack
        symm = symmetric_group()
    else:
        from proto.ir_study.h100_anchor.stack import Stack
        symm = Symm()

    if engine == "tt":
        from proto.ir_study.h100_anchor.training import _native
        check = _Check(cs, values)
        trainable = {w: n for w, n in names.items() if w in cs.paired.values()}
        asynchronous = world == local and task == "training"
        step, read, _ = _native(export, trainable, world // local, local, asynchronous, False, symm, {})
        required = {"x", "dx"}
    elif engine == "ak":
        plan, schedule, _ = load("winner.json")
        cs = replace(cs, params=tuple(w for w in cs.params if w in plan.inputs))
        for layer in values:
            defined = DefinedValues(cs.g, layer, "cpu")
            layer.update({k: defined[k] for k in cs.params if k not in layer})
        check = _Check(cs, values)
        ex = Stack(cs, plan, schedule, Blocks(cs, *machine("h100x8")), dist.get_rank(), world)
        if world > local:
            arenas = ex.storage_pool(symm, len(values))
        else:
            size = max(ex.L.size.values())
            arenas = [symm.tensor((size,), torch.uint8) for _ in values]
        ex.build_stack(values, symm, arenas)
        step, read = ex.stack, ex.layer_outputs
        required = {"X1", "dX0", *cs.paired}
    else:
        raise ValueError(engine)

    for _ in range(3):
        step()
    check.check(engine, "eager", read)
    if engine == "ak":
        ex.reset_stack(values)
    graph = capture(step)
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()
    check.check(engine, "graph", read)
    if symm.check_err():
        raise ValueError("synchronization")
    samples = []
    harness.time_graph(_Timed(graph, 0), n_replays=8, trials=12, warm=3, samples=samples)
    _log("samples_ms", samples)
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
