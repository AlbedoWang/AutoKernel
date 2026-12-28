"""Time the current AutoParallel placement using the shared layer and cache checks."""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
from autoparallel import autoparallel_backend
from autoparallel.graph_passes import graph_utils

from ap_run import check, plan, prepare
from autokernel.runtime.nccl_env import configure_nccl
from proto.ir_study.h100_anchor.native_baselines import gate


def main():
    torch.set_grad_enabled(False)
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    configure_nccl()
    dist.init_process_group("nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
    if not dist.get_rank():
        source = Path(graph_utils.__file__)
        print(source, hashlib.sha256(source.read_bytes()).hexdigest(), flush=True)
    dest = Path(sys.argv[1])
    ex = torch.load("rotary.pt", weights_only=True, mmap=True)
    module, times = plan(ex, dest)
    args, cache = prepare(ex, module, dest)
    start = time.perf_counter()
    compiled = torch.compile(module, backend=autoparallel_backend(enable_ac=False), fullgraph=True)

    def forward():
        return compiled(*args)

    outputs = forward()
    torch.cuda.synchronize()
    times["compile_first_forward_s"] = time.perf_counter() - start
    eager = check(ex, outputs, cache, dest, "eager")
    for _ in range(3):
        forward()
    torch.cuda.synchronize()
    dist.barrier()
    holder = {}
    graph = gate.capture(lambda: holder.update(outputs=forward()))
    graph.replay()
    captured = check(ex, holder["outputs"], cache, dest, "graph")
    timing = gate.measure(graph, forward)
    graph.replay()
    check(ex, holder["outputs"], cache, dest, "post")
    if not dist.get_rank():
        row = dict(case=ex["case"], rel_err_eager=eager, rel_err_graph=captured, err=False, **times, **timing)
        (dest / "results.jsonl").write_text(json.dumps(row) + "\n")
    del graph
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
