"""Bisect the general-kernel launch segfault seen after earlier interpreters in one process (torchrun 8):
  mode twice     the disjoint-view case twice
  mode push      one push_gen case (no capture / soak), then the disjoint-view case
  mode pushsoak  one push_gen case with capture + soak, then the disjoint-view case"""
import faulthandler
import json
import os
import sys
from pathlib import Path

import torch
import torch.distributed as dist

faulthandler.enable(all_threads=True)
mode = sys.argv[1]
rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
torch.cuda.set_device(rank)
from autokernel.runtime.nccl_env import configure_nccl  # noqa: E402
configure_nccl()
dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
from tests.gpu.test_lower_transfers import disjoint_view  # noqa: E402


def push_case(soak_too):
    from autokernel.mesh.ir import Dist, Layout, S
    from autokernel.runtime.harness import seeded_values
    from autokernel.runtime.interp import Interpreter
    from autokernel.runtime.lower import lower
    from autokernel.runtime.plan import Plan
    from autokernel.search.export import assignment_from_json, assignment_to_json, plan_from_json
    from autokernel.verify.soak import soak
    from autokernel.workloads.registry import workload
    data = json.loads((Path("tests/fixtures/plans/mech/push_gen.json")).read_text())
    graph, _ = workload(data["workload"])
    values = seeded_values(graph)
    assignment = plan_from_json(data)
    assignment.real, assignment.kernels, assignment.modes = {}, [], {}
    assignment.output_layouts = {"out": Layout("out", "mesh", (("u", S("m", Dist("block"))),))}
    assignment = assignment_from_json(json.loads(json.dumps(assignment_to_json(assignment))))
    program = Plan.from_json(json.loads(json.dumps(lower(graph, assignment).to_json())))
    interp = Interpreter(graph, program, rank, world, values, assignment)
    interp.step()
    torch.cuda.synchronize()
    if soak_too:
        interp.capture()
        soak(interp, None, None, n=10)
    del interp
    print("RANK", rank, "push done", flush=True)


if mode == "twice":
    disjoint_view(rank, world)
    print("RANK", rank, "first done", flush=True)
else:
    push_case(mode == "pushsoak")
ok = disjoint_view(rank, world)
print("RANK", rank, mode, "OK" if ok else "FAIL", flush=True)
dist.barrier()
os._exit(0)
