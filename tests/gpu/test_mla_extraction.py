"""MLA on the mechanism fixture's H100 shape, using the current MILP and CUDA G5 path.

Run with torchrun --nproc_per_node=8 -m tests.gpu.test_mla_extraction --out <records>.
The two restricted arms fix the attention form and the associated resident reads.
The unrestricted arm uses the same candidates, prices, layouts and solver settings.
The historical hand-written graphs run through the same solver with their cuts fixed.
"""
import argparse
import json
import os
from pathlib import Path

from tests.helpers.mla_manual import ALTERNATIVES


def _solve(graph, inputs, workload, machine_name, out):
    """the solver arms and the P2 gate (autokernel/tools/accept_extraction.py, CPU)"""
    from autokernel.tools.accept_extraction import solve_arms
    comparison = solve_arms(workload, machine_name, out)
    print(json.dumps(comparison), flush=True)
    return comparison["restricted_matches_manual"] and comparison["unrestricted_not_worse"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    out = ap.parse_args().out
    fixture = Path(__file__).parents[1] / "fixtures" / "plans" / "mech" / "mla_abs.json"
    record = json.loads(fixture.read_text())
    if os.environ.setdefault("AK_MACHINE", record["machine"]) != record["machine"]:
        raise ValueError(f"MLA fixture requires AK_MACHINE={record['machine']}")

    import torch
    import torch.distributed as dist

    from autokernel.runtime.harness import run
    from autokernel.runtime.lower import lower
    from autokernel.runtime.nccl_env import configure_nccl
    from autokernel.search.export import plan_from_json
    from autokernel.workloads.registry import workload

    spec = {k: v for k, v in record["workload"].items() if k != "variant"}
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    assert world == spec["world"] and "H100" in torch.cuda.get_device_name(local_rank)
    torch.cuda.set_device(local_rank)
    configure_nccl()
    dist.init_process_group("nccl", device_id=torch.device("cuda", local_rank))

    graph, inputs = workload(spec)
    bad = 0
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        solved = out / "solve.json"
        if solved.exists():
            # arms solved on a host with the solver license (tools/accept_extraction.py --out <this dir>)
            comparison = json.loads(solved.read_text())["comparison"]
            print(json.dumps(comparison), flush=True)
            bad += not (comparison["restricted_matches_manual"] and comparison["unrestricted_not_worse"])
        else:
            bad += not _solve(graph, inputs, spec, record["machine"], out)
    dist.barrier()
    for form in (*ALTERNATIVES, "unrestricted"):
        data = json.loads((out / f"{form}.json").read_text())
        assignment = plan_from_json(data)
        plan = lower(graph, assignment, pred_us=data["pred_us"])
        result = run(graph, assignment, plan, rank, world, seed=0, do_graph=False,
                     tol=5e-2, tag=f"MLA {form}", out=out / "g5.jsonl")
        bad += result["status"] != "OK"
        dist.barrier()
    os._exit(1 if bad else 0)


if __name__ == "__main__":
    main()
