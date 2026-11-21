"""Existing full-size C2 push fixtures followed by the existing Lamport all-gather.

The delivered producer output must include completed outgoing sends before a downstream peer wait can
occupy the SMs. Validate Assignment/Plan JSON round trips, final CUDA outputs and delay-injected replay.
usage: torchrun --nproc_per_node=8 -m tests.gpu.test_push_outputs
"""
import json
import os

import torch
import torch.distributed as dist

from autokernel.mesh.schedule import Realization
from autokernel.runtime.harness import run
from autokernel.runtime.lower import lower
from autokernel.runtime.plan import Plan
from autokernel.search.export import plan_from_json, plan_to_json
from autokernel.verify.soak import soak
from tests.unit.test_push_outputs import push_plan


def main():
    rank, world = int(os.environ['RANK']), int(os.environ['WORLD_SIZE'])
    torch.cuda.set_device(rank)
    from autokernel.runtime.nccl_env import configure_nccl
    configure_nccl()
    dist.init_process_group('nccl', device_id=torch.device('cuda', rank))
    bad = 0
    for provider in ('gen', 'template', 'lib'):
        graph, assignment, _ = push_plan(provider, 'replicated')
        assignment.real[('fwd', 'gemm', 'out', str(assignment.output_layouts['out']))] = Realization('lamport_ag')
        assignment = plan_from_json(json.loads(json.dumps(plan_to_json(assignment))))
        program = Plan.from_json(json.loads(json.dumps(lower(graph, assignment).to_json())))
        result = run(graph, assignment, program, rank, world, seed=0, tol=5e-2,
                     tag=f'C2 {provider} push -> Lamport AG', post=lambda it, ref, ok: soak(it, ref, ok, n=50))
        bad += result['status'] != 'OK' or not result.get('soak_ok', False)
        torch.cuda.synchronize()
        dist.barrier()
    os._exit(1 if bad else 0)


if __name__ == '__main__':
    main()
