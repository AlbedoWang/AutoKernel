"""C2's existing full-size fixture through Assignment JSON, lowering, Plan JSON and CUDA execution.

The variable under test is the output shard's distribution, including a rotated owner. Check each physical
rank's actual tile against the global CUDA reference, independently of Interpreter.rel_error's layout parser.
usage: torchrun --nproc_per_node=8 -m tests.gpu.test_lower_transfers
"""
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist

from autokernel.mesh.ir import Dist, Layout, S, Tiling, ZIGZAG, layout_of, replicated
from autokernel.mesh.schedule import Assignment
from autokernel.mesh.regions import full, owned
from autokernel.runtime.harness import seeded_values
from autokernel.runtime.interp import Interpreter
from autokernel.runtime.lib import reference
from autokernel.runtime.lower import lower
from autokernel.runtime.plan import Plan
from autokernel.runtime.xfer import RegionCopy
from autokernel.search.export import assignment_from_json, assignment_to_json, layout_to_json, plan_from_json
from autokernel.verify.soak import soak
from autokernel.workloads.registry import workload


def disjoint_view(rank, world):
    """W1's q projection reads two disjoint sequence intervals from a replicated norm output."""
    from autokernel.codegen.general import general_spec
    from autokernel.kernel.kir import cta_tiling, derive, gpu_tiling
    from autokernel.kernel.lower_ops import lower as lower_window, out_axes
    from autokernel.workloads.transformer_layer import build
    # Same BF16 W1 dimensions as test_serial_nd: cuDNN's attention leaf supports head dimension 64.
    sizes = dict(M=512, e=256, h=4, d=64, f=512)
    graph = build(L=1, mesh=(("u", 8),), **sizes)
    tilings = {op.name: Tiling("mesh", op.name, ()) for op in graph.ops}
    tilings['q_0'] = Tiling('mesh', 'q_0', (('u', 's', ZIGZAG),))
    assignment = Assignment(tilings, {t: replicated(graph, t) for t in graph.params},
                            {t: replicated(graph, t) for t in graph.inputs})
    kg = lower_window(graph, ['q_0'], tilings)
    kernel_plan = derive(kg, gpu_tiling(kg.key, grid=(("s", 8), ("h", 1))),
                         cta_tiling(kg.key, consumer_wgs=1), relaxed=True)
    spec = general_spec(kernel_plan, storage={t: out_axes(graph, kg, t) for t in kg.roots})
    op, tiling = graph.op_by_name('q_0'), tilings['q_0']
    kernels = [dict(ops=['q_0'], anchor='q_0', modes={}, spec=spec,
                    ins={t: layout_to_json(layout_of(graph, t, tiling, 'in')) for t in op.inputs},
                    outs={t: layout_to_json(layout_of(graph, t, tiling, 'out')) for t in op.outputs})]
    assignment = plan_from_json(json.loads(json.dumps(dict(assignment_to_json(assignment), kernels=kernels))))
    program = Plan.from_json(json.loads(json.dumps(lower(graph, assignment).to_json())))
    values = seeded_values(graph)
    expected = reference(graph, values)
    interp = Interpreter(graph, program, rank, world, values, assignment)
    worst = 0.0
    for repeat in range(2):
        interp.step()
        torch.cuda.synchronize()
        for check in program.checks:
            actual, target = interp.buf[check['buffer']].float(), expected[check['tensor']].float()
            error = (actual - target).norm() / target.norm().clamp_min(1e-30)
            worst = max(worst, error.item()) if torch.isfinite(error) else float('inf')
    error = torch.tensor(worst, device='cuda')
    dist.all_reduce(error, op=dist.ReduceOp.MAX)
    interp.capture()
    delayed = soak(interp, None, None, n=50)
    ok = torch.isfinite(error).item() and error.item() < 5e-2 and delayed['soak_ok']
    if rank == 0:
        print(json.dumps(dict(case='W1 disjoint generated input', sizes=sizes,
                              seed=0, reference='CUDA fp32', dtype='bf16', max_rank_relative_l2=error.item(),
                              tolerance=5e-2, repeats=2, ok=ok, **delayed)), flush=True)
    return ok


def main():
    rank, world = int(os.environ['RANK']), int(os.environ['WORLD_SIZE'])
    torch.cuda.set_device(rank)
    from autokernel.runtime.nccl_env import configure_nccl
    configure_nccl()
    dist.init_process_group('nccl', device_id=torch.device('cuda', rank))
    fixture = Path(__file__).resolve().parents[1] / 'fixtures/plans/mech/push_gen.json'
    data = json.loads(fixture.read_text())
    graph, _ = workload(data['workload'])
    values = seeded_values(graph)
    expected = reference(graph, values)['out']
    bad = 0
    for distribution in (Dist('block'), Dist('block', rot=3)):
        assignment = plan_from_json(data)
        assignment.real = {}
        assignment.kernels = []
        assignment.modes = {}
        target = Layout('out', 'mesh', (('u', S('m', distribution)),))
        assignment.output_layouts = {'out': target}
        assignment = assignment_from_json(json.loads(json.dumps(assignment_to_json(assignment))))
        program = Plan.from_json(json.loads(json.dumps(lower(graph, assignment).to_json())))
        interp = Interpreter(graph, program, rank, world, values, assignment)
        interp.step()
        torch.cuda.synchronize()
        check = next(c for c in program.checks if c['tensor'] == 'out')
        actual = interp.buf[check['buffer']].float()
        tile = RegionCopy(full(graph, 'out'), owned(graph, target, rank)).take(expected).float()
        error = (actual - tile).norm() / tile.norm().clamp_min(1e-30)
        dist.all_reduce(error, op=dist.ReduceOp.MAX)
        numeric_ok = torch.isfinite(error).item() and error.item() < 5e-2
        delayed = dict(soak_iters=0, soak_ok=False)
        if numeric_ok:
            interp.capture()
            delayed = soak(interp, None, None, n=50)
        ok = numeric_ok and delayed['soak_ok']
        bad += not ok
        if rank == 0:
            print(json.dumps(dict(distribution=str(distribution), workload=data['workload'], seed=0,
                                  reference='CUDA fp32', dtype='bf16', max_rank_relative_l2=error.item(),
                                  tolerance=5e-2, ok=ok, **delayed)), flush=True)
        del interp
    if not bad:
        bad += not disjoint_view(rank, world)
    dist.barrier()
    os._exit(0 if not bad else 1)


if __name__ == '__main__':
    main()
