"""Execute frozen layer plans, check outputs and time CUDA graph replays.

Use torchrun with one process per device. Each plan in a run must have the
same workload and mesh. Training runs use the repeated-layer driver.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch
import torch.distributed as dist

from autokernel.compiler.ir.geometry import ivs, make_box
from autokernel.compiler.ir.tasks import leaves
from autokernel.compiler.topology import WORLD
from autokernel.runtime.executor import Executor
from workloads.cases import target_of


class _Timed:
    """what runtime/harness.time_graph replays"""

    def __init__(self, graph, pred_us):
        self.graph = graph
        self.plan = type("P", (), {"pred_us": pred_us})()

    def replay(self):
        self.graph.replay()


def capture(fn):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    gr = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gr, stream=s):
        fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    return gr


def rel_error(x, ref):
    x, ref = x.float(), ref.float()
    return float((x - ref).norm() / (ref.norm() + 1e-30))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("plans", nargs="+")
    ap.add_argument("--replays", type=int, default=20)
    ap.add_argument("--trials", type=int, default=7)
    ap.add_argument("--profile", action="store_true", help="5 replays inside cudaProfilerStart / Stop (nsys), no timing")
    ap.add_argument("--no-check", action="store_true")
    ap.add_argument("--rotary", help="baselines/export.py file whose cos / sin replace the seeded ones")
    ap.add_argument("--legacy-sublayer-override", action="store_true",
                    help="allow legacy attention-only plans")
    args = ap.parse_args()
    from autokernel.mesh.ir import Mesh
    from workloads.cases import case
    case_name, mesh = target_of(args.plans, args.legacy_sublayer_override)
    if Mesh(mesh).world > WORLD and case_name not in ("llama_prefill", "deepseek_v3_decode"):
        ap.error("use the training entry point for multi-node training")
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", rank)))
    from autokernel.runtime.nccl_env import configure_nccl
    configure_nccl()
    dist.init_process_group("nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
    from autokernel.price.machine import load as machine
    from autokernel.runtime import harness, lib
    from autokernel.runtime.mesh import symmetric_group
    from autokernel.compiler.cost import Blocks
    from autokernel.compiler.artifacts import load
    torch.set_grad_enabled(False)
    cs = case(case_name, "full", mesh)
    m, tab = machine("h100x8")
    if cs.paired:
        from examples import training
        torch.autograd.set_multithreading_enabled(False)
        return training.run(args, cs, mesh, m, tab)
    blocks = Blocks(cs, m, tab)
    out_name = cs.outputs[0]
    multi = len(cs.outputs) > 1
    if multi and not args.rotary and not args.no_check:
        raise ValueError("multi-output validation requires exported references via --rotary")
    t0 = time.time()
    loaded = [(p, *load(p)) for p in args.plans]
    for p, plan, _, _ in loaded:
        if (plan.case, tuple(tuple(d) for d in plan.mesh)) != (case_name, mesh):
            raise SystemExit(f"{p}: its Plan is case {plan.case}, mesh {plan.mesh}; the record says {case_name}, "
                             f"{mesh}")
    if Mesh(mesh).world != world:
        raise SystemExit(f"mesh {mesh} has {Mesh(mesh).world} devices; WORLD_SIZE is {world}")
    exs = [Executor(cs, plan, s1, blocks, rank, world) for _, plan, s1, _ in loaded]
    from torch._dynamo.utils import counters
    size = max(max(ex.L.size.values()) for ex in exs)
    symm = symmetric_group()
    reductions = None
    if world == 2 * WORLD:
        from autokernel.runtime.efa_rma import _bind_reductions
        reductions = _bind_reductions(exs)
    arena, peer_arena = symm.tensor((size,), torch.uint8)
    for ex in exs:
        ex.bind(arena, peer_arena, symm)
    if rank == 0:
        print(f"{len(exs)} plans: replay + layout {time.time() - t0:.1f} s; arena {size / 2**30:.2f} GiB", flush=True)
    values = harness.seeded_values(cs.traced, seed=0)
    if args.rotary:
        tables = torch.load(args.rotary, mmap=True, weights_only=True)
        for t in ("cos", "sin"):
            if tables["case"] != case_name or tuple(tables[t].shape) != tuple(values[t].shape):
                raise SystemExit(f"{args.rotary}: case {tables['case']}, {t} {tuple(tables[t].shape)}; this run needs "
                                 f"{case_name}, {tuple(values[t].shape)}")
            values[t] = tables[t]
    ref = None
    if rank == 0 and not args.no_check:
        t0 = time.time()
        r32 = lib.reference(cs.traced, values, dtype=torch.float32)
        ref = r32[cs.traced_names[out_name]].float().cpu()
        for t in cs.outputs if multi else ():
            ref_diff = rel_error(r32[cs.traced_names[t]].float().cpu(), tables["refs"][t])
            print("reference cross-check", t, ref_diff, flush=True)
            assert ref_diff <= 1e-5
        del r32
        r16 = lib.reference(cs.traced, values, dtype=torch.bfloat16)
        ref16 = r16[cs.traced_names[out_name]].float().cpu()
        del r16
        torch.cuda.empty_cache()
        print(f"reference {time.time() - t0:.1f} s; bf16 reference vs fp32 reference: {rel_error(ref16, ref):.3e}",
              flush=True)
        if args.rotary:
            print(f"fp32 reference vs {args.rotary}'s: {rel_error(ref, tables['ref']):.3e}", flush=True)
    dist.barrier()
    assembled = {}                          # rank 0: (name, fused) -> the plan's output (the last check)
    for (path, plan, s1, rec), ex in zip(loaded, exs):
        t0 = time.time()
        ex.build(symm)
        arena.zero_()
        from autokernel.runtime.expression import DefinedValues
        ex.place_inputs(DefinedValues(cs.g, values, "cpu"))
        torch.cuda.reset_peak_memory_stats()
        warm_s, nfused = ex.warm_fused()
        torch.cuda.synchronize()
        compiled = [None] * world
        dist.all_gather_object(compiled, dict(fused_nodes=nfused, warm_s=warm_s,
                                              graph_breaks=sum(counters["graph_break"].values()),
                                              unique_graphs=counters["stats"]["unique_graphs"]))
        dist.barrier()
        row = dict(label=rec["label"], name=rec["name"], plan=os.path.basename(path), fused=bool(rec.get("fused")),
                   s1_ms=s1["makespan"] * 1e3, arena_GiB=size / 2**30,
                   arena_plan_GiB=max(ex.L.size.values()) / 2**30, flag_words=ex.nflags, nodes_here=len(ex.order),
                   build_s=time.time() - t0, fused_compile_per_rank=compiled, rotary=args.rotary)
        ex.stats.clear()
        ex.ce_log.clear()
        ex.iteration()
        torch.cuda.synchronize()
        row["stats_rank0_iteration"] = dict(ex.stats)
        per_rank = [None] * world
        dist.all_gather_object(per_rank, (dict(ex.stats), list(ex.ce_log)))
        row["stats_per_rank"] = [x[0] for x in per_rank]
        row["ce_log_per_rank"] = [x[1] for x in per_rank]          # (node, task, src, row bytes, rows) per CE op
        err = ex.symm.check_err()

        def check():
            if not multi:
                parts = [(box, ex.output(out_name, make_box(cs.g, dict(box.ranges))).float().cpu())
                         for dev, box in plan.outputs[out_name] if dev == rank]
                got = [None] * world if rank == 0 else None
                dist.gather_object(parts, got, dst=0)
                if rank != 0:
                    return None
                full = torch.empty_like(ref)
                for lst in got:
                    for box, x in lst:
                        idx = []
                        for a in leaves(cs.g, out_name):
                            (lo, hi), = ivs(cs.g, box, a)
                            idx.append(slice(lo, hi))
                        full[tuple(idx)] = x.reshape(full[tuple(idx)].shape)
                assembled[(rec["name"], bool(rec.get("fused")))] = full
                return rel_error(full, ref)
            metrics = {}
            for t in cs.outputs:
                box, = (b for d, b in plan.outputs[t] if d == rank)
                assert not box.ranges
                expected = tables["refs"][t]
                full = ex.output(t, make_box(cs.g, dict(box.ranges))).float().cpu().reshape_as(expected)
                metrics[t] = rel_error(full, expected)
                if t == out_name:
                    assembled[(rec["name"], bool(rec.get("fused")))] = full
                else:
                    op, = (o for o in cs.traced.ops if t in o.outputs and o.kind == "scatter")
                    state, index, _ = op.inputs
                    slots = values[index].reshape(-1).long()
                    dim = op.spec["dim"]
                    slot = full.size(dim) - slots.numel()
                    assert torch.equal(slots, torch.arange(slot, full.size(dim)))
                    metrics[t + "_last"] = rel_error(full.index_select(dim, slots), expected.index_select(dim, slots))
                    prefix = values[state].narrow(dim, 0, slot).bfloat16().float()
                    assert torch.equal(full.narrow(dim, 0, slot), prefix), (rank, t)
            errors = [None] * world
            dist.all_gather_object(errors, metrics)
            if rank == 0:
                print("all outputs, prefix exact", errors, flush=True)
            assert all(0 <= v <= 0.025 for e in errors for v in e.values())
            return max(v for e in errors for v in e.values())
        if not args.no_check:
            row["rel_err_eager"] = check()
        gr = capture(ex.iteration)
        gr.replay()
        torch.cuda.synchronize()
        if not args.no_check:
            row["rel_err_graph"] = check()
            other = assembled.get((rec["name"], not rec.get("fused"))) if rank == 0 else None
            if other is not None:
                mine = assembled[(rec["name"], bool(rec.get("fused")))]
                row["rel_diff_vs_pair"] = rel_error(mine, other)
                row["max_abs_diff_vs_pair"] = float((mine - other).abs().max())
                row["max_abs_output"] = float(other.abs().max())
        if args.profile:
            # inside the profiler range: 2 eager iterations with an NVTX range per S1 node (kernels per node), then 5
            # graph replays (the timeline); each separated by a barrier
            torch.cuda.synchronize()
            dist.barrier()
            torch.cuda.cudart().cudaProfilerStart()
            for _ in range(2):
                ex.iteration(nvtx=True)
                torch.cuda.synchronize()
                dist.barrier()
            torch.cuda.nvtx.range_push("graph replays")
            for _ in range(5):
                gr.replay()
            torch.cuda.synchronize()
            torch.cuda.nvtx.range_pop()
            torch.cuda.cudart().cudaProfilerStop()
            dist.barrier()
        else:
            samples = []
            row.update(harness.time_graph(_Timed(gr, s1["makespan"] * 1e6), n_replays=args.replays,
                                          trials=args.trials, warm=3, samples=samples))
            row["samples_ms"] = samples
            if not args.no_check:
                print("post check", check(), flush=True)
            ge = capture(ex.empty)
            row["empty"] = harness.time_graph(_Timed(ge, 10.0), n_replays=args.replays, trials=args.trials, warm=3)
            del ge
        row["err"] = bool(err or ex.symm.check_err())
        row["max_allocated_GiB_rank0"] = torch.cuda.max_memory_allocated() / 2**30
        if rank == 0:
            print(json.dumps({k: v for k, v in row.items() if k != "samples_ms"}), flush=True)
            with open(args.out, "a") as f:
                f.write(json.dumps(row) + "\n")
        del gr
        torch.cuda.synchronize()
        dist.barrier()
    if reductions is not None:
        reductions.close()
    sys.stdout.flush()
    torch.cuda.cudart().cudaProfilerStop()
    os._exit(0)


if __name__ == "__main__":
    main()
