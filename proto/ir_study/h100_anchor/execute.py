"""H100 anchor calibration, step 2: one harness that executes every lowered plan (plans.py JSON) task by task on the 8
GPUs, checks its output against the single-GPU reference of the traced layer, and times CUDA-graph replays.

What runs (per device, mirroring S1's timeline, common/cost.py):
  queues   S1's nodes, from the plan JSON: compute, collective (or legacy serialized), and copy queues for the CE nodes
           into it (one per move group and receiver) on its copy stream, each queue in S1's (step, plan position) order;
           every plan task is in exactly one node and runs once
  deps     the creators of the pieces a task reads, from a replay of the plan's step semantics (common/plan.py) done here;
           checked equal to S1's node dependences before anything runs.  A device uses stream order or a CUDA event. A remote
           dependency uses a flag word in symmetric memory (runtime/sync.write_value into the
           consumer's flags after the creator, wait_value before the consumer)
  compute  the op's library leaf (runtime/lib) on the block: einsum / elementwise / rowwise on a copy of the graph sliced to
           the block's extents (common/cost.Blocks._tiling, as S1 prices them); attention on the full graph with the
           implementation S1 priced the block with (Executor.impl: common/cost.Blocks.attention_impl / leaf_impl's
           choice -- e.g. FlashAttention-3 where its measured rows are cheaper -- else the runtime's dispatch): the
           batched call (lib._attention_batched, unread statistic omitted) when the block cuts
           neither sequence axis, else the regional leaf (lib._attention_region: a library call per causal piece, LSE
           merges) into an fp32 state
  fused    a compute node of several tasks (S1's launch-group of one "group:" kernel: contraction-free ops, distinct, no
           partial output; checked when the executor is made) runs as ONE PyTorch Inductor-compiled function
           (h100_anchor/fused_group.py: the members' expressions resolved when built, mode "default" without inner CUDA
           graphs, cached by structure and layout): its external inputs read as for a single task, its external outputs
           written into their arena views by the function; a piece only members read (and no plan output meets) is a
           local of the function and has no arena tile.  Compiled and run twice per node (warm_fused) before the first
           iteration, on every rank before the barrier that precedes it
  moves    S1's realization per group: "ce" = receiver-issued copies from the peer's symmetric buffer on its copy stream:
           a box contiguous on both sides one copy_ (cudaMemcpyAsync, as runtime/serial_exec's CE fetch), a strided box one
           cuMemcpy2DAsync per regular 2-D block (still the copy engine; copy_ of a strided view would run an SM kernel);
           "nccl:<kind>" = one NCCL collective on its assigned stream over the group's members -- the world's default
           process group, or a subgroup made once per member set (Executor.build, _process_group) -- all-to-all /
           all-gather / reduce-scatter (packed send buffer by member rank, received blocks unpacked) and all-reduce
  merges   LSE partials folded into S1's accumulator piece by runtime/merge.lse_merge, sum partials added; a complete
           result written as values in the tensor's dtype
Buffers: per (device, tensor) value tiles: dense, storage order with composite axes split into their leaf axes, one per
group of overlapping boxes the device holds or reads; along an axis cut into several intervals the intervals are ordered so
that the most timed accesses are one run, each in increasing order.  An access still several runs goes through a dense
temporary (layout copies, counted).  A partial piece: a dense buffer of its own.  All in one symmetric arena per device
(the same size on every rank, shared by the plans of a run; arena_plan_GiB: the plan's own size, without the
group-internal pieces of its fused nodes).
Iteration: fork the copy stream, every node, join, zero the own flag words, runtime/symm.KernBarrier (no device overwrites
a buffer a peer still reads in the previous replay); the empty iteration (join + reset + barrier) is timed on its own.
Timing: runtime/harness.time_graph (CUDA graph, 3 warm replays, trials of n back-to-back replays, slowest rank).
Case and mesh: every plan JSON's top-level `case` and `mesh` (written by h100_anchor/plans.py and step3/d6_plans.py;
the run scripts' --case / --mesh names): one case and mesh for all the plans of a run, the mesh equal to each Plan's;
a plan JSON without them (written before the full-layer gate) stops the run.  The sub-layer cases C2 / C5 are frozen
(CLAUDE.md, Hard Scope Gate): run only with --legacy-sublayer-override.
A plan JSON pair of one program (plans.py records with one `name`, `fused` false / true, e.g. twostage/export_plans.py)
in one run: the second's row has the relative difference of the two plans' outputs (graph replay; rank 0).
--rotary EXPORT.pt: the rotary inputs cos / sin from a native_baselines/export.py file (the upstream module's tables
for positions 0..S-1) instead of their seeded values (standard normal, as every input), so that this run's reference
and inputs are the native baselines' (P3 / P4); weights and X0 stay the seeded values.
usage: torchrun --nproc_per_node=8 -m proto.ir_study.h100_anchor.execute OUT.jsonl PLAN.json [...] [--replays N]
       [--trials T] [--profile] [--no-check] [--rotary EXPORT.pt] [--legacy-sublayer-override]   (unset
       LD_LIBRARY_PATH; AK_MACHINE=h100x8; PYTHONHASHSEED=0)"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch
import torch.distributed as dist

from autokernel.compiler.ir.geometry import (cov_boxes, coverage, covers, intersect, ivs, make_box,
                                             merge_ivs, needed, project, union_box, union_cov)
from autokernel.compiler.ir.tasks import Compute, Merge, Move, leaves
from autokernel.compiler.topology import WORLD
from autokernel.runtime.executor import (
    _CU, _GROUPS, _M2D, _MemOp, _process_group, ce_blocks, Executor, mem_ops, memcpy2d, WAIT_VALUE_32,
    WRITE_VALUE_32,
)
from autokernel.compiler.physical.layout import _canon, _order_atoms, ALIGN, axis_map, Layout, Piece, Replay, Tile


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


def target_of(paths, override):
    """(case name, mesh) of the plan JSONs: their top-level case and mesh, one for all, through the full-layer gate"""
    from proto.ir_study.common.cases import SEARCH_MESHES, full_layer_gate
    seen = set()
    for p in paths:
        d = json.load(open(p))
        if "case" not in d or "mesh" not in d:
            raise SystemExit(f"{p}: no top-level 'case' / 'mesh' (a plan JSON written before the full-layer "
                             f"gate); write it again with h100_anchor/plans.py or step3/d6_plans.py")
        if d["mesh"] not in SEARCH_MESHES:
            raise SystemExit(f"{p}: mesh {d['mesh']!r} is not one of {sorted(SEARCH_MESHES)}")
        seen.add((d["case"], d["mesh"]))
    if len(seen) != 1:
        raise SystemExit(f"the plans are for several cases / meshes: {sorted(seen)}")
    (name, mesh), = seen
    return full_layer_gate(name, override), SEARCH_MESHES[mesh]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("plans", nargs="+")
    ap.add_argument("--replays", type=int, default=20)
    ap.add_argument("--trials", type=int, default=7)
    ap.add_argument("--profile", action="store_true", help="5 replays inside cudaProfilerStart / Stop (nsys), no timing")
    ap.add_argument("--no-check", action="store_true")
    ap.add_argument("--rotary", help="native_baselines/export.py file whose cos / sin replace the seeded ones")
    ap.add_argument("--legacy-sublayer-override", action="store_true",
                    help="allow plans of the frozen sub-layers C2 / C5 (CLAUDE.md, Hard Scope Gate)")
    args = ap.parse_args()
    from autokernel.mesh.ir import Mesh
    from proto.ir_study.common.cases import case
    case_name, mesh = target_of(args.plans, args.legacy_sublayer_override)
    if Mesh(mesh).world > WORLD and case_name not in ("C4", "C7"):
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
        from proto.ir_study.h100_anchor import training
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
