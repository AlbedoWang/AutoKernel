"""H100 anchor calibration, step 3: library-op microbenchmarks at the seven plans' own shapes, next to the S1 values
(hard constraint 4: only library ops are timed here; nothing measured is fitted into S1, common/cost.py or a table).

  attention    every distinct attention block of the plans (query / key heads, the causal pieces of its region), timed as
               the harness runs it (execute.Executor.compute on the block's own tiles: the batched cuDNN call or the
               regional leaf), its pieces as bare library calls (lib.attention_fwd4, cuDNN) and as FlashAttention-3
               (flash_attn_interface, for reference), next to S1's block price (cost.Blocks.compute) and S1's roofline
               line per piece (cost._piece_compute)
  ce groups    every CE move group of the plans, all receivers at once, as the harness runs it (execute.Executor.ce: a
               copy_ per contiguous box, cuMemcpy2DAsync per strided block; a receiver's moves staggered by source,
               Executor.ce_order), the same in plan order (every receiver pulling from the sources in rank order), and
               the staggered moves as contiguous copies of the same bytes (the table's method: copy_ from a peer view),
               next to S1's group time and its per-receiver sum of peer_ce.time(bytes, bidir=True); one barrier kernel
               starts each replay (its own time, measured alone, subtracted)
  nccl         every distinct NCCL option S1 priced for the plans' groups (all-to-all and all-gather at the message
               size S1 used, the rotation as a send / receive pair; CUDA graph, eager when the capture fails), next to
               transfer.mover_time (the h100x8 table)
  concurrency  one GEMM of the plans (the Ulysses Q projection block, M N K = 4096 4096 4096) on the compute stream
               against an NCCL all-to-all (the Ulysses Q all-to-all message) and against CE pulls (one receiver's Q group:
               7 x 4 MiB from 7 peers) on a side stream, every rank at once; contention.py's method (the interferer covers
               the victim's window, then the roles swap); S1's convention: NCCL serialized with compute, CE parallel.
               The CE pulls are staggered by source as execute.Executor.ce_order
Timing: CUDA graphs (probes/common.gtime: reps inside one graph, median of trials), the slowest rank.
usage: torchrun --nproc_per_node=8 -m proto.ir_study.h100_anchor.micro OUT.json PLAN.json [...]"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from collections import defaultdict

import torch
import torch.distributed as dist

from autokernel.probes.common import etime, gtime


def slowest(x):
    t = torch.tensor([float(x)], device="cuda", dtype=torch.float64)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return t.item()


def gather(obj):
    out = [None] * dist.get_world_size()
    dist.all_gather_object(out, obj)
    return out


# ----------------------------------------------------------------------------------------------- attention
def attention(exs, recs, m, blocks):
    from autokernel.runtime import lib
    from autokernel.runtime.dispatch import _attention_interval_pieces, dispatch, library_op
    from proto.ir_study.common.builders import ivs, project
    from proto.ir_study.common.cost import _piece_compute
    r = dist.get_rank()
    g = exs[0].g
    seen, mine = {}, []
    for ex, rec in zip(exs, recs):
        for i, t in enumerate(ex.plan.tasks):
            if getattr(t, "op", None) is None or g.op_by_name(t.op).kind != "attention":
                continue
            op = g.op_by_name(t.op)
            qa, ka = op.spec["query_axis"], op.spec["key_axis"]
            rows, cols = ivs(g, t.region, qa), ivs(g, t.region, ka)
            pieces = _attention_interval_pieces(rows, cols, True)
            heads = tuple(sorted((a, sum(hi - lo for lo, hi in ivs(g, t.region, a))) for a in op.iter_axes
                                 if a not in (qa, ka) and not g.axes[a].has("inner")))
            full = rows == ((0, g.axes[qa].size),) and cols == ((0, g.axes[ka].size),)
            partial = any(p.cov is not None for p in ex.rp.writes[i])
            key = (heads, tuple((n, k, d) for _, n, _, k, d in pieces), full, partial)
            if key not in seen:
                seen[key] = (rec["label"], i, t.dev)
            if seen[key] == (rec["label"], i, t.dev) and t.dev == r:
                mine.append((key, ex, rec, i))
    rows_out = []
    for key, ex, rec, i in mine:
        t = ex.plan.tasks[i]
        op = g.op_by_name(t.op)
        leaf_ms = gtime(lambda: ex.compute(i), reps=5, trials=5)
        heads, pieces, full, partial = key
        hq = math.prod(n for _, n in heads)
        hkv = next(n for a, n in heads if a == "k_proj_weight00")
        raw, fa3 = [], []
        lop = library_op(g, op)
        for n, k, d in pieces:
            q = torch.randn(1, hq, n, 128, device="cuda", dtype=torch.bfloat16)
            kk = torch.randn(1, hkv, k, 128, device="cuda", dtype=torch.bfloat16)
            v = torch.randn(1, hkv, k, 128, device="cuda", dtype=torch.bfloat16)
            raw.append(gtime(lambda: lib.attention_fwd4(lop, q, kk, v, d, "cudnn"), reps=5, trials=5))
            try:
                from flash_attn_interface import flash_attn_func
                qs, ks, vs = (x.transpose(1, 2).contiguous() for x in (q, kk, v))
                fa3.append(gtime(lambda: flash_attn_func(qs, ks, vs, causal=bool(d)), reps=5, trials=5))
            except Exception as e:  # noqa: BLE001
                fa3.append(f"{type(e).__name__}: {str(e)[:80]}")
        ext = {a: sum(hi - lo for lo, hi in ivs(g, t.region, a)) for a in op.iter_axes}
        gm, tiling = blocks._tiling(op, ext, (op.spec["query_axis"], op.spec["key_axis"]))
        s1_pieces = [_piece_compute(gm, lop, tiling, m, dispatch(g, op) == "flash", [(0, n, 0, k, d)])
                     for n, k, d in pieces]
        rows_out.append(dict(plan=rec["label"], task=i, device=t.dev, q_heads=hq, kv_heads=hkv,
                             pieces=[list(p) for p in pieces], cuts_sequence=not full, partial=partial,
                             leaf_ms=leaf_ms, cudnn_pieces_ms=raw, fa3_pieces_ms=fa3,
                             s1_block_ms=blocks.compute(t.op, t.region) * 1e3,
                             s1_pieces_ms=[x * 1e3 for x in s1_pieces]))
    return [row for lst in gather(rows_out) for row in lst]


# ----------------------------------------------------------------------------------------------- CE groups
def ce_groups(exs, recs, symm):
    from autokernel.price.machine import load
    m, _ = load("h100x8")
    r = dist.get_rank()
    out = []
    for ex, rec in zip(exs, recs):
        for gi, grp in enumerate(ex.s1["groups"]):
            if grp["chosen"] != "ce":
                continue
            mine = [i for i in grp["moves"] if ex.plan.tasks[i].dst == r]
            side = ex.copy_stream

            def run(contig=False, plan_order=False, mine=mine):
                comp = torch.cuda.current_stream()
                symm.barrier()
                side.wait_stream(comp)
                ex.plan_order = plan_order
                with torch.cuda.stream(side):
                    for i in ex.ce_order(mine):
                        if contig:
                            mv = ex.plan.tasks[i]
                            n = moved_bytes(ex, i)
                            ex.arena.narrow(0, 0, n).copy_(ex.peer_arena[mv.src].narrow(0, 0, n))
                        else:
                            ex.ce(i)
                ex.plan_order = False
                comp.wait_stream(side)
            bar = slowest(gtime(lambda: symm.barrier(), reps=5, trials=5))
            t = slowest(gtime(run, reps=5, trials=5)) - bar
            tp = slowest(gtime(lambda: run(plan_order=True), reps=5, trials=5)) - bar
            tc = slowest(gtime(lambda: run(True), reps=5, trials=5)) - bar
            ex.stats.clear()
            for i in mine:
                ex.ce(i)
            torch.cuda.synchronize()
            st = gather(dict(ex.stats))
            table = max(sum(m.movers["peer_ce"].time(moved_bytes(ex, i), bidir=True)
                            for i in grp["moves"] if ex.plan.tasks[i].dst == int(d)) for d in grp["ce_into"]) \
                if grp["ce_into"] else 0.0
            out.append(dict(plan=rec["label"], group=gi, tensor=grp["tensor"], step=grp["step"], kind=grp["kind"],
                            moves=len(grp["moves"]), bytes_per_move=sorted({moved_bytes(ex, i) for i in grp["moves"]}),
                            s1_ce_ms=grp["options"]["ce"] * 1e3, table_sum_ms=table * 1e3, measured_ms=t,
                            plan_order_ms=tp, contiguous_same_bytes_ms=tc, ce_ops_per_rank=[s.get("ce_ops", 0) for s in st],
                            ce_2d_ops_per_rank=[s.get("ce_2d_ops", 0) for s in st]))
    return out


def moved_bytes(ex, i):
    from proto.ir_study.common.builders import ivs
    from proto.ir_study.common.cases import leaves
    mv = ex.plan.tasks[i]
    g = ex.g
    if mv.coverage is None:
        return g.tensors[mv.tensor].esize * math.prod(sum(hi - lo for lo, hi in ivs(g, mv.box, x))
                                                      for x in leaves(g, mv.tensor))
    (p, _), = ex.rp.reads[i][:1]
    return sum(tl.nbytes for tl in p.buf)


# ----------------------------------------------------------------------------------------------- NCCL
def nccl(exs, recs):
    from autokernel.price.machine import load
    from autokernel.price.steps import piece_time
    from autokernel.price.transfer import NCCL_OF, mover_time
    m, _ = load("h100x8")
    W, r = dist.get_world_size(), dist.get_rank()
    want = set()
    for ex in exs:
        for grp in ex.s1["groups"]:
            for opt, sec in grp["options"].items():
                if not opt.startswith("nccl:") or grp["n"] != W:
                    continue
                kind = opt[5:]
                if kind == "rotation":
                    want.add((kind, max(moved_bytes(ex, i) for i in grp["moves"])))
                elif kind in ("all-to-all", "all-gather"):
                    per = [moved_bytes(ex, i) for i in grp["moves"]]
                    if kind == "all-to-all":
                        held = per[0] * W
                    else:
                        srcs = defaultdict(set)
                        for i in grp["moves"]:
                            srcs[ex.plan.tasks[i].src].add(moved_bytes(ex, i))
                        held = W * max(max(v) for v in srcs.values())
                    want.add((kind, held))
    out = []
    buf = torch.empty(max(b for _, b in want) // 2 + W, dtype=torch.bfloat16, device="cuda")
    for kind, nb in sorted(want):
        el = nb // 2 // W * W
        a, b = buf[:el], torch.empty(el, dtype=torch.bfloat16, device="cuda")
        if kind == "all-to-all":
            fn = lambda: dist.all_to_all_single(b, a)                                          # noqa: E731
            s1 = mover_time(m, NCCL_OF["all_to_all"], nb, W)
        elif kind == "all-gather":
            fn = lambda: dist.all_gather_into_tensor(b, a[:el // W])                           # noqa: E731
            s1 = mover_time(m, NCCL_OF["all_gather"], nb, W)
        else:
            el = nb // 2
            a, b = buf[:el], torch.empty(el, dtype=torch.bfloat16, device="cuda")

            def fn(a=a, b=b):
                ops = [dist.P2POp(dist.isend, a, (r + 1) % W), dist.P2POp(dist.irecv, b, (r - 1) % W)]
                for w in dist.batch_isend_irecv(ops):
                    w.wait()
            s1 = piece_time(m, "nccl", nb, W)
        try:
            t, timer = slowest(gtime(fn, reps=5, trials=5, sync=dist.barrier)), "graph"
        except Exception as e:  # noqa: BLE001  (a collective the CUDA graph cannot capture: eager, back to back)
            torch.cuda.synchronize()
            t, timer = slowest(etime(fn, reps=5, trials=5, sync=dist.barrier)), f"eager ({type(e).__name__})"
        out.append(dict(kind=kind, bytes=nb, measured_ms=t, s1_table_ms=s1 * 1e3, timer=timer))
        del a, b
    return out


# ----------------------------------------------------------------------------------------------- concurrency
def concurrency(symm):
    """contention.py's pair(): the interferer first on a side stream, the victim on the current stream"""
    W, r = dist.get_world_size(), dist.get_rank()
    A = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    B = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    n = 4 << 20                                          # bytes per pull: the Ulysses Q all-to-all move
    src, peers = symm.tensor((n * W // 2,), torch.bfloat16)
    dst = torch.empty(n * W // 2, dtype=torch.bfloat16, device="cuda")
    held = n * W                                         # the Ulysses Q all-to-all message per rank
    a2a_in = torch.randn(held // 2, device="cuda", dtype=torch.bfloat16)
    a2a_out = torch.empty_like(a2a_in)
    side = torch.cuda.Stream()

    def gemm():
        torch.mm(A, B)

    def ce():
        for k in range(1, W):                            # staggered by source, as execute.Executor.ce_order
            j = (r + k) % W
            dst.narrow(0, k * n // 2, n // 2).copy_(peers[j].narrow(0, r * n // 2, n // 2))

    def a2a():
        dist.all_to_all_single(a2a_out, a2a_in)

    def solo(fn, reps):
        for _ in range(2):
            fn()
        torch.cuda.synchronize()
        dist.barrier()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(reps):
            fn()
        e1.record()
        e1.synchronize()
        return e0.elapsed_time(e1) / reps

    def pair(vfn, vreps, ifn, ireps):
        torch.cuda.synchronize()
        dist.barrier()
        cur = torch.cuda.current_stream()
        ia, ib = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        va, vb = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        side.wait_stream(cur)
        with torch.cuda.stream(side):
            ia.record()
            for _ in range(ireps):
                ifn()
            ib.record()
        va.record()
        for _ in range(vreps):
            vfn()
        vb.record()
        cur.wait_stream(side)
        torch.cuda.synchronize()
        return va.elapsed_time(vb) / vreps, ia.elapsed_time(ib) / ireps

    tg = slowest(solo(gemm, 20))
    out = dict(gemm_ms=tg)
    for name, fn in (("nccl_all_to_all", a2a), ("ce_pulls", ce)):
        ti = slowest(solo(fn, 10))
        vreps = 20
        ireps = max(2, int(2 * vreps * tg / ti) + 1)
        gv = slowest(sorted(pair(gemm, vreps, fn, ireps)[0] for _ in range(3))[1]) / tg
        ireps2 = 10
        vreps2 = max(2, int(2 * ireps2 * ti / tg) + 1)
        gi = slowest(sorted(pair(gemm, vreps2, fn, ireps2)[1] for _ in range(3))[1]) / ti
        out[name] = dict(solo_ms=ti, gemm_slowdown=gv, interferer_slowdown=gi,
                         s1_convention="serialized on the compute stream" if name.startswith("nccl")
                         else "fully parallel (no slowdown)")
    return out


def main():
    out_path, *plans = sys.argv[1:]
    rank, world = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", rank)))
    from autokernel.runtime.nccl_env import configure_nccl
    configure_nccl()
    dist.init_process_group("nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
    from autokernel.price.machine import load as machine
    from autokernel.runtime.sync import Symm
    from proto.ir_study.common.cases import case
    from proto.ir_study.common.cost import Blocks
    from proto.ir_study.h100_anchor.execute import Executor
    from proto.ir_study.h100_anchor.plans import load
    torch.set_grad_enabled(False)
    cs = case("C2", "full")
    m, tab = machine("h100x8")
    blocks = Blocks(cs, m, tab)
    loaded = [load(p) for p in plans]
    exs = [Executor(cs, plan, s1, blocks, rank, world) for plan, s1, _ in loaded]
    recs = [rec for _, _, rec in loaded]
    symm = Symm()
    size = max(max(ex.L.size.values()) for ex in exs)
    arena, peer_arena = symm.tensor((size,), torch.uint8)
    arena.zero_()
    for ex in exs:
        ex.bind(arena, peer_arena, symm)
        ex.build(symm)
    torch.cuda.synchronize()
    dist.barrier()
    res = {}
    for name, fn in (("attention", lambda: attention(exs, recs, m, blocks)), ("ce_groups", lambda: ce_groups(exs, recs, symm)),
                     ("nccl", lambda: nccl(exs, recs)), ("concurrency", lambda: concurrency(symm))):
        t0 = time.time()
        res[name] = fn()
        torch.cuda.synchronize()
        dist.barrier()
        if rank == 0:
            print(f"{name}: {time.time() - t0:.0f} s", flush=True)
            print(json.dumps(res[name])[:3000], flush=True)
    if rank == 0:
        json.dump(res, open(out_path, "w"), indent=1)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
