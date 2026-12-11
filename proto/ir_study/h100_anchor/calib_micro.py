"""H100 calibration step 1: library-op microbenchmarks that become rows of the h100 tables (hard constraint 4: library
calls only, each timed standalone on the machine; no plan is timed here and nothing is fitted to a plan's timing).

  attention  every call of attn_calls.json (the distinct regional attention library calls S1 prices in the IR C spaces
             of C2 and C5): q / k / v made in the op's storage layout at the key's local shapes, viewed as the runtime
             views them (runtime/lib._to4) and passed to runtime/lib.attention_fwd4 with the runtime's dispatch -- the
             call runtime/lib._attention_region makes per piece (a diagonal piece: causal square; a full piece:
             non-causal rows x keys) and _attention_batched makes for a whole block.  Row: probe "leaf", key =
             common/cost.piece_key (price/leaf.leaf_key's format), us per call.  A call with "impl" runs that
             implementation (runtime/dispatch.capable_impls, e.g. fa3) and is keyed with it (piece_key's impl: the row
             cost.Blocks._regional_calls reads)
  leaf       every call of nonregional.py's output (an attention op S1 prices by price/leaf.op_time: C5 / C6's score-part
             causal alternatives with both sequence axes whole, C7's decode attentions): the op on cost.Blocks._tiling's
             graph at the block's extents, inputs in their storage layout at the local shapes, every output into a
             buffer of its layout, run by runtime/lib._run_bound_op with no meta (the runtime's own dispatch on the
             local shapes, then _put into the buffers) -- the leaf op_time prices.  Row: probe "leaf", key =
             price/leaf.leaf_key on that graph (the key op_time looks up), us per call; same timer as `attention`.
             A call with "impl" runs that implementation (runtime/dispatch.capable_impls; meta {"impl"}) and is keyed
             with it (leaf_key's impl: the row S1's Blocks.leaf_impl reads).
             --check: no timing; the same call's numerics (check_call) on the call's own extents (sequence axes
             included: short sequences), inputs seeded per call
  gemm       (1) the legacy leaf_tables.jsonl schema (b_layout absent) at the shapes of a file {"shapes": [{"N", "K",
             "M": [M values of GEMM_MS]}]}: cuBLAS bf16 torch.mm(A[M,K], B[K,N], out=C) timed exactly as
             autokernel/probes/libtables.py legacy rows (v3_gtime: one CUDA graph of 50 calls, 10 when M N K >= 2^34,
             median of 5 replays); a shape that raises is a row with its error, not timed; (2) the given plans' einsum
             blocks as the harness runs them (execute.Executor.compute on the block's tiles) next to the bare GEMM of the
             same (M, N, K): what the library leaf adds around the GEMM kernel (not a table row); none without plans
  ce2d       peer_ce_2d.jsonl: per op a copy-engine copy into this device from a peer's symmetric buffer -- contiguous:
             copy_ (cudaMemcpyAsync), as the harness's contiguous moves; else cuMemcpy2DAsync of rows of `row_bytes` at a
             pitch of 4 x row_bytes, as the harness's strided moves.  Every rank pulls 7 such copies back to back, one
             from each other rank, staggered (rank r from r+1, ..., r+7), in one CUDA graph after a barrier kernel;
             us = (replay - barrier alone) / 7, slowest rank, median of 5 trials of 5 replays
  fan        validation of the source-contention model with the same copies (contiguous): k receivers pulling B bytes
             from one source at once (receivers 1..k, source 0), and one receiver pulling B bytes from k sources one
             after another (receiver 0, sources 1..k); k = 1..7, B = 1, 4, 16 MiB; slowest rank, barrier subtracted
usage: torchrun --nproc_per_node=8 -m proto.ir_study.h100_anchor.calib_micro PART OUT.json [ARGS]
       PART attention ATTN_CALLS.json | leaf NONREGIONAL_CALLS.json [--check] | gemm SHAPES.json [PLAN.json ...] | ce2d |
       fan"""
from __future__ import annotations

import json
import math
import os
import statistics
import sys
import time

import torch
import torch.distributed as dist

from autokernel.probes.common import gtime

ROW_BYTES = (256, 512, 1024, 2048, 4096, 16384, 65536, 262144, 1048576)
SIZES = tuple(1 << k for k in range(12, 27))                 # 4 KiB .. 64 MiB per copy
GEMM_MS = (16, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768)


def slowest(x):
    t = torch.tensor([float(x)], device="cuda", dtype=torch.float64)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return t.item()


def gather(obj):
    out = [None] * dist.get_world_size()
    dist.all_gather_object(out, obj)
    return out


def reps_for(fn, target_ms=2.0):
    fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    fn()
    b.record()
    b.synchronize()
    return max(1, min(50, int(target_ms / max(a.elapsed_time(b), 1e-3))))


# ----------------------------------------------------------------------------------------------- attention
def attention(path):
    from autokernel.price.machine import load as machine
    from autokernel.runtime import lib
    from autokernel.runtime.dispatch import dispatch, library_op
    from proto.ir_study.common.cases import case
    from proto.ir_study.common.cost import Blocks, piece_key
    from autokernel.mesh.ir import layout_of
    from autokernel.mesh.shapes import tile_shape
    r, W = dist.get_rank(), dist.get_world_size()
    calls = json.load(open(path))["calls"]
    m, tab = machine("h100x8")
    blocks, out = {}, []
    for j, c in enumerate(calls):
        if j % W != r:
            continue
        if c["case"] not in blocks:
            blocks[c["case"]] = Blocks(case(c["case"], "full"), m, tab)
        bl = blocks[c["case"]]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        g = bl.g
        op = g.op_by_name(c["op"])
        qa, ka = op.spec["query_axis"], op.spec["key_axis"]
        ext = {**{a: n for a, n in c["other"]}, qa: g.axes[qa].size, ka: g.axes[ka].size}
        gm, tiling = bl._tiling(op, ext, (qa, ka))
        lop = library_op(g, op)
        key = piece_key(gm, op, tiling, c["rows"], c["keys"], c["diagonal"], c.get("impl"))
        impl = c.get("impl") or dispatch(g, op)
        xs = []
        for t in lop.inputs:
            shape = list(tile_shape(gm, layout_of(gm, t, tiling, "in")))
            ren = lop.spec.get("rename", {}).get(t, {})
            names = [ren.get(a, a) for a in gm.tensors[t].axes]
            shape = [c["rows"] if a == qa else c["keys"] if a == ka else n for a, n in zip(names, shape)]
            xs.append(lib._to4(gm, lop, t, torch.randn(shape, device="cuda").to(torch.bfloat16)))
        row = dict(c, key=key, impl=impl)
        try:
            fn = lambda xs=xs, d=c["diagonal"]: lib.attention_fwd4(lop, *xs, d, impl)          # noqa: E731
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            fn()                                     # the call's first run (the library builds its plan for the shape)
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            reps = reps_for(fn)
            t3 = time.perf_counter()
            samples = [gtime(fn, reps=reps, trials=1) for _ in range(5)]
            t4 = time.perf_counter()
            row.update(us=statistics.median(samples) * 1e3, samples_us=[x * 1e3 for x in samples], reps=reps,
                       wall_s=dict(setup=t1 - t0, first_call=t2 - t1, reps_for=t3 - t2, samples=t4 - t3))
        except Exception as e:  # noqa: BLE001
            torch.cuda.synchronize()
            row.update(error=f"{type(e).__name__}: {str(e)[:300]}")
        out.append(row)
        del xs
    return [x for lst in gather(out) for x in lst]


# ----------------------------------------------------------------------------------------------- GEMM
def check_call(gm, lop, ins, outs, meta):
    """numerics of one leaf call (runtime/lib._run_bound_op with meta, the timed call) against the fp64 math path on
    the same bf16 inputs, by FlashAttention-3's own test rule (hopper/test_flash_attn.py:256-257, :286 at c3d14b2):
    max|out - ref| <= 2 max|pt - ref| + fwd_atol, fwd_atol = 2 max|(bf16(ref) + 0.3 - 0.3) - bf16(ref)|, pt the bf16
    math path (impl sdpa_math_parts: fp32 accumulation, bf16 output; FA3's pt computes in bf16 throughout, so this pt
    is the stricter); the statistic by FlashInfer's MLA test (tests/attention/test_deepseek_mla.py:195-196 at v0.7.6):
    |lse - ref| <= 1e-3 + 1e-3 |ref|.  Then the same implementation as the regional leaf (lib._attention_region, the
    executor's call for a block cutting a sequence axis; fp32 outputs as the executor's work state) on the second half
    of the queries against every key -- one full and one diagonal piece, LSE-merged -- against the same reference rows"""
    from autokernel.runtime import lib
    from autokernel.runtime.dispatch import dispatch
    from proto.ir_study.h100_anchor.execute import rel_error
    oo = next(o for o in lop.outputs if o not in lop.stats)
    so = next((o for o in lop.outputs if o in lop.stats), None)
    math_path = dict(impl="sdpa_math_parts")
    lib._run_bound_op(gm, lop, ins, outs, meta=meta)
    pt = {o: torch.empty_like(x) for o, x in outs.items()}
    lib._run_bound_op(gm, lop, ins, pt, meta=math_path)
    ref = {o: torch.empty_like(x, dtype=torch.float64) for o, x in outs.items()}
    lib._run_bound_op(gm, lop, {t: x.double() for t, x in ins.items()}, ref, meta=math_path)

    def judge(o_val, o_ref, o_pt, lse=None, lse_ref=None):
        err = lambda x: float((x.double() - o_ref).abs().max())                     # noqa: E731
        r16 = o_ref.to(o_pt.dtype)
        res = dict(max_abs=err(o_val), rel=rel_error(o_val, o_ref), pt_max_abs=err(o_pt), pt_rel=rel_error(o_pt, o_ref),
                   fwd_atol=2 * float(((r16 + 0.3) - 0.3 - r16).abs().max()))
        res["ok"] = res["max_abs"] <= 2 * res["pt_max_abs"] + res["fwd_atol"]
        if lse is not None:
            d = (lse.double() - lse_ref).abs()
            res.update(lse_max_abs=float(d.max()), lse_ok=bool((d <= 1e-3 + 1e-3 * lse_ref.abs()).all()))
            res["ok"] = res["ok"] and res["lse_ok"]
        return res

    out = dict(whole=judge(outs[oo], ref[oo], pt[oo], *((outs[so], ref[so]) if so else ())))
    qa = lop.spec["query_axis"]
    names = {t: [lop.spec.get("rename", {}).get(t, {}).get(a, a) for a in gm.tensors[t].axes]
             for t in (*lop.inputs, *lop.outputs)}
    if any(gm.axes[a].parts for t in lop.inputs for a in gm.tensors[t].axes):
        out["regional"] = "not run: a composite input axis (execute.py raises for it)"
        return out
    n = gm.axes[qa].size
    half = lambda t, x: x.narrow(names[t].index(qa), n // 2, n - n // 2) if qa in names[t] else x  # noqa: E731
    regions = {t: tuple((ax, ((n // 2, n),) if nm == qa else ((0, gm.axes[ax].size),))
                        for ax, nm in zip(gm.tensors[t].axes, names[t])) for t in lop.inputs}
    rins = {t: half(t, x).contiguous() for t, x in ins.items()}
    routs = {o: torch.empty_like(half(o, x), dtype=torch.float32) for o, x in outs.items()}
    lib._run_bound_op(gm, lop, rins, routs, meta=dict(impl=(meta or {}).get("impl") or dispatch(gm, lop),
                                                      regions=regions, workspace=None, merge_contract=None))
    out["regional"] = judge(routs[oo], half(oo, ref[oo]), half(oo, pt[oo]),
                            *((routs[so], half(so, ref[so])) if so else ()))
    return out


def leaf(path, out_path, check=False):
    from autokernel.mesh.ir import layout_of
    from autokernel.mesh.shapes import tile_shape
    from autokernel.price.leaf import leaf_key
    from autokernel.price.machine import load as machine
    from autokernel.runtime import lib
    from autokernel.runtime.dispatch import dispatch, library_op
    from proto.ir_study.common.cases import case
    from proto.ir_study.common.cost import Blocks
    r, W = dist.get_rank(), dist.get_world_size()
    calls = json.load(open(path))["calls"]
    m, tab = machine("h100x8")
    blocks, out = {}, []
    partial = open(f"{out_path}.rank{r}.jsonl", "w")         # each row as it is measured (a crash keeps them)
    for j, c in enumerate(calls):
        if j % W != r:
            continue
        if c["case"] not in blocks:
            blocks[c["case"]] = Blocks(case(c["case"], "full"), m, tab)
        bl = blocks[c["case"]]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        op = bl.g.op_by_name(c["op"])
        skip = (op.spec["query_axis"], op.spec["key_axis"]) if op.spec.get("causal") and not check else ()
        gm, tiling = bl._tiling(op, dict(map(tuple, c["ext"])), skip)
        impl = c.get("impl")
        key = leaf_key(gm, op, tiling, impl)
        lop = library_op(gm, gm.op_by_name(op.name))
        meta = dict(impl=impl) if impl else None
        row = dict(c, key=key, impl=impl or dispatch(gm, lop))
        if check:
            torch.manual_seed(j)
        try:
            def make(t, side):
                dt = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[gm.tensors[t].dtype]
                shape = list(tile_shape(gm, layout_of(gm, t, tiling, side)))
                return (torch.randn(shape, device="cuda") * 0.25).to(dt) if side == "in" else \
                    torch.empty(shape, dtype=dt, device="cuda")
            ins = {t: make(t, "in") for t in dict.fromkeys(lop.inputs)}
            outs = {o: make(o, "out") for o in lop.outputs}
            if check:
                row.update(check_call(gm, lop, ins, outs, meta), wall_s=time.perf_counter() - t0)
            else:
                fn = lambda: lib._run_bound_op(gm, lop, ins, outs, meta=meta)          # noqa: E731
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                fn()
                torch.cuda.synchronize()
                t2 = time.perf_counter()
                reps = reps_for(fn)
                t3 = time.perf_counter()
                samples = [gtime(fn, reps=reps, trials=1) for _ in range(5)]
                t4 = time.perf_counter()
                row.update(us=statistics.median(samples) * 1e3, samples_us=[x * 1e3 for x in samples], reps=reps,
                           wall_s=dict(setup=t1 - t0, first_call=t2 - t1, reps_for=t3 - t2, samples=t4 - t3))
        except Exception as e:  # noqa: BLE001
            torch.cuda.synchronize()
            row.update(error=f"{type(e).__name__}: {str(e)[:300]}")
        out.append(row)
        partial.write(json.dumps(row) + "\n")
        partial.flush()
        ins = outs = None
    return [x for lst in gather(out) for x in lst]


def gemm(shapes_path, plans):
    from autokernel.probes.libtables import v3_gtime
    r, W = dist.get_rank(), dist.get_world_size()
    rows = []
    shapes = json.load(open(shapes_path))["shapes"]
    if any(not set(s["M"]) <= set(GEMM_MS) for s in shapes):
        raise SystemExit(f"{shapes_path}: an M outside GEMM_MS")
    jobs = [(s["N"], s["K"], mm) for s in shapes for mm in s["M"]]
    for j, (N, K, M) in enumerate(jobs):
        if j % W != r:
            continue
        row = dict(probe="gemm", lib="cublas", M=M, N=N, K=K,
                   source="h100_anchor/calib_micro.py gemm (libtables legacy method)")
        try:
            A = torch.randn(M, K, device="cuda").to(torch.bfloat16)
            B = torch.randn(K, N, device="cuda").to(torch.bfloat16)
            C = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
            g_ms, gs = v3_gtime(lambda: torch.mm(A, B, out=C), reps=50 if M * N * K < 2 ** 34 else 10)
            row.update(graph_ms=g_ms, tflops=2 * M * N * K / g_ms / 1e9, samples_ms=gs)
        except Exception as e:  # noqa: BLE001  (the shape stays unmeasured, listed with its error)
            torch.cuda.synchronize()
            row.update(error=f"{type(e).__name__}: {str(e)[:300]}")
        rows.append(row)
        A = B = C = None
        torch.cuda.empty_cache()
    table = [x for lst in gather(rows) for x in lst]
    return dict(table=table, leaves=gemm_leaves(plans))


def gemm_leaves(plans):
    """each distinct einsum block of the plans on the device running it, as the harness runs it, and the bare GEMM;
    [] without plans.  The case is the one the plans' JSON records (plans.py: top-level `case`), through the full-layer
    gate (cases.full_layer_gate: never a frozen sub-layer)"""
    if not plans:
        return []
    from autokernel.price.machine import load as machine
    from autokernel.runtime.sync import Symm
    from proto.ir_study.common.builders import ivs
    from proto.ir_study.common.cases import case, full_layer_gate, leaves
    from proto.ir_study.common.cost import Blocks
    from proto.ir_study.h100_anchor.execute import Executor
    from proto.ir_study.h100_anchor.plans import load
    r, W = dist.get_rank(), dist.get_world_size()
    loaded = [load(p) for p in plans]
    name, = {rec["case"] for _, _, rec in loaded}
    cs = case(full_layer_gate(name), "full")
    m, tab = machine("h100x8")
    bl = Blocks(cs, m, tab)
    exs = [(Executor(cs, plan, s1, bl, r, W), rec) for plan, s1, rec in loaded]
    symm = Symm()
    size = max(max(ex.L.size.values()) for ex, _ in exs)
    arena, peers = symm.tensor((size,), torch.uint8)
    arena.zero_()
    seen, out = set(), []
    for ex, rec in exs:
        ex.bind(arena, peers, symm)
        g = ex.g
        for i, t in enumerate(ex.plan.tasks):
            if getattr(t, "op", None) is None or g.op_by_name(t.op).kind != "einsum":
                continue
            ext = tuple(sorted((a, sum(hi - lo for lo, hi in ivs(g, t.region, a))) for a in g.op_by_name(t.op).iter_axes))
            if t.dev != r or (t.op, ext) in seen:
                continue
            seen.add((t.op, ext))
            op = g.op_by_name(t.op)
            e = dict(ext)
            oax, in0, in1 = (set(leaves(g, x)) for x in (op.outputs[0], op.inputs[0], op.inputs[1]))
            M = math.prod(e[a] for a in oax if a in in0 and a not in in1)
            N = math.prod(e[a] for a in oax if a in in1 and a not in in0)
            K = math.prod(e[a] for a in op.contract_axes)
            leaf = gtime(lambda i=i, ex=ex: ex.compute(i), reps=5, trials=5)
            A = torch.randn(M, K, device="cuda").to(torch.bfloat16)
            B = torch.randn(K, N, device="cuda").to(torch.bfloat16)
            C = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
            bare = gtime(lambda: torch.mm(A, B, out=C), reps=10, trials=5)
            out.append(dict(plan=rec["label"], task=i, op=t.op, extents=dict(ext), M=M, N=N, K=K, leaf_ms=leaf,
                            bare_gemm_ms=bare, s1_ms=bl.compute(t.op, t.region) * 1e3))
            del A, B, C
    return [x for lst in gather(out) for x in lst]


# ----------------------------------------------------------------------------------------------- copy engine
def _copier(symm, nbytes, row_bytes):
    """(src symmetric buffer, its peer views, dst, copy(src_peer_view_base, k)) for one copy of nbytes"""
    from proto.ir_study.h100_anchor.execute import memcpy2d
    W = dist.get_world_size()
    span = nbytes if not row_bytes else nbytes * 4                  # pitch 4 x row bytes
    src, peers = symm.tensor((span,), torch.uint8)
    dst = torch.empty(span * W, dtype=torch.uint8, device="cuda")

    def copy(j, k):
        if not row_bytes:
            dst.narrow(0, k * span, nbytes).copy_(peers[j].narrow(0, 0, nbytes))
        else:
            memcpy2d(dst.data_ptr() + k * span, 4 * row_bytes, peers[j].data_ptr(), 4 * row_bytes, row_bytes,
                     nbytes // row_bytes)
    return src, peers, dst, copy


def ce2d(symm):
    r, W = dist.get_rank(), dist.get_world_size()
    bar = slowest(gtime(lambda: symm.barrier(), reps=5, trials=5))
    rows = []
    side = torch.cuda.Stream()
    for row_bytes in (0,) + ROW_BYTES:
        for nbytes in SIZES:
            if row_bytes and nbytes < 2 * row_bytes:
                continue
            src, peers, dst, copy = _copier(symm, nbytes, row_bytes)

            def run():
                comp = torch.cuda.current_stream()
                symm.barrier()
                side.wait_stream(comp)
                with torch.cuda.stream(side):
                    for k in range(1, W):
                        copy((r + k) % W, k)
                comp.wait_stream(side)
            samples = [(slowest(gtime(run, reps=5, trials=1)) - bar) / (W - 1) for _ in range(5)]
            rows.append(dict(probe="peer_ce_2d", row_bytes=row_bytes, bytes=nbytes, us=statistics.median(samples) * 1e3,
                             samples_us=[x * 1e3 for x in samples], pitch_bytes=4 * row_bytes, ops=W - 1,
                             pattern="8 ranks, each 7 copies back to back from r+1..r+7"))
            del src, peers, dst
    return rows


def fan(symm):
    r, W = dist.get_rank(), dist.get_world_size()
    bar = slowest(gtime(lambda: symm.barrier(), reps=5, trials=5))
    side = torch.cuda.Stream()
    out = []
    for nbytes in (1 << 20, 4 << 20, 16 << 20):
        src, peers, dst, copy = _copier(symm, nbytes, 0)
        for mode in ("into_one_source", "one_receiver"):
            for k in range(1, W):
                def run(k=k, mode=mode):
                    comp = torch.cuda.current_stream()
                    symm.barrier()
                    side.wait_stream(comp)
                    with torch.cuda.stream(side):
                        if mode == "into_one_source" and 1 <= r <= k:
                            copy(0, 0)                  # receivers 1..k pull from rank 0 at once
                        if mode == "one_receiver" and r == 0:
                            for j in range(1, k + 1):
                                copy(j, j)              # receiver 0 pulls from 1..k one after another
                    comp.wait_stream(side)
                samples = [slowest(gtime(run, reps=5, trials=1)) - bar for _ in range(5)]
                out.append(dict(mode=mode, k=k, bytes=nbytes, us=statistics.median(samples) * 1e3,
                                samples_us=[x * 1e3 for x in samples]))
        del src, peers, dst
    return out


def main():
    part, out_path, *args = sys.argv[1:]
    rank = int(os.environ["RANK"])
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", rank)))
    from autokernel.runtime.nccl_env import configure_nccl
    configure_nccl()
    import datetime
    # a long watchdog: ranks wait in the final gather while others still time slow calls (no collective in between)
    dist.init_process_group("nccl", device_id=torch.device("cuda", torch.cuda.current_device()),
                            timeout=datetime.timedelta(hours=4))
    torch.set_grad_enabled(False)
    from autokernel.runtime.sync import Symm
    t0 = time.time()
    if part == "attention":
        res = attention(args[0])
    elif part == "leaf":
        res = leaf(args[0], out_path, check="--check" in args[1:])
    elif part == "gemm":
        res = gemm(args[0], args[1:])
    elif part == "ce2d":
        res = ce2d(Symm())
    elif part == "fan":
        res = fan(Symm())
    else:
        raise SystemExit(f"unknown part {part}")
    torch.cuda.synchronize()
    dist.barrier()
    if rank == 0:
        json.dump(dict(part=part, seconds=time.time() - t0, rows=res), open(out_path, "w"), indent=1)
        print(f"{part}: {time.time() - t0:.0f} s, {len(res)} rows", flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
