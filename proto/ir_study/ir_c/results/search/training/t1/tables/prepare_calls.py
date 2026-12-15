"""T1 tables, step 1 (CPU only; nothing runs on a GPU): the library calls S1 prices for case C8 (llama_layer_train at
70B widths, sequence 16384) on every mesh of cases.MESHES, with the existing enumeration code of h100_anchor, staged as
call lists for calib_micro (attention / leaf parts) and calib_micro gemm, plus the GPU-time arithmetic of measuring
them.  Nothing is appended to the committed tables.
  bwd   every attention_bwd block (nonregional.work over every skeleton chunk of space.skeletons: both sequence axes
        whole, ir.whole_axes), as a calib_micro `leaf` call (case, op, ext) per implementation runtime/dispatch.
        capable_impls lists (the dispatch default and FA3), keyed by price/leaf.leaf_key; exhaustive
  fwd   the regional causal attention's library calls (attn_calls.work: per block the pieces of
        dispatch._attention_interval_pieces), as calib_micro `attention` calls per implementation (cuDNN / FA3), keyed
        by cost.piece_key; on a seeded sample of the skeleton chunks (fraction --fwd-sample, seed 0; the distinct calls
        found at 1/4, 1/2 and all of the sample are reported to show whether the set saturates)
  gemm  every einsum block (mlp_gemm_calls.space_work / gemm_work) on a seeded sample (--gemm-sample), its S1 GEMM path
        and the (N, K) coverage of tables/h100/leaf_tables.jsonl (mlp_gemm_calls.coverage)
GPU time, arithmetic only (no measurement): a calib_micro attention / leaf row runs its call 13 + 10 reps times
(first call 1, reps_for 2, five gtime samples of 2 + 2 reps: calib_micro.py:70-80, probes/common.gtime),
reps = clamp(2 ms / t, 1, 50), t the call's S1 model time (no measured row exists), plus a per-row overhead from the
earlier runs' records (setup + first call - t, median: cuDNN attention 0.045 s, FA3 attention 0.003 s, leaf 0.070 s:
fullayer/p4_native_audit/fa3/box/out/measure_sample/{cudnn,fa3}_sample.json, h100_calib/mla_leaf/box/out/measure/
fa3_qv.json); rows split over 8 ranks (calib_micro: row j on rank j % 8).
usage: python -P prepare_calls.py OUT_DIR PROCESSES [--fwd-sample F] [--gemm-sample F]"""
import argparse
import json
import math
import os
import random
import time
from collections import Counter, defaultdict
from multiprocessing import Pool

CASE = "C8"
CHUNK = 16
OVERHEAD = {"attention": {"default": 0.045, "fa3": 0.003}, "leaf": {"default": 0.070, "fa3": 0.070}}


def gpu_seconds(t, part, impl):
    reps = max(1, min(50, int(2e-3 / max(t, 1e-6))))
    return OVERHEAD[part]["fa3" if impl == "fa3" else "default"] + (13 + 10 * reps) * t


def chunks_of(cs, op_name, mesh):
    from proto.ir_study.ir_c import space as SP
    sks = list(SP.skeletons(cs.g, cs.g.op_by_name(op_name), mesh))
    return [sks[i:i + CHUNK] for i in range(0, len(sks), CHUNK)]


def bwd_part(cs, procs):
    from autokernel.price.leaf import leaf_key, measured, op_time
    from autokernel.price.machine import load
    from autokernel.runtime.dispatch import capable_impls
    from proto.ir_study.common.cases import MESHES
    from proto.ir_study.common.cost import Blocks
    from proto.ir_study.h100_anchor import nonregional as NR
    jobs = [(CASE, mesh, n, ch) for n in NR.nonregional_ops(cs) for mesh in MESHES for ch in chunks_of(cs, n, mesh)]
    calls = Counter()
    with Pool(procs) as pool:
        for _, _, op_name, _, _, res in pool.imap_unordered(NR.work, jobs):
            for ext, k in res.items():
                calls[(op_name, ext)] += k
    m, tab = load("h100x8")
    bl, have = Blocks(cs, m, tab), measured("h100").t
    rows = []
    for (op_name, ext), blocks in sorted(calls.items()):
        op = cs.g.op_by_name(op_name)
        skip = (op.spec["query_axis"], op.spec["key_axis"])
        gm, tiling = bl._tiling(op, dict(ext), skip)
        t = op_time(gm, op, tiling, m, tab)
        default, *others = capable_impls(gm, op, tiling)
        for impl in (None, *others):
            key = leaf_key(gm, op, tiling, impl)
            rows.append(dict(case=CASE, op=op_name, ext=[list(x) for x in ext], impl=impl, key=key,
                             in_table=key in have, blocks=blocks, model_us=t * 1e6,
                             gpu_s=gpu_seconds(t, "leaf", impl), dispatch_default=default))
    return dict(jobs=len(jobs), calls=rows)


def fwd_part(cs, procs, frac):
    from autokernel.mesh.ir import Tiling                                     # noqa: F401 (tiling via Blocks)
    from autokernel.price.leaf import measured
    from autokernel.price.machine import load
    from autokernel.runtime.dispatch import dispatch, library_op
    from proto.ir_study.common.cases import MESHES
    from proto.ir_study.common.cost import Blocks, _piece_compute, piece_key
    from proto.ir_study.h100_anchor import attn_calls as AC
    rng = random.Random(0)
    jobs = []
    for n in AC.regional_ops(cs):
        for mesh in MESHES:
            chs = chunks_of(cs, n, mesh)
            jobs += [(CASE, mesh, n, ch) for ch in rng.sample(chs, max(1, round(len(chs) * frac)))]
    rng.shuffle(jobs)
    marks = {len(jobs) // 4: "quarter", len(jobs) // 2: "half", len(jobs): "all"}
    calls, seen, done = {}, {}, 0
    with Pool(procs) as pool:
        for _, mesh, op_name, _, res in pool.imap_unordered(AC.work, jobs):
            done += 1
            for (c, other, complete), _ in res.items():
                calls.setdefault((op_name, other, c), complete)
            if done in marks:
                seen[marks[done]] = len(calls)
    m, tab = load("h100x8")
    bl, have = Blocks(cs, m, tab), measured("h100").t
    rows = []
    for (op_name, other, c), _ in sorted(calls.items()):
        op = cs.g.op_by_name(op_name)
        qa, ka = op.spec["query_axis"], op.spec["key_axis"]
        ext = {**dict(other), qa: cs.g.axes[qa].size, ka: cs.g.axes[ka].size}
        gm, tiling = bl._tiling(op, ext, (qa, ka))
        lop = library_op(cs.g, op)
        flash = dispatch(cs.g, op) == "flash"
        rows_, keys_, diag = c[5], c[6], c[7]
        t = _piece_compute(gm, lop, tiling, m, flash, [(0, rows_, 0, keys_, diag)])
        for impl in (None, "fa3"):
            key = piece_key(gm, op, tiling, rows_, keys_, diag, impl)
            rows.append(dict(case=CASE, op=op_name, other=[list(x) for x in other], B=c[0], Hq=c[1], Hkv=c[2],
                             Dqk=c[3], Dv=c[4], rows=rows_, keys=keys_, diagonal=diag, impl=impl, key=key,
                             in_table=key in have, model_us=t * 1e6, gpu_s=gpu_seconds(t, "attention", impl)))
    return dict(jobs=len(jobs), sample=frac, distinct_by_progress=seen, calls=rows)


def gemm_part(cs, procs, frac):
    from proto.ir_study.common.cases import MESHES
    from proto.ir_study.h100_anchor import mlp_gemm_calls as MG
    rng = random.Random(0)
    jobs = []
    for n in MG.einsum_ops(cs):
        for mesh in MESHES:
            chs = chunks_of(cs, n, mesh)
            jobs += [(CASE, mesh, n, ch) for ch in rng.sample(chs, max(1, round(len(chs) * frac)))]
    blocks = set()
    with Pool(procs) as pool:
        for _, _, op_name, _, _, exts in pool.imap_unordered(MG.space_work, jobs):
            blocks.update((op_name, x) for x in exts)
    rows = MG.gemm_work((CASE, sorted(blocks)))
    tab = MG._env(CASE)["tab"]
    need = defaultdict(set)
    for r in rows:
        if r.get("path") in ("legacy", "grid"):
            (mm, nn, kk), group = r["MNK"], r["group"]
            need[(nn, kk, group)].add(mm)
    cov = []
    for (nn, kk, group), ms in sorted(need.items(), key=str):
        cls, sweep = MG.coverage(tab, group, nn, kk, sorted(ms))
        cov.append(dict(N=nn, K=kk, group=list(group), M=sorted(ms), coverage=cls, sweep=sweep))
    return dict(jobs=len(jobs), sample=frac, blocks=len(rows),
                paths=dict(Counter(r.get("path") for r in rows)), coverage=cov,
                rows=[dict(r, ext=[list(x) for x in r["ext"]]) for r in rows])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("procs", type=int)
    ap.add_argument("--fwd-sample", type=float, default=0.02)
    ap.add_argument("--gemm-sample", type=float, default=0.02)
    ap.add_argument("--parts", nargs="*", default=["bwd", "fwd", "gemm"])
    a = ap.parse_args()
    from proto.ir_study.common.cases import case
    os.makedirs(a.out, exist_ok=True)
    cs = case(CASE, "full")
    summary = {}
    for part in a.parts:
        t0 = time.time()
        res = dict(bwd=lambda: bwd_part(cs, a.procs), fwd=lambda: fwd_part(cs, a.procs, a.fwd_sample),
                   gemm=lambda: gemm_part(cs, a.procs, a.gemm_sample))[part]()
        res["seconds"] = time.time() - t0
        json.dump(res, open(os.path.join(a.out, f"{part}_calls.json"), "w"), indent=1, default=str)
        rows = res.get("calls", [])
        by_impl = defaultdict(lambda: [0, 0.0])
        for r in rows:
            by_impl[str(r["impl"])][0] += 1
            by_impl[str(r["impl"])][1] += r["gpu_s"]
        summary[part] = dict(seconds=res["seconds"], jobs=res["jobs"], rows=len(rows),
                             in_table=sum(r["in_table"] for r in rows),
                             by_impl={k: dict(rows=n, gpu_s=round(s, 1), wall_8_ranks_min=round(s / 8 / 60, 2))
                                      for k, (n, s) in by_impl.items()},
                             **{k: res[k] for k in ("distinct_by_progress", "paths", "blocks") if k in res})
        if part == "gemm":
            summary[part]["coverage"] = Counter(c["coverage"] for c in res["coverage"])
        print(part, json.dumps(summary[part], default=str), flush=True)
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
