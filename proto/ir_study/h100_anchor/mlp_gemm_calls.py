"""Full-layer M0: the einsum (GEMM) blocks S1 prices for the full layers C4 (Llama-3-8B) and C6 (DeepSeek-V3 layer 0) on
every mesh of cases.MESHES, the table path each takes and its coverage by tables/h100/leaf_tables.jsonl.

Blocks (CPU, no timing)
  space    every einsum op of the case (cs.ops: every G' alternative), every skeleton of ir_c/space.skeletons (spatial and
           time digits; the factored space prices exactly these: factored.FSpace enumerates SP.skeletons per op,
           factored.py:618, and Builder.options prices the compute of instantiate(resolve(sk)), factored.py:286-293;
           resolve adds local / zigzag digits only to an op with a causal spec, factored.variants, factored.py:136-145,
           so for an einsum it is the skeleton itself): every slot and device's computed region -> its extents
  experts  every evaluation program of ir_c/experts.programs, lowered (ir_c/lower): every einsum Compute task's region.
           Fusing (milp.fuse) groups tasks into kernels without changing them, so the unfused lowering has the same
           blocks; a program that cannot be built or lowered is listed with its error
  A block is (op, extents); S1 prices it as cost.Blocks.compute -> Blocks._leaf -> Blocks.leaf_impl -> price/leaf.op_time
  on Blocks._tiling's graph: the measured leaf row if any (price/leaf.measured_time), else max(op_model, launch floor).
GEMM path of a block (recorded, not re-derived: op_model runs on a LeafTable wrapper that logs every table call)
  op_model's einsum branch (price/leaf.py): a non-GEMM (fn rmsnorm_dgain, not two inputs, K = 1 or a batch axis) streams;
  a bf16 [M,K] x [N,K] -> [M,N] block first asks the "NK_transpose" grid (leaf_tables._grid_gemm: None outside the grid's
  measured M range); then min(M, N) < 16 streams; else the legacy (b_layout None, rotation, bf16) table
  (leaf_tables.LeafTable.gemm: the (N, K) M sweep interpolated log-log, linear in M above its largest M, its first value
  below its smallest; an absent (N, K): the nearest N K's efficiency scaled by FLOPs).
Coverage per needed (N, K, group): (a) the group has (N, K) and its M sweep spans every M the blocks need; (b) it has
(N, K) but some needed M lies outside the sweep (above: linear extrapolation); (c) it lacks (N, K) (nearest-shape scaling;
for the grid: interpolation or the nearest grid point).
Estimate: the H100 time to measure (b) + (c) of the legacy group with calib_micro.py gemm's protocol (every M of GEMM_MS
per (N, K); libtables.v3_gtime: 2 warm calls + one replay + 5 timed replays of a graph of reps calls, reps 50 or 10 when
M N K >= 2^34), per-call time = S1's own legacy estimate (a model value), plus a per-job overhead taken from the previous
calib_micro gemm run; jobs split over 8 ranks.
usage (README section 5 environment):
  python -P -m proto.ir_study.h100_anchor.mlp_gemm_calls OUT_DIR PROCESSES [--sample F] [--cases C4 C6]
  --sample F: a random fraction F of each (case, mesh, op)'s skeleton chunks only (seed 0): the cost estimate"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from collections import Counter, defaultdict
from multiprocessing import Pool

CHUNK = 16
GEMM_MS = (16, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768)     # calib_micro.GEMM_MS
LEGACY = (None, "rotation", "bf16")
_CTX = {}


def _env(name):
    if name not in _CTX:
        from autokernel.price.machine import load
        from proto.ir_study.common.cases import case
        from proto.ir_study.common.cost import Blocks
        cs = case(name, "full")
        m, tab = load("h100x8")
        _CTX[name] = dict(cs=cs, m=m, tab=tab, blocks=Blocks(cs, m, tab))
    return _CTX[name]


def ext_of(g, op, region):
    from proto.ir_study.common.builders import ivs
    return tuple(sorted((a, sum(hi - lo for lo, hi in ivs(g, region, a))) for a in op.iter_axes))


def einsum_ops(cs):
    return [n for n in cs.ops if cs.g.op_by_name(n).kind == "einsum"]


def space_work(args):
    """the extents of every computed region of the families of a chunk of skeletons"""
    case_name, mesh, op_name, sks = args
    from autokernel.mesh.ir import Mesh
    from proto.ir_study.ir_c.ir import OpMapping, instantiate
    t0 = time.time()
    g = _env(case_name)["cs"].g
    op, M = g.op_by_name(op_name), Mesh(tuple(tuple(d) for d in mesh))
    exts = set()
    for sk in sks:
        for _, per in instantiate(g, M, OpMapping(op_name, sk)):
            exts.update(ext_of(g, op, reg) for _, reg in per.values() if reg is not None)
    return case_name, tuple(map(tuple, mesh)), op_name, len(sks), time.time() - t0, exts


def expert_work(args):
    """the einsum blocks of every expert program of (case, mesh): {label: (blocks or None, error)}"""
    case_name, mesh = args
    from proto.ir_study.common.plan import Compute
    from proto.ir_study.ir_c import experts as E
    from proto.ir_study.ir_c.lower import lower
    t0 = time.time()
    cs = _env(case_name)["cs"]
    g, mesh = cs.g, tuple(map(tuple, mesh))
    out = {}
    for label, knobs, make in E.programs(cs, mesh):
        name = f"{label} {json.dumps(knobs, sort_keys=True)}"
        try:
            plan = lower(cs, mesh, make())
        except Exception as e:  # noqa: BLE001  (listed per program, as experts.py lists the inapplicable ones)
            out[name] = (None, f"{type(e).__name__}: {e}"[:300])
            continue
        out[name] = ({(t.op, ext_of(g, g.op_by_name(t.op), t.region)) for t in plan.tasks
                      if isinstance(t, Compute) and g.op_by_name(t.op).kind == "einsum"}, None)
    return case_name, mesh, out, time.time() - t0


class _Logged:
    """the LeafTable op_model reads, logging every gemm() call and its answer"""

    def __init__(self, tab):
        self.tab, self.calls = tab, []

    def __getattr__(self, name):
        return getattr(self.tab, name)

    def gemm(self, M, N, K, **kw):
        price = self.tab.gemm(M, N, K, **kw)
        self.calls.append(((M, N, K), (kw.get("b_layout"), kw.get("residency", "rotation"), kw.get("dtype", "bf16")),
                           price))
        return price


def gemm_work(args):
    """the S1 price path of each (op, extents) block of one case"""
    case_name, blocks = args
    from autokernel.price.leaf import measured, measured_time, op_model, op_time
    e = _env(case_name)
    m, tab, bl, g = e["m"], e["tab"], e["blocks"], e["cs"].g
    floor = measured("h100").launch_floor
    out = []
    for op_name, ext in blocks:
        op = g.op_by_name(op_name)
        gm, tiling = bl._tiling(op, dict(ext))
        s1 = op_time(gm, op, tiling, m, tab)
        row = dict(op=op_name, ext=ext, s1=s1)
        t = measured_time(gm, op, tiling, m)
        if t is not None:
            row.update(path="measured row")
        else:
            lt = _Logged(tab)
            price = op_model(gm, op, tiling, m, lt)
            assert max(price, floor) == s1, (op_name, ext, price, s1)
            row["calls"] = [(shape, group, p) for shape, group, p in lt.calls]
            used = [(shape, group) for shape, group, p in lt.calls if p is not None]
            row["path"] = "stream" if not used else "grid" if used[0][1] != LEGACY else "legacy"
            if used:
                row["MNK"], row["group"] = used[0]
        out.append(row)
    return out


def coverage(tab, group, n, k, ms):
    """(class, detail) of the M values ms of (N, K) in table group: a / b / c (module docstring)"""
    if group == LEGACY:
        sweep = sorted(m for m, _ in tab._legacy_index.get((n, k), ()))
    else:
        sweep = sorted({m for (m, nn, kk) in tab.gemm_rows.get(group, {}) if (nn, kk) == (n, k)})
    if not sweep:
        return "c", None
    if all(sweep[0] <= m <= sweep[-1] for m in ms):
        return "a", (sweep[0], sweep[-1])
    return "b", (sweep[0], sweep[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("procs", type=int)
    ap.add_argument("--sample", type=float, default=0.0)
    ap.add_argument("--cases", nargs="*", default=["C4", "C6"], choices=("C4", "C6"))   # full layers only (CLAUDE.md)
    args = ap.parse_args()
    from proto.ir_study.common.cases import MESHES
    from proto.ir_study.ir_c import space as SP
    os.makedirs(args.out, exist_ok=True)
    rng = random.Random(0)
    t0 = time.time()
    jobs, n_sk, n_chunks = [], Counter(), Counter()
    for name in args.cases:
        e = _env(name)
        g = e["cs"].g
        print(f"{name}: case built ({time.time() - t0:.0f} s), {len(e['cs'].ops)} ops, einsum {len(einsum_ops(e['cs']))}",
              flush=True)
        for op_name in einsum_ops(e["cs"]):
            for mesh in MESHES:
                sks = list(SP.skeletons(g, g.op_by_name(op_name), mesh))
                chunks = [sks[i:i + CHUNK] for i in range(0, len(sks), CHUNK)]
                n_sk[(name, mesh, op_name)], n_chunks[(name, mesh, op_name)] = len(sks), len(chunks)
                pick = rng.sample(chunks, max(1, round(len(chunks) * args.sample))) if args.sample else chunks
                jobs += [(name, mesh, op_name, c) for c in pick]
    t_enum = time.time() - t0
    print(f"skeleton listing {t_enum:.0f} s: {sum(n_sk.values())} skeletons, {sum(n_chunks.values())} chunks, "
          f"{len(jobs)} chunks to run", flush=True)
    blocks = defaultdict(set)                      # (case, mesh) -> {(op, ext)}
    secs, done = Counter(), Counter()
    with Pool(args.procs) as pool:
        t1 = time.time()
        for name, mesh, op_name, n, sec, exts in pool.imap_unordered(space_work, jobs):
            blocks[(name, mesh)].update((op_name, x) for x in exts)
            secs[(name, mesh, op_name)] += sec
            done[(name, mesh, op_name)] += 1
        t_space = time.time() - t1
        est = sum(secs[k] * n_chunks[k] / done[k] for k in done)
        print(f"space blocks: {t_space:.0f} s on {args.procs} processes; every chunk extrapolated: {est:.0f} "
              f"process-seconds = {est / args.procs / 60:.1f} min on {args.procs} processes", flush=True)
        for k in sorted(n_sk):
            if done[k]:
                print(f"  {k[0]} {'x'.join(str(n) for _, n in k[1])} {k[2]}: skeletons {n_sk[k]}, chunks {n_chunks[k]} "
                      f"(ran {done[k]}), {secs[k]:.1f} s (x chunks / ran: {secs[k] * n_chunks[k] / done[k]:.0f} s)")
        t1 = time.time()
        experts = {}
        for name, mesh, out, sec in pool.imap_unordered(expert_work, [(n, m) for n in args.cases for m in MESHES]):
            experts[(name, mesh)] = out
            for label, (bs, err) in out.items():
                if bs:
                    blocks[(name, mesh)].update(bs)
        t_experts = time.time() - t1
        print(f"experts: {t_experts:.0f} s", flush=True)
        t1 = time.time()
        per_case = defaultdict(set)
        for (name, _), bs in blocks.items():
            per_case[name] |= bs
        rows = {}
        for name, res in zip(per_case, pool.map(gemm_work, [(n, sorted(bs)) for n, bs in per_case.items()])):
            rows.update({(name, r["op"], r["ext"]): r for r in res})
        t_gemm = time.time() - t1
    report(args, blocks, experts, rows, n_sk, n_chunks, done,
           dict(enumerate=t_enum, space=t_space, experts=t_experts, gemm=t_gemm, total=time.time() - t0))


def report(args, blocks, experts, rows, n_sk, n_chunks, done, seconds):
    from proto.ir_study.common.cases import MESHES
    tab = _env(args.cases[0])["tab"]
    sampled = bool(args.sample)
    print(f"\n{'SAMPLE (fraction %g of the chunks): counts below are of the sample, not the space' % args.sample if sampled else 'EXHAUSTIVE: every skeleton of every einsum op, every expert'}")
    for (name, mesh), out in sorted(experts.items()):
        bad = {k: v[1] for k, v in out.items() if v[0] is None}
        print(f"experts {name} {'x'.join(str(n) for _, n in mesh)}: {len(out)} programs, {len(out) - len(bad)} lowered; "
              f"not applicable: {len(bad)}")
        for k, err in bad.items():
            print(f"    {k}: {err[:160]}")
    need = defaultdict(lambda: defaultdict(set))       # scope -> (N, K, group S1 priced it from) -> {M}
    paths, declined = defaultdict(Counter), defaultdict(set)
    scoped = {f"{name} {'x'.join(str(n) for _, n in mesh)}": {(name, op, x) for op, x in bs}
              for (name, mesh), bs in blocks.items()}
    for name in {n for n, _ in blocks}:                       # per case over its meshes, then both cases
        scoped[f"{name} all meshes"] = {(name, op, x) for (n, _), bs in blocks.items() if n == name for op, x in bs}
    scoped["union"] = {k for (n, _), bs in blocks.items() for k in ((n, op, x) for op, x in bs)}
    for scope, keys in sorted(scoped.items()):
        for key in keys:
            r = rows[key]
            paths[scope][r["path"]] += 1
            if "MNK" in r:
                (M, N, K), group = r["MNK"], r["group"]
                need[scope][(N, K, group)].add(M)
            declined[scope].update((shape, grp) for shape, grp, p in r.get("calls", ()) if p is None)
    print("\n| scope | einsum blocks | stream | grid | legacy | measured row | grid declined (M outside its range) | "
          "(N, K, group) a / b / c | M range needed |")
    print("|---|---|---|---|---|---|---|---|---|")
    classes = {}
    for scope in sorted(need, key=lambda s: (s == "union", s)):
        cls = {key: coverage(tab, key[2], key[0], key[1], ms) for key, ms in need[scope].items()}
        classes[scope] = cls
        c = Counter(v[0] for v in cls.values())
        ms = sorted({m for v in need[scope].values() for m in v})
        p = paths[scope]
        print(f"| {scope} | {sum(p.values())} | {p['stream']} | {p['grid']} | {p['legacy']} | {p['measured row']} | "
              f"{len(declined[scope])} | {c['a']} / {c['b']} / {c['c']} | {ms[0] if ms else '-'} .. {ms[-1] if ms else '-'} |")
    print("\nunion: every needed (N, K, group), its M values, its class (a / b / c) and the table's M sweep")
    print("| N | K | group | class | sweep | needed M | scopes |")
    print("|---|---|---|---|---|---|---|")
    union = need["union"]
    for key in sorted(union, key=lambda k: (classes["union"][k][0], str(k[2]), k[0], k[1])):
        cl, sw = classes["union"][key]
        scopes = sorted(s for s in need if s != "union" and "all" not in s and key in need[s])
        print(f"| {key[0]} | {key[1]} | {key[2]} | {cl} | {sw} | {sorted(union[key])} | {', '.join(scopes)} |")
    todo = sorted((n, k) for (n, k, grp), (cl, _) in classes["union"].items() if grp == LEGACY and cl in "bc")
    print(f"\nto measure (legacy group, classes b + c): {len(todo)} (N, K) x {len(GEMM_MS)} M = {len(todo) * len(GEMM_MS)} "
          f"jobs: {todo}")
    est = estimate(tab, todo)
    print(f"estimate (model values, not a measurement): timed calls {est['calls_s']:.1f} s of GPU time; overhead "
          f"{est['overhead_per_job_s']:.2f} s per job (previous run: {est['basis']}); per rank (8, round-robin): "
          f"{est['rank_max_s']:.0f} s max -> about {est['rank_max_s'] / 60:.1f} min of wall time plus process start")
    json.dump(dict(args=vars(args), seconds=seconds, sampled=sampled,
                   skeletons={f"{a}|{'x'.join(str(n) for _, n in b)}|{c}": v for (a, b, c), v in n_sk.items()},
                   chunks_run={f"{a}|{'x'.join(str(n) for _, n in b)}|{c}": v for (a, b, c), v in done.items()},
                   experts={f"{a}|{'x'.join(str(n) for _, n in b)}": {k: (sorted(map(list, v[0])) if v[0] else None, v[1])
                                                                       for k, v in out.items()}
                            for (a, b), out in experts.items()},
                   blocks=[dict(case=k[0], op=k[1], ext=list(k[2]), **{x: y for x, y in r.items() if x not in ("op", "ext")})
                           for k, r in rows.items()],
                   scopes={s: [dict(N=k[0], K=k[1], group=k[2], M=sorted(v), cls=classes[s][k][0], sweep=classes[s][k][1])
                               for k, v in need[s].items()] for s in need},
                   to_measure=todo, estimate=est),
              open(os.path.join(args.out, "mlp_gemm_calls.json" if not sampled else "mlp_gemm_calls_sample.json"), "w"),
              indent=1, default=str)


def estimate(tab, todo):
    """seconds to measure every M of GEMM_MS at each (N, K) of todo with calib_micro.gemm (module docstring)"""
    prev = os.path.join(os.path.dirname(__file__), "..", "ir_c", "results", "search", "h100_calib", "gemm", "gemm.json")
    d = json.load(open(prev))
    timed = sum((2 + 6 * (50 if r["M"] * r["N"] * r["K"] < 2 ** 34 else 10)) * r["graph_ms"] * 1e-3
                for r in d["rows"]["table"])
    jobs = len(d["rows"]["table"]) + len(d["rows"]["leaves"])
    overhead = max(0.0, (d["seconds"] * 8 - timed) / jobs)
    per = []
    for n, k in todo:
        for mm in GEMM_MS:
            reps = 50 if mm * n * k < 2 ** 34 else 10
            per.append((2 + 6 * reps) * tab.gemm(mm, n, k))
    ranks = Counter()
    for j, t in enumerate(per):
        ranks[j % 8] += t + overhead
    return dict(calls_s=sum(per), overhead_per_job_s=overhead, rank_max_s=max(ranks.values(), default=0.0),
                basis=f"h100_calib/gemm/gemm.json: {d['seconds']:.1f} s x 8 ranks for {jobs} jobs, {timed:.2f} s of "
                      f"timed calls")


if __name__ == "__main__":
    main()
