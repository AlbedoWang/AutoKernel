"""Step 3 D, part 4: d3_solve.py with the CE interval rows and the slots-aware dominance (the space priced again), run
with the expert starts and as a control without them (STARTS_JSON = none); also Spearman's rank correlation of MILP T
with S1 over the re-ranked plans and the rows / variables / nonzeros the CE interval rows add. As D3: a case's full
factored space on a mesh solved once (the user's settings). The priced space from the pickle (d2_price.py), FMILP in
search mode (objective min T) built as d2_build.py does; the 25 1/N expert starts of d2_build.json loaded as Gurobi
MIP starts (NumStart, StartNumber; per start every x, the G' residents, the weight starts and the fused edges);
MIPFocus 1, PoolSearchMode 0, PoolSolutions 200, TimeLimit LIMIT, MIPGap 0.01, Threads 8. A callback records the
incumbent and the bound over time. After the solve: the pool deduped by op-option assignment, each lowered and
deduped by signature (the best T per signature), the best 20 by MILP T -- together with every mapped start of
STARTS_JSON (its fixed-solve MILP T and values, milp.assemble; deduped by signature: D14) -- priced by S1 and
re-ranked, labeled by catalog family (search.label), MILP / S1 > 1 flagged; T4 (search.translate + common.check on
the small instance) on the S1 winner, whose plan is listed per op -- when divisibility allows: a winner whose digits
do not fit the small instance (Illegal from translate / check_family) is recorded as t4 = {applicable: false, reason}
(D13). Each row also carries its signature's short hash (sha1 of the signature key) and the run the attention pieces
S1 took from the roofline (Blocks.fallback; exit 1 when any).
usage: python -P d4_solve.py PICKLE STARTS_JSON|none OUT_DIR LIMIT --case CASE --mesh {8,2x4,4x2}
       [--legacy-sublayer-override]  (README section 5 environment; C2 / C5 frozen without the override, CLAUDE.md; the
       files are CASE_MESH_factored.json, CASE_MESH_factored_gurobi.log, MESH the --mesh name)"""
import argparse
import hashlib
import json
import os
import re
import resource
import sys
import time

from gurobipy import GRB

from autokernel.mesh.ir import Illegal, Mesh
from autokernel.price.machine import load
from proto.ir_study.common.cases import add_target_args, case, mesh_name, target
from proto.ir_study.common.check import check
from proto.ir_study.common.cost import price
from proto.ir_study.common.signature import signature
from proto.ir_study.ir_c.factored import FMILP, FSpace
from proto.ir_study.ir_c.ir import check_family
from proto.ir_study.ir_c.lower import lower
from proto.ir_study.ir_c.milp import US, assemble
from proto.ir_study.ir_c.search import catalog_sigs, label, program_json, translate

MESH = None                             # set by main (--mesh); merge_starts reads it
TOP = 20


def main(path, starts_path, out_dir, limit, case_name, mesh):
    global MESH
    MESH = mesh
    os.makedirs(out_dir, exist_ok=True)
    cs = case(case_name, "full")
    print(f"case {case_name} ({len(cs.ops)} ops), mesh {mesh_name(MESH)}", flush=True)
    m, tab = load("h100x8")
    t0 = time.time()
    fs = FSpace.load(path, cs, m, tab)
    t_load = time.time() - t0
    t0 = time.time()
    mi = FMILP(fs, threads=8)
    mi.m.update()
    t_build = time.time() - t0
    M = mi.m
    starts = json.load(open(starts_path))["starts"] if starts_path != "none" else {}
    names = list(starts)
    if names:
        M.NumStart = len(names)
    xs = list(mi.x.items())
    for s, name in enumerate(names):
        st = starts[name]
        M.Params.StartNumber = s
        M.setAttr("Start", [v for _, v in xs], [float(st["x"].get(op) == r) for (op, r), v in xs])
        for w, v in st["mat"].items():
            mi.mat[w].Start = v
        for (w, k), v in mi.z.items():
            if w in st["z"]:
                v.Start = float(st["z"][w] == k)
        fused = {tuple(e) for e in st["f"]}
        for e, v in mi.f.items():
            v.Start = float(e in fused)
    log = os.path.join(out_dir, f"{case_name}_{mesh_name(MESH)}_factored_gurobi.log")
    M.Params.LogFile = log
    M.Params.MIPFocus = 1
    M.Params.PoolSearchMode = 0
    M.Params.PoolSolutions = 200
    M.Params.TimeLimit = limit
    M.Params.MIPGap = 0.01
    M.Params.Threads = 8
    trace, found, last = [], [], [0.0]

    def cb(model, where):
        if where == GRB.Callback.MIPSOL:
            found.append((model.cbGet(GRB.Callback.RUNTIME), model.cbGet(GRB.Callback.MIPSOL_OBJ)))
        elif where == GRB.Callback.MIP:
            rt = model.cbGet(GRB.Callback.RUNTIME)
            if rt - last[0] >= 5.0:
                last[0] = rt
                trace.append((rt, model.cbGet(GRB.Callback.MIP_OBJBST), model.cbGet(GRB.Callback.MIP_OBJBND),
                              model.cbGet(GRB.Callback.MIP_NODCNT)))
    t0 = time.time()
    M.optimize(cb)
    t_solve = time.time() - t0
    text = open(log).read()
    root = re.search(r"Root relaxation: objective ([-+0-9.eE]+), (\d+) iterations, ([0-9.]+) seconds", text)
    method = [ln.strip() for ln in text.splitlines() if re.search(r"(Concurrent|barrier|Barrier|simplex|Simplex)",
                                                                       ln) and "seconds" not in ln][:6]
    start_lines = [ln.strip() for ln in text.splitlines() if "MIP start" in ln]
    solver = dict(status=M.Status, runtime=M.Runtime, nodes=M.NodeCount, iterations=M.IterCount,
                  objective=M.ObjVal / US if M.SolCount else None, bound=M.ObjBound / US,
                  gap=M.MIPGap if M.SolCount else None, sol_count=M.SolCount,
                  root=dict(objective=float(root.group(1)) / US, iterations=int(root.group(2)),
                            seconds=float(root.group(3))) if root else None, root_method_lines=method,
                  start_lines=start_lines, max_mem_gb=_attr(M, "MaxMemUsed"), mem_gb=_attr(M, "MemUsed"),
                  found=found, trace=trace, load_seconds=t_load, build_seconds=t_build, solve_seconds=t_solve,
                  size=dict(variables=M.NumVars, binaries=M.NumBinVars, rows=M.NumConstrs, nonzeros=M.NumNZs,
                            general_constraints=M.NumGenConstrs, forest=mi.forest_stats, **mi.ce_stats))
    print("SOLVER", json.dumps({k: v for k, v in solver.items() if k not in ("found", "trace")}), flush=True)
    t0 = time.time()
    assignments, best = {}, {}
    for k in range(M.SolCount):
        M.Params.SolutionNumber = k
        key = tuple(sorted(key for key, v in mi.x.items() if v.Xn > 0.5))
        T = mi.T.Xn / US
        if key in assignments and assignments[key][0] <= T:
            continue
        assignments[key] = (T, k)
    for key, (T, k) in assignments.items():
        prog = mi.program(k)
        try:
            plan = lower(cs, MESH, prog)
        except (Illegal, ValueError, IndexError) as e:
            print(f"pool {k}: not lowered: {type(e).__name__}: {e}"[:200], flush=True)
            continue
        sig = signature(cs, plan)
        if sig not in best or T < best[sig]["T"]:
            best[sig] = dict(T=T, k=k, prog=prog, plan=plan, starts=[])
    pool_top = {sig for sig, _ in sorted(best.items(), key=lambda kv: kv[1]["T"])[:TOP]}
    if starts_path != "none":
        merge_starts(cs, fs, starts_path, best)
    cat = catalog_sigs(cs, MESH)
    rows, progs = [], {}
    for sig, b in sorted(best.items(), key=lambda kv: kv[1]["T"]):
        if sig not in pool_top and not b["starts"]:
            continue
        T, k, prog, plan = b["T"], b["k"], b["prog"], b["plan"]
        row = dict(pool_index=k, milp=T, label=label(cs, plan, sig, cat), program=program_json(prog),
                   signature=hashlib.sha1(repr(sig.key).encode()).hexdigest()[:10], starts=b["starts"])
        progs[row["signature"]] = prog
        try:
            r = price(cs, plan, m, tab, fs.blocks)
            row.update(s1=r.makespan, breakdown=r.breakdown, weight_bytes=max(r.weight_bytes.values()),
                       peak_bytes=max(r.peak_bytes.values()))
        except ValueError as e:
            row.update(s1=None, error=str(e)[:300])
        rows.append(row)
    rows.sort(key=lambda r: (r["s1"] is None, r["s1"] or 0.0))
    priced = [r for r in rows if r["s1"] is not None]
    rho = spearman([r["milp"] for r in priced], [r["s1"] for r in priced])
    t_post = time.time() - t0
    win = rows[0]
    small = case(cs.name, "small")
    try:                                # T4 when divisibility allows: the winner's digits must fit the small instance
        prog_small = translate(progs[win["signature"]], cs, small)
        for f in prog_small.families:
            check_family(small.g, dict(Mesh(MESH).dims), f)
    except Illegal as e:
        t4 = dict(applicable=False, reason=f"{type(e).__name__}: {e}"[:300])
    else:
        rep = check(small, lower(small, MESH, prog_small))
        t4 = dict(applicable=True, ok=rep.ok, violations={k: v[:3] for k, v in rep.violations.items()},
                  error=rep.error, counts=rep.counts)
    res = dict(case=case_name, mesh=MESH, limit=limit, starts=len(names), spearman=rho, solver=solver, pool=M.SolCount,
               assignments=len(assignments),
               signatures=len(best), post_seconds=t_post,
               peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, rows_=rows,
               roofline_pieces=sum(fs.blocks.fallback.values()), t4=t4)
    json.dump(res, open(os.path.join(out_dir, f"{case_name}_{mesh_name(MESH)}_factored.json"), "w"), indent=1,
              default=str)
    print(f"pool {M.SolCount} -> {len(assignments)} op-option assignments -> {len(best)} signatures; post {t_post:.0f} "
          f"s; peak RSS {res['peak_rss_gib']:.2f} GiB; T4 {_t4(t4)}; Spearman(MILP T, S1) over "
          f"the {len(priced)} re-ranked plans = {rho}")
    print("\nincumbents found (runtime s, MILP T ms):", [(round(t, 1), round(o / 1e3, 4)) for t, o in found])
    print("trace (runtime s, incumbent ms, bound ms, nodes):",
          [(round(t, 0), round(b / 1e3, 4), round(d / 1e3, 4), int(n)) for t, b, d, n in trace])
    print("\n| S1 rank | MILP T ms | S1 ms | MILP / S1 | signature | label | compute | merge | NCCL | CE | wait comm | "
          "wait devices | launches | weights GiB | peak GiB |\n|" + "---|" * 15)
    for k, r in enumerate(rows, 1):
        if r["s1"] is None:
            print(f"| - | {r['milp'] * 1e3:.3f} | n/a | | {r['signature']} | {r['label']} | {r['error'][:80]} |")
            continue
        b = r["breakdown"]
        flag = " (> 1)" if r["milp"] > r["s1"] else ""
        print(f"| {k} | {r['milp'] * 1e3:.3f} | {r['s1'] * 1e3:.3f} | {r['milp'] / r['s1']:.3f}{flag} | "
              f"{r['signature']} | {r['label']}{' [start: ' + ', '.join(r['starts']) + ']' if r['starts'] else ''} | "
              + " | ".join(f"{b[x] * 1e3:.3f}" for x in ("compute", "merge", "nccl", "ce", "wait_comm", "wait_devices"))
              + f" | {b['kernels']} | {r['weight_bytes'] / 2**30:.3f} | {r['peak_bytes'] / 2**30:.2f} |")
    print(f"\nS1 winner (pool {win['pool_index']}, MILP {win['milp'] * 1e3:.3f} ms, S1 {win['s1'] * 1e3:.3f} ms, "
          f"{win['label']}); params {win['program']['params']}; choice {win['program']['choice']}")
    for f in win["program"]["families"]:
        digits = [(d["axis"], d["n"], d["role"], tuple(d["shift"]), d["zigzag"]) for d in f["digits"]]
        print(f"  {f['op']}: {digits} merge {f['merge']} kernel {f['kernel']} routes {f['routes']}")
    print(f"\nattention pieces priced by the roofline (Blocks.fallback, the S1 re-rank): {res['roofline_pieces']}")
    if res["roofline_pieces"]:
        sys.exit(1)


def spearman(a, b):
    """Spearman's rank correlation (average ranks on ties), None when a side is constant"""
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        out, k = [0.0] * len(v), 0
        while k < len(order):
            j = k
            while j + 1 < len(order) and v[order[j + 1]] == v[order[k]]:
                j += 1
            for i in order[k:j + 1]:
                out[i] = (k + j) / 2 + 1
            k = j + 1
        return out
    ra, rb = ranks(a), ranks(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    va, vb = sum((x - ma) ** 2 for x in ra), sum((y - mb) ** 2 for y in rb)
    return cov / (va * vb) ** 0.5 if va and vb else None


def _attr(M, name):
    try:
        return getattr(M, name)
    except Exception:                       # an attribute this Gurobi version does not have
        return None


def merge_starts(cs, fs, build, best):
    """every mapped start of BUILD (d2_build.py's JSON: its fixed-solve MILP T per program and the start's x, f, mat,
    z) assembled as the MILP would (milp.assemble), lowered and added to best (signature -> dict) -- a signature the
    pool has keeps the lower MILP T and lists the start, so every start is re-ranked with the pool (D14)"""
    data = json.load(open(build))
    milp = {r["program"]: r.get("milp") for r in data["rows"]}
    for name, st in data["starts"].items():
        if milp.get(name) is None:
            continue
        prog = assemble(fs, st["x"], [tuple(e) for e in st["f"]], st["mat"], st["z"])
        plan = lower(cs, MESH, prog)
        sig = signature(cs, plan)
        b = best.setdefault(sig, dict(T=milp[name], k=None, prog=prog, plan=plan, starts=[]))
        b["starts"].append(name)
        if milp[name] < b["T"]:
            b.update(T=milp[name], k=None, prog=prog, plan=plan)


def _t4(t4):
    return f"ok={t4['ok']} error={t4['error']}" if t4["applicable"] else f"not applicable ({t4['reason']})"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("pickle")
    ap.add_argument("starts", help="d2_build.py's JSON, or none")
    ap.add_argument("out_dir")
    ap.add_argument("limit", type=float)
    add_target_args(ap)
    args = ap.parse_args()
    main(args.pickle, args.starts, args.out_dir, args.limit, *target(args))
