"""Evaluation driver: every suite workload solved in every mode, the plans run through the executor (correctness check
+ CUDA-graph time) on the GPU machine, and the result tables.

  workloads  workloads/suite.py
  modes      full       the whole space: meshes of <= 2 dims (--mesh auto), mesh-level serial loops, every realization,
                        generated kernels incl. the general generator, convex windows, rewrites, persistent programs
             base       the base space on the 1-D mesh (no serial loops, no general generator, consecutive windows)
             two_stage_lib      stage 1 = an Alpa / AutoParallel-style planner (library collectives, async issue),
                                stage 2 everything else under the fixed tilings and residency
             two_stage_overlap  stage 1 = every parallelization decision a library-kernel planner can price (also
                                streamed / pushed chunked library GEMMs, ring / streamed serial ops), stage 2 as above
             abl_*      one switch off (on ABLATION_SET): mesh1d, serial, reals, gen (library kernels only), general,
                        programs, fusion, rewrites
usage (from the repository root):
  AK_MACHINE=h100x8 python -m autokernel.tools.evaluate --phase solve [--modes full,base] [--only w1_L1_M32768_fwd,...] [--jobs 8]
  python -m autokernel.tools.evaluate --phase batch > batch.sh      (GPU machine: every plan through tools/run.py)
  python -m autokernel.tools.evaluate --phase table --results <dir of the run records>"""
import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("AK_MACHINE", "h100x8")
from autokernel import paths  # noqa: E402
from autokernel.workloads.suite import ABLATION_SET, MODELS, WORKLOADS  # noqa: E402

PLANS = os.path.join(paths.ROOT, "plans", "h100x8", "eval")
PRICES = paths.prices("h100x8")
FULL = ["--space", "full", "--gen", "exec", "--windows", "convex", "--programs", "--mesh", "auto"]
MODES = {
    "full": FULL,
    "base": ["--space", "base", "--gen", "exec", "--mesh", "8"],
    "two_stage_lib": FULL + ["--decoupled", "--stage1", "lib"],
    "two_stage_overlap": FULL + ["--decoupled", "--stage1", "overlap"],
    "abl_mesh1d": [a if a != "auto" else "8" for a in FULL],
    "abl_serial": FULL + ["--off", "serial"],
    "abl_reals": FULL + ["--off", "reals"],
    "abl_gen": [a if a != "exec" else "none" for a in FULL],
    "abl_general": FULL + ["--off", "general"],
    "abl_programs": [a for a in FULL if a != "--programs"],
    "abl_fusion": FULL + ["--off", "fusion"],
    "abl_rewrites": FULL + ["--off", "rewrites"],
}


def plan_path(mode, name):
    return os.path.join(PLANS, mode, f"{name}.json")


def solve_cmd(mode, name, out, prices=PRICES, python=sys.executable):
    """the solve command of one (mode, workload): tools/solve.py with the mode's arguments (a whole model:
    tools/solve_model.py, one mesh, 1/N parameter memory); also tools/solve_many.py's, so that the measurement loop
    re-solves an eval plan exactly as it was solved"""
    margs = list(MODES[mode])
    if name.startswith("mirage_"):                      # one-GPU benchmarks: the 1-device mesh
        i = margs.index("--mesh")
        margs[i + 1] = "1"
    if name in MODELS:                                  # a whole model: layer by layer (tools/solve_model.py, one mesh)
        if "--mesh" in margs and margs[margs.index("--mesh") + 1] == "auto":
            margs[margs.index("--mesh") + 1] = "8"
        return [python, "-W", "ignore", "-m", "autokernel.tools.solve_model"] + MODELS[name] + margs + \
            ["--prices", prices, "--out", out, "--param_shard"]
    return [python, "-W", "ignore", "-m", "autokernel.tools.solve"] + WORKLOADS[name] + margs + ["--prices", prices, "--out", out]


def solve_one(mode, name):
    out = plan_path(mode, name)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    cmd = solve_cmd(mode, name, out)
    env = dict(os.environ, PYTHONHASHSEED="0")
    from autokernel.tools.loop import leaf_store
    if os.path.exists(leaf_store(PRICES)):              # the measurement loop's library-leaf times (price/leaf.measured)
        env["AK_LEAF_EXTRA"] = leaf_store(PRICES)
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=paths.ROOT, env=env)
    lines = r.stdout.splitlines()
    pred = next((ln for ln in reversed(lines) if ln.startswith(("pred", "best mesh", "chosen alternative"))), r.stderr[-300:])
    return mode, name, pred.strip()[:160], os.path.exists(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["solve", "batch", "table"])
    ap.add_argument("--modes", default="")
    ap.add_argument("--only", default="")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--results", default=os.path.join(paths.ROOT, "results", "h100x8", "eval"))
    ap.add_argument("--prefix", default="eval", help="run-record files <results>/<prefix>_<mode>.jsonl")
    args = ap.parse_args()
    modes = args.modes.split(",") if args.modes else list(MODES)
    jobs = []
    for m in modes:
        names = ABLATION_SET if m.startswith(("abl_", "two_stage")) else list(WORKLOADS) + list(MODELS)
        if args.only:
            names = [n for n in names if n in args.only.split(",")]
        jobs += [(m, n) for n in names]
    if args.phase == "solve":
        jobs = [(m, n) for m, n in jobs if not os.path.exists(plan_path(m, n))]
        with ThreadPoolExecutor(args.jobs) as ex:
            for mode, name, pred, ok in ex.map(lambda j: solve_one(*j), jobs):
                print(f"{mode:13s} {name:22s} {'OK  ' if ok else 'FAIL'} {pred}", flush=True)
    elif args.phase == "batch":
        pf = args.prefix
        print("#!/bin/bash\n# every solved plan through the executor (correctness check + CUDA-graph time)\nunset LD_LIBRARY_PATH\n"
              "export AK_MACHINE=h100x8 AK_CUTLASS=$HOME/cutlass/include PYTHONHASHSEED=0\ncd $HOME/ak")
        for m, n in jobs:
            p = os.path.relpath(plan_path(m, n), paths.ROOT)
            print(f'[ -f {p} ] && {{ echo "== {m} {n} $(date +%T)" >> ~/{pf}.log; timeout 2400 scripts/run_plans.sh ~/{pf}_{m}.jsonl '
                  f'$(pwd)/{p} >> ~/{pf}.log 2>&1; echo "rc $?" >> ~/{pf}.log; }}')
        # ideal-overlap lower bounds of the full plans: per-rank compute vs communication kernel time (profile_plan.py)
        for m, n in jobs:
            if m != "full":
                continue
            p = os.path.relpath(plan_path(m, n), paths.ROOT)
            print(f'[ -f {p} ] && {{ echo "== bound {n} $(date +%T)" >> ~/{pf}.log; timeout 1800 $HOME/ak_env/bin/torchrun '
                  f'--nproc_per_node=8 -m autokernel.tools.profile_plan --plan $(pwd)/{p} --graph --bound_out ~/{pf}_bounds.jsonl '
                  f'> /dev/null 2>&1; echo "rc $?" >> ~/{pf}.log; }}')
        print(f'echo "BATCH DONE" >> ~/{pf}.log')
    else:
        table(args.results, modes, args.prefix)


def _rows(path):
    out = {}
    if os.path.exists(path):
        for ln in open(path):
            if ln.startswith("{"):
                r = json.loads(ln)
                out[_plan_of_tag(r["tag"])] = r
    return out


def _plan_of_tag(tag):
    """plan name of a run record's tag '<workload tag> plan:<file>' (or the second key, which older records use)"""
    for k in (" plan:", " v5:"):
        if k in tag:
            return tag.split(k)[-1].replace(".json", "")
    return tag


def table(res, modes, prefix="eval"):
    """markdown: per workload the measured ms (and pred) per mode; ablation slowdowns vs full; joint vs two-stage;
    predicted-order agreement among the modes of each workload"""
    meas = {m: _rows(os.path.join(res, f"{prefix}_{m}.jsonl")) for m in modes}
    names = list(WORKLOADS)
    print("| workload | " + " | ".join(modes) + " |")
    print("|---|" + "---|" * len(modes))
    agree = total = 0
    for n in names:
        cells, pts = [], []
        for m in modes:
            r = meas[m].get(n)
            if r is None:
                cells.append("")
                continue
            ok = r.get("status") == "OK"
            cells.append(f"{r.get('ms', 0):.3f} ({r['pred_us'] / 1e3:.3f})" + ("" if ok else f" {r.get('status', '')[:12]}"))
            if ok:
                pts.append((r["pred_us"], r["ms"]))
        if any(cells):
            print(f"| {n} | " + " | ".join(cells) + " |")
        for (p1, t1), (p2, t2) in ((a, b) for i, a in enumerate(pts) for b in pts[i + 1:]):
            if p1 != p2:
                total += 1
                agree += (p1 < p2) == (t1 < t2)
    print(f"\npredicted order agrees with measured order on {agree}/{total} plan pairs (same workload, different modes)")
    # external baselines (same machine and round: <prefix>_bl.jsonl from the external harnesses)
    bl = _baselines(os.path.join(res, f"{prefix}_bl.jsonl"))
    if bl and "full" in meas:
        print("\n| workload | full ms | best external | its ms | external / full |")
        print("|---|---|---|---|---|")
        for n in names:
            r = meas["full"].get(n)
            if n in bl and r and r.get("status") == "OK":
                impl, ms = min(bl[n].items(), key=lambda kv: kv[1])
                print(f"| {n} | {r['ms']:.3f} | {impl} | {ms:.3f} | {ms / r['ms']:.2f} |")
    mirage_table(res, meas, prefix)
    # achieved / ideal-overlap bound (full plans; bound_plan.py: max(compute-only, comm-only) CUDA-graph time)
    bpath = os.path.join(res, f"{prefix}_bounds.jsonl")
    if os.path.exists(bpath):
        print("\n| workload | full ms | compute-only ms | comm-only ms | bound ms | achieved / bound |")
        print("|---|---|---|---|---|---|")
        last = {}                                      # a plan measured twice (restarted pass): the later row
        for ln in open(bpath):
            if ln.startswith("{"):
                b = json.loads(ln)
                last[b["plan"].replace(".json", "")] = b
        for n in [w for w in WORKLOADS if w in last] + sorted(set(last) - set(WORKLOADS)):
            b = last[n]
            print(f"| {n} | {b['full_ms']:.3f} | {b['compute_ms']:.3f} | {b['comm_ms']:.3f} | {b['bound_ms']:.3f} | "
                  f"{b['full_ms'] / max(b['bound_ms'], 1e-9):.2f} |")

MIRAGE_CASES = {"rmsnorm_bs1": "mirage_rmsnorm", "gated_mlp": "mirage_gated_mlp", "lora": "mirage_lora", "gqa_bs1": "mirage_gqa",
                "qknorm_gqa_bs1": "mirage_qknorm_gqa", "ntrans_bs1": "mirage_ntrans"}


def mirage_table(res, meas, prefix="eval"):
    """our plans for Mirage's 6 benchmarks vs Mirage's best muGraph (searched from scratch on the same machine;
    CUDA-graph replay time when Mirage's runtime is capturable, else eager CUDA-event time)"""
    path = os.path.join(res, f"{prefix}_mirage_bl.jsonl")
    if not os.path.exists(path):
        return
    bl = {}
    for ln in open(path):
        if ln.startswith("{"):
            r = json.loads(ln)
            bl[r["case"]] = r
    # Mirage's runtime launches outside the capturing stream: its "graph" time (1.6-1.8 us, below the weights' HBM read
    # time) captured nothing, so the eager CUDA-event time (host launch included) is the Mirage number
    print("\n| benchmark | full ms | base-space ms | Mirage best muGraph ms (eager) | Mirage rel err | search s | Mirage / full |")
    print("|---|---|---|---|---|---|---|")
    for case, n in MIRAGE_CASES.items():
        f, v, b = meas.get("full", {}).get(n), meas.get("base", {}).get(n), bl.get(case, {})
        fm = f["ms"] if f and f.get("status") == "OK" else None
        vm = v["ms"] if v and v.get("status") == "OK" else None
        em = b.get("mirage_ms")
        bad = b.get("err") is not None and b["err"] > 5e-2
        note = (" (wrong result)" if bad else "") if em is not None else " " + (b.get("error") or b.get("run_error") or "not run")[:40]
        fmt = lambda x: f"{x:.4f}" if x is not None else "-"  # noqa: E731
        ratio = f"{em / fm:.2f}" if em is not None and fm and not bad else "-"
        print(f"| {n} | {fmt(fm)} | {fmt(vm)} | {fmt(em)}{note} | {b.get('err', float('nan')):.1e} | "
              f"{b.get('search_s', float('nan')):.0f} | {ratio} |")


def _bl_name(r):
    """suite workload name of a baseline row"""
    c, sh = r.get("case"), r.get("shape") or {}
    if c == "C1":
        return f"c1_M{sh['M']}_N{sh['N']}"
    if c == "C2":
        return f"c2_M{sh['M']}_K{sh['K']}"
    if c == "C3":
        return f"c3_M{sh['M']}"
    if c == "C4":
        return f"c4_B{sh['B']}_N{sh['N']}"
    if c == "C5":
        return f"c5_S{sh['S']}"
    if c == "C6":
        return f"c6_M{sh['M']}_V{sh['V']}"
    if c == "C7":
        return f"c7_M{sh['M']}_N{sh['N']}"
    if c == "W4":
        return f"w4_B{sh['B']}_N{sh['N']}"
    if c == "W2F":
        return "w2_M131072_fwd"
    if c == "W1fwd":
        return "w1_L1_M32768_fwd"
    tag = r.get("tag", "")
    if tag.startswith("W1 L1 M32768 megatron/fwd"):
        return "w1_L1_M32768_fwd"
    if tag.startswith("W1 L1 M32768 megatron"):
        return "w1_L1_M32768_step"
    if tag.startswith("W1 L4 M32768 megatron"):
        return "w1_L4_M32768_step"
    if tag.startswith("W3") and "/fwd" in tag:
        return "w3_M16384_fwd"
    if tag.startswith("W3"):
        return "w3_M16384_step"
    return None


def _baselines(path):
    """{workload: {impl: ms}} of the valid baseline rows (no error, status OK where given)"""
    out = {}
    if not os.path.exists(path):
        return out
    for ln in open(path):
        if not ln.startswith("{"):
            continue
        r = json.loads(ln)
        if r.get("error") or not r.get("ms") or r.get("status", "OK") != "OK":
            continue
        n = _bl_name(r)
        if n is None:
            continue
        impl = r.get("impl") or r.get("tag", "").split()[-1]
        out.setdefault(n, {})
        out[n][impl] = min(r["ms"], out[n].get(impl, float("inf")))
    return out


if __name__ == "__main__":
    main()
