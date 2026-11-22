"""GPU acceptance of the mechanisms (PLAN_next M3 5.4, M4.1, M4.2, M5.1, M5.2, M6.3).  Every fixture plan of
tools/mech_plans.py (tests/fixtures/plans/mech, one mechanism each: multicast one-shot / two-shot, Lamport, remote
read, generated stream / push, library step programs, the lse fold in the consumer, ring attention, the attention
variants, the FlashInfer MLA leaf, a model with embedding / lm_head / loss ends) runs through the executor
(autokernel/tools/run.py): G5 -- every task's output against the fp32 single-GPU reference --, the CUDA-graph timing,
and G3 -- N delay-injected replays without a timed-out spin, reproducing the outputs.  The step-program fixtures
run a second time with AK_STEP_EXEC=1 (runtime/step_exec.py) and their times are listed next to the default
executor's (PLAN_next 5.4 item 4: a slowdown above 10 % is reported, not tuned).
usage (on the 8-GPU machine, from ak/):  python -m tests.gpu.test_mechanisms [--soak 200] [--only a,b] [--out mech.jsonl]
Exit status 0 iff every plan passes G5 and G3 in every executor."""
import argparse
import json
import os
import subprocess
import sys

FIX = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "fixtures", "plans", "mech")


def run(plans, out, soak, env_extra, nproc, timeout):
    env = dict(os.environ, PYTHONHASHSEED="0", **env_extra)
    env.setdefault("AK_MACHINE", "h100x8")
    torchrun = os.environ.get("TORCHRUN", "torchrun")
    status = {}
    for p in plans:                      # one launch per plan: a hang or crash costs that plan only
        cmd = [torchrun, f"--nproc_per_node={nproc}", "-m", "autokernel.tools.run", "--plan", p, "--out", out] + \
            (["--soak", str(soak)] if soak else [])
        try:
            r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout)
            status[os.path.basename(p)] = None if r.returncode == 0 else f"rc {r.returncode}: {r.stderr[-300:]}"
        except subprocess.TimeoutExpired:
            status[os.path.basename(p)] = f"TIMEOUT after {timeout} s"
    return status


def records(path):
    out = {}
    if os.path.exists(path):
        for ln in open(path):
            if ln.startswith("{"):
                r = json.loads(ln)
                out[r["tag"].split(" plan:")[-1]] = r
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--soak", type=int, default=200)
    ap.add_argument("--only", default="")
    ap.add_argument("--nproc", type=int, default=8)
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--out", default="mech.jsonl")
    ap.add_argument("--fixtures", default=FIX, help="a fixture directory of tools/mech_plans.py (e.g. a 2-GPU set made with "
                    "AK_MACHINE=h200x2 --mesh 2, run with --nproc 2 and the same AK_MACHINE)")
    args = ap.parse_args()
    FIX_ = args.fixtures
    index = json.load(open(os.path.join(FIX_, "index.json")))
    names = [n for n, e in index.items() if e["ok"] and (not args.only or n in args.only.split(","))]
    skipped = [n for n, e in index.items() if not e["ok"]]
    plans = [os.path.join(FIX_, index[n]["plan"]) for n in names]
    base, stepx = args.out, os.path.splitext(args.out)[0] + "_stepexec.jsonl"
    st0 = run(plans, base, args.soak, {}, args.nproc, args.timeout)
    progs = [os.path.join(FIX_, index[n]["plan"]) for n in names if index[n]["step_program"]]
    st1 = run(progs, stepx, args.soak, {"AK_STEP_EXEC": "1"}, args.nproc, args.timeout)
    r0, r1 = records(base), records(stepx)
    bad = 0
    print(f"{'fixture':22s} {'executor':9s} {'status':10s} {'check_rel':>10s} {'G3':>5s} {'ms':>9s}")
    for n in names:
        f = index[n]["plan"]
        for ex, rs, st in (("default", r0, st0), ("step_exec", r1, st1)):
            if ex == "step_exec" and not index[n]["step_program"]:
                continue
            r = rs.get(f)
            if r is None:
                bad += 1
                print(f"{n:22s} {ex:9s} NO RECORD  {st.get(f) or ''}")
                continue
            ok = r.get("status") == "OK" and (not args.soak or r.get("soak_ok"))
            bad += not ok
            print(f"{n:22s} {ex:9s} {r.get('status', '?')[:10]:10s} {r.get('check_rel', float('nan')):10.2e} "
                  f"{str(r.get('soak_ok', '-'))[:5]:>5s} {r.get('ms', float('nan')):9.4f}")
        if index[n]["step_program"] and f in r0 and f in r1 and r0[f].get("ms") and r1[f].get("ms"):
            ratio = r1[f]["ms"] / r0[f]["ms"]
            if ratio > 1.10:
                print(f"{'':22s} step_exec / default = {ratio:.3f}  (> 1.10: list it, decide whether it is an implementation defect)")
    if skipped:
        print("fixtures without their mechanism on this solve (not run):", skipped)
    print("FAIL" if bad else "PASS", f"({bad} failing of {len(names)} fixtures + {len(progs)} step-exec reruns)")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
