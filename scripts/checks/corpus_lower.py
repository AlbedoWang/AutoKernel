"""PLAN_redesign §6 P1 gate: lower every saved plan of the corpus (plans/h100x8/**.json) the legacy way (re-derived from
the decisions) with the code tree on PYTHONPATH, and write one JSON line per plan: status and the lowered program.

    PYTHONPATH=<tree> python corpus_lower.py --plans <dir> --out <file.jsonl> [--jobs N]

Run it once with the checkpoint tree and once with HEAD; corpus_compare.py diffs the two files."""
import argparse
import glob
import json
import multiprocessing as mp
import os
import signal
import traceback


def one(pf):
    signal.alarm(600)
    try:
        from autokernel.runtime.lower import lower
        from autokernel.search import export
        from autokernel.workloads.registry import workload
        d = json.load(open(pf))
        if "workload" not in d:
            return dict(plan=pf, status="not_a_plan")
        g, _ = workload(d["workload"])
        asg = export.plan_from_json(d)
        asg.kernels = d.get("kernels", [])
        if getattr(asg, "graph", None) is None:
            try:
                from autokernel.mesh.schedule import apply_recompute
            except ImportError:
                apply_recompute = None
            if apply_recompute is not None:
                g, asg = apply_recompute(g, asg)
        plan = lower(g, asg, pred_us=d.get("pred_us", 0.0), pred_peak=d.get("pred_peak_bytes", 0.0),
                     meta=dict(workload=d["workload"]))
        return dict(plan=pf, status="ok", program=plan.to_json())
    except BaseException as e:      # noqa: BLE001 (the record is the point)
        tb = traceback.extract_tb(e.__traceback__)
        where = f"{os.path.basename(tb[-1].filename)}:{tb[-1].lineno}" if tb else ""
        return dict(plan=pf, status="error", error=f"{type(e).__name__}: {str(e)[:300]}", where=where)
    finally:
        signal.alarm(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plans", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=16)
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.plans, "**", "*.json"), recursive=True))
    root = os.path.abspath(a.plans)
    with mp.get_context("fork").Pool(a.jobs, maxtasksperchild=8) as pool, open(a.out, "w") as f:
        for i, r in enumerate(pool.imap_unordered(one, files)):
            r["plan"] = os.path.relpath(os.path.abspath(r["plan"]), root)
            f.write(json.dumps(r, sort_keys=True, default=str) + "\n")
            f.flush()
            if i % 50 == 0:
                print(i, len(files), flush=True)


if __name__ == "__main__":
    main()
