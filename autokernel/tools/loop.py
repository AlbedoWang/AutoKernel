"""The measurement loop (PLAN_next M7): solve -> run -> measure every unmeasured price of the chosen plan -> re-solve,
until the chosen plan contains no unmeasured generated kernel, library leaf or step program.

Prices have two levels: kernels and library leaves (one kernel's time), and step programs (a serial op's whole loop:
fetches, steps, deliveries, barriers -- price/steps.py).  A measured row replaces the model's price for its key
(names-free: other layers and other plans reuse it); an underestimated candidate is chosen, measured, corrected and
loses the next solve -- no hand calibration.
  status  python -m autokernel.tools.loop status --plan p.json --prices store.jsonl
  ingest  python -m autokernel.tools.loop ingest --measured m.jsonl --prices store.jsonl
  run     python -m autokernel.tools.loop run --solve "<tools/solve arguments without --out/--prices>" --prices store.jsonl
          --out plans/x.json [--rounds 6] [--nproc 8]          (on the GPU machine)
Leaf measurements go to <prices dir>/leaf_measured_loop.jsonl, read by price/leaf.measured() through $AK_LEAF_EXTRA."""
import argparse
import json
import os
import shlex
import subprocess
import sys


def leaf_store(prices):
    return os.path.join(os.path.dirname(os.path.abspath(prices)), "leaf_measured_loop.jsonl")


def unmeasured(d, prices):
    """[(item, key)] of a plan's priced items without a measurement"""
    from autokernel.kernel.api import PriceStore
    from autokernel.price.leaf import MeasuredLeaves, leaf_key, measured
    from autokernel.search import export
    from autokernel.workloads.registry import workload
    st = PriceStore(prices)
    have = {r["key"] for r in st.rows if r.get("status", "OK") == "OK" and r.get("meas")}
    leaves = MeasuredLeaves(leaf_store(prices))
    g, _ = workload(d["workload"])
    asg = export.plan_from_json(d)
    out = []
    for k in d.get("kernels", []):
        if k.get("measure_key") and k["measure_key"] not in have:
            out.append(("kernel", k["measure_key"]))
    covered = {o for k in d.get("kernels", []) for o in k["ops"]} | set(asg.folded)
    host = (d.get("machine") or os.environ.get("AK_MACHINE", "h100x8")).split("x")[0]
    base = measured(host)
    for op in g.ops:
        if op.phase == "opt" or op.name in covered or op.name not in asg.tilings or asg.tilings[op.name].mesh_serial:
            continue
        key = leaf_key(g, op, asg.tilings[op.name])
        if key not in base.t and key not in leaves.t:
            out.append(("leaf", key))
    for op, sr in d.get("step_real", {}).items():
        if sr.get("prog_key") and sr["prog_key"] not in have:
            out.append(("program", sr["prog_key"]))
    return out


def ingest(measured_path, prices):
    from autokernel.kernel.api import PriceStore
    st = PriceStore(prices)
    n = dict(kernel=0, leaf=0, program=0)
    lf = open(leaf_store(prices), "a")
    for ln in open(measured_path):
        r = json.loads(ln)
        item = r.get("item")
        if not item or not r.get("key"):
            continue
        if item == "leaf":
            lf.write(json.dumps(dict(probe="leaf", key=r["key"], us=r["us"], source="tools/loop.py")) + "\n")
        else:
            st.record_measurement(r["key"], r.get("family") or item, (r.get("pred_us") or 0.0) * 1e-6, r["us"] * 1e-6,
                                  detail=dict(kind=item, task=r["task"]))
        n[item] += 1
    lf.close()
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["status", "ingest", "run"])
    ap.add_argument("--plan", default="")
    ap.add_argument("--measured", default="")
    ap.add_argument("--prices", required=True)
    ap.add_argument("--solve", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--nproc", type=int, default=8)
    args = ap.parse_args()
    os.environ["AK_LEAF_EXTRA"] = leaf_store(args.prices)
    if args.cmd == "status":
        todo = unmeasured(json.load(open(args.plan)), args.prices)
        for it, k in todo:
            print(it, k)
        print(f"{len(todo)} unmeasured")
        return
    if args.cmd == "ingest":
        print(ingest(args.measured, args.prices))
        return
    log = []
    for rnd in range(args.rounds):
        out = args.out.replace(".json", f"_r{rnd}.json")
        r = subprocess.run([sys.executable, "-W", "ignore", "-m", "autokernel.tools.solve"] + shlex.split(args.solve) +
                           ["--prices", args.prices, "--out", out], capture_output=True, text=True, env=dict(os.environ))
        if not os.path.exists(out):
            raise SystemExit(f"round {rnd}: solve failed\n{r.stderr[-2000:]}")
        d = json.load(open(out))
        todo = unmeasured(d, args.prices)
        log.append(dict(round=rnd, pred_us=d["pred_us"], unmeasured=len(todo)))
        print(f"round {rnd}: pred {d['pred_us']:.1f} us, {len(todo)} unmeasured", flush=True)
        if not todo:
            json.dump(dict(d, loop=log), open(args.out, "w"), indent=1, default=str)
            print(f"converged after {rnd} measurement rounds -> {args.out}")
            return
        m = out.replace(".json", "_measured.jsonl")
        subprocess.run(["torchrun", f"--nproc_per_node={args.nproc}", "-m", "autokernel.tools.measure_tasks", "--plan", out,
                        "--out", m], check=True, env=dict(os.environ))
        print("  ingested", ingest(m, args.prices), flush=True)
    raise SystemExit(f"not converged after {args.rounds} rounds: {log}")


if __name__ == "__main__":
    main()
