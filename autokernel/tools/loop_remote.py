"""The measurement loop (tools/loop.py) split across machines: the solver runs here (the Gurobi license is local) or on
--solve_hosts (CPU servers with their own license: tools/solve_many.py there), the measurements on the GPU box over ssh.
Per round:
  1. status: every workload's current plan -> its unmeasured items (kernels, library leaves, step programs);
  2. a greedy cover: the fewest plans whose unmeasured items cover every unmeasured key (a key measured once serves
     every plan: names-free keys);
  3. the box: rsync those plans, run tools/measure_tasks.py on each (8 GPUs, one at a time), rsync the rows back;
  4. ingest the rows into the price stores (tools/loop.py ingest);
  5. re-solve every workload that had an unmeasured item (the suite's arguments), in parallel: locally, or split over
     --solve_hosts "h200:8,pro6000:14" (host:jobs; the repo is rsynced to --solve_root at the start, the two stores the
     solver reads -- the price store and the loop's leaf store -- every round; one ssh per host to launch, one per host
     per poll, so a gateway in front of the hosts sees few connections);
until no plan has an unmeasured item or --rounds is reached.  Everything of a round lives in <work>/r<k>/.
The box's GPUs are shared with other jobs of this project: every remote run holds `flock ~/.gpu.lock` (other scripts
take the same lock), so a measurement never overlaps another GPU job.  --start k resumes at round k from --plans
(e.g. <work>/r<k>/solved after an interrupted loop).
usage: python -m autokernel.tools.loop_remote --host ubuntu@IP --key ~/.ssh/ak-h100 --plans DIR --work DIR
           [--names a,b] [--rounds 4] [--start 0] [--jobs 7] [--prices store.jsonl]
           [--solve_hosts h200:8,pro6000:14 --solve_root aksolve/ak --solve_python ak_solve_env/bin/python]
           [--modes full,base,two_stage_lib,...  (--plans: the eval plan dir <mode>/<workload>.json)]"""
import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

FULL = ["--space", "full", "--gen", "exec", "--windows", "convex", "--programs", "--mesh", "auto", "--time_limit", "120"]
REMOTE_ENV = ("unset LD_LIBRARY_PATH; export AK_MACHINE=h100x8 AK_CUTLASS=$HOME/cutlass/include PYTHONHASHSEED=0 "
              "PATH=$HOME/ak_env/bin:$PATH; cd ~/ak")


def cover(todo):
    """todo: {name: set(item keys)} -> the names of a greedy set cover of all keys"""
    left = set().union(*todo.values()) if todo else set()
    pick = []
    while left:
        n = max(todo, key=lambda x: len(todo[x] & left))
        if not todo[n] & left:
            break
        pick.append(n)
        left -= todo[n]
    return pick


def _retry(cmd, tries=4):
    """ssh / rsync to a solve host: a gateway in front of the hosts resets connections now and then -- retry"""
    for i in range(tries):
        if subprocess.run(cmd).returncode == 0:
            return
        time.sleep(30)
    raise RuntimeError(f"failed {tries}x: {' '.join(cmd)[:200]}")


def solve_remote(hosts, names, nxt, prices, rdir, args):
    """re-solve `names` on the solve hosts (weighted by their job counts) into the local directory nxt"""
    from autokernel.tools.loop import leaf_store
    part = {h: [] for h, _ in hosts}
    jobs = dict(hosts)
    for n in names:
        h = min(part, key=lambda h: (len(part[h]) + 1) / jobs[h])
        part[h].append(n)
    part = {h: ns for h, ns in part.items() if ns}
    for h, ns in part.items():
        _retry(["ssh", h, f"mkdir -p ~/{rdir}/stores ~/{rdir}/solved; rm -f ~/{rdir}/solved/DONE"])
        stores = [prices] + ([leaf_store(prices)] if os.path.exists(leaf_store(prices)) else [])
        _retry(["rsync", "-az"] + stores + [f"{h}:{rdir}/stores/"])
        leaf = f"--leaf ~/{rdir}/stores/{os.path.basename(leaf_store(prices))}" if len(stores) > 1 else ""
        cmd = (f"cd ~/{args.solve_root} && ( nohup ~/{args.solve_python} -m autokernel.tools.solve_many --names {','.join(ns)} "
               f"--out ~/{rdir}/solved --prices ~/{rdir}/stores/{os.path.basename(prices)} {leaf} --jobs {jobs[h]} "
               f"> ~/{rdir}/solve_many.log 2>&1 & )")
        _retry(["ssh", h, cmd])
        print(f"  solving on {h}: {ns}", flush=True)
    left = set(part)
    while left:
        time.sleep(120)
        for h in sorted(left):
            r = subprocess.run(["ssh", "-o", "ConnectTimeout=30", h, f"cat ~/{rdir}/solved/DONE 2>/dev/null"],
                               capture_output=True, text=True)        # (a failed poll -- gateway reset -- just waits)
            if r.returncode == 0 and r.stdout.strip():
                print(f"  {h}: " + " ".join(r.stdout.split()), flush=True)
                left.discard(h)
    for h in part:
        _retry(["rsync", "-az", f"{h}:{rdir}/solved/", nxt + "/"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", required=True)
    ap.add_argument("--key", default=os.path.expanduser("~/.ssh/ak-h100"))
    ap.add_argument("--plans", required=True, help="directory of the round-0 plans <name>.json (tools/solve.py outputs)")
    ap.add_argument("--work", required=True)
    ap.add_argument("--names", default="", help="workloads (suite names); default: every <name>.json in --plans")
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--start", type=int, default=0, help="first round number (resume from --plans)")
    ap.add_argument("--jobs", type=int, default=7)
    ap.add_argument("--timeout", type=int, default=2400, help="seconds per remote measurement")
    ap.add_argument("--prices", default="")
    ap.add_argument("--solve_hosts", default="", help="host:jobs,... -- re-solve there instead of locally")
    ap.add_argument("--solve_root", default="aksolve/ak", help="the repo on the solve hosts (relative to $HOME)")
    ap.add_argument("--solve_python", default="ak_solve_env/bin/python", help="python on the solve hosts (relative to $HOME)")
    ap.add_argument("--modes", default="", help="eval modes (tools/evaluate.py MODES): --plans holds <mode>/<workload>.json; "
                    "plan ids <mode>__<workload>, re-solved with the mode's arguments (evaluate.solve_cmd)")
    args = ap.parse_args()
    from autokernel.paths import prices as store_of
    from autokernel.tools.loop import ingest, leaf_store, unmeasured
    from autokernel.workloads.suite import MODELS, WORKLOADS
    prices = os.path.abspath(args.prices or store_of("h100x8"))
    os.environ["AK_LEAF_EXTRA"] = leaf_store(prices)
    ssh = ["ssh", "-i", args.key, "-o", "ServerAliveInterval=30", args.host]
    rsync_e = f"ssh -i {args.key}"
    if args.modes:                         # eval plans: one id per (mode, workload); a measured key serves every mode
        cur = {f"{m}__{f[:-5]}": os.path.join(args.plans, m, f) for m in args.modes.split(",")
               if os.path.isdir(os.path.join(args.plans, m)) for f in sorted(os.listdir(os.path.join(args.plans, m)))
               if f.endswith(".json") and f[:-5] in WORKLOADS and (not args.names or f[:-5] in args.names.split(","))}
    else:
        names = args.names.split(",") if args.names else sorted(f[:-5] for f in os.listdir(args.plans)
                                                                 if f.endswith(".json") and not f.startswith("_")
                                                                 and f[:-5] in WORKLOADS)
        cur = {n: os.path.join(args.plans, f"{n}.json") for n in names}
    logp = os.path.join(args.work, "loop_log.json")
    log = [r for r in json.load(open(logp)) if r["round"] < args.start] if args.start and os.path.exists(logp) else []
    shosts = [(h, int(j)) for h, j in (x.rsplit(":", 1) for x in args.solve_hosts.split(","))] if args.solve_hosts else []
    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    for h, _ in shosts:
        _retry(["ssh", h, f"mkdir -p ~/{args.solve_root}"])
        _retry(["rsync", "-az", "--exclude", ".git", "--exclude", "__pycache__", "--exclude", "results",
                repo + "/", f"{h}:{args.solve_root}/"])
    for rnd in range(args.start, args.rounds + 1):
        rd = os.path.join(args.work, f"r{rnd}")
        os.makedirs(os.path.join(rd, "plans"), exist_ok=True)
        todo = {}
        for n, p in cur.items():
            if os.path.exists(p):
                todo[n] = {f"{it}|{k}" for it, k in unmeasured(json.load(open(p)), prices)}
        todo = {n: s for n, s in todo.items() if s}
        keys = set().union(*todo.values()) if todo else set()
        print(f"round {rnd}: {len(todo)} of {len(cur)} plans with unmeasured items, {len(keys)} keys", flush=True)
        log.append(dict(round=rnd, plans_unmeasured=len(todo), keys=len(keys),
                        pred_us={n: json.load(open(p)).get("pred_us") for n, p in cur.items() if os.path.exists(p)}))
        json.dump(log, open(os.path.join(args.work, "loop_log.json"), "w"), indent=1)
        if not todo or rnd == args.rounds:
            break
        pick = cover(todo)
        print(f"  measuring {len(pick)} plans: {pick}", flush=True)
        for n in pick:
            subprocess.run(["cp", cur[n], os.path.join(rd, "plans", f"{n}.json")], check=True)
        remote = f"~/loop/{os.path.basename(os.path.abspath(args.work))}/r{rnd}"     # (two loops share the box)
        subprocess.run(ssh + [f"mkdir -p {remote}/meas; rm -f {remote}/done.txt"], check=True)
        subprocess.run(["rsync", "-az", "-e", rsync_e, os.path.join(rd, "plans") + "/", f"{args.host}:{remote}/plans/"], check=True)
        body = "; ".join(f"timeout {args.timeout} torchrun --nproc_per_node=8 -m autokernel.tools.measure_tasks "
                         f"--plan {remote}/plans/{n}.json --out {remote}/meas/{n}.jsonl > {remote}/meas/{n}.log 2>&1; "
                         f"echo \"{n} rc $?\" >> {remote}/done.txt" for n in pick)
        script = f"{REMOTE_ENV}; {body}; echo ROUND_DONE >> {remote}/done.txt"
        subprocess.run(ssh + [f"cat > {remote}/run.sh << 'EOF'\n{script}\nEOF\n"
                              f"( flock $HOME/.gpu.lock bash {remote}/run.sh > /dev/null 2>&1 & )"], check=True)
        while True:
            time.sleep(60)
            r = subprocess.run(ssh + [f"cat {remote}/done.txt 2>/dev/null"], capture_output=True, text=True)
            if "ROUND_DONE" in r.stdout:
                print("  box:", " ".join(ln for ln in r.stdout.split("\n") if " rc " in ln), flush=True)
                break
        subprocess.run(["rsync", "-az", "-e", rsync_e, f"{args.host}:{remote}/meas/", os.path.join(rd, "meas") + "/"], check=True)
        tot = dict(kernel=0, leaf=0, program=0)
        for n in pick:
            m = os.path.join(rd, "meas", f"{n}.jsonl")
            if os.path.exists(m):
                for k, v in ingest(m, prices).items():
                    tot[k] += v
        print(f"  ingested {tot}", flush=True)
        log[-1].update(measured_plans=pick, ingested=tot)
        nxt = os.path.join(args.work, f"r{rnd + 1}", "solved")
        os.makedirs(nxt, exist_ok=True)

        names_rs = [n for n in sorted(todo) if n.split("__")[-1] not in MODELS]   # whole models: tools/solve_model.py (not here)
        if shosts:
            solve_remote(shosts, names_rs, nxt, prices, f"aksolve/loop/{os.path.basename(os.path.abspath(args.work))}/r{rnd + 1}",
                         args)
        else:
            def solve(n):
                out = os.path.join(nxt, f"{n}.json")
                if "__" in n:
                    from autokernel.tools.evaluate import solve_cmd
                    cmd = solve_cmd(*n.split("__", 1), out, prices=prices)
                else:
                    cmd = [sys.executable, "-W", "ignore", "-m", "autokernel.tools.solve"] + WORKLOADS[n] + FULL + ["--prices", prices, "--out", out]
                subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ, PYTHONHASHSEED="0", AK_MACHINE="h100x8"))
            with ThreadPoolExecutor(args.jobs) as ex:
                list(ex.map(solve, names_rs))
        for n in names_rs:
            out = os.path.join(nxt, f"{n}.json")
            if os.path.exists(out):
                cur[n] = out
            else:
                print(f"  re-solve failed: {n}", flush=True)
    json.dump(log, open(os.path.join(args.work, "loop_log.json"), "w"), indent=1)
    print("LOOP DONE", flush=True)


if __name__ == "__main__":
    main()
