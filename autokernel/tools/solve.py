"""Solve a whole model, traced from its upstream code, over the whole search space (search/space.py) with Gurobi, and
export an executable plan JSON.  The graph is the model's whole decode step -- head, every layer, tail -- solved as one
problem with subgraph clustering (search/repeated.py).  The only inputs are the problem's own: the model, its batch,
the mesh (GPUs of a one-dimensional mesh), the per-GPU memory cap and the solver's time.
usage: python -m autokernel.tools.solve --model llama_decode --mesh 8 --out plan.json [--batch 8] [--time_limit S]
           [--mem_cap GB] [--threads N]"""
import argparse
import json
import os
import time

from autokernel.price import machine as PM
from autokernel.search import export, fusion
from autokernel.search.problem import describe
from autokernel.workloads.registry import MODELS, model_workload, workload


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=MODELS)
    ap.add_argument("--mesh", type=int, required=True, help="GPUs of the one-dimensional mesh")
    ap.add_argument("--batch", type=int, default=None, help="default: the model's deployment batch")
    ap.add_argument("--time_limit", type=float, default=3600.0, help="Gurobi time limit per solve, seconds")
    ap.add_argument("--mem_cap", type=float, default=None, help="per-GPU memory cap, GB (default: the machine's HBM)")
    ap.add_argument("--threads", type=int, default=0, help="Gurobi threads (0: Gurobi's default)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    # The plan's export deep-copies kernel graphs and step programs (search/export.rename_tensors), whose nesting grows
    # with the model: run the solve on a thread with a large stack and a matching recursion limit.
    import sys
    import threading
    sys.setrecursionlimit(1 << 20)
    threading.stack_size(1 << 30)
    failure = []

    def target():
        try:
            _solve(args)
        except BaseException as e:            # (re-raised on the main thread: SystemExit codes and tracebacks)
            failure.append(e)
    worker = threading.Thread(target=target, name="solve")
    worker.start()
    worker.join()
    if failure:
        raise failure[0]


def _solve(args):
    from autokernel.paths import MACHINE
    wd = model_workload(args.model, args.mesh, args.batch)
    g, kw = workload(wd)
    m, tab = PM.load(MACHINE)
    cap = args.mem_cap * 1e9 if args.mem_cap is not None else float(m.gpu.hbm_bytes)

    def build_solve(mem_cap):
        t0 = time.time()
        p, sol, rounds = fusion.search(g, m, tab, args.time_limit, args.threads, mem_cap=mem_cap, verbose=True, **kw)
        t1 = time.time()
        print(f"built {len(p.seq)} segments  {len(p.cands)} candidates  {len(p.xfers)} transfers  "
              f"{len(rounds)} fusion rounds  build and solve {t1 - t0:.1f}s"
              + ("  clustered" if p.repeated is not None else ""), flush=True)
        if sol is None:
            why = {"infeasible": "MILP infeasible",
                   "time_limit": f"no feasible solution within --time_limit {args.time_limit:g} s"}.get(
                getattr(p, "milp_status", ""), f"MILP {getattr(p, 'milp_status', 'without a solution')}")
            raise SystemExit(f"no feasible plan ({why})")
        return p, sol, t1 - t0, rounds

    # Memory: the uncapped problem first (its generated windows pruned against their library price, sound only
    # without a cap); its optimum is the capped optimum when it fits the cap, else the capped problem is solved.
    p, sol, build_s, rounds = build_solve(float("inf"))
    peak = max(sol["mem"])
    memory = f"uncapped plan within the cap (peak {peak / 1e9:.2f} GB of {cap / 1e9:.2f})"
    if peak > cap * (1 + 1e-9):
        memory = f"uncapped plan over the cap (peak {peak / 1e9:.2f} GB of {cap / 1e9:.2f}): capped problem"
        p, sol, build_s, rounds = build_solve(cap)
    print("memory:", memory, flush=True)
    print(p.search_stats.describe())
    print(f"pred {sol['obj'] * 1e6:.1f} us  bound {(sol.get('bound') or sol['obj']) * 1e6:.1f} us  "
          f"build and solve {build_s:.1f}s  "
          f"milp {sol['secs']:.1f}s  {sol['nvars']} variables  {sol['ncons']} constraints")
    whole = p.solved                 # the problem the solution selects from: p, or its expansion (search/cluster.py)
    print(describe(whole, sol))
    asg = export.from_solution(whole, sol)
    d = export.plan_to_json(asg)
    d["programs"] = ([list(whole.programs[j].anchors) for j in sol.get("programs", [])]
                     if getattr(whole, "programs", None) else [])
    st = p.search_stats
    d.update(pred_us=sol["obj"] * 1e6, bound_us=(sol["bound"] if sol.get("bound") is not None else sol["obj"]) * 1e6,
             optimal=bool(sol.get("optimal", True)), time_limit=args.time_limit, pred_peak_bytes=max(sol["mem"]),
             workload=wd, machine=MACHINE, memory=memory, search=st.describe(),
             search_stats=dict(windows=st.windows, pairs=st.pairs, kappas=st.kappas, pruned_lb=st.pruned_lb,
                               priced=st.priced, added=st.added, eclasses=st.eclasses, enodes=st.enodes,
                               n_cands=len(p.cands), clustered=p.repeated is not None, build_s=build_s,
                               milp_s=sol["secs"], fusion_rounds=rounds,
                               fused_windows=sol.get("fused_windows", [])))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(d, f, indent=1, default=str)
    print("wrote", args.out, "kernels:", [k["ops"] for k in d["kernels"]])


if __name__ == "__main__":
    main()
