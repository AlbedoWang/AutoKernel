"""Solve a whole model layer by layer (search/periodic.py) and write one plan JSON of it.

Every (input, output) pair of candidate residual-stream layouts of one layer type is solved by tools/solve.py (in
parallel processes, the same search arguments); with --vocab the model's head (embedding lookup) is solved once per
output layout and its tail (final norm + lm_head, + cross-entropy with --train) once per input layout
(workloads/head_tail.py); a shortest walk over head, the L layers and tail picks the boundary layouts, and the parts'
plans are renamed into the model graph.  The model's per-GPU memory is then taken from that plan (every layer's
parameters + the live activations of its segments: mesh/schedule.memory_profile); with --mem_cap and a model above
it, the parts are solved again under a cap lowered by the excess (up to --mem_rounds times).  The record keeps every
part's objective, the chosen walk and the memory rounds.
usage: python -m autokernel.tools.solve_model --llama '{"B": 8, "S": 1024, "e": 4096, "h": 32, "d": 128, "f": 14336, "kv": 8}'
           --layers 32 --vocab 128256 --mesh 8 [--mem_cap hbm] [solver arguments ...] --out plans/l8b_32.json"""
import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="llama", choices=["llama", "llama_decode", "dsv2lite_decode", "moe"],
                    help="layer builder (workloads/models.py); dsv2lite_decode has two layer types: a dense layer 0, MoE after")
    ap.add_argument("--llama", required=True, help="layer sizes (workloads/llama.py / models.py)")
    ap.add_argument("--layers", type=int, required=True)
    ap.add_argument("--vocab", type=int, default=0, help="the model's ends: embedding lookup + final norm + lm_head "
                    "(+ cross-entropy with --train) over this vocabulary; 0: the layer stack alone")
    ap.add_argument("--train", action="store_true", help="llama / moe: training step; the gradient stream dX shares the "
                    "boundary layouts of X (a layer's input gradient leaves in its input's layout)")
    ap.add_argument("--mesh", default="8")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--mem_cap", default="", help="per-GPU memory cap of the whole model: hbm | GB (layer solves get "
                    "the same cap; the model is checked after stitching)")
    ap.add_argument("--mem_rounds", type=int, default=6)
    ap.add_argument("--out", required=True)
    args, rest = ap.parse_known_args()
    from autokernel.mesh.schedule import memory_profile
    from autokernel.search.export import layout_to_json, plan_from_json
    from autokernel.search.periodic import _key, boundary_layouts, shortest_walk_types, stitch
    from autokernel.workloads.registry import workload
    mesh = [int(x) for x in args.mesh.split(",")]
    sizes = json.loads(args.llama)
    if args.train and args.model not in ("llama", "moe"):
        raise SystemExit("--train: llama / moe layers only")
    if args.model == "moe":            # Qwen3-30B-A3B MoE layers (workloads/moe_layer.py, each layer its recorded routing)
        base = dict(kind="w3", L=1, M=int(sizes["M"]), fwd_only=not args.train, mesh=mesh, per_layer_routing=True)
    else:
        base = dict(kind=args.model, L=1, sizes=sizes, mesh=mesh, **({"fwd_only": not args.train} if args.model == "llama" else {}))
    if args.model == "dsv2lite_decode":
        types = {"dense": dict(base, first_dense=True), "moe": dict(base, first_dense=False)}
        seq = ["dense"] + ["moe"] * (args.layers - 1)
    else:
        types = {"layer": base}
        seq = ["layer"] * args.layers
    ends = {}
    if args.vocab:
        ends = {"head": dict(head=True, vocab=args.vocab), "tail": dict(tail="loss" if args.train else "logits", vocab=args.vocab)}
    graphs = {ty: workload(wl) for ty, wl in types.items()}
    lams = []
    for ty, (g1, kw) in graphs.items():
        for lay in boundary_layouts(g1, "X0", "X1") + [kw["input_layouts"]["X0"]]:
            if _key(lay) not in {_key(x) for x in lams}:
                lams.append(lay)
    x0 = graphs[seq[0]][1]["input_layouts"]["X0"]
    keys = [_key(lay) for lay in lams]
    idx = {k: i for i, k in enumerate(keys)}
    first_dense = {"dense": True, "moe": False}

    def wl_args(ty):
        """tools/solve.py workload arguments of a layer type (ty in types) or an end (head / tail: the 0-layer graph)"""
        L = "0" if ty in ends else "1"
        sz = dict(sizes, first_dense=first_dense.get(ty, False)) if args.model == "dsv2lite_decode" else sizes
        if args.model == "moe":
            a = ["--workload", "w3", "--L", L, "--M", str(int(sizes["M"])), "--per_layer_routing"] + ([] if args.train else ["--fwd_only"])
        else:
            a = ["--workload", args.model, "--L", L, "--llama", json.dumps(sz)] + (["--train"] if args.train else [])
        # a layer of a stack: its weight prefetch may start in the previous layer (one layer: nothing precedes it)
        return a + (["--ends", json.dumps(ends[ty])] if ty in ends else (["--periodic"] if args.layers > 1 else []))

    def boundary(ty, i, j):
        """fixed input / required output layouts of a part: a layer (stream in i, out j), the head (out j), the tail
        (in i); a training step's gradient stream runs the other way in the same layouts"""
        bin_, bout = {}, {}
        if ty != "head":
            bin_["X0"] = layout_to_json(lams[i])
        if ty != "tail":
            bout["X0" if ty == "head" else "X1"] = layout_to_json(lams[j])
        if args.train:
            if ty == "head":
                bin_["dX0"] = layout_to_json(lams[j])
            elif ty == "tail":
                bout["dX0"] = layout_to_json(lams[i])
            else:
                bin_["dX1"], bout["dX0_acc"] = layout_to_json(lams[j]), layout_to_json(lams[i])
        return {"in": bin_, "out": bout}

    def run_round(work, caps):
        """caps: part type (layer type, head, tail) -> --mem_cap value or None"""
        os.makedirs(work, exist_ok=True)

        def solve(job):
            ty, i, j = job
            out = os.path.join(work, f"{ty}_in{i}_out{j}.json")
            extra = ["--mem_cap", caps[ty]] if caps.get(ty) else []
            if caps.get(ty) and ty in types:
                extra += ["--persist_scale", str(args.layers)]     # every layer holds its persistent memory at once
            if not os.path.exists(out):
                cmd = [sys.executable, "-W", "ignore", "-m", "autokernel.tools.solve"] + wl_args(ty) + \
                    ["--mesh", args.mesh, "--boundary", json.dumps(boundary(ty, i, j)), "--out", out] + rest + extra
                r = subprocess.run(cmd, capture_output=True, text=True)
                if not os.path.exists(out):
                    print(f"{ty} ({i}, {j}) failed: {r.stderr[-300:]}", flush=True)
                    return job, None
            return job, json.load(open(out))
        n = len(lams)
        jobs = [(ty, i, j) for ty in types for i in range(n) for j in range(n)]
        if ends:
            jobs += [("head", -1, j) for j in range(n)] + [("tail", i, -1) for i in range(n)]
        with ThreadPoolExecutor(args.jobs) as ex:
            res = dict(ex.map(solve, jobs))
        cost = {ty: {(keys[i], keys[j]): d["pred_us"] for (t2, i, j), d in res.items() if t2 == ty and d is not None} for ty in types}
        fc = {keys[j]: d["pred_us"] for (t2, i, j), d in res.items() if t2 == "head" and d is not None} if ends else None
        lc = {keys[i]: d["pred_us"] for (t2, i, j), d in res.items() if t2 == "tail" and d is not None} if ends else None
        total, walk = shortest_walk_types(seq, cost, first=None if ends else {_key(x0)}, first_cost=fc, last_cost=lc)
        if walk is None:
            raise SystemExit("no feasible walk over the layers")
        # every part's objective carries the step's one graph launch (search/mesh_problem.STEP_OVERHEAD); the model pays
        # it once (the same constant in every pair: the walk is unchanged)
        from autokernel.search.mesh_problem import STEP_OVERHEAD
        total -= (args.layers + (2 if ends else 0) - 1) * STEP_OVERHEAD * 1e6
        plans = [res[(seq[l], idx[walk[l]], idx[walk[l + 1]])] for l in range(args.layers)]
        names = [{o.name for o in graphs[ty][0].ops} | set(graphs[ty][0].tensors) | set(graphs[ty][0].params) for ty in seq]
        kw_ends = {}
        if ends:
            for e_, k in (("head", ("head", -1, idx[walk[0]])), ("tail", ("tail", idx[walk[-1]], -1))):
                ge, _ = workload(dict(base, L=0, ends=ends[e_]))
                kw_ends[e_] = (res[k], {o.name for o in ge.ops} | set(ge.tensors) | set(ge.params))
        wl = dict(base, L=args.layers, **({"ends": dict(head=True, tail=ends["tail"]["tail"], vocab=args.vocab)} if ends else {}))
        gL, _ = workload(wl)
        d = stitch(plans, args.layers, names, g=gL, **kw_ends)
        peak = max(memory_profile(gL, plan_from_json(d)))
        type_peak = {ty: max(p_.get("pred_peak_bytes", 0) for t_, p_ in zip(seq, plans) if t_ == ty) for ty in set(seq)}
        return dict(d=d, total=total, walk=walk, wl=wl, cost=cost, fc=fc, lc=lc, peak=peak, type_peak=type_peak,
                    njobs=len(jobs), plans=plans)

    from autokernel.price import machine as PM
    m, _ = PM.load()
    cap_b = (float(m.gpu.hbm_bytes) if args.mem_cap == "hbm" else float(args.mem_cap) * 1e9) if args.mem_cap else None
    rounds = []
    caps = {ty: args.mem_cap or None for ty in list(types) + list(ends)}
    work = os.path.splitext(args.out)[0] + "_layers"
    r, ok_caps = None, None
    gb = lambda c: float(m.gpu.hbm_bytes) / 1e9 if c == "hbm" else float(c)       # noqa: E731
    for rnd in range(max(1, args.mem_rounds)):
        try:
            nr = run_round(work if rnd == 0 else f"{work}_m{rnd}", caps)
        except SystemExit as e:
            # no feasible walk under these caps: back halfway toward the last feasible ones (the last round is kept)
            print(f"round {rnd}: {e}", flush=True)
            if r is None:
                raise
            caps = {ty: (f"{(gb(caps[ty]) + gb(ok_caps[ty])) / 2:.4f}" if ty in types else caps[ty]) for ty in caps}
            continue
        r, ok_caps = nr, dict(caps)
        rounds.append(dict(caps=dict(caps), pred_us=r["total"], peak_bytes=r["peak"], type_peak_bytes=r["type_peak"]))
        print(f"round {rnd}: pred {r['total']:.1f} us  model peak {r['peak'] / 1e9:.2f} GB  caps {caps}", flush=True)
        if cap_b is None or r["peak"] <= cap_b * (1 + 1e-9):
            break
        # the layer problems count their persistent memory once per layer (--persist_scale); what the model still
        # overshoots by (the walk's mixed layouts, the ends) comes off their cap (head and tail occur once: theirs stays)
        for ty in types:
            caps[ty] = f"{0.98 * gb(caps[ty]) * cap_b / r['peak']:.4f}"
    d = r["d"]
    walk = r["walk"]
    d.update(workload=r["wl"], pred_us=r["total"],
             periodic=dict(layouts=[str(lay) for lay in lams], types=seq,
                           cost={ty: {f"{idx[a]}->{idx[b]}": c for (a, b), c in cs.items()} for ty, cs in r["cost"].items()},
                           head={str(idx[k]): c for k, c in (r["fc"] or {}).items()}, tail={str(idx[k]): c for k, c in (r["lc"] or {}).items()},
                           walk=[idx[k] for k in walk], memory_rounds=rounds),
             pred_peak_bytes=r["peak"], gen=r["plans"][0].get("gen"), space=r["plans"][0].get("space"),
             machine=r["plans"][0].get("machine"), search=f"periodic over {r['njobs']} part solves")
    if cap_b is not None and r["peak"] > cap_b * (1 + 1e-9):
        d["over_mem_cap"] = True
        print(f"model peak {r['peak'] / 1e9:.2f} GB still above the cap {cap_b / 1e9:.2f} GB after {len(rounds)} rounds")
    json.dump(d, open(args.out, "w"), indent=1, default=str)
    print(f"pred {r['total']:.1f} us  layers {args.layers}  types {sorted(types)}{' + head / tail' if ends else ''}  "
          f"boundary layouts {len(lams)}  walk {[idx[k] for k in walk]}  peak {r['peak'] / 1e9:.2f} GB -> {args.out}")


if __name__ == "__main__":
    main()
