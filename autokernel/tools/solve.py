"""Solve a workload with the two-level search (Gurobi, CPU) and export an executable plan JSON: the mesh-level
assignment plus the generated kernels (restricted to what the code generator emits: --gen exec).
usage: python -m autokernel.tools.solve --workload w1 --L 1 [--fwd_only] --out plans/w1_L1.json
       python -m autokernel.tools.solve --workload single --case W4 --shape '{"B":1,...}' --out ..."""
import argparse
import json
import math
import os
import sys
import time

from autokernel.price import machine as PM  # noqa: E402
from autokernel.search import milp as milp  # noqa: E402

from autokernel.search import export  # noqa: E402
from autokernel.search.problem import LIB_REALIZATIONS, TEMPLATE_REALIZATIONS, build, describe  # noqa: E402
from autokernel.search.providers import GenProvider, any_skeleton_executable  # noqa: E402
from autokernel.workloads.registry import workload  # noqa: E402,F401


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workload", default="w1")
    ap.add_argument("--L", type=int, default=1)
    ap.add_argument("--M", type=int, default=8192)
    ap.add_argument("--fwd_only", action="store_true")
    ap.add_argument("--train", action="store_true", help="llama: the training step (forward + backward + optimizer)")
    ap.add_argument("--per_layer_routing", action="store_true", help="w3: every layer its own routing inputs (model stacks)")
    ap.add_argument("--prefer_mode", default="", help="comma list of boundary modes (search/caps.py: mc, mcrs, mcst, rfold, "
                    "lamport, rread, stream, push, slib, plib): every candidate covering an op that some candidate with one of "
                    "them covers, but without one, gets a 1 s penalty -- fixture plans that exercise a mechanism (tools/mech_plans.py)")
    ap.add_argument("--persist_scale", type=int, default=1, help="with --mem_cap: this layer is one of a stack of N "
                    "(tools/solve_model.py); its parameters, whole-step staging, saved activations and kept transfers count N "
                    "times against the cap")
    ap.add_argument("--periodic", action="store_true", help="a layer of a periodic stack (tools/solve_model.py): a "
                    "weight prefetch may start in the previous layer's forward tail (search/mesh_problem.async_segments)")
    ap.add_argument("--ends", default="", help="llama / llama_decode / dsv2lite_decode / w3: the model's head and tail "
                    "(workloads/head_tail.py), JSON {\"head\": true, \"tail\": \"logits\" | \"loss\", \"vocab\": V}; with --L 0 "
                    "the head or the tail alone (tools/solve_model.py)")
    ap.add_argument("--case", default="")
    ap.add_argument("--shape", default="{}")
    ap.add_argument("--gen", default="exec", help="exec (emittable kernels only) | full (analysis) | none (library only)")
    ap.add_argument("--templates", action="store_true", help="also the hand-written Triton templates (runtime/triton; ablation)")
    ap.add_argument("--time_limit", type=float, default=300)
    ap.add_argument("--prices", default="", help="measured kernel times (PriceStore JSONL, e.g. autokernel/data/prices/h100x8.jsonl): exact keys replace "
                    "the analytic price, families scale the rest")
    ap.add_argument("--s_dist", default="block", help="w1 / w3: Dist of the inputs' sequence axis: block | zz")
    ap.add_argument("--attn", default="head", help="w1 / w3: attention tilings: head | any (incl. the context-parallel leaf)")
    ap.add_argument("--ablate", default="", help="comma list: rewrites (no algebraic rewrites), fusion (one-op "
                    "windows), hooks (all-local kernel boundaries, NCCL / copy-engine communication only); measure = omit --prices")
    ap.add_argument("--mirage", action="store_true", help="Mirage µGraph kernels as window candidates (search/mirage.py; "
                    "with --gen none: library + Mirage kernels only); unmeasured matches are appended to <plans>/mirage_missing.jsonl")
    ap.add_argument("--decoupled", action="store_true", help="two-stage baseline: stage 1 searches the parallel strategy (mesh "
                    "tilings incl. mesh-level serial loops, parameter residency) with library kernels only; stage 2 fixes it and "
                    "searches everything else (fusion windows, rewrites, kernels, communication hooks and realizations, keep / "
                    "recompute)")
    ap.add_argument("--stage1", default="overlap", choices=["lib", "overlap"], help="--decoupled stage 1: lib = an "
                    "Alpa / AutoParallel-style planner (library collectives, async issue, no serial loops); overlap = also the "
                    "library-kernel overlap (chunked library GEMMs with streamed / pushed transfers, ring / streamed serial ops)")
    ap.add_argument("--space", default="base", choices=["base", "full"], help="search space (search/space.py): base (no "
                    "mesh-level serial loops, no general generator) | full")
    ap.add_argument("--mesh", default="", help="mesh shape, e.g. 8 | 2,4 | 4,2 (at most 2 dims) | auto (every shape, best "
                    "plan kept); default: the 1-D mesh of the machine")
    ap.add_argument("--llama", default="", help="Llama prefill layer sizes as JSON (B, S, e, h, d, f) -- workload llama")
    ap.add_argument("--param_shard", action="store_true", help="1/N parameter memory -- every weight sharded over all mesh "
                    "dims (the motivation experiment's AutoParallel constraint)")
    ap.add_argument("--force_serial", default="", help="measurements: JSON {kind, x, chunks, dist[, D, route, mover, site]} -- "
                    "ops of that kind take exactly that serial loop and step realization")
    ap.add_argument("--windows", default="", help="consecutive | convex fusion windows (search/windows.py)")
    ap.add_argument("--coverage", action="store_true", help="coverage check of the generators: build only; report the window candidates whose "
                    "kernel plans have no generator")
    ap.add_argument("--programs", action="store_true", help="persistent-program columns over general-engine windows")
    ap.add_argument("--off", default="", help="ablations, comma list of Space switches turned off: serial (no "
                    "mesh-level serial loops: no ring / streamed ops), reals (library collectives only, no overlap), "
                    "general (no general generator: skeleton generators only), fusion (one-op windows), rewrites (original variant only), "
                    "a capability row's mode (search/caps.py: slib, plib, stream, push, rread, lamport, mc, mcrs, mcst, rfold); "
                    "the 1-D mesh is --mesh 8, library kernels only --gen none, no programs = without --programs")
    ap.add_argument("--only_general", action="store_true", help="persistent-program acceptance harness: every op through the general engine "
                    "(generated windows: general engine only; other candidates get a 1 s penalty so the MILP avoids them)")
    ap.add_argument("--boundary", default="", help="layer solves of a whole model (tools/solve_model.py): JSON {\"in\": {tensor: "
                    "layout JSON}, \"out\": {tensor: layout JSON}} -- fixed input layouts / required output layouts")
    ap.add_argument("--mem_cap", default="", help="per-GPU memory cap: hbm (the machine's HBM capacity) | a number of GB; "
                    "default none (every plan fits)")
    ap.add_argument("--fix_from", default="", help="analysis / regression: fix the mesh tilings and parameter residency of this "
                    "plan JSON, including its saved extraction choices (the model re-chooses realizations and kernels, "
                    "as decoupled stage 2)")
    ap.add_argument("--pool", type=int, default=0, help="differential sweep (PLAN_redesign 3.6): also export, strictly "
                    "assemble and replay up to this many further feasible solutions of the solver's pool")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    abl = set(filter(None, args.ablate.split(",")))
    off = set(filter(None, args.off.split(",")))
    abl |= {x for x in off if x in ("fusion", "rewrites")}
    from autokernel.paths import MACHINE, world
    if args.workload in ("w1", "w3"):
        wd = dict(kind=args.workload, L=args.L, M=args.M, fwd_only=args.fwd_only)
        if args.per_layer_routing:
            wd["per_layer_routing"] = True
        if args.s_dist != "block":
            wd["s_dist"] = args.s_dist
        if args.attn != "head":
            wd["attn"] = args.attn
    elif args.workload == "mla":
        wd = dict(kind="mla", **json.loads(args.shape or "{}"))
    elif args.workload == "mirage":
        wd = dict(kind="mirage", **json.loads(args.shape or "{}"))
    elif args.workload == "variant":
        wd = dict(kind="variant", **json.loads(args.shape or "{}"))
    elif args.workload == "llama":
        wd = dict(kind="llama", L=args.L, sizes=json.loads(args.llama or "{}"), fwd_only=not args.train)
    elif args.workload == "llama_decode":
        wd = dict(kind="llama_decode", L=args.L, sizes=json.loads(args.llama or "{}"))
    elif args.workload == "dsv2lite_decode":
        sz = json.loads(args.llama or "{}")
        wd = dict(kind="dsv2lite_decode", L=args.L, first_dense=bool(sz.pop("first_dense", True)), sizes=sz)
    else:
        wd = dict(kind="single", case=args.case, shape=json.loads(args.shape))
    if args.ends:
        if wd["kind"] not in ("llama", "llama_decode", "dsv2lite_decode", "w3"):
            raise SystemExit("--ends: llama / llama_decode / dsv2lite_decode / w3 only")
        wd["ends"] = json.loads(args.ends)
    if world() != 2:
        wd["world"] = world()
    if args.mesh == "auto":
        return solve_shapes(args)
    if args.mesh:
        wd["mesh"] = [int(x) for x in args.mesh.split(",")]
        if len(wd["mesh"]) > 2:
            raise SystemExit("meshes of more than 2 dims are not implemented")
    g, kw = workload(wd)
    m, tab = PM.load()                                    # $AK_MACHINE
    if args.prices:                                       # measured step-program times (tools/loop.py) replace their models
        from autokernel.kernel.api import PriceStore as _PS
        from autokernel.price.steps import load_program_prices
        load_program_prices(_PS(args.prices))
    if args.mem_cap:
        kw["mem_cap"] = float(m.gpu.hbm_bytes) if args.mem_cap == "hbm" else float(args.mem_cap) * 1e9
        kw["allow_recompute"] = True                  # under a cap a saved activation may be recomputed in the backward
    if args.periodic:
        kw["periodic"] = True
    if args.boundary:
        from autokernel.search.export import layout_from_json
        bd = json.loads(args.boundary)
        kw["input_layouts"] = dict(kw.get("input_layouts") or {}, **{t: layout_from_json(t, l) for t, l in bd.get("in", {}).items()})
        kw["output_layouts"] = dict(kw.get("output_layouts") or {}, **{t: layout_from_json(t, l) for t, l in bd.get("out", {}).items()})
    gen = None
    if args.gen != "none":
        from autokernel.kernel.api import PriceStore
        prices = PriceStore(args.prices) if args.prices else None
        from autokernel.kernel.api import SearchBudget
        gen = GenProvider(m, executable=any_skeleton_executable if args.gen == "exec" else None, prices=prices,
                          general=(args.space == "full" and "general" not in off), only_general=args.only_general,
                          budget=SearchBudget(depth=0, max_variants=1) if "rewrites" in abl else None)
    t0 = time.time()
    reals = LIB_REALIZATIONS + (TEMPLATE_REALIZATIONS if args.templates else ())
    if "reals" in off:
        abl.add("hooks")
    if "hooks" in abl:
        reals = ("lib", "async")
    if "reals" in off:                                   # library collectives, no overlap of any kind
        reals = ("lib",)
    mir = None
    if args.mirage:
        from autokernel.paths import plans_dir
        from autokernel.search.mirage import MirageProvider
        mir = MirageProvider(os.path.join(plans_dir(), "mirage.jsonl"))
    import dataclasses
    from autokernel.search.space import BASE, FULL
    space = FULL if args.space == "full" else BASE
    if off & {"serial", "general"}:
        space = dataclasses.replace(space, serial=space.serial and "serial" not in off,
                                    general_engine=space.general_engine and "general" not in off)
    if "rewrites" in abl:                                # graph-level extraction off as well as kernel variants
        space = dataclasses.replace(space, rewrites=False)
    if "fusion" in abl:
        space = dataclasses.replace(space, max_window_ops=1)          # convex windows read the Space bound
    from autokernel.search.caps import CAPS
    caps_off = tuple(sorted(off & {c.mode for c in CAPS}))
    if caps_off:                                                      # capability rows off, by mode (e.g. mc,mcrs,mcst,rfold)
        space = dataclasses.replace(space, caps_off=caps_off)
    from autokernel.mesh.extract import expand
    g = expand(g, space)
    stage1 = None
    if args.decoupled:
        kw, stage1 = fix_parallel(g, m, tab, reals, kw, args.time_limit, space,
                                  resident_filter=_one_over_n(g) if args.param_shard else None, mode=args.stage1)
    if args.force_serial:
        from autokernel.mesh.classify import classify

        fs = json.loads(args.force_serial)
        prev = kw.get("tiling_filter")
        serial_ops = {op.name for op in g.ops if (match := classify(g, op)) is not None and match.kind == fs["kind"]}

        def forced(op, t, fs=fs, prev=prev):
            if prev is not None and not prev(op, t):
                return False
            if op.name not in serial_ops and op.name.removesuffix("#rc") not in serial_ops:
                return True
            if not t.mesh_serial:
                return False
            x, c, D, dist = t.mesh_serial
            return (x == fs["x"] and c == fs["chunks"] and dist.kind == fs.get("dist", "block")
                    and ("D" not in fs or "".join(D) == fs["D"]))
        kw["tiling_filter"] = forced
        space = dataclasses.replace(space, serial=True, prune_serial=False, serial_chunks=(fs["chunks"],),
                                    serial_routes=(fs.get("route", "owner"),) if "route" in fs else space.serial_routes,
                                    step_movers=(fs["mover"],) if "mover" in fs else space.step_movers,
                                    merge_sites=(fs["site"],) if "site" in fs else space.merge_sites)
    res_filter = _one_over_n(g) if args.param_shard else None
    if args.fix_from:
        from autokernel.search.export import layout_from_json, tiling_from_json
        with open(args.fix_from) as src:
            d0 = json.load(src)
        fixed = {op: tiling_from_json(t).describe() for op, t in d0["tilings"].items()}
        fres = {w: str(layout_from_json(w, lay)) for w, lay in (d0.get("resident") or {}).items()}
        tf_fix = kw.get("tiling_filter")
        kw["tiling_filter"] = lambda op, t, tf_fix=tf_fix: ((op.name not in fixed or t.describe() == fixed[op.name])
                                                            and (tf_fix is None or tf_fix(op, t)))
        rf0 = res_filter
        res_filter = lambda w, lay, rf0=rf0: (w not in fres or str(lay) == fres[w]) and (rf0 is None or rf0(w, lay))
    if args.windows:
        space = dataclasses.replace(space, windows=args.windows)
    if wd.get("mesh") and math.prod(wd["mesh"]) == 1:
        # one device: every tiling over a size-1 mesh axis is the replicated op (with degenerate partials): keep that one
        prev1 = kw.get("tiling_filter")
        kw["tiling_filter"] = lambda op, t, prev1=prev1: (not t.map and not t.serial and not t.accept_partial
                                                          and (prev1 is None or prev1(op, t)))
    # (--prefer_mode: no lower-bound pruning, so that the preferred mechanism's candidates exist even where they lose)
    p = build(g, m, tab, gen=gen, realizations=reals, max_ops=1 if "fusion" in abl else 8, hooks="hooks" not in abl, mirage=mir,
              rho=1e9 if args.prefer_mode else 0.0,
              space=space, resident_filter=res_filter, **kw)
    if args.fix_from:
        _pin_parallel(p, fixed, fres, exact=d0.get("graph") is not None, source="--fix_from")
    if stage1 is not None:
        _pin_parallel(p, stage1["tilings"], stage1["resident"], exact=True, source="decoupled stage 1")
    if mir is not None and mir.missing:
        from autokernel.paths import plans_dir
        mir.write_missing(os.path.join(plans_dir(), "mirage_missing.jsonl"))
        print("mirage: no tuned time for", sorted(mir.missing))
    t1 = time.time()
    if args.coverage:
        st = p.search_stats
        res = dict(workload=wd, windows=st.windows, kappas=st.kappas, priced=gen.calls if gen else 0, no_plan=gen.none if gen else 0,
                   no_code=getattr(gen, "no_code", 0), examples=getattr(gen, "no_code_examples", []), build_s=t1 - t0,
                   space=args.space, windows_kind=args.windows or "consecutive")
        print(json.dumps(res, default=str))
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        json.dump(res, open(args.out, "w"), indent=1, default=str)
        return
    if args.prefer_mode:
        _prefer_modes(p, set(args.prefer_mode.split(",")))
    if args.only_general:
        def _general(c):
            e = getattr(c, "kernel", None)
            return getattr(c, "provider", "lib") == "gen" and getattr(e, "codegen", None) is not None and e.codegen[0] == "general"
        for c in p.cands:
            if not _general(c):
                c.time += 1.0
                c.penalized = True
    p.persist_scale = args.persist_scale
    sol = milp.solve(p, time_limit=args.time_limit, pool=args.pool)
    if sol is None:
        raise SystemExit(f"no feasible plan (MILP infeasible{' under --mem_cap ' + args.mem_cap if args.mem_cap else ''})")
    if args.programs and space.general_engine:
        # persistent programs: add program columns for the solution's chains of general-engine windows,
        # re-solve, until no new column appears
        from autokernel.search.program import add_program_columns
        for _ in range(3):
            if not add_program_columns(p, sol, m):
                break
            sol = milp.solve(p, time_limit=args.time_limit, pool=args.pool)
        print(f"programs: {len(getattr(p, 'programs', []))} columns, chosen {sol.get('programs')}")
        for ln in getattr(p, "_prog_log", [])[:20]:
            print("  program:", ln)
    if args.only_general:
        bad = sorted({p.cands[i].op for i in sol["pick"].values() if getattr(p.cands[i], "penalized", False)})
        print(f"only_general: ops not through the general engine: {bad or 'none'}")
    print(p.search_stats.describe())
    print(f"pred {sol['obj'] * 1e6:.1f} us  build {t1 - t0:.1f}s  milp {sol['secs']:.1f}s")
    print(describe(p, sol))
    asg = export.from_solution(p, sol)
    d = export.plan_to_json(asg)
    d["programs"] = [list(p.programs[j].anchors) for j in sol.get("programs", [])] if getattr(p, "programs", None) else []
    d.update(pred_us=sol["obj"] * 1e6, pred_peak_bytes=max(sol["mem"]), workload=wd, gen=args.gen, templates=args.templates,
             ablate=sorted(abl), off=sorted(off), prices=bool(args.prices), machine=MACHINE, mirage=bool(args.mirage),
             search=p.search_stats.describe(), fwd_only=bool(wd.get("fwd_only")), space=args.space,
             search_stats=dict(windows=p.search_stats.windows, pairs=p.search_stats.pairs, kappas=p.search_stats.kappas,
                               pruned_lb=p.search_stats.pruned_lb, priced=p.search_stats.priced, added=p.search_stats.added,
                               inner_keys=p.search_stats.inner_keys, inner_hits=p.search_stats.inner_hits,
                               n_cands=len(p.cands), build_s=t1 - t0, milp_s=sol["secs"]))
    if stage1 is not None:
        d["stage1"] = stage1
        print(f"stage 1 (library kernels) pred {stage1['pred_us']:.1f} us")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(d, open(args.out, "w"), indent=1, default=str)
    print("wrote", args.out, "kernels:", [k["ops"] for k in d["kernels"]])


def _check_child(r):
    """a per-mesh / per-alternative solve that died in Gurobi (license, token limit, memory) is not "no plan for this
    choice": skipping it would keep the best of the others and silently narrow the search"""
    if r.returncode != 0 and "GurobiError" in r.stderr:
        raise SystemExit("child solve failed in Gurobi: " + r.stderr.strip()[-400:])


def solve_shapes(args):
    """--mesh auto: solve every mesh shape of the machine (<= 2 dims) in its own process, keep the best plan"""
    import shlex
    import subprocess
    from autokernel.paths import world
    from autokernel.mesh.ir import mesh_shapes
    best = None
    argv = sys.argv[1:]
    i = argv.index("--mesh")
    for shape in mesh_shapes(world()):
        out = args.out.replace(".json", "_" + "x".join(map(str, shape)) + ".json")
        cmd = [sys.executable, "-W", "ignore", "-m", "autokernel.tools.solve"] + argv[:i] + argv[i + 2:]
        cmd = [c if c != args.out else out for c in cmd] + ["--mesh", ",".join(map(str, shape))]
        r = subprocess.run(cmd, capture_output=True, text=True)
        _check_child(r)
        pred = next((ln for ln in r.stdout.splitlines() if ln.startswith("pred")), r.stderr[-300:])
        print("x".join(map(str, shape)), pred, flush=True)
        if os.path.exists(out):
            d = json.load(open(out))
            if best is None or d["pred_us"] < best[0]:
                best = (d["pred_us"], shape, d)
    if best is not None:
        best[2]["mesh_shape"] = list(best[1])
        json.dump(best[2], open(args.out, "w"), indent=1, default=str)
        print(f"best mesh {'x'.join(map(str, best[1]))}: pred {best[0]:.1f} us -> {args.out}")
    del shlex


def _one_over_n(g):
    from autokernel.mesh.ir import bytes_local

    def keep(w, lay):
        return bytes_local(g, lay) * g.mesh.world == g.nbytes(w) or g.nbytes(w) < (1 << 20)     # small gains stay free
    return keep


def _cand_modes(c):
    """the boundary mode kinds a candidate absorbs (its own fused edges and its window's kernel boundary)"""
    from autokernel.codegen.adapters import kind
    md = dict(getattr(c, "modes", None) or {})
    k = getattr(c, "kappa", None)
    if k is not None:
        md.update(getattr(k, "modes", None) or {})
    return {kind(v) for v in md.values() if v}


def _cand_ops(c):
    return set(getattr(c, "window", None) or (c.op,)) | set(getattr(c, "cover_tilings", None) or {})


def _prefer_modes(p, want):
    """--prefer_mode: a 1 s penalty on every candidate that covers an op some candidate with a wanted mode covers but
    has none of them, so the MILP picks the mechanism wherever it is legal"""
    target = set()
    for c in p.cands:
        if _cand_modes(c) & want:
            target |= _cand_ops(c)
    for c in p.cands:
        if (_cand_ops(c) & target) and not (_cand_modes(c) & want):
            c.time += 1.0
            c.penalized = True
    print(f"prefer_mode {sorted(want)}: ops with a candidate {sorted(target) or 'none'}")


def fix_parallel(g, m, tab, reals, kw, time_limit, space, resident_filter=None, mode="overlap"):
    """stage 1 of the decoupled baseline: the mesh-level search priced with library kernels; returns the workload kwargs
    with a tiling filter that admits only the chosen tiling of every op (a serial tiling included: its describe() names
    the loop), and the stage-1 record.
      mode lib      an Alpa / AutoParallel-style planner: library collectives (blocking or issued asynchronously), no
                    mesh-level serial loops
      mode overlap  every parallelization decision a library-kernel planner can price: also the chunked library GEMMs
                    with streamed / pushed transfers and the ring / streamed serial ops (one library kernel per step)
    resident_filter: the same parameter-residency restriction as stage 2 (--param_shard: 1/N parameter memory)"""
    import dataclasses
    from autokernel.search.problem import LIB_REALIZATIONS
    t0 = time.time()
    if mode == "lib":
        r1, sp1 = ("lib", "async"), dataclasses.replace(space, serial=False)
    else:
        r1, sp1 = tuple(r for r in reals if r in LIB_REALIZATIONS), space
    p1 = build(g, m, tab, gen=None, realizations=r1, resident_filter=resident_filter, space=sp1, **kw)
    s1 = milp.solve(p1, time_limit=time_limit)
    if s1 is None:
        raise SystemExit("decoupled stage 1: no feasible plan")
    fixed = {}
    for op, ci in s1["pick"].items():
        c = p1.cands[ci]
        fixed[op] = (c.tiling if c.op == op else c.cover_tilings[op]).describe()
    tf0 = kw.get("tiling_filter")

    def tf(op, t):
        return t.describe() == fixed.get(op.name, t.describe()) and (tf0 is None or tf0(op, t))
    rec = dict(pred_us=s1["obj"] * 1e6, tilings=fixed, resident={w: str(p1.resident[w][j]) for w, j in s1["res"].items()},
               secs=time.time() - t0, mode=mode, realizations=list(r1), serial=sp1.serial)
    return dict(kw, tiling_filter=tf), rec


def _pin_parallel(p, tilings, resident, *, exact, source):
    """Pin the graph and residency decisions of a saved parallel strategy."""
    from autokernel.mesh.egraph import optional_ops, optional_residents

    def matches(problem, op, i):
        candidate = problem.cands[i]
        tiling = candidate.tiling if candidate.op == op else candidate.cover_tilings[op]
        return tiling.describe() == tilings[op]

    missing_ops = [op for op in tilings if not any(matches(p, op, i) for i in p.by_op.get(op, ()))]
    missing_layouts = [w for w, layout in resident.items() if not any(str(lay) == layout for lay in p.resident.get(w, ()))]
    if missing_ops or missing_layouts:
        raise SystemExit(f"{source}: not in this search space: tilings of {missing_ops[:6]}, resident layouts of {missing_layouts[:6]}")
    operations = sorted(optional_ops(p.g)) if exact else ()
    optional_storage = sorted(optional_residents(p.g)) if exact else ()
    if exact:
        unfixed = sorted(set(p.by_op).difference(operations, tilings))
        unfixed = [op for op in unfixed if p.g.op_by_name(op).phase != "opt"]
        unstored = sorted(set(p.resident).difference(optional_storage, resident))
        if unfixed or unstored:
            raise SystemExit(f"{source}: incomplete parallel strategy: operations {unfixed[:6]}, residents {unstored[:6]}")
    base = getattr(p, "extra_rows", None)

    def rows(p_, model, x, y):
        if base:
            base(p_, model, x, y)
        model.update()
        blocked = {i for op in tilings for i in p_.by_op[op] if not matches(p_, op, i)}
        for i in sorted(blocked):
            model.addConstr(x[i] == 0, name=f"pin_tiling[{i}]")
        for op in operations:
            model.addConstr(model.getVarByName(f"use[{op}]") == int(op in tilings), name=f"pin_use[{op}]")
        for w in optional_storage:
            model.addConstr(model.getVarByName(f"mat[{w}]") == int(w in resident), name=f"pin_mat[{w}]")
        for w, layout in resident.items():
            j = next(i for i, lay in enumerate(p_.resident[w]) if str(lay) == layout)
            model.addConstr(model.getVarByName(f"z[{w},{j}]") == 1, name=f"pin_layout[{w},{j}]")
    p.extra_rows = rows


if __name__ == "__main__":
    main()
