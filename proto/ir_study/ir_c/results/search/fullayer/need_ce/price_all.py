"""Need-ordered CE queues (fullayer/need_ce): every plan we have, priced by the S1 of the source tree this runs from (run
once from HEAD's tree, the old CE order, and once from the worktree with common/cost.py's need order); weight starts
as recorded, nothing re-descended, so old and new differ in the CE issue order only.
  experts     per case x mesh (C4 / C6 x 2x4 / 8) every M0c expert with a final S1 (fullayer/m0c/out/2_baseline): its
              program fused as b_baseline fuses it (milp.fuse), at its M0c final starts (2_baseline; the fence-free
              variant's own starts where 3_fence checked it), with its fences and with none; fused and unfused
              (lns.own_kernels)
  m3_final    per case x mesh the run_twostage.py `programs` (search_1, expert_best, static_default): macro program at
              its starts, with its fences and with none, through unpack -> milp.fuse (fused) / every kernel own
              (unfused) -> S1
  measured    every plan JSON the H100 executed (m4_prep/plans, m4_final/plans/C4_2x4, m4_final/plans/consolidated):
              its Plan (plans.plan_from) priced as is (these are the unfused lowered plans)
A pricing that raises (a cycle: cost.schedule's ValueError, or any other ValueError / Illegal) is recorded with its
message.  Blocks.fallback is asserted empty per worker.
usage (README section 5 environment): python -P price_all.py OUT.json [PROCS]"""
import glob
import json
import os
import sys
import time
from dataclasses import replace
from multiprocessing import Pool

from autokernel.mesh.ir import Illegal
from autokernel.price.machine import load
from proto.ir_study.common.cases import MESH_NAMES, case
from proto.ir_study.common.cost import Blocks, price
from proto.ir_study.h100_anchor.plans import plan_from
from proto.ir_study.ir_c import experts as E
from proto.ir_study.ir_c.coarsen import coarsen, unpack
from proto.ir_study.ir_c.ir import Digit, Family, Program
from proto.ir_study.ir_c.lower import lower
from proto.ir_study.ir_c.milp import fuse
from proto.ir_study.ir_c.space import param_options

F = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
CONFIGS = [("C4", "2x4"), ("C4", "8"), ("C6", "2x4"), ("C6", "8")]
PARTS = ("compute", "merge", "nccl", "ce", "wait_comm", "wait_devices")
_W = {}


def env(cn):
    if cn not in _W:
        cs = case(cn, "full")
        m, tab = load("h100x8")
        _W[cn] = (cs, m, tab, Blocks(cs, m, tab), coarsen(cs))
    return _W[cn]


def starts(cs, mesh, axes_params):
    out = []
    for w, axes in axes_params:
        cand = [d for d in param_options(cs.g, w, mesh) if [x.axis for x in d] == list(axes)]
        assert len(cand) == 1, (w, axes)
        out.append((w, cand[0]))
    return tuple(out)


def own(prog):
    return replace(prog, families=tuple(replace(f, kernel="own") if f.kernel.startswith("group:") else f
                                        for f in prog.families))


def macro(pj):
    fams = tuple(Family(d["op"], tuple(Digit(x["axis"], x["n"], x["role"], tuple(x["shift"]), x["zigzag"])
                                       for x in d["digits"]), d["merge"], d["kernel"],
                        tuple(tuple(r) for r in d["routes"])) for d in pj["families"])
    return Program(fams, (), tuple(tuple(c) for c in pj["choice"]), tuple(pj["fences"]))


def priced(cs, mesh, plan, m, tab, blocks):
    try:
        r = price(cs, plan, m, tab, blocks)
    except (Illegal, ValueError) as ex:
        return dict(error=f"{type(ex).__name__}: {ex}"[:300])
    if blocks.fallback:
        raise AssertionError(f"roofline pieces {dict(blocks.fallback)}")
    return dict(s1_ms=r.makespan * 1e3, **{k: r.breakdown[k] * 1e3 for k in PARTS})


def job(task):
    kind, key, cn, ms, payload = task
    cs, m, tab, blocks, cg = env(cn)
    mesh = MESH_NAMES[ms]
    t0 = time.perf_counter()
    out = {}
    if kind == "expert":
        label, knobs, axes = payload
        make = next(mk for lb, kn, mk in E.programs(cs, mesh) if lb == label and kn == knobs)
        fused, _ = fuse(cs, mesh, make(), m, tab, blocks)
        prog = replace(fused, params=starts(cs, mesh, axes))
        for fence in ("fenced", "fence-free"):
            p = prog if fence == "fenced" else replace(prog, fences=())
            for pipe, q in (("fused", p), ("unfused", own(p))):
                out[f"{fence}|{pipe}"] = priced(cs, mesh, lower(cs, mesh, q), m, tab, blocks)
    elif kind == "m3":
        mp, axes = payload
        mp = macro(mp)
        for fence in ("fenced", "fence-free"):
            x = mp if fence == "fenced" else replace(mp, fences=())
            u = unpack(cg, x)
            for pipe, q in (("fused", fuse(cs, mesh, u, m, tab, blocks)[0]), ("unfused", own(u))):
                out[f"{fence}|{pipe}"] = priced(cs, mesh, lower(cs, mesh, replace(q, params=starts(cs, mesh, axes))),
                                                m, tab, blocks)
    else:
        out["as executed|unfused"] = priced(cs, mesh, plan_from(payload), m, tab, blocks)
    return key, out, time.perf_counter() - t0


def tasks():
    out = []
    for cn, ms in CONFIGS:
        t = f"{cn}_{ms}"
        b = json.load(open(os.path.join(F, "m0c", "out", "2_baseline", f"b_baseline_{t}.json")))
        fe = json.load(open(os.path.join(F, "m0c", "out", "3_fence", f"fence_{t}.json")))
        free = {(r["program"], json.dumps(r["knobs"], sort_keys=True)): r for r in fe["rows"]}
        for p in b["programs"]:
            if "best" not in p:
                continue
            k = (p["program"], json.dumps(p["knobs"], sort_keys=True))
            out.append(("expert", f"expert|{t}|{p['program']} {k[1]}", cn, ms, (p["program"], p["knobs"],
                                                                               p["best"]["params"])))
            fr = free.get(k)
            if fr is not None and not fr["same_program"]:
                out.append(("expert", f"expert-fencefree-starts|{t}|{p['program']} {k[1]}", cn, ms,
                            (p["program"], p["knobs"], fr["best"]["params"])))
        r = json.load(open(os.path.join(F, "m3_final", t, f"twostage_{t}_full.json")))
        for name, x in r["programs"].items():
            out.append(("m3", f"m3_final|{t}|{name}", cn, ms, (x["macro_program"], x["starts"])))
    paths = sorted(glob.glob(os.path.join(F, "m4_prep", "plans", "*.json")) +
                   glob.glob(os.path.join(F, "m4_final", "plans", "C4_2x4", "*.json")) +
                   glob.glob(os.path.join(F, "m4_final", "plans", "consolidated", "*", "*.json")))
    for p in paths:
        d = json.load(open(p))
        out.append(("plan", f"measured|{os.path.relpath(p, F)}", d["case"], d["mesh"], d["plan"]))
    return out


def main(out, procs):
    todo = tasks()
    t0 = time.perf_counter()
    with Pool(procs) as pool:
        res = {k: dict(prices=v, seconds=s) for k, v, s in pool.imap_unordered(job, todo, chunksize=1)}
    errors = {k: {x: y["error"] for x, y in v["prices"].items() if "error" in y} for k, v in res.items()}
    errors = {k: v for k, v in errors.items() if v}
    print(f"{len(todo)} items ({sum(len(v['prices']) for v in res.values())} pricings) in "
          f"{time.perf_counter() - t0:.0f} s on {procs} processes; items with a failed pricing: {len(errors)}")
    for k, v in sorted(errors.items())[:40]:
        print(f"    {k}: {v}")
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 16)
