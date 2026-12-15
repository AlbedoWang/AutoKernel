"""H100 anchor calibration, step 1: the seven C2 plans (full size, flat 8, bf16, 1/N weight starts, UNFUSED) lowered by
ir_c/lower.py and priced by S1 (common/cost.py), written as JSON the GPU harness (execute.py) runs task by task.

  a  the D3 S1 winner: results/search/step3/d3/C2_8_factored.json rows_[0] (head-chunked Ulysses with the
     dominance-substituted Q / K / V projections), its own 1/N weight starts
  b  the K RoPE after the all-to-all variant: results/search/cp3c/C2_8_experts.json rows_[0]; its 1/N weight starts
     enumerated as results/search/step3/b_baseline.py does (every combination of space.param_options over the weights
     its lowering places), the best by S1 of the unfused plan
  c-g  head_chunked_ulysses, ulysses, agkv zigzag, ring zigzag, mercury: programs.py as experts.programs makes them,
     with the best 1/N placement results/search/step3/b/b_baseline.json records for them
Unfused: every "group:<name>" kernel back to "own" (one library launch per task, no per-edge fusion).
Held-out set (`--held-out`, the calibration's step 4): h fsdp+ulysses, i passq zigzag, j tpsp, k asynctp chunks 4 (with
their b_baseline.json best 1/N placements), l the D4 search winner (results/search/step3/d4/starts/C2_8_factored.json
rows_[0], S1 rank 1, its own 1/N starts), unfused alike.

The JSON holds the case and mesh it was written for (top-level `case`, `mesh`: the --case / --mesh names of the run
scripts, which execute.py builds its Case and Mesh from), the Plan (tasks in plan order, inputs, outputs, choice) and
S1's Report: makespan, the critical device's breakdown, every move group with the realization S1 chose
(common/cost._group: "ce" or "nccl:<kind>") and every timeline node.
These plans are C2's: a frozen sub-layer (CLAUDE.md, Hard Scope Gate), written only with --legacy-sublayer-override.
usage: python -P -m proto.ir_study.h100_anchor.plans OUT_DIR [--held-out] --legacy-sublayer-override
       (README section 5 environment)"""
from __future__ import annotations

import itertools
import json
import os
import sys
from dataclasses import asdict, replace

from proto.ir_study.common import catalog as C
from proto.ir_study.common.plan import Box, Compute, Merge, Move, Plan
from proto.ir_study.ir_c import programs as P
from proto.ir_study.ir_c.ir import Digit, Family, Program

RESULTS = os.path.join(os.path.dirname(__file__), "..", "ir_c", "results", "search")
D3 = os.path.join(RESULTS, "step3", "d3", "C2_8_factored.json")
CP3C = os.path.join(RESULTS, "cp3c", "C2_8_experts.json")
BASELINE = os.path.join(RESULTS, "step3", "b", "b_baseline.json")
D4 = os.path.join(RESULTS, "step3", "d4", "starts", "C2_8_factored.json")
# label -> (name, b_baseline (program, knobs) or None, maker); the makers are experts.programs' (no gurobipy import)
SPECS = {
    "a": ("d3_winner", None),
    "b": ("cp3c_k_rope_after_a2a", None),
    "c": ("head_chunked_ulysses", ("head_chunked_ulysses", {})),
    "d": ("ulysses", ("ulysses", {})),
    "e": ("agkv_zigzag", ("agkv", {"zigzag": True})),
    "f": ("ring_zigzag", ("ring", {"zigzag": True})),
    "g": ("mercury", (C.MERCURY_HYBRID, {})),
}
HELD_OUT = {
    "h": ("fsdp_ulysses", ("fsdp+ulysses", {})),
    "i": ("passq_zigzag", ("passq", {"zigzag": True})),
    "j": ("tpsp", ("tpsp", {})),
    "k": ("asynctp_chunks4", ("asynctp", {"chunks": 4})),
    "l": ("d4_winner", None),
}


def program_json(prog):
    """ir_c/search.program_json (not imported: search.py needs gurobipy)"""
    return dict(families=[asdict(f) for f in prog.families], params=[[w, [asdict(d) for d in ds]]
                                                                      for w, ds in prog.params],
                choice=list(prog.choice), fences=list(prog.fences))


def program_from_json(d):
    """inverse of program_json"""
    def digits(ds):
        return tuple(Digit(x["axis"], x["n"], x["role"], tuple(x["shift"]), x["zigzag"]) for x in ds)
    fams = tuple(Family(f["op"], digits(f["digits"]), f["merge"], f["kernel"], tuple(tuple(r) for r in f["routes"]))
                 for f in d["families"])
    return Program(fams, tuple((w, digits(ds)) for w, ds in d["params"]), tuple(tuple(c) for c in d["choice"]),
                   tuple(d["fences"]))


def unfused(prog):
    return replace(prog, families=tuple(replace(f, kernel="own") if f.kernel.startswith("group:") else f
                                        for f in prog.families))


def make(cs, mesh, program, knobs):
    """experts.programs' maker of (program, knobs)"""
    if program == "head_chunked_ulysses":
        return P.head_chunked_ulysses(cs, mesh)
    return P.program(cs, mesh, program, **knobs)


def placed_weights(cs, prog):
    """the weights the program's lowering places (b_baseline.weights): model weights its computed ops read, and the
    resident weights its G' takes for a class some computed op reads"""
    from proto.ir_study.ir_c.lower import computed
    choice = {**cs.choice, **dict(prog.choice)}
    read = {t for op in computed(cs, choice) for t in cs.g.op_by_name(op).inputs}
    out = [w for w in cs.params if w in read]
    return out + [n for c, n in choice.items() if n in cs.params and c in read and n not in out]


def one_n(cs, mesh, recorded):
    """b_baseline's recorded placement [[weight, [axis per mesh dim]], ...] as program params (space.param_options'
    digits with those axes; exactly one option matches)"""
    from proto.ir_study.ir_c import space as SP
    out = []
    for w, axes in recorded:
        hit = [d for d in SP.param_options(cs.g, w, mesh) if [x.axis for x in d] == axes]
        if len(hit) != 1:
            raise ValueError(f"{w}: {len(hit)} 1/N options with axes {axes}")
        out.append((w, hit[0]))
    return tuple(out)


def best_one_n(cs, mesh, prog, m, tab, blocks):
    """b_baseline's enumeration on `prog` (unfused): every combination of 1/N starts of the weights it places, lowered
    and priced; -> (best params, [(params axes, makespan or error)])"""
    from autokernel.mesh.ir import Illegal
    from proto.ir_study.common.cost import price
    from proto.ir_study.ir_c import space as SP
    from proto.ir_study.ir_c.lower import lower
    ws = placed_weights(cs, prog)
    rows, best = [], None
    for combo in itertools.product(*[[(w, d) for d in SP.param_options(cs.g, w, mesh)] for w in ws]):
        try:
            t = price(cs, lower(cs, mesh, replace(prog, params=combo)), m, tab, blocks).makespan
        except (Illegal, ValueError, IndexError) as ex:
            rows.append(([[w, [x.axis for x in d]] for w, d in combo], f"{type(ex).__name__}: {ex}"[:200]))
            continue
        rows.append(([[w, [x.axis for x in d]] for w, d in combo], t))
        if best is None or t < best[1]:
            best = (combo, t)
    return best[0], rows


def programs(cs, mesh, m, tab, blocks, specs=SPECS):
    """label -> (name, unfused program, how its weight starts were chosen)"""
    base = {(p["program"], json.dumps(p["knobs"], sort_keys=True)): p for p in json.load(open(BASELINE))["programs"]}
    out = {}
    for label, (name, key) in specs.items():
        if label in ("a", "l"):
            src = D3 if label == "a" else D4
            prog = unfused(program_from_json(json.load(open(src))["rows_"][0]["program"]))
            out[label] = (name, prog, dict(source=("d3" if label == "a" else "d4/starts") + " rows_[0] params (1/N)"))
        elif label == "b":
            prog = unfused(program_from_json(json.load(open(CP3C))["rows_"][0]["program"]))
            params, rows = best_one_n(cs, mesh, prog, m, tab, blocks)
            out[label] = (name, replace(prog, params=params), dict(source="enumerated unfused (b_baseline rule)",
                                                                    combos=rows))
        else:
            rec = base[(key[0], json.dumps(key[1], sort_keys=True))]["best"]["params"]
            prog = replace(make(cs, mesh, *key), params=one_n(cs, mesh, rec))
            out[label] = (name, prog, dict(source="b_baseline.json best (fused enumeration)", recorded=rec))
    return out


# ----------------------------------------------------------------------------------------------- JSON
def box_json(b):
    return [[a, [list(iv) for iv in ivs]] for a, ivs in b.ranges]


def box_from(j):
    return Box(tuple((a, tuple(tuple(iv) for iv in ivs)) for a, ivs in j))


def cov_json(cov):
    if cov is None:
        return None
    return {"box": box_json(cov)} if isinstance(cov, Box) else {"boxes": [box_json(b) for b in cov]}


def cov_from(j):
    if j is None:
        return None
    return box_from(j["box"]) if "box" in j else tuple(box_from(b) for b in j["boxes"])


def task_json(t):
    if isinstance(t, Compute):
        return dict(kind="compute", dev=t.dev, op=t.op, region=box_json(t.region), step=t.step, kernel=t.kernel)
    if isinstance(t, Merge):
        return dict(kind="merge", dev=t.dev, tensor=t.tensor, box=box_json(t.box), step=t.step, kernel=t.kernel)
    return dict(kind="move", tensor=t.tensor, box=box_json(t.box), src=t.src, dst=t.dst, step=t.step, via=t.via,
                coverage=cov_json(t.coverage))


def task_from(j):
    if j["kind"] == "compute":
        return Compute(j["dev"], j["op"], box_from(j["region"]), j["step"], j["kernel"])
    if j["kind"] == "merge":
        return Merge(j["dev"], j["tensor"], box_from(j["box"]), j["step"], j["kernel"])
    return Move(j["tensor"], box_from(j["box"]), j["src"], j["dst"], j["step"], j["via"], cov_from(j["coverage"]))


def plan_json(plan):
    places = lambda d: {t: [[dev, box_json(b)] for dev, b in v] for t, v in d.items()}      # noqa: E731
    return dict(case=plan.case, mesh=[list(x) for x in plan.mesh], name=plan.name, choice=plan.choice,
                inputs=places(plan.inputs), outputs=places(plan.outputs), tasks=[task_json(t) for t in plan.tasks])


def plan_from(j):
    places = lambda d: {t: [(dev, box_from(b)) for dev, b in v] for t, v in d.items()}      # noqa: E731
    return Plan(j["case"], tuple(tuple(x) for x in j["mesh"]), [task_from(t) for t in j["tasks"]],
                places(j["inputs"]), places(j["outputs"]), dict(j["choice"]), j["name"])


def report_json(r):
    return dict(makespan=r.makespan, critical=r.critical, breakdown=r.breakdown, busy=r.busy,
                peak_bytes=r.peak_bytes, weight_bytes=r.weight_bytes,
                groups=[dict(tensor=g.tensor, step=g.step, moves=g.moves, members=list(g.members), n=g.n, kind=g.kind,
                             options=g.options, ce_into=g.ce_into, chosen=g.chosen) for g in r.groups],
                nodes=[dict(name=n.name, kind=n.kind, res=[list(x) for x in n.res], order=list(n.order), tasks=n.tasks,
                            deps=sorted(n.deps), dur=n.dur, saved=n.saved, start=n.start, finish=n.finish,
                            after=n.after) for n in r.nodes])


def load(path):
    """(Plan, the S1 report dict, the record) of a JSON this module wrote"""
    d = json.load(open(path))
    return plan_from(d["plan"]), d["s1"], d


def _training_candidate(space, path):
    """Restore a scheduled full-layer parent, rejecting stale placements or incompatible prices."""
    from proto.ir_study.common import cost
    from proto.ir_study.ir_c.lower import lower

    plan, report, record = load(path)
    program = program_from_json(record["program"])
    if plan != lower(space.case, space.mesh, program, plan.name):
        raise ValueError(f"{path}: program and plan disagree")
    fixed = {tuple(sorted(g["moves"])): g["chosen"] for g in report["groups"]}
    run = cost._Run(space.case, plan, space.blocks, fixed)
    for node, old in zip(run.nodes, report["nodes"], strict=True):
        node.order = tuple(old["order"])
    cost.schedule(run.nodes)
    if space.blocks.fallback or json.loads(json.dumps(report_json(run.report()))) != report:
        raise ValueError(f"{path}: training parent failed S1 replay")
    return program, run


def _training_plan(space, paths, layers, name):
    """Use the anchor record format for the first automatic choice, before any GPU timing."""
    from proto.ir_study.common.cases import mesh_name
    from proto.ir_study.ir_c._refine import _refine

    parents = [_training_candidate(space, path) for path in paths]
    _, program, run = _refine(space, parents, layers, ("X1", "dX1"))[0]
    return dict(label=name, name=name, case=space.case.name, mesh=mesh_name(space.mesh),
                program=program_json(program), plan=plan_json(run.plan), s1=report_json(run.report()))


def main(out_dir, held_out=False, override=False):
    from autokernel.price.machine import load as machine
    from proto.ir_study.common.cases import MESHES, case, full_layer_gate, mesh_name
    full_layer_gate("C2", override)
    from proto.ir_study.common.cost import Blocks, price
    from proto.ir_study.ir_c.lower import lower
    os.makedirs(out_dir, exist_ok=True)
    mesh = MESHES[0]
    cs = case("C2", "full")
    m, tab = machine("h100x8")
    blocks = Blocks(cs, m, tab)
    rows = []
    for label, (name, prog, how) in programs(cs, mesh, m, tab, blocks, HELD_OUT if held_out else SPECS).items():
        plan = lower(cs, mesh, prog, name)
        r = price(cs, plan, m, tab, blocks)
        if plan_from(plan_json(plan)).tasks != plan.tasks:
            raise AssertionError(f"{label}: the plan JSON does not round-trip")
        rec = dict(label=label, name=name, case=cs.name, mesh=mesh_name(mesh), program=program_json(prog),
                   weights=how, plan=plan_json(plan), s1=report_json(r))
        json.dump(rec, open(os.path.join(out_dir, f"{label}_{name}.json"), "w"))
        b = r.breakdown
        chosen = sorted({(g.tensor, g.kind, g.chosen) for g in r.groups})
        rows.append(f"| {label} | {name} | {r.makespan * 1e3:.3f} | {b['compute'] * 1e3:.3f} | {b['merge'] * 1e3:.3f} | "
                    f"{b['nccl'] * 1e3:.3f} | {b['ce'] * 1e3:.3f} | {b['wait_comm'] * 1e3:.3f} | "
                    f"{b['wait_devices'] * 1e3:.3f} | {b['kernels']} | {b['launch'] * 1e3:.4f} | "
                    f"{sum(isinstance(t, Compute) for t in plan.tasks)} / {sum(isinstance(t, Move) for t in plan.tasks)}"
                    f" / {sum(isinstance(t, Merge) for t in plan.tasks)} | {len(r.groups)} |")
        print(f"{label} {name}: S1 {r.makespan * 1e3:.4f} ms; weights {how['source']}; "
              f"params {[[w, [x.axis for x in d]] for w, d in prog.params]}", flush=True)
        for t, kind, ch in chosen:
            n = sum(1 for g in r.groups if (g.tensor, g.kind, g.chosen) == (t, kind, ch))
            print(f"    {n:3d} group(s) {t} {kind} -> {ch}", flush=True)
        if label == "b":
            for axes, t in how["combos"]:
                print(f"    1/N combo {axes}: {t if isinstance(t, str) else f'{t * 1e3:.4f} ms'}", flush=True)
    print("\n| plan | name | S1 ms | compute | merge | NCCL | CE | wait comm | wait devices | launches | launch ms | "
          "computes / moves / merges | move groups |\n|" + "---|" * 13)
    print("\n".join(rows))


if __name__ == "__main__":
    main(sys.argv[1], "--held-out" in sys.argv[2:], "--legacy-sublayer-override" in sys.argv[2:])
