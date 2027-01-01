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
from dataclasses import replace

from autokernel.compiler.ir.tasks import Compute, Merge, Move
from proto.ir_study.common import catalog as C
from autokernel.compiler.artifacts import (
    box_from, box_json, cov_from, cov_json, load, plan_from, plan_json, program_from_json, program_json,
    report_json, task_from, task_json,
)
from proto.ir_study.ir_c import programs as P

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


def unfused(prog):
    return replace(prog, mappings=tuple(replace(f, kernel="own") if f.kernel.startswith("group:") else f
                                        for f in prog.mappings))


def make(cs, mesh, program, knobs):
    """experts.programs' maker of (program, knobs)"""
    if program == "head_chunked_ulysses":
        return P.head_chunked_ulysses(cs, mesh)
    return P.program(cs, mesh, program, **knobs)


def placed_weights(cs, prog):
    """the weights the program's lowering places (b_baseline.weights): model weights its computed ops read, and the
    resident weights its G' takes for a class some computed op reads"""
    from proto.ir_study.ir_c.lower import computed
    choice = {**cs.choice, **dict(prog.graph_selection)}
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
            t = price(cs, lower(cs, mesh, replace(prog, parameter_placement=combo)), m, tab, blocks).makespan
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
            out[label] = (name, replace(prog, parameter_placement=params), dict(source="enumerated unfused (b_baseline rule)",
                                                                    combos=rows))
        else:
            rec = base[(key[0], json.dumps(key[1], sort_keys=True))]["best"]["params"]
            prog = replace(make(cs, mesh, *key), parameter_placement=one_n(cs, mesh, rec))
            out[label] = (name, prog, dict(source="b_baseline.json best (fused enumeration)", recorded=rec))
    return out


# ----------------------------------------------------------------------------------------------- JSON
def _training_plan(space, layers, name):
    """Select from a newly built spatial space without any saved programs or schedules."""
    from proto.ir_study.common.cases import mesh_name
    from proto.ir_study.ir_c._refine import _refine

    score, program, run = _refine(space, layers, ("X1", "dX1"))[0]
    print("selected stack score", score, flush=True)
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
              f"params {[[w, [x.axis for x in d]] for w, d in prog.parameter_placement]}", flush=True)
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
