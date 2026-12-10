"""M4 preparation: plan JSONs of a few full-layer expert programs for h100_anchor/execute.py (the plans.py record format:
label, name, case, mesh, program, weights, plan, s1).  Each program is ir_c/experts.programs' own for the case and mesh,
at its own weight placement (the placements programs.py writes, as M0 lowered and priced them), unfused (every plan the
anchor executes is unfused: plans.py), lowered and priced by S1 (common/cost.price) here.  Printed per plan: S1 and its
breakdown, every move group S1 realizes with NCCL (kind, members) and the member sets the executor makes process groups
for (Executor.__init__: one per sorted member set).
usage (README section 5 environment): python -P m4_plans.py OUT_DIR --case C4|C6 --mesh 8|2x4|4x2 LABEL ...
  LABEL: an experts.programs label with knobs {} (e.g. "tpsp|sp", "ulysses|sp", "cm_asynctp"); `scan`: no plan written,
  every expert program of the case and mesh (knobs included) priced, its NCCL groups' member sets listed.
  --realize nccl:KIND: every move group of fewer devices than the mesh with that NCCL option realized with it, every
  other group as S1 chose (common/cost.price(realized=): S1 of that realization; the plan's name gets a suffix) -- to
  run the executor's subgroup collectives on a plan whose S1 prefers the copy engine"""
import argparse
import json
import os
import re

from autokernel.mesh.ir import Mesh
from autokernel.price.machine import load
from proto.ir_study.common.cases import add_target_args, case, mesh_name, target
from proto.ir_study.common.cost import Blocks, price
from proto.ir_study.h100_anchor.plans import plan_from, plan_json, program_json, report_json
from proto.ir_study.ir_c import experts as E
from proto.ir_study.ir_c.lower import lower


def scan(cs, mesh, m, tab, blocks):
    """every expert program: S1 and the member sets of the move groups it realizes with NCCL"""
    for label, knobs, make in E.programs(cs, mesh):
        try:
            r = price(cs, lower(cs, mesh, make()), m, tab, blocks)
        except Exception as e:  # noqa: BLE001  (listed, as experts.py lists the programs it cannot build)
            print(f"{label} {knobs}: not applicable: {type(e).__name__}: {str(e)[:120]}", flush=True)
            continue
        world = Mesh(tuple(mesh)).world
        nccl = sorted({(g.chosen, tuple(g.members)) for g in r.groups if g.chosen.startswith("nccl:")})
        sub = [x for x in nccl if len(x[1]) < world]
        # subgroup move groups with a reducing NCCL option S1 did not choose (the CE realization was cheaper)
        cand = sorted({(k, tuple(g.members)) for g in r.groups if g.n < world and not g.chosen.startswith("nccl:")
                       for k in g.options if k in ("nccl:reduce-scatter", "nccl:all-reduce")})
        print(f"{label} {knobs}: S1 {r.makespan * 1e3:.3f} ms; NCCL groups {nccl}; subgroup {bool(sub)}; subgroup "
              f"reducing options not chosen {cand}", flush=True)


def main(out_dir, case_name, mesh, labels, realize=None):
    os.makedirs(out_dir, exist_ok=True)
    cs = case(case_name, "full")
    m, tab = load("h100x8")
    blocks = Blocks(cs, m, tab)
    if labels == ["scan"]:
        return scan(cs, mesh, m, tab, blocks)
    makes = {label: make for label, knobs, make in E.programs(cs, mesh) if not knobs}
    for k, label in enumerate(labels):
        prog = makes[label]()
        name = re.sub(r"[^A-Za-z0-9]+", "_", label).strip("_")
        plan = lower(cs, mesh, prog, name)
        if plan_from(plan_json(plan)).tasks != plan.tasks:
            raise AssertionError(f"{label}: the plan JSON does not round-trip")
        r = price(cs, plan, m, tab, blocks)
        if realize:
            world = Mesh(tuple(mesh)).world
            forced = {tuple(sorted(g.moves)): realize for g in r.groups if g.n < world and realize in g.options}
            if not forced:
                raise SystemExit(f"{label}: no move group of fewer than {world} devices has the option {realize}")
            r = price(cs, plan, m, tab, blocks, realized={**{tuple(sorted(g.moves)): g.chosen for g in r.groups},
                                                          **forced})
            name += "_" + re.sub(r"[^A-Za-z0-9]+", "_", realize)
        rec = dict(label=chr(ord("a") + k), name=name, case=case_name, mesh=mesh_name(mesh),
                   program=program_json(prog), weights=dict(source="the program's own placement (ir_c/programs.py)"),
                   plan=plan_json(plan), s1=report_json(r))
        path = os.path.join(out_dir, f"{case_name}_{mesh_name(mesh)}_{name}.json")
        json.dump(rec, open(path, "w"))
        b = r.breakdown
        nccl = [g for g in r.groups if g.chosen.startswith("nccl:")]
        keys = sorted({tuple(sorted(g.members)) for g in nccl})
        print(f"{label}: {path}; S1 {r.makespan * 1e3:.3f} ms (compute {b['compute'] * 1e3:.3f}, merge "
              f"{b['merge'] * 1e3:.3f}, NCCL {b['nccl'] * 1e3:.3f}, CE {b['ce'] * 1e3:.3f}, wait comm "
              f"{b['wait_comm'] * 1e3:.3f}, wait devices {b['wait_devices'] * 1e3:.3f}); tasks {len(plan.tasks)}; move "
              f"groups {len(r.groups)}, NCCL {len(nccl)}; process groups the executor makes: {keys}", flush=True)
        for g in nccl:
            print(f"    {g.chosen} {g.tensor} step {g.step}: members {list(g.members)} (n {g.n}), "
                  f"{len(g.moves)} moves", flush=True)
    print(f"roofline attention pieces (Blocks.fallback): {sum(blocks.fallback.values())}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    add_target_args(ap)
    ap.add_argument("labels", nargs="+")
    ap.add_argument("--realize", default=None)
    args = ap.parse_args()
    main(args.out, *target(args), args.labels, args.realize)
