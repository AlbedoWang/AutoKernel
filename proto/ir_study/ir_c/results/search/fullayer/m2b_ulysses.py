"""M2b diagnostic for M3 (no fix): the Ulysses-type Stage 1 program -- the static SPMD baseline with the default G'
(spatial_milp.static_spmd over the pruned view: its attention takes the heads over all eight devices) -- against the
expert EXPERT (experts.programs) mapped to a macro program (coarsen.macro_program), per MacroOp: equal family or not
(digits, merge, routes), contracting or not, and the fences; S1 by the pipeline unpack -> milp.fuse ->
weight_coord_descent -> S1 of both, of every one-MacroOp swap -- the skeleton with that MacroOp's family taken from
the expert, and the expert with it taken from the skeleton --, and of group swaps: the skeleton with the expert's
fences, with the expert's families on the differing contracting MacroOps before the attention / after it (with and
without the fences), and with all of the expert's differing families (PROCS processes).
usage: python -P m2b_ulysses.py OUT.json EXPERT PROCS --case CASE --mesh {8,2x4,4x2}  (README section 5 environment)"""
import argparse
import json
from dataclasses import replace
from multiprocessing import Pool

from autokernel.price.machine import load
from proto.ir_study.common.cases import add_target_args, case, mesh_name, target
from proto.ir_study.ir_c import experts as E
from proto.ir_study.ir_c.coarsen import coarsen, macro_program, unpack
from proto.ir_study.ir_c.milp import fuse
from proto.ir_study.ir_c.spatial import SpatialSpace
from proto.ir_study.ir_c.spatial_milp import MacroView, static_spmd
from proto.ir_study.ir_c.weights import weight_coord_descent

_W = {}


def pipeline(mp):
    cs, cg, mesh, m, tab, blocks = (_W[k] for k in ("cs", "cg", "mesh", "m", "tab", "blocks"))
    fused, _ = fuse(cs, mesh, unpack(cg, mp), m, tab, blocks)
    wc = weight_coord_descent(cs, mesh, fused, m, tab, blocks)
    return wc.s1, wc.breakdown


def fam_str(f):
    return [(d.axis, d.n, d.role, d.zigzag, d.shift) for d in f.digits], f.merge, list(f.routes)


def main(out, expert, procs, name, mesh):
    cs = case(name, "full")
    cg = coarsen(cs)
    m, tab = load("h100x8")
    sp = SpatialSpace(cg, mesh, m, tab, procs=procs)
    sk = static_spmd(MacroView(sp, prune=True), log=lambda *_: None)["default"]["macro_program"]
    ex = macro_program(cg, next(mk for lb, kn, mk in E.programs(cs, mesh) if lb == expert and not kn)())
    a, b = {f.op: f for f in sk.families}, {f.op: f for f in ex.families}
    diff = [mc.name for mc in cg.macros if (mc.name in a) != (mc.name in b)
            or mc.name in a and fam_str(a[mc.name]) != fam_str(b[mc.name])]
    print(f"{name} {mesh_name(mesh)}: the static SPMD (default G') program vs {expert}: {len(diff)} of "
          f"{len(set(a) | set(b))} MacroOps differ; fences {list(sk.fences)} vs {list(ex.fences)}; G' "
          f"{list(sk.choice)} "
          f"vs {list(ex.choice)}", flush=True)
    for x in diff:
        mc = cg.macro_by_name[x]
        print(f"  {x} ({'contracting' if mc.is_contracting else 'non-contracting'}, {len(mc.ops)} ops): skeleton "
              f"{fam_str(a[x]) if x in a else '-'} | expert {fam_str(b[x]) if x in b else '-'}", flush=True)
    progs = [("skeleton", sk), (expert, ex)]
    for x in diff:
        if x in a and x in b:
            progs.append((f"skeleton with {x} from {expert}", replace(sk, families=tuple(
                b[x] if f.op == x else f for f in sk.families))))
            progs.append((f"{expert} with {x} from the skeleton", replace(ex, families=tuple(
                a[x] if f.op == x else f for f in ex.families))))
    progs.append((f"{expert} without its fences", replace(ex, fences=())))
    pos = {mc.name: k for k, mc in enumerate(cg.macros)}
    att = next(mc.name for mc in cg.macros if mc.is_contracting and any(
        cs.g.op_by_name(op).kind == "attention" for op in mc.ops) and mc.name in a)

    def swap(names, fences):
        return replace(sk, families=tuple(b[f.op] if f.op in names and f.op in b else f for f in sk.families),
                       fences=fences)
    before = {x for x in diff if pos[x] < pos[att]}
    after = {x for x in diff if pos[x] > pos[att]}
    progs += [("skeleton with the expert's fences", swap(set(), ex.fences)),
              ("skeleton with the expert's MacroOps before the attention", swap(before, ())),
              ("skeleton with the expert's MacroOps after the attention", swap(after, ())),
              ("skeleton with the expert's MacroOps after the attention and its fences", swap(after, ex.fences)),
              ("skeleton with every differing MacroOp of the expert, no fences", swap(set(diff), ())),
              ("skeleton with every differing MacroOp of the expert and its fences", swap(set(diff), ex.fences))]
    _W.update(cs=cs, cg=cg, mesh=mesh, m=m, tab=tab, blocks=sp.blocks)
    with Pool(procs) as pool:
        res = pool.map(pipeline, [p for _, p in progs], chunksize=1)
    rows = []
    for (label, _), (s1, bd) in zip(progs, res):
        rows.append(dict(program=label, s1=s1, breakdown=bd))
        print(f"{label}: pipeline S1 {s1 * 1e3:.3f} ms (compute {bd['compute'] * 1e3:.3f}, merge "
              f"{bd['merge'] * 1e3:.3f}, NCCL {bd['nccl'] * 1e3:.3f}, CE {bd['ce'] * 1e3:.3f}, wait comm "
              f"{bd['wait_comm'] * 1e3:.3f}, wait devices {bd['wait_devices'] * 1e3:.3f})", flush=True)
    json.dump(dict(case=name, mesh=mesh_name(mesh), expert=expert, differ=diff,
                   skeleton={x: fam_str(f) for x, f in a.items()},
                   expert_families={x: fam_str(f) for x, f in b.items()},
                   rows=rows), open(out, "w"), indent=1, default=str)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("expert")
    ap.add_argument("procs", type=int)
    add_target_args(ap)
    args = ap.parse_args()
    main(args.out, args.expert, args.procs, *target(args))
