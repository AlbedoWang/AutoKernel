"""M3b: does one M6_BlockReshard move reach the early run's step-probe target?  Per early run_twostage.py output
(fullayer/m3/early/out/<case>_<mesh>/twostage_*_full.json): its #1's macro program P, the expert best's E; the target
T = P with every MacroOp whose family differs from E's set to E's (step_probe.py's "all -> expert's" row, no fence).
Every M6 move from P, enumerated (Moves.region: each MacroOp with another SpatialSpace option, each such option, both
directions, each REGION_SIZES limit): the moves whose program equals T, else the fewest MacroOps left differing from
T and a move leaving that few.  Then whether M5_Fence (Moves.fence before E's fence MacroOp) on T gives E.
usage (README section 5 environment): python -P reach_probe.py OUT.json RESULT.json"""
import json
import os
import sys
from dataclasses import replace

from proto.ir_study.common.cases import MESH_NAMES, case
from proto.ir_study.ir_c import lns
from proto.ir_study.ir_c.coarsen import coarsen

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "m3", "early"))
from fence_probe import macro  # noqa: E402


def main(path, result):
    rec = json.load(open(path))
    cs = case(rec["case"], rec["size"])
    mesh = MESH_NAMES[rec["mesh"]]
    cg = coarsen(cs)
    mv = lns.Moves(cg, mesh)
    P = macro(rec["programs"]["search_1"]["macro_program"])
    E = macro(rec["programs"]["expert_best"]["macro_program"])
    fp, fe = {f.op: f for f in P.families}, {f.op: f for f in E.families}
    diff = sorted(n for n in fp if n in fe and fp[n] != fe[n])
    T = replace(P, families=tuple(fe[f.op] if f.op in diff else f for f in P.families))
    ft = {f.op: f for f in T.families}
    moves = hits = 0
    best = (len(diff) + 1, None)
    for name in sorted(fp):
        for opt in mv.options(name):
            if opt == lns._spatial(fp[name]):
                continue
            for direction, edges in (("downstream", mv.down), ("upstream", mv.up)):
                for size in lns.REGION_SIZES:
                    out = mv.region(fp, name, opt, edges, size)
                    if not all(mv.legal(f) for f in out.values()):
                        continue
                    moves += 1
                    left = sum(1 for n in ft if out.get(n, fp[n]) != ft[n])
                    if left == 0:
                        hits += 1
                    if left < best[0]:
                        best = (left, dict(target=name, option=[[d.axis, d.n, d.role, d.zigzag] for d in opt],
                                           direction=direction, size=size, region=sorted(out)))
    fenced = replace(T, fences=mv.fence(T, E.fences[0])) if E.fences else T
    print(f"{rec['case']} {rec['mesh']}: #1 {rec['programs']['search_1']['s1_ms']:.3f} ms; MacroOps differing from the "
          f"expert best: {diff}")
    print(f"M6 moves from the #1 (legal, enumerated): {moves}; moves reaching T exactly: {hits}; fewest MacroOps left "
          f"differing from T: {best[0]} by {json.dumps(best[1])}")
    print(f"M5_Fence before {list(E.fences)} on T gives the expert best's macro program: "
          f"{lns.canonical(fenced) == lns.canonical(E)}")
    json.dump(dict(differing=diff, moves=moves, hits=hits, fewest_left=best[0], best_move=best[1],
                   fence_on_target_is_expert=lns.canonical(fenced) == lns.canonical(E)), open(result, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
