"""Step 3 item C: the factored encoding (factored.py) with x fixed to each evaluation program, against S1 (C2 full, flat
8, h100x8 model values), as T3 does for the exact encoding.  Per program (experts.py's, fused as NOTES_search.md section
10.3 by milp.fuse; weights where the program places them): its families mapped to skeleton-level options (local
digits and zigzag stripped, merge and routes kept; the factored option resolves local digits and zigzag by its own
rule), the factored space over those options only, FMILP in fixed mode (T, the program's fused edges), and S1 of
  (a) the program as written (fused), and
  (b) the program the factored option stands for (FMILP.program(): the resolved families, the same fusion),
with MILP / S1 for both; MILP / S1 > 1 is flagged (the factored encoding is not a relaxation).
usage: python -P c_experts.py OUT.json [LABEL ...]  (README section 5 environment; labels: a subset, for development)"""
import json
import sys
import time
from dataclasses import replace

from autokernel.mesh.ir import Illegal
from autokernel.price.machine import load
from proto.ir_study.common.cases import MESHES, case
from proto.ir_study.common.cost import Blocks, price
from proto.ir_study.ir_c import experts as E
from proto.ir_study.ir_c.factored import FMILP, FSpace, strip
from proto.ir_study.ir_c.lower import lower
from proto.ir_study.ir_c.milp import US, fuse

MESH = MESHES[0]


def main(out, labels=()):
    cs = case("C2", "full")
    m, tab = load("h100x8")
    blocks = Blocks(cs, m, tab)
    rows = []
    for label, knobs, make in E.programs(cs, MESH):
        if labels and label not in labels:
            continue
        name = f"{label} {knobs}"
        try:
            prog = make()
            lower(cs, MESH, prog)
        except (Illegal, ValueError, IndexError) as e:
            rows.append(dict(program=name, applicable=False, error=f"{type(e).__name__}: {e}"[:200]))
            continue
        t0 = time.time()
        prog, edges = fuse(cs, MESH, prog, m, tab, blocks)
        fams = {f.op: [replace(f, digits=strip(f.digits), kernel="own")] for f in prog.families}
        places = {w: [dict(prog.params).get(w)] for w in cs.params}
        row = dict(program=name, fused_edges=len(edges))
        try:
            fs = FSpace(cs, MESH, m, tab, families=fams, placements=places, blocks=blocks)
            mi = FMILP(fs, fused=set(edges), threads=4)
            mi.m.Params.OutputFlag = 0
            mi.solve(300)
            row.update(status=mi.m.Status, milp=mi.T.X / US if mi.m.SolCount else None,
                       pipes=sum(v.X > 0.5 for v in mi.pipe.values()) if mi.m.SolCount else None,
                       pairs=len(fs.pairs), price_seconds=fs.option_seconds + fs.pair_seconds)
            s1 = price(cs, lower(cs, MESH, prog), m, tab, blocks).makespan
            row.update(s1_program=s1)
            if mi.m.SolCount:
                resolved = mi.program()
                mine = {f.op: f for f in prog.families}
                row.update(resolved_differs=sorted(f.op for f in resolved.families if f.digits != mine[f.op].digits))
                try:
                    row.update(s1_resolved=price(cs, lower(cs, MESH, resolved), m, tab, blocks).makespan)
                except (Illegal, ValueError, IndexError) as e:
                    row.update(s1_resolved=None, resolved_error=f"{type(e).__name__}: {e}"[:200])
        except (Illegal, ValueError, IndexError, KeyError) as e:
            row.update(error=f"{type(e).__name__}: {e}"[:300])
        row["seconds"] = time.time() - t0
        rows.append(row)
        print(_line(row), flush=True)
    json.dump(dict(case="C2", mesh=MESH, rows=rows), open(out, "w"), indent=1, default=str)
    print("\n| program | fused edges | MILP ms | S1 program ms | MILP / S1 | S1 resolved ms | MILP / S1 resolved | "
          "pipes | resolved families differ in |\n|" + "---|" * 9)
    for r in rows:
        print(_line(r))


def _line(r):
    if "milp" not in r:
        return f"| {r['program']} | {r.get('error', '')[:150]} |"
    f = lambda v: "n/a" if v is None else f"{v * 1e3:.3f}"
    q = lambda a, b: "n/a" if a is None or b is None else f"{a / b:.3f}" + (" (> 1)" if a > b * (1 + 1e-9) else "")
    return (f"| {r['program']} | {r['fused_edges']} | {f(r['milp'])} | {f(r.get('s1_program'))} | "
            f"{q(r['milp'], r.get('s1_program'))} | {f(r.get('s1_resolved'))} | {q(r['milp'], r.get('s1_resolved'))} | "
            f"{r.get('pipes')} | {', '.join(r.get('resolved_differs', [])) or '-'} |")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
