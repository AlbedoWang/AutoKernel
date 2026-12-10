"""Dissection, step 1: per MacroOp of the final-M3 #1 and the expert best (lib.Case): block / part (lib), spatial digits
(axis/extent@mesh dim, z: zigzag), time digits (axis/extent@level, <shift digit indices), routes per input, merge,
the fused group after milp.fuse of the unpacked program (the MacroOps whose ops share one "group:" kernel; the
pipeline's kernels, lns.S1Pool fused), identical rows marked; the fence (MacroOp, its first op, block / part); per
weight the 1/N start (axes per mesh dim).
usage (README section 5 environment): python -P compare.py CASE_MESH OUT.json   (CASE_MESH: C4_2x4 or C6_2x4)"""
import json
import sys
from collections import defaultdict

from autokernel.price.machine import load
from proto.ir_study.common.cost import Blocks
from proto.ir_study.ir_c.coarsen import unpack
from proto.ir_study.ir_c.ir import timed
from proto.ir_study.ir_c.milp import fuse

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from lib import Case, _spatial  # noqa: E402


def sp(f):
    return " ".join(f"{d.axis}/{d.n}@{d.role}{'z' if d.zigzag else ''}" for d in _spatial(f)) or "replicated"


def tm(f):
    return " ".join(f"{d.axis}/{d.n}@{d.role}{'<' + ','.join(map(str, d.shift)) if d.shift else ''}"
                    for _, d in timed(f.digits)) or "-"


def groups(cg, prog, cs, mesh, m, tab, blocks):
    """MacroOp -> the other MacroOps in its fused kernel group (milp.fuse of the unpacked program)"""
    fused, _ = fuse(cs, mesh, unpack(cg, prog), m, tab, blocks)
    by = defaultdict(set)
    for f in fused.families:
        if f.kernel.startswith("group:"):
            by[f.kernel].add(cg.op_to_macro[f.op])
    out = {}
    for ms in by.values():
        for x in ms:
            out[x] = sorted(ms - {x})
    return out


def main(name, out):
    K = Case(name)
    m, tab = load("h100x8")
    blocks = Blocks(K.cs, m, tab)
    gp, ge = (groups(K.cg, p, K.cs, K.mesh, m, tab, blocks) for p in (K.P, K.E))
    fp, fe = {f.op: f for f in K.P.families}, {f.op: f for f in K.E.families}
    pos = {op: i for i, op in enumerate(K.cs.ops)}
    rows = []
    print(f"{name}: #1 S1 {K.P_s1:.3f} ms ({K.rec['programs']['search_1']['signature']}), expert best "
          f"{K.E_s1:.3f} ms ({K.rec['programs']['expert_best']['signature']}); identical rows marked =\n")
    print("| MacroOp (ops) | block / part | program | spatial | time | routes | merge | fused with | same |")
    print("|" + "---|" * 9)
    for mc in sorted(K.cg.macros, key=lambda mc: pos[mc.ops[0]]):
        if mc.name not in fp:
            continue
        a, b = fp[mc.name], fe[mc.name]
        cells = [(sp(f), tm(f), dict(f.routes), f.merge, g.get(mc.name, [])) for f, g in ((a, gp), (b, ge))]
        same = cells[0] == cells[1]
        blk = "/".join(K.label.get(mc.name, ("?", "?")))
        rows.append(dict(macro=mc.name, ops=list(mc.ops), block=K.label.get(mc.name), identical=same,
                         search_1=dict(zip(("spatial", "time", "routes", "merge", "fused_with"), cells[0])),
                         expert=dict(zip(("spatial", "time", "routes", "merge", "fused_with"), cells[1]))))
        for tag, c in (("#1", cells[0]), ("expert", cells[1])):
            print(f"| {mc.name} ({len(mc.ops)}) | {blk} | {tag} | {c[0]} | {c[1]} | {c[2] or '-'} | {c[3]} | "
                  f"{c[4] or '-'} | {'=' if same else ''} |")
    fence = {}
    for tag, prog in (("#1", K.P), ("expert", K.E)):
        fence[tag] = [dict(macro=x, first_op=K.cg.macro_by_name[x].ops[0], block=K.label.get(x)) for x in prog.fences]
        print(f"\nfence of {tag}: " + "; ".join(
            f"before MacroOp {f['macro']} (op {f['first_op']}, {'/'.join(f['block'])})" for f in fence[tag]))
    ws = {w: [x.axis for x in d] for w, d in K.P_starts}
    we = {w: [x.axis for x in d] for w, d in K.E_starts}
    print("\nweight starts (axes per mesh dim): weight | #1 | expert | same")
    for w in sorted(set(ws) | set(we)):
        print(f"  {w} | {ws.get(w)} | {we.get(w)} | {'=' if ws.get(w) == we.get(w) else ''}")
    json.dump(dict(case=name, rows=rows, fence=fence, weights=dict(search_1=ws, expert=we)), open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
