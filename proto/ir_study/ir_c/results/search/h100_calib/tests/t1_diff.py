"""H100 calibration: why the six T1 checks of common/test_cost.py that passed at HEAD fail with the calibrated S1.
Each failing check is recomputed with S1 as it is and with the two calibrated inputs switched back to IR-0's, one at a
time, in this process only (the files are not changed):
  roofline    Blocks._call without the measured rows of tables/h100/leaf_measured.jsonl (every piece _piece_compute)
  all copies  Blocks.live = every attention output (the leaf's output copies include an unread statistic, as IR-0)
  peer_ce     cost._PEER_CE_2D["h100"] = None (CE moves priced by the machine's peer_ce curve, as copy_time)
With all of them switched back, S1 equals S1 at HEAD (test_cost_head.log prints).  The C2 SPMD expectation itself moved:
IR-0's op_time takes an exact-shape measured row of leaf_measured.jsonl when one exists (price/leaf.op_time), and the
whole-sequence 4-head causal leaf is now one (printed: op_time, the row, and op_time / the T1 expectation without it).
usage: PYTHONPATH=<repo> python -P proto/ir_study/ir_c/results/search/h100_calib/tests/t1_diff.py  (README section 5 env.)"""
from __future__ import annotations

from dataclasses import replace

from autokernel.mesh.steps import StepReal, derive_program, step_x_ranges
from autokernel.mesh.transfer import derive_transfer
from autokernel.mesh.ir import BLOCK, Tiling, sharded
from autokernel.price.leaf import op_time
from autokernel.price.machine import load
from autokernel.price.serial import _library_compute
from autokernel.price.transfer import copy_time
from proto.ir_study.common import catalog as C
from proto.ir_study.common import cost
from proto.ir_study.common.builders import coverage, ivs, project
from proto.ir_study.common.cost import Blocks, _piece_compute, price
from proto.ir_study.common.plan import Compute
from proto.ir_study.common.test_cost import FLAT, _attention_sizes, _plan, _ring
from autokernel.price.leaf import _OP_TIME, attn_waves, leaf_key, measured
from autokernel.runtime.dispatch import library_op


class Roofline(Blocks):
    def _call(self, gm, op, lop, tiling, flash, piece, heads):
        return _piece_compute(gm, lop, tiling, self.m, flash, [piece])


def blocks(cs, m, tab, roofline=False, all_copies=False):
    b = (Roofline if roofline else Blocks)(cs, m, tab)
    if all_copies:
        b.live = {o for n in cs.ops for o in cs.g.op_by_name(n).outputs}
    return b


def spmd(name, family, m, tab):
    cs, prog, plan = _plan(name, FLAT, family)
    g = cs.g
    fams = {f.op: f for f in prog.families}
    variants = {v: blocks(cs, m, tab, *v) for v in ((False, False), (True, False), (False, True), (True, True))}
    seen = set()
    for task in plan.tasks:
        if not isinstance(task, Compute):
            continue
        op = g.op_by_name(task.op)
        if not (op.kind == "attention" and op.spec.get("causal")) or (task.op, task.region) in seen:
            continue
        seen.add((task.op, task.region))
        fam = fams[task.op]
        if {d.axis for d in fam.digits} & {op.spec["query_axis"], op.spec["key_axis"]}:
            continue
        lop = library_op(g, op)
        tiling = Tiling("mesh", op.name, tuple(("u", d.axis, BLOCK) for d in fam.digits))
        ir0 = op_time(g, op, tiling, m, tab)
        S = g.axes[op.spec["query_axis"]].size
        inst, score, value = _attention_sizes(g, lop, tiling)
        tc = m.gpu.compute["tc"]
        exact = 2 * (score + value) * inst * (S * (S + 1) // 2) / (tc * attn_waves(S, inst, m.gpu.sms))
        half = 2 * (score + value) * S * S * inst * 0.5 / tc
        want = ir0 - half + exact
        key = leaf_key(g, op, tiling)
        row = measured("h100").t.get(key)
        want0 = want
        if row is not None:                         # IR-0 and the T1 expectation without that row
            del measured("h100").t[key]
            _OP_TIME.pop(g, None)
            want0 = op_time(g, op, tiling, m, tab) - half + exact
            measured("h100").t[key] = row
            _OP_TIME.pop(g, None)
        print(f"{name} {family} {task.op}: IR-0 op_time now {ir0 * 1e6:.2f} us; measured row of its exact shape "
              + (f"{row * 1e6:.2f} us; T1 expectation without it {want0 * 1e6:.2f} us" if row is not None else "none"))
        got = {v: b.compute(task.op, task.region) for v, b in variants.items()}
        print(f"{name} {family} {task.op} dev {task.dev}: T1 expects {want * 1e6:.2f} us | S1 {got[False, False] * 1e6:.2f}"
              f" | roofline {got[True, False] * 1e6:.2f} | all copies {got[False, True] * 1e6:.2f} | both "
              f"{got[True, True] * 1e6:.2f} (rel diff to the expectation without the row "
              f"{abs(got[True, True] - want0) / want0:.1e}) | measured call - "
              f"roofline {(got[False, True] - got[True, True]) * 1e6:+.2f}, unread statistic copy "
              f"{(got[True, True] - got[True, False]) * 1e6:.2f}")


def ring(name, m, tab):
    cs, _, plan = _plan(name, FLAT, "ring")
    g = cs.g
    op, lop, rg, sp = _ring(cs)
    ka = op.spec["key_axis"]
    prog = derive_program(g, op, rg, StepReal("owner", "collective"), sp)
    comp = _library_compute(g, op, rg, sp, prog, m, tab)
    o = lop.outputs[0]
    worst = {}
    for roof in (False, True):
        b = blocks(cs, m, tab, roofline=roof)
        worst[roof] = (0.0, None)
        for dev in range(1, 8):
            ts = [t for t in plan.tasks if isinstance(t, Compute) and t.op == op.name and t.dev == dev]
            fold = b.fold(lop, o, coverage(g, lop, o, ts[0].region), project(g, lop, ts[0].region, o), own=True)
            ir0 = {st.s: c for st, c in zip(prog.steps[dev], comp[dev])}
            for t in ts:
                s, = [s for s in range(sp.T) if tuple(map(tuple, step_x_ranges(g, sp, dev, s))) == ivs(g, t.region, ka)]
                d = abs(b.compute(op.name, t.region) + fold - ir0[s]) / ir0[s]
                if d > worst[roof][0]:
                    worst[roof] = (d, (dev, s, b.compute(op.name, t.region) + fold, ir0[s]))
    for roof, (d, at) in worst.items():
        print(f"{name} ring, {'roofline' if roof else 'S1'}: worst rel diff of step compute + fold vs IR-0 {d:.1e}"
              + (f" at (dev, step) {at[:2]}: {at[2] * 1e6:.2f} vs {at[3] * 1e6:.2f} us" if at else ""))


def moves(m, tab):
    cs, _, plan = _plan("C2", FLAT, "ulysses")
    g, R = cs.g, C.roles(cs)
    att = g.op_by_name(R.attention)
    out = cs.class_of[att.outputs[0]]
    for table in (True, False):
        if not table:
            cost._PEER_CE_2D["h100"] = None
        rep = price(cs, plan, m, tab)
        for t, src, dst in [(t, R.seq, R.heads[0]) for t in dict.fromkeys(att.inputs)] + [(out, R.heads[0], R.seq)]:
            grp, = [x for x in rep.groups if x.tensor == t and x.kind == "all-to-all"]
            tr = derive_transfer(g, t, sharded(g, t, "u", src), sharded(g, t, "u", dst))
            ce = copy_time(g, replace(tr, merge=""), m, "ce")
            print(f"C2 ulysses {t} all-to-all, CE {'peer_ce_2d table' if table else 'peer_ce curve'}: S1 "
                  f"{grp.options['ce'] * 1e6:.2f} us vs IR-0 copy_time {ce * 1e6:.2f} us (rel diff "
                  f"{abs(grp.options['ce'] - ce) / ce:.1e})")
    cost._PEER_CE_2D.pop("h100")


def main():
    m, tab = load("h100x8")
    for name, family in (("C2", "ulysses"), ("C2", "tpsp"), ("C5", "ulysses"), ("C5", "tpsp")):
        spmd(name, family, m, tab)
    ring("C2", m, tab)
    moves(m, tab)


if __name__ == "__main__":
    main()
