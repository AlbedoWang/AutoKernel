"""Measurements quoted in NOTES.md that the unit tests assert only as pass / fail (small instance, pro6000 CPU):
  plans   per case x mesh: every catalog plan, Mercury and the uncatalogued compositions -- check ok, family, max
          output error, lower() wall time (one process), and the number of (tensor, reader) edges of the plan's G'
  usp     USP (head dim a, 2x4) with the sequence in block order instead of the cyclic order: its signature moves
  causal  the 36 random attention frames of test_frame_projection_is_the_signature_entry: how many signature entries
          differ from the frame projection
usage: probes.py plans CASE MESH_INDEX | usp | causal"""
from __future__ import annotations

import random
import sys
import time

from proto.ir_study.common import catalog as C
from proto.ir_study.common.cases import MESHES, case
from proto.ir_study.common.check import check
from proto.ir_study.common.signature import signature
from proto.ir_study.ir_b import space as S
from proto.ir_study.ir_b.ir import MESH, TIME, AxisMap, Digit, OpMap
from proto.ir_study.ir_b.lower import computed, lower
from proto.ir_study.ir_b.witness import program, uncatalogued


def plans(cn, mi):
    cs, mesh = case(cn), MESHES[mi]
    names = [(n, v) for n, vs in C.families(cs, mesh).items() for v in vs]
    names += ([(C.MERCURY_HYBRID, {})] if C.roles(cs).attention else []) + [(u, {}) for u in uncatalogued(cs, mesh)]
    edges = sum(1 for op in computed(cs, cs.choice) for t in dict.fromkeys(cs.g.op_by_name(op).inputs)
                if t in cs.choice)
    worst, times = 0.0, []
    for name, v in names:
        prog = program(cs, mesh, name, **v)
        t0 = time.time()
        plan = lower(cs, prog)
        times.append(time.time() - t0)
        r = check(cs, plan)
        err = max(r.error.values())
        worst = max(worst, err)
        print(f"{name} {v}: ok={r.ok} family={C.family(cs, plan)} error={err:.1e} lower={times[-1]:.3f}s")
    times.sort()
    print(f"{cn} {mesh}: {len(names)} plans, max error {worst:.1e}, lower() median {times[len(times) // 2]:.3f}s "
          f"max {times[-1]:.3f}s, edges (tensor, reader) of G' = {edges}")


def usp():
    cs, mesh = case("C2"), MESHES[1]
    R = C.roles(cs)
    for order in ("cyclic", "block"):
        prog = program(cs, mesh, "usp", head_dim="a")
        if order == "block":
            a = prog.ops[R.attention]
            axes = {**dict(a.axes), R.seq: AxisMap((Digit(4, (MESH, "b", 0)),)),
                    R.key: AxisMap((Digit(4, (TIME, 1), (("b", 0),)),))}
            prog.ops[R.attention] = OpMap(tuple(sorted(axes.items())), a.mesh_digits, merge=a.merge)
        plan = lower(cs, prog)
        sig = signature(cs, plan)
        moves = sorted((t, k, "".join(sorted(d))) for t, k, d in sig.moves)
        print(f"usp head_dim=a, {order} order: ok={check(cs, plan).ok} family={C.family(cs, plan)} moves={moves}")


def causal():
    cs = case("C2")
    op = "attention26"
    differ = total = 0
    for mesh in MESHES:
        rng = random.Random(0)                              # the test draws attention26 first with this seed
        for fr in rng.sample(list(S.frames(cs.g, op, mesh)), 12):
            prog = program(cs, mesh, "agkv")
            prog.ops[op] = next(S.completions(cs.g, op, mesh, fr))
            plan = lower(cs, prog)
            entry = {o: (b, lp) for o, b, lp in signature(cs, plan).ops}[op]
            total += 1
            if entry != S.projection(cs.g, op, mesh, fr):
                differ += 1
                print(f"{mesh} frame {fr}\n  projection {S.projection(cs.g, op, mesh, fr)}\n  signature  {entry}")
    print(f"causal attention: {differ} of {total} sampled frames have a signature entry other than the projection")


if __name__ == "__main__":
    if sys.argv[1] == "plans":
        plans(sys.argv[2], int(sys.argv[3]))
    elif sys.argv[1] == "usp":
        usp()
    else:
        causal()
