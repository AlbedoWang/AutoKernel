"""IR-B space size per case x mesh (NOTES.md section 3): per op the frames, the signature entries and K_o (space.py),
then over G' (every consistent choice among Case.alternatives):
  programs   sum_G' prod_{o in G'} K_o * prod_params (1 + shardable axes) * 2^(n-1) nests * 2^(n-1) launch windows
  signatures sum_G' prod_{o in G'} sig_o   (the ops part of the signature; moves and shared loops only add), and
             the same at G' = Case.choice alone (plans that differ from it only by G' are catalog families + rewrites)
and the selection-MILP sizes of NOTES.md section 6: x = sum_o frames_o (or sig_o), y = sum over (tensor, reader) of
producer layout classes x reader need classes (frame projections onto the tensor's axes).
usage: count.py SIZE OUT_JSON   (SIZE small | full)"""
from __future__ import annotations

import itertools
import json
import math
import sys
import time

from proto.ir_study.common.cases import MESHES, case, leaves
from proto.ir_study.ir_b import space as S
from proto.ir_study.ir_b.lower import computed


def choices(cs):
    """every G': one producer per class with alternatives, an op chosen for all the classes it writes"""
    classes = [c for c, ns in cs.alternatives.items() if len(ns) > 1]
    writes = {}
    for c, ns in cs.alternatives.items():
        for n in ns:
            writes.setdefault(n, set()).add(c)
    for pick in itertools.product(*(cs.alternatives[c] for c in classes)):
        ch = {**cs.choice, **dict(zip(classes, pick))}
        if all(ch.get(c) == n for n in set(pick) for c in writes[n] if c in classes):
            yield ch


def classes_of(projections, axes):
    """distinct frame projections onto `axes` (the op's names of one tensor's axes): bindings and loops there"""
    return len({(tuple((u, a & axes) for u, a in bind), frozenset((a, sh) for a, sh in loops if a in axes))
                for bind, loops in projections})


def run(size, mesh):
    rows = {}
    for cn in ("C2", "C3", "C4"):
        t0 = time.time()
        cs = case(cn, size)
        g, W = cs.g, math.prod(n for _, n in mesh)
        per, proj = {}, {}
        for op in cs.ops:
            frames = list(S.frames(g, op, mesh))
            K = sum(S.frame_count(g, op, mesh, fr) for fr in frames)
            proj[op] = {S.projection(g, op, mesh, fr) for fr in frames}
            per[op] = dict(E=S.eligible(g, op), frames=len(frames), K=K, sig=len(proj[op]))
        progs, sigs, gs = 0, 0, 0
        x_frames = x_sig = y = 0
        for ch in choices(cs):
            ops = computed(cs, ch)
            n = len(ops)
            params = {t for op in ops for t in g.op_by_name(op).inputs if t in cs.params}
            pf = math.prod(1 + sum(1 for a in leaves(g, t) if not g.axes[a].has("inner") and g.axes[a].size % W == 0)
                           for t in params)
            progs += math.prod(per[o]["K"] for o in ops) * pf * 4 ** (n - 1)
            sigs += math.prod(per[o]["sig"] for o in ops)
            gs += 1
            if ch == {**cs.choice}:
                sig_default = math.prod(per[o]["sig"] for o in ops)
                x_frames = sum(per[o]["frames"] for o in ops)
                x_sig = sum(per[o]["sig"] for o in ops)
                made = {cs.class_of[t]: (o, t) for o in ops for t in g.op_by_name(o).outputs}
                for c in ops:
                    oc = g.op_by_name(c)
                    for t in dict.fromkeys(oc.inputs):
                        if t not in made:
                            continue
                        p, out = made[t]
                        ren = oc.spec.get("rename", {}).get(t, {})
                        lp = classes_of(proj[p], set(leaves(g, out)))
                        nc = classes_of(proj[c], {ren.get(a, a) for a in leaves(g, t)})
                        y += lp * nc
        rows[cn] = dict(ops=per, gprimes=gs, log10_programs=math.log10(progs), log10_signatures=math.log10(sigs),
                        log10_signatures_default=math.log10(sig_default),
                        x_frames=x_frames, x_sig=x_sig, y_classes=y, seconds=round(time.time() - t0, 1))
        print(f"{size} {mesh} {cn}: G'={gs} log10 programs={math.log10(progs):.1f} signatures>={math.log10(sigs):.1f}"
              f" (G'=choice: {math.log10(sig_default):.1f})"
              f" x(frames)={x_frames} x(sig)={x_sig} y(classes)={y} [{time.time() - t0:.1f}s]", flush=True)
    return rows


def main():
    size, out = sys.argv[1], sys.argv[2]
    res = {}
    for mesh in MESHES:
        res[str(mesh)] = run(size, mesh)
    for m, rows in res.items():
        for cn, r in rows.items():
            for op, x in r["ops"].items():
                x["K"] = f"{math.log10(x['K']):.2f}" if x["K"] else "0"
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    big = ("attention26", "einsum9", "einsum27", "einsum42", "elementwise0", "elementwise3")
    for m, rows in res.items():
        ops = rows["C4"]["ops"]
        print(m, " ".join(f"{o}: frames {ops[o]['frames']} sig {ops[o]['sig']} log10K {ops[o]['K']}" for o in big))


if __name__ == "__main__":
    main()
