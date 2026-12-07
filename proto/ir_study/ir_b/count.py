"""IR-B space size per case x mesh (NOTES.md sections 3 and 10.4): per op the frames, the signature entries and K_o
(space.py), then over every distinct G' (gprimes: a producer -- an op, or the class's resident parameter -- for every
class the case outputs need):
  programs   sum_G' prod_{o in G'} K_o * prod_{params read} (1 + shardable axes) * 2^(n-1) nests * 2^(n-1) windows
  signatures sum_G' prod_{o in G'} sig_o   (the ops part of the signature; moves and shared loops only add)
and the same at G' = Case.choice alone (plans that differ from it only by G' are catalog families + rewrites).
The selection MILP (NOTES.md section 6) at G' = Case.choice and over the whole e-graph (G' chosen jointly: every op of
the case): x = sum_o sig_o (or frames_o), u = one binary per op and per resident, y = sum over (producer, reader,
class) of producer layout classes x reader need classes (frame projections onto the class's axes; a resident: its
placements), rows = one cover per op + (joint: one need row per (reader, class)) + L + N linking rows per edge.
`sumsplit`: the same counts with the proposed direct-sum split admitted (space.sum_axes).
usage: count.py SIZE MESH_INDEX OUT_JSON CASE...   (SIZE small | full)"""
from __future__ import annotations

import json
import math
import sys
import time

from proto.ir_study.common.cases import MESHES, case, leaves
from proto.ir_study.ir_b import space as S
from proto.ir_study.ir_b.lower import computed


def gprimes(cs):
    """every distinct G' (class -> op or resident parameter) over the classes the case outputs need; an op is chosen
    for every class it writes"""
    g, res = cs.g, cs.g.extraction.residents
    writes = {}
    for c, ns in cs.alternatives.items():
        for n in ns:
            writes.setdefault(n, []).append(c)
    out = []

    def walk(pick, todo):
        while todo and (todo[-1] in pick or todo[-1] not in cs.alternatives):
            todo = todo[:-1]
        if not todo:
            out.append(pick)
            return
        c, rest = todo[-1], todo[:-1]
        for n in cs.alternatives[c] + ((res[c],) if c in res else ()):
            if n == res.get(c):
                walk({**pick, c: n}, rest)
            elif all(pick.get(k, n) == n for k in writes[n]):
                walk({**pick, **dict.fromkeys(writes[n], n)}, rest + list(g.op_by_name(n).inputs))
    walk({}, list(cs.outputs))
    return out


def classes_of(projections, axes):
    """distinct frame projections onto `axes` (the op's names of one tensor's axes): bindings and loops there"""
    return len({(tuple((u, a & axes) for u, a in bind), frozenset((a, sh) for a, sh in loops if a in axes))
                for bind, loops in projections})


def placements(cs, c, W):
    """a parameter's (or a resident class's) starts: where read, or block-sharded along one shardable axis"""
    g = cs.g
    return 1 + sum(1 for a in leaves(g, c) if not g.axes[a].has("inner") and g.axes[a].size % W == 0)


def selection(cs, proj, nframes, ops, joint, W):
    """(x over sig, x over frames, u, y, rows) of the selection MILP over `ops`; joint: every producer of a class (the
    G' choice in the MILP), else the specification's"""
    g, res = cs.g, cs.g.extraction.residents
    y = rows = 0
    for r in ops:
        o = g.op_by_name(r)
        for c in dict.fromkeys(o.inputs):
            prods = [p for p in (cs.alternatives.get(c, ()) if joint else (cs.choice.get(c),)) if p in cs.ops]
            if not prods:
                continue
            ren = o.spec.get("rename", {}).get(c, {})
            n = classes_of(proj[r], {ren.get(a, a) for a in leaves(g, c)})
            ls = [classes_of(proj[p], set(leaves(g, next(t for t in g.op_by_name(p).outputs if cs.class_of[t] == c))))
                  for p in prods] + ([placements(cs, c, W)] if joint and c in res else [])
            y += sum(l * n for l in ls)
            rows += sum(l + n for l in ls) + (1 if joint else 0)
    u = len(ops) + (sum(1 for c in res if c in cs.alternatives) if joint else 0)
    return dict(x_sig=sum(len(proj[o]) for o in ops), x_frames=sum(nframes[o] for o in ops), u=u, y=y,
                rows=rows + len(ops))


def totals(cs, picks, K, sig, W):
    """(log10 programs, log10 signatures) summed over the G' in `picks`"""
    g, progs, sigs = cs.g, 0, 0
    for pick in picks:
        ops = [n for n in cs.ops if n in set(pick.values())]
        params = {t for op in ops for t in g.op_by_name(op).inputs if t in cs.params}
        params |= {c for op in ops for c in g.op_by_name(op).inputs if pick.get(c) in cs.params}
        pf = math.prod(placements(cs, t, W) for t in params)
        progs += math.prod(K[o] for o in ops) * pf * 4 ** (len(ops) - 1)
        sigs += math.prod(sig[o] for o in ops)
    return math.log10(progs), math.log10(sigs)


def run(cn, size, mesh):
    t0 = time.time()
    cs = case(cn, size)
    g, W = cs.g, math.prod(n for _, n in mesh)
    per, proj, K, sig, nframes = {}, {}, {}, {}, {}
    for op in cs.ops:
        fr = list(S.frames(g, op, mesh))
        K[op] = sum(S.frame_count(g, op, mesh, f) for f in fr)
        proj[op] = {S.projection(g, op, mesh, f) for f in fr}
        sig[op], nframes[op] = len(proj[op]), len(fr)
        per[op] = dict(e=len(S.eligible(g, op)), frames=len(fr), sig=sig[op], log10K=round(math.log10(K[op]), 2))
    picks = gprimes(cs)
    spec_ops = computed(cs, cs.choice)
    spec = {c: n for c, n in cs.choice.items() if n in spec_ops}
    lp, ls = totals(cs, picks, K, sig, W)
    lp0, ls0 = totals(cs, [spec], K, sig, W)
    out = dict(ops_union=len(cs.ops), ops_spec=len(spec_ops), gprimes=len(picks),
               gprimes_no_resident=sum(1 for p in picks if not set(p.values()) & set(cs.params)),
               log10_programs=round(lp, 1), log10_signatures=round(ls, 1),
               log10_programs_spec=round(lp0, 1), log10_signatures_spec=round(ls0, 1),
               spec=selection(cs, proj, nframes, spec_ops, False, W),
               joint=selection(cs, proj, nframes, cs.ops, True, W), ops=per)
    ext = {op: S.op_count(g, op, mesh, sums=True) for op in cs.ops if S.sum_axes(g, op)}
    if ext:
        K2 = {**K, **{op: k for op, (k, _, _) in ext.items()}}
        lp2, ls2 = totals(cs, picks, K2, {**sig, **{op: len(s) for op, (_, _, s) in ext.items()}}, W)
        out["sumsplit"] = dict(ops={op: dict(axes={a: S.divisor(g, a) for a in S.sum_axes(g, op)},
                                             frames=[nframes[op], nf], sig=[sig[op], len(s)],
                                             log10K=[per[op]["log10K"], round(math.log10(k), 2)])
                                    for op, (k, nf, s) in ext.items()},
                               log10_programs=round(lp2, 1), log10_signatures=round(ls2, 1))
    out["seconds"] = round(time.time() - t0, 1)
    split = {k: v for k, v in out.get("sumsplit", {}).items() if k != "ops"}
    print(f"{size} {mesh} {cn}: ops {len(spec_ops)}/{len(cs.ops)} G'={len(picks)} log10 programs {lp:.1f} (spec "
          f"{lp0:.1f}) signatures {ls:.1f} (spec {ls0:.1f}) spec {out['spec']} joint {out['joint']} sumsplit {split} "
          f"[{out['seconds']}s]", flush=True)
    return out


def main():
    size, mi, path, names = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4:]
    res = {cn: run(cn, size, MESHES[mi]) for cn in names}
    with open(path, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
