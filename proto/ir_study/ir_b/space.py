"""The bounded IR-B space generated from its primitives, per op, over the named-axis graph only (no op / axis names,
no shapes beyond divisibility).  NOTES.md section 3 states the bounds and the formulas.

A frame is the part of Theta_o that fixes the op's signature entry: the factorization of every mesh dim into mesh
digits, which axis each mesh digit takes (or none: replicated), and up to two time levels (axis, size, skew mesh
digits).  A completion adds what only changes layouts and knobs: per axis at most one local digit (size 2 or 4, or a
zigzag fold of size 2 on a causal axis), its position (most / least significant), and the order of space vs time
digits.  K_o counts frames x completions x merge sites x fetch levels x carried launch levels.
"""
from __future__ import annotations

import itertools
import math

from autokernel.kernel.expr import Concat, Restrict, walk
from proto.ir_study.ir_b.ir import LOCAL, MESH, TIME, AxisMap, Digit, OpMap, mesh_problems

FACTORS = {2: ((2,),), 4: ((4,), (2, 2)), 8: ((8,), (2, 4), (4, 2), (2, 2, 2))}    # mesh digits, parts {2, 4, 8}
CHUNKS = (2, 4)                 # an unskewed time digit (chunk loop)
LOCALS = (2, 4)                 # a local digit (several blocks per device per step)


def divisor(g, a):
    """what an axis' block count must divide: its size; for a direct-sum axis split component by component (the
    proposed sum-split, NOTES.md section 10) every component's size"""
    ax = g.axes[a]
    return math.gcd(*(g.axes[p].size for p in ax.sum_of)) if ax.sum_of else ax.size


def sum_axes(g, op):
    """the direct-sum axes sum-split would add to E_o: iterated and not contracted by an op whose expression addresses
    no axis by offset (no Concat / Restrict), components with a common divisor > 1"""
    o = g.op_by_name(op)
    if any(isinstance(n, (Concat, Restrict)) for n in walk(list(o.roots.values()))):
        return []
    return [a for a in o.iter_axes if g.axes[a].sum_of and a not in o.contract_axes and divisor(g, a) > 1]


def eligible(g, op, sums=False):
    """E_o: the splittable axes (non-INNER, size > 1); sums: also sum_axes"""
    return [a for a in g.op_by_name(op).iter_axes if not g.axes[a].has("inner") and g.axes[a].size > 1] + \
        (sum_axes(g, op) if sums else [])


def frames(g, op, mesh, sums=False):
    """-> (mesh digit sizes per dim, {(dim, k): axis}, levels ((axis, size, skew), ...)) of every admissible frame"""
    o = g.op_by_name(op)
    E = eligible(g, op, sums)
    for facts in itertools.product(*(FACTORS[n] for _, n in mesh)):
        refs = [((u, k), s) for (u, _), ds in zip(mesh, facts) for k, s in enumerate(ds)]
        for assign in itertools.product([None, *E], repeat=len(refs)):
            placed = {r: a for (r, _), a in zip(refs, assign) if a is not None}
            size = dict(refs)
            skews = [sk for n in range(1, len(placed) + 1) for sk in itertools.combinations(list(placed), n)]
            one = [(a, c, ()) for a in E for c in CHUNKS] + \
                  [(a, math.prod(size[r] for r in sk), sk) for a in E for sk in skews]
            replicated = len(placed) < len(refs)
            for levels in itertools.chain([()], ((x,) for x in one), itertools.product(one, one)):
                prod = {a: 1 for a in E}
                for r, a in placed.items():
                    prod[a] *= size[r]
                for a, s, _ in levels:
                    prod[a] *= s
                if any(divisor(g, a) % p for a, p in prod.items()):
                    continue
                if replicated and any(prod[a] > 1 for a in o.contract_axes if a in prod):
                    continue
                yield facts, placed, levels


def _axis_options(ks, kt, causal, free):
    """completions of one axis with ks space and kt time digits (axis size / their product = free): space-vs-time
    order, local digit none / 2 / 4 (either end when other digits exist), zigzag fold (causal, most significant)"""
    out = 2 if ks and kt else 1
    for loc in LOCALS:
        if free % loc == 0:
            out += (2 if ks + kt else 1) * (2 if ks and kt else 1)
    if causal and free % 2 == 0 and ks + kt:
        out += 2 if ks and kt else 1
    return out


def completion_count(g, op, mesh, frame, sums=False):
    """the number of Theta_o of a frame (what completions() enumerates)"""
    o = g.op_by_name(op)
    facts, placed, levels = frame
    size = {(u, k): s for (u, _), ds in zip(mesh, facts) for k, s in enumerate(ds)}
    replicated = len(placed) < len(size)
    n = 1
    for a in eligible(g, op, sums):
        if a in o.contract_axes and replicated:
            continue                    # frames() left it unsplit; no local digit either
        ks = sum(1 for b in placed.values() if b == a)
        kt = sum(1 for b, _, _ in levels if b == a)
        p = math.prod([size[r] for r, b in placed.items() if b == a] + [s for b, s, _ in levels if b == a])
        n *= _axis_options(ks, kt, g.axes[a].has("causal"), divisor(g, a) // p)
    return n


def frame_count(g, op, mesh, frame, sums=False):
    """the number of OpMaps of a frame: Theta_o completions x merge sites x fetch levels x carried launch levels"""
    o = g.op_by_name(op)
    _, placed, levels = frame
    split = any(a in o.contract_axes for a in placed.values()) or any(a in o.contract_axes for a, _, _ in levels)
    L = len(levels)
    knobs = (2 if split and L else 1) * (L + 1) ** len(set(o.inputs)) * 2 ** L
    return completion_count(g, op, mesh, frame, sums) * knobs


def op_count(g, op, mesh, sums=False):
    """(K_o, frames, distinct signature entries of the op)"""
    K, nf, sigs = 0, 0, set()
    for fr in frames(g, op, mesh, sums):
        K += frame_count(g, op, mesh, fr, sums)
        nf += 1
        sigs.add(projection(g, op, mesh, fr))
    return K, nf, sigs


def projection(g, op, mesh, frame):
    """the op's signature entry a frame fixes: per mesh dim the bound axes, and the loops (axis, shift dims)"""
    _, placed, levels = frame
    bind = tuple((u, frozenset(a for (v, _), a in placed.items() if v == u)) for u, _ in mesh)
    loops = {}
    for a, _, sk in levels:                 # devices differing in a skew digit the axis is not placed on: a rotation
        loops[a] = loops.get(a, frozenset()) | frozenset(r[0] for r in sk if placed.get(r) != a)
    return bind, frozenset(loops.items())


def completions(g, op, mesh, frame):
    """every Theta_o (OpMap, merge "owner", no hoisting, no carried launch) of a frame: the enumeration that
    frame_count's completion factor counts"""
    o = g.op_by_name(op)
    facts, placed, levels = frame
    size = {(u, k): s for (u, _), ds in zip(mesh, facts) for k, s in enumerate(ds)}
    order = {r: i for i, r in enumerate(size)}
    replicated = len(placed) < len(size)
    per = []
    for a in eligible(g, op):
        sp = [Digit(size[r], (MESH, *r)) for r in sorted((r for r, b in placed.items() if b == a), key=order.get)]
        tm = [Digit(s, (TIME, lv), tuple(sorted(sk, key=order.get))) for lv, (b, s, sk) in enumerate(levels, 1)
              if b == a]
        free = g.axes[a].size // math.prod(d.size for d in sp + tm)
        cores = [sp + tm] + ([tm + sp] if sp and tm else [])
        opts = [AxisMap(tuple(c)) for c in cores]
        if not (a in o.contract_axes and replicated):
            for loc in LOCALS:
                if free % loc == 0:
                    for c in cores:
                        ends = [[Digit(loc, (LOCAL,))] + c] + ([c + [Digit(loc, (LOCAL,))]] if c else [])
                        opts += [AxisMap(tuple(e)) for e in ends]
            if g.axes[a].has("causal") and free % 2 == 0 and sp + tm:
                opts += [AxisMap(tuple([Digit(2, (LOCAL,))] + c), True) for c in cores]
        per.append([(a, am) for am in opts])
    for combo in itertools.product(*per):
        yield OpMap(tuple(sorted((a, am) for a, am in combo if am.digits)), facts)


def admissible(g, op, mesh, m):
    """m is in the bounded space: well formed, and of the canonical forms the generator emits"""
    if mesh_problems(g, op, m, mesh) or any(ds not in FACTORS[n] for ds, (_, n) in zip(m.mesh_digits, mesh)):
        return False
    placed = {(d.to[1], d.to[2]): a for a, d in m.digits() if d.to[0] == MESH}
    levels = tuple((a, d.size, d.skew) for lv in (1, 2) for a, d in m.digits() if d.to == (TIME, lv))
    for a, s, sk in levels:
        if not sk and s not in CHUNKS:
            return False
    frame = (m.mesh_digits, placed, levels)
    canon = OpMap(m.axes, m.mesh_digits)
    if canon not in set(completions(g, op, mesh, frame)):
        return False
    o = g.op_by_name(op)
    split = any(d.to[0] != LOCAL for a, d in m.digits() if a in o.contract_axes)
    return m.merge == "owner" or bool(split and levels)
