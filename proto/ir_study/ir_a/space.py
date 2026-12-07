"""The bounded space of IR A generated from its primitives over the named-axis graph, and its size (NOTES.md sections 3-4).

Per op o (A_o = its iteration axes without the `inner` flag; nothing else about the op is read):
  F         split factors {mesh dim sizes} | {2, 4}
  distribute  every mesh dim u: none (replicated) or a join of 1-2 sub-axes of distinct axes, extents in F,
            product = |u| (ordered: major first)
  time      0, 1 or 2 levels, each one sub-axis with an extent in F (the step / chunk count)
  order     per axis, its bound sub-axes (mesh and time) in any order, major first
  gap       per axis at most one kernel sub-axis (factor in F) placed before one of its bound sub-axes (a cyclic
            layout: USP's query rows); a kernel sub-axis after the last bound one is the remainder itself
  shift     every time sub-axis: unshifted or shifted by one mesh sub-axis
  legality  the product of an axis's factors divides its size (a direct sum's: every component's)
  sums      (bound flag, extension `sumsplit`, NOTES.md section 10.2) also the direct-sum output axes the op does not
            address by offset, split component by component
Graph level: G' (one producer per class with alternatives), compute_at (nests), read levels, write modes, weight
placement (count.py).
"""
from __future__ import annotations

import itertools
import math
from collections import Counter

from proto.ir_study.ir_a.ir import Sched, components, sum_split


def factors(mesh):
    return tuple(sorted({n for _, n in mesh} | {2, 4}))


def joins(size, F):
    """the ordered joins of 1-2 extents in F whose product is `size`"""
    return [(size,)] * (size in F) + [(x, y) for x in F for y in F if x * y == size]


def split_axes(g, op, sums=False):
    o = g.op_by_name(op)
    return [a for a in o.iter_axes if not g.axes[a].has("inner") or sums and sum_split(g, o, a)]


def divides(g, a, p):
    return all(n % p == 0 for n in components(g, a))


def structures(g, mesh, op, first=None, sums=False):
    """(slots, assignment): slots = [("mesh", u, k, f) | ("time", level, f)], assignment = the axis of every slot
    (distinct axes inside one join; the product per axis divides its size).  first: only those whose time level 1
    has that extent (the schedules that can join a nest of that trip count)"""
    F, axes = factors(mesh), split_axes(g, op, sums)
    for jn in itertools.product(*([()] + joins(n, F) for _, n in mesh)):
        for nt in range(3):
            for T in itertools.product(F, repeat=nt):
                if first is not None and T[:1] != (first,):
                    continue
                slots = [("mesh", u, k, f) for (u, _), fs in zip(mesh, jn) for k, f in enumerate(fs)]
                slots += [("time", lvl, f) for lvl, f in enumerate(T)]
                for assign in itertools.product(axes, repeat=len(slots)):
                    if any(len(set(assign[i] for i, s in enumerate(slots) if s[0] == "mesh" and s[1] == u))
                           != len(fs) for (u, _), fs in zip(mesh, jn)):
                        continue
                    prod = Counter()
                    for s, a in zip(slots, assign):
                        prod[a] = prod[a] * s[-1] if a in prod else s[-1]
                    if all(divides(g, a, p) for a, p in prod.items()):
                        yield slots, assign


def count(g, mesh, op, first=None, sums=False):
    """the number of schedules of op (closed form over the structures):
    N_o = sum_{structures} prod_a k_a! (1 + k_a * #{x in F: x * P_a | |a|}) * (1 + m)^{#time levels}
    (k_a, P_a: number and product of the slots on axis a; m: number of mesh slots)"""
    F, total = factors(mesh), 0
    for slots, assign in structures(g, mesh, op, first, sums):
        per = Counter(assign)
        prod = Counter()
        for s, a in zip(slots, assign):
            prod[a] = prod[a] * s[-1] if a in prod else s[-1]
        w = 1
        for a, k in per.items():
            w *= math.factorial(k) * (1 + k * sum(divides(g, a, x * prod[a]) for x in F))
        m = sum(s[0] == "mesh" for s in slots)
        total += w * (1 + m) ** sum(s[0] == "time" for s in slots)
    return total


def schedules(g, mesh, op, sums=False):
    """every schedule of op in the bounded space, as Sched"""
    F = factors(mesh)
    for slots, assign in structures(g, mesh, op, sums=sums):
        by_axis = {}
        for i, a in enumerate(assign):
            by_axis.setdefault(a, []).append(i)
        options = []
        for a, idx in by_axis.items():
            opts = []
            for order in itertools.permutations(idx):
                p = math.prod(slots[i][-1] for i in idx)
                opts.append((a, order, None))
                for pos in range(len(order)):
                    opts += [(a, order, (pos, x)) for x in F if divides(g, a, x * p)]
            options.append(opts)
        for choice in itertools.product(*options):
            split, sub = {}, {}
            for a, order, gap in choice:
                fs = [slots[i][-1] for i in order]
                j = [k + (gap is not None and k >= gap[0]) for k in range(len(order))]
                if gap is not None:
                    fs.insert(gap[0], gap[1])
                split[a] = tuple(fs)
                sub.update({i: (a, jj) for i, jj in zip(order, j)})
            mesh_subs = {u: [sub[i] for i, s in enumerate(slots) if s[0] == "mesh" and s[1] == u] for u, _ in mesh}
            time = [sub[i] for i, s in enumerate(slots) if s[0] == "time"]
            msubs = [x for xs in mesh_subs.values() for x in xs]
            for sh in itertools.product([None] + msubs, repeat=len(time)):
                yield Sched.of(split, mesh_subs, time, {x: y for x, y in zip(time, sh) if y is not None})


def op_signature(mesh, s):
    """the per-op part of signature.Signature an op with schedule s gets (structural: per mesh dim the axes bound,
    the looped axes with the dims of their shift sources; a shift along a dim the looped axis is itself bound to is
    invisible -- neighbours along it visit different sets)"""
    dim_of = {x: u for u, xs in s.mesh for x in xs}
    bind = tuple((u, frozenset(a for x, xs in s.mesh if x == u for a, _ in xs)) for u, _ in mesh)
    loops = {}
    sh = dict(s.shift)
    for a, j in s.time:
        d = dim_of[sh[(a, j)]] if (a, j) in sh else None
        loops.setdefault(a, set()).update({d} if d and a not in dict(bind)[d] else set())
    return bind, frozenset((a, frozenset(d)) for a, d in loops.items())


def signature_classes(g, mesh, op, first=None, sums=False):
    """the distinct op_signature values of op's schedules -> a representative schedule of each (natural sub-axis
    order, no gap, a shift from the first mesh sub-axis on the chosen dim), from the structures (orders and gaps do
    not enter; shifts enter through the dim of their source)"""
    out = {}
    for slots, assign in structures(g, mesh, op, first, sums):
        dims = sorted({s[1] for s in slots if s[0] == "mesh"})
        bind = tuple((u, frozenset(a for s, a in zip(slots, assign) if s[0] == "mesh" and s[1] == u))
                     for u, _ in mesh)
        time = [a for s, a in zip(slots, assign) if s[0] == "time"]
        for sh in itertools.product([None] + dims, repeat=len(time)):
            loops = {}
            for a, d in zip(time, sh):
                loops.setdefault(a, set()).update({d} if d and a not in dict(bind)[d] else set())
            key = (bind, frozenset((a, frozenset(d)) for a, d in loops.items()))
            if key not in out:
                out[key] = _natural(slots, assign, sh)
    return out


def _natural(slots, assign, shift_dims):
    """the schedule of a structure with every axis's sub-axes in slot order, no gap, each time sub-axis shifted by
    the first mesh sub-axis on its chosen dim"""
    split, sub = {}, []
    for s, a in zip(slots, assign):
        sub.append((a, len(split.get(a, ()))))
        split[a] = split.get(a, ()) + (s[-1],)
    mesh = {}
    for s, x in zip(slots, sub):
        if s[0] == "mesh":
            mesh.setdefault(s[1], []).append(x)
    time = [x for s, x in zip(slots, sub) if s[0] == "time"]
    return Sched.of(split, mesh, time, {x: mesh[d][0] for x, d in zip(time, shift_dims) if d})


def in_space(g, mesh, op, s, sums=False):
    """whether schedule s is one the generator emits (the bounds of the module docstring)"""
    F, axes = factors(mesh), split_axes(g, op, sums)
    split = dict(s.split)
    bound = [x for _, xs in s.mesh for x in xs] + list(s.time)
    if any(a not in axes or any(f not in F for f in fs) for a, fs in split.items()) or len(s.time) > 2:
        return False
    for u, xs in s.mesh:
        if not 1 <= len(xs) <= 2 or len({a for a, _ in xs}) != len(xs):
            return False
    for a, fs in split.items():
        mine = sorted(j for b, j in bound if b == a)
        kernel = [j for j in range(len(fs)) if j not in mine]
        if len(kernel) > 1 or (kernel and kernel[0] > max(mine, default=-1)):
            return False
    msubs = set(x for _, xs in s.mesh for x in xs)
    return all(x in s.time and y in msubs for x, y in s.shift)
