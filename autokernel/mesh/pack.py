"""Sibling packing (C3, BRAINSTORM_egraph.md §3): regions whose trees end in the same leaf X times distinct static
classes W_1 .. W_n, over the same axes of X, are one contraction of X with the direct sum of the W_i, restricted:
X W_1 | .. | X W_n = X [W_1 | .. | W_n].  The free axes every W_i has -- by name, else by the first unmatched axis of
the same size -- stay outside the sum, so a mesh tiling still splits them; a W_i's other free axis (at most one) is its
component of the sum, a point component (size 1) when it has none.  A member is a restriction of the packed product
to its component, written under the view of its own axes."""
from __future__ import annotations

import hashlib

from autokernel.kernel.expr import Concat, Restrict, Tensor
from autokernel.mesh import network as N
from autokernel.mesh.ir import INNER, Axis
from autokernel.search.space import MAX_WINDOW_OPS


def pack(eg, candidates):
    """candidates: mesh/saturate.EGraph._candidate records; one packing per group of two to MAX_WINDOW_OPS regions"""
    groups = {}
    for c in candidates:
        cls, labels = c["x"]
        key = (c["phase"], cls, tuple(i for i, l in enumerate(labels) if l in c["contracted"]),
               eg.classes[c["root"]].dtype, eg.classes[c["w"][0]].dtype)
        groups.setdefault(key, {}).setdefault(c["root"], c)          # (the first tree of a region: its declared one)
    for members in groups.values():
        # (a group beyond the region bound -- one leaf read by every layer's projections -- has no subset to prefer)
        if 1 < len(members) <= MAX_WINDOW_OPS:
            _pack(eg, list(members.values()))


def _align(eg, frees):
    """(shared: one row of member labels per axis outside the sum, rest: each member's other labels)"""
    size = eg.labels.size
    matched = [set() for _ in frees]
    shared = []
    for a in frees[0]:
        row = [a]
        for i, free in enumerate(frees[1:], 1):
            b = a if a in free and a not in matched[i] else next(
                (b for b in free if b not in matched[i] and b not in frees[0] and size[b] == size[a]), None)
            if b is None:
                break
            row.append(b)
        else:
            shared.append(row)
            for i, b in enumerate(row):
                matched[i].add(b)
    return shared, [[l for l in free if l not in matched[i]] for i, free in enumerate(frees)]


def _pack(eg, members):
    xcls, xlabels = members[0]["x"]
    x = eg.classes[xcls]
    contracted = [i for i, l in enumerate(xlabels) if l in members[0]["contracted"]]
    kept = [i for i in range(len(xlabels)) if i not in contracted]
    frees = [[l for l in m["w"][1] if l not in m["contracted"]] for m in members]
    shared, rest = _align(eg, frees)
    names = [row[0] for row in shared]
    knames = [x.axes[i] for i in contracted]
    if any(len(r) > 1 for r in rest) or len({*names, *knames, *(x.axes[i] for i in kept)}) != len(names) + len(x.axes):
        return
    sizes = [eg.labels.size[r[0]] if r else 1 for r in rest]
    digest = hashlib.sha256(repr((names, knames, sizes, [bool(r) for r in rest])).encode()).hexdigest()[:10]
    total = f"_pk{digest}"
    comps = [f"{total}_{i}" for i in range(len(members))]
    for comp, size in zip(comps, sizes):
        eg.new_axes[comp] = Axis(comp, size, flags=frozenset({INNER}))
    eg.new_axes[total] = Axis(total, sum(sizes), flags=frozenset({INNER}), sum_of=tuple(comps))
    for a in (*comps, total):
        eg.sizes[a] = eg.labels.size[a] = eg.new_axes[a].size

    # the packed weight: each member's W read with its shared axes named as the first member's, its contracted axes as
    # X's, its own axis as its component
    parts, views = [], []
    for j, m in enumerate(members):
        mx = m["x"][1]
        view = {}
        for l in m["w"][1]:
            if l in m["contracted"]:
                view[l] = x.axes[mx.index(l)]
            elif l in rest[j]:
                view[l] = comps[j]
            else:
                view[l] = names[next(i for i, row in enumerate(shared) if row[j] == l)]
        views.append(view)
        parts.append((comps[j], m["w"][0], tuple(view[l] for l in m["w"][1])))
    axes = (*names, total, *knames)
    taken = set(axes)
    reference = Concat(total, tuple((comp, eg.class_expr(w, read, taken)) for comp, w, read in parts))
    weight = eg._class(("pack", tuple((w, read) for _, w, read in parts)), axes, eg.classes[parts[0][1]].dtype, True,
                       reference)
    eg.phase = members[0]["phase"]
    eg._node(weight, Concat(total, tuple((comp, Tensor(w, read)) for comp, w, read in parts)))

    # the packed product X . weight, and each member a restriction of it
    bound = {i: eg.labels.fresh(x.axes[i]) for i in contracted}
    xread = tuple(bound.get(i, x.axes[i]) for i in range(len(x.axes)))
    out = (*(x.axes[i] for i in kept), *names, total)
    net = N.Net((N.Factor(xcls, xread), N.Factor(weight, (*names, total, *(bound[i] for i in contracted)))), out)
    product, labels = eg._net_class(net, eg.classes[members[0]["root"]].dtype, {l: l for l in out})
    eg._join(product, labels, [(xcls, xread), (weight, net.factors[1].labels)])
    offsets = [sum(sizes[:j]) for j in range(len(members))]
    pread = Tensor(product, eg.classes[product].axes)
    for j, m in enumerate(members):
        mx = m["x"][1]
        node = {mx[i]: x.axes[i] for i in kept}
        node.update((l, view) for l, view in views[j].items() if l not in m["contracted"])
        root = Restrict(pread, total, comps[j] if rest[j] else None, offsets[j])
        view = tuple((a, node[l]) for a, l in zip(eg.classes[m["root"]].axes, m["labels"]) if a != node[l])
        eg._node(m["root"], root, views=view)
