"""Candidate enumeration: per-op mesh tilings, parameter resident layouts and the
realization kinds legal for each reshard primitive.  Pure functions of the Graph; no costs here."""
from __future__ import annotations

import itertools

import math

from autokernel.mesh.ir import BLOCK, CAUSAL, INNER, ROUTED, ROUTED_D, ZIGZAG, Graph, Illegal, Layout, Op, R, S, Tiling, check_tiling
from autokernel.mesh.semantics import _tensor_sum_inputs
from autokernel.mesh.shapes import _routed_pair_rows, routing_meta

MIN_AXIS = 4                    # axes smaller than this (e.g. the qkv triple) are never split


def axis_candidates(g: Graph, op: Op, u: str):
    """(axis, Dist) choices of one unit dim for `op`: None (replicated) plus every legal split"""
    f = g.mesh.size(u)
    out = [(None, None)]
    if "shard_axes" in op.spec:
        # an opaque local function (a local_map): only the axes it declares it can run sharded on, in blocks
        return out + [(a, BLOCK) for a in op.spec["shard_axes"] if g.axes[a].size % f == 0]
    meta = getattr(g, "meta", None) or {}
    routing = routing_meta(g)
    tok = routing[0] if routing is not None else None
    for a in op.iter_axes:
        ax = g.axes[a]
        if ax.has(INNER) or ax.size < MIN_AXIS:
            continue
        if ax.has(ROUTED):
            out.append((a, ROUTED_D(op.spec.get("hist", "hist"))))
            continue
        if ax.size % f:
            continue
        out.append((a, BLOCK))
        if a == tok and _routed_pair_rows(g, op):
            # an op between two expert-grouped GEMMs can work on the routed (token, slot) rows in place
            out.append((a, ROUTED_D(meta.get("hist", "hist"))))
        if ax.has(CAUSAL):
            # zigzag balances the causal work between units; for every other op it is the same work as
            # Block under another row order, so a whole layer can stay zigzag without permutes
            out.append((a, ZIGZAG))
    return out


def partial_candidates(g: Graph, op: Op, u: str):
    """inputs the op may consume as Partial(sum) over u (deferred merge): linear inputs, one at a time
    (two only for a linear add)"""
    opts = [()]
    lin = [t for t in op.linear_in if g.tensors[t].role != "param"]
    for t in lin:
        opts.append(((u, t),))
    if len(lin) == 2 and _tensor_sum_inputs(op):
        opts.append(tuple((u, t) for t in lin))
    return opts


SERIAL_CHUNKS = (1, 2, 4)


def nonempty_subsets(names):
    for k in range(1, len(names) + 1):
        yield from itertools.combinations(names, k)


def serial_options(g: Graph, op: Op, base: Tiling, chunks=SERIAL_CHUNKS):
    """mesh-level serial loops of a base tiling: (axis, chunks, dims, Dist) for every axis the map leaves whole and
    every non-empty set of mesh dims (legality and the step rules are checked by the caller)"""
    out = []
    if not op.roots:
        return out
    mapped = {a for _, a, _ in base.map}
    for x in op.iter_axes:
        ax = g.axes[x]
        if ax.has(INNER) or ax.parts or ax.size < MIN_AXIS or x in mapped:
            continue
        for D in nonempty_subsets(g.mesh.names):
            for dist in (BLOCK,) + ((ZIGZAG,) if ax.has(CAUSAL) else ()):
                for c in chunks:
                    out.append(((x, c, D, dist),))
    return out


def tilings(g: Graph, op: Op, deferred=True, serial=False):
    """all legal mesh tilings of one op: per mesh dim one axis (or none); an axis may occupy several dims; with
    `serial`, also every legal mesh-level serial loop over an axis the map leaves whole"""
    from autokernel.kernel.contract import NotDerivable
    from autokernel.mesh.steps import derive_steps
    units = g.mesh.names
    per_unit = [axis_candidates(g, op, u) for u in units]
    res = []
    for combo in itertools.product(*per_unit):
        mp = tuple((u, a, d) for u, (a, d) in zip(units, combo) if a is not None)
        free = [u for u, (a, d) in zip(units, combo) if a is None]
        ap_opts = [()]
        if deferred and free:
            for u in free:
                for ap in partial_candidates(g, op, u):
                    if ap and ap not in ap_opts:
                        ap_opts.append(ap)
        for ap in ap_opts:
            t = Tiling("mesh", op.name, mp, accept_partial=ap)
            try:
                check_tiling(g, t)
            except Illegal:
                continue
            res.append(t)
            if not serial or ap:
                continue
            for sr in serial_options(g, op, t):
                ts = Tiling("mesh", op.name, mp, sr)
                try:
                    check_tiling(g, ts)
                    derive_steps(g, op, ts)
                except (Illegal, NotDerivable):
                    continue
                res.append(ts)
    return res


def resident_layouts(g: Graph, w: str):
    """storage layouts of a parameter: per mesh dim replicated or sharded along one of its axes (an axis may occupy
    several dims; 1/N memory = sharded on every dim).  The FSDP "flat" shard of a row-major tensor is the Block shard
    of its leading axis, so it needs no separate kind."""
    t = g.tensors[w]
    leaves = []
    for a in t.axes:
        leaf = g.axes[a].parts[0] if g.axes[a].parts else a
        if g.axes[leaf].size >= MIN_AXIS:
            leaves.append(leaf)
    per_dim = [[R] + [S(x) for x in leaves] for _ in g.mesh.names]
    outs = []
    for combo in itertools.product(*per_dim):
        lay = Layout(w, "mesh", tuple(zip(g.mesh.names, combo)))
        ok = True
        for x in leaves:
            f = math.prod(g.mesh.size(u) for u, st in lay.per_unit if st.kind == "S" and st.axis == x)
            if g.axes[x].size % f:
                ok = False
        if ok:
            outs.append(lay)
    return list(dict.fromkeys(outs))
