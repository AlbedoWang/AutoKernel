"""Expert patterns written as IR-A programs: every catalog family (common/catalog.py names), the Mercury hybrid and
compositions outside the catalog.  Evaluation fixtures: the ops' roles (attention, head / sequence / hidden axes, model
axes, column / row projections) come from common.catalog.roles as the catalog's generators take them; the space
generator (space.py) never reads this file.

Layout vocabulary (all IR-A primitives): over(axis) = split(axis, mesh dim sizes) with sub-axis i distributed on dim i
(rank order, the I/O contract's layout); a dim listed in `gap` keeps its sub-axis in the kernel (a cyclic layout:
USP's query rows); time(...) binds sub-axes to the nest's time levels; shift(x, y); compute_at = Program.at.
"""
from __future__ import annotations

import math

from proto.ir_study.common import catalog as C
from proto.ir_study.common.builders import Builder
from proto.ir_study.common.cases import WORLD, leaves
from proto.ir_study.ir_a.ir import Program, Sched, components, computed, sum_split


class _Layouts:
    def __init__(self, case, mesh, choice=None):
        self.case, self.g, self.mesh = case, case.g, tuple(tuple(d) for d in mesh)
        self.R = C.roles(case, choice)
        self.sizes = [n for _, n in self.mesh]

    def op(self, name):
        return self.g.op_by_name(name)

    def over(self, axis, gap=(), dims=None):
        """(split, mesh): axis split over `dims` (default all, in mesh order), sub-axis i on dims[i]; a dim in `gap` is
        a kernel sub-axis (a trailing one dropped: it is the remainder)"""
        dims = [d for d in self.mesh if dims is None or d[0] in dims]
        while dims and dims[-1][0] in gap:
            dims = dims[:-1]
        split = {axis: tuple(n for _, n in dims)} if dims else {}
        return split, {u: [(axis, i)] for i, (u, _) in enumerate(dims) if u not in gap}

    @staticmethod
    def sched(*parts, time=(), shift=None):
        split, mesh = {}, {}
        for sp, me in parts:
            for a, fs in sp.items():
                split[a] = split.get(a, ()) + tuple(fs)
            for u, xs in me.items():
                mesh.setdefault(u, []).extend(xs)
        return Sched.of(split, mesh, time, shift)

    def sp(self, op, gap=()):
        return self.over(self.R.seq, gap) if self.R.seq in self.op(op).iter_axes else ({}, {})

    def model(self, op):
        m = C._model_axes(self.R, self.g, op)
        return m[0] if m else None

    def tp(self, op, seq=True):
        m = self.model(op)
        return self.sched(self.over(m)) if m else self.sched(self.sp(op)) if seq else Sched()

    def gemm(self, op):
        return C._gemm_kind(self.R, self.g, op, self.case.params)

    def weights(self, ops):
        return {w: self.R.hidden for op in ops for w in self.op(op).inputs if w in self.case.params}


def _merge(progs):
    p = progs[0]
    for q in progs[1:]:
        for f in ("sched", "at", "read", "write", "weights", "kernel"):
            getattr(p, f).update(getattr(q, f))
    return p


# ----------------------------------------------------------------------------------------------- attention block
def _attention(L, ops, kind, fsdp=False, head_dim=None, carried=False):
    R, sizes = L.R, L.sizes
    s, k, h = R.seq, R.key, R.heads[0]
    sched = {op: L.sched(L.sp(op)) for op in ops}
    p = Program(L.case, L.mesh, sched, weights=L.weights(ops) if fsdp else {})
    att = R.attention
    out = L.case.class_of[L.op(att).outputs[0]]
    n = len(sizes)
    if kind == "ulysses":
        sched[att] = L.sched(L.over(h))
    elif kind in ("agkv", "aglatent"):
        sched[att] = L.sched(L.over(s))
        if kind == "aglatent":          # the per-head K / V ops replicated over every key: only the latent moves
            side = C._kv_side(C._Ctx(Builder(L.case, L.mesh, "", L.R.choice), R), ops)
            sched.update({op: Sched() for op in side})
    elif kind == "ring":
        sched[att] = L.sched(L.over(s), ({k: sizes}, {}), time=[(k, i) for i in range(n)],
                             shift={(k, i): (s, i) for i in range(n)})
        if carried:
            p.kernel[att] = "nest"
    elif kind == "passq":
        sched[att] = L.sched(L.over(k), ({s: sizes}, {}), time=[(s, i) for i in range(n)],
                             shift={(s, i): (k, i) for i in range(n)})
        p.write[(att, out)] = (n, "home")
    elif kind == "usp":
        ring, = [u for u, _ in L.mesh if u != head_dim]
        sp, _ = L.over(s, gap=(head_dim,))
        r = [u for u, _ in L.mesh][:len(sp[s])].index(ring)
        sched[att] = L.sched(L.over(h, dims=(head_dim,)), L.over(s, gap=(head_dim,)), ({k: sp[s]}, {}),
                             time=[(k, r)], shift={(k, r): (s, r)})
    elif kind == C.MERCURY_HYBRID:
        sched[att] = _mercury(L)
        p.read.update({(att, t): 0 for t in L.op(att).inputs})
        p.write[(att, out)] = (len(sched[att].time), "next")
    else:
        raise ValueError(kind)
    return p


def _mercury(L):
    """SOSP'25 fig. 13 as common/catalog.py reads it (NOTES_catalog.md section 3).  2x4: heads in 4 blocks (H00 on a,
    H01 joined with the key half KV0 on b), queries in 4 chunks over two time levels, Shift Q00 by H01, Shift Q01 by
    KV0.  4x2 / flat: H0 (4 blocks) on the 4-way part, KV0 on the 2-way part, Shift Q0 by KV0."""
    R, sizes = L.R, tuple(L.sizes)
    s, k, h = R.seq, R.key, R.heads[0]
    if sizes == (2, 4):
        (a, _), (b, _) = L.mesh
        return Sched.of({h: (2, 2), k: (2,), s: (2, 2)}, {a: [(h, 0)], b: [(h, 1), (k, 0)]}, [(s, 0), (s, 1)],
                        {(s, 0): (h, 1), (s, 1): (k, 0)})
    if sizes == (4, 2):
        (a, _), (b, _) = L.mesh
        return Sched.of({h: (4,), k: (2,), s: (2,)}, {a: [(h, 0)], b: [(k, 0)]}, [(s, 0)], {(s, 0): (k, 0)})
    (u, _), = L.mesh
    return Sched.of({h: (4,), k: (2,), s: (2,)}, {u: [(h, 0), (k, 0)]}, [(s, 0)], {(s, 0): (k, 0)})


# ----------------------------------------------------------------------------------------------- TP / MLP blocks
def _chunks(L, op, base):
    """base with the sequence axis cut into 2 chunks by a time loop"""
    return Sched.of({**dict(base.split), L.R.seq: (2,)}, dict(base.mesh), [(L.R.seq, 0)])


def _tp(L, ops, kind):
    """tpsp / asynctp / domino / tp (the decode step's TP: no token sharding, no loop)"""
    sched = {op: L.tp(op, seq=kind not in ("domino", "tp")) for op in ops}
    p = Program(L.case, L.mesh, sched)
    if kind == "domino":
        for op in ops:
            sched[op] = _chunks(L, op, sched[op])
            p.at[op] = ops[0]
    elif kind == "tp":                  # the row projections' partials all-reduced: folded on every reader
        p.write.update({(op, L.case.class_of[L.op(op).outputs[0]]): (0, "home") for op in ops if L.gemm(op) == "row"})
    elif kind == "asynctp":
        params = L.case.params
        for op in ops:
            if L.gemm(op) in ("column", "row"):
                sched[op] = _chunks(L, op, sched[op])
            if L.gemm(op) == "row":
                p.write[(op, L.case.class_of[L.op(op).outputs[0]])] = (1, "home")
        cols = [op for op in ops if L.gemm(op) == "column"]
        for op in cols:
            src = [t for t in L.op(op).inputs if t not in params]
            p.at[op] = next(x for x in cols if set(src) <= set(L.op(x).inputs))
    return p


def _block(L, ops, name, **knobs):
    if name in C.TP_FAMILIES or name == "tp":
        return _tp(L, ops, name)
    if name in ("sp", "fsdp", "dp"):
        return Program(L.case, L.mesh, {op: L.sched(L.sp(op)) for op in ops},
                       weights=L.weights(ops) if name == "fsdp" else {})
    if name == "dpattn":                # token-parallel, except the ops writing a case output held replicated
        outs = set(L.case.outputs)
        return Program(L.case, L.mesh, {op: Sched() if outs & {L.case.class_of[t] for t in L.op(op).outputs}
                                        else L.sched(L.sp(op)) for op in ops})
    fsdp, _, kind = name.rpartition("+")
    return _attention(L, ops, kind, fsdp=fsdp == "fsdp", **knobs)


def family_program(case, mesh, name, choice=None, **knobs):
    """the IR-A program of catalog family `name` (or MERCURY_HYBRID) on case x mesh, under G' = case.choice overridden
    by `choice` (`name` with ABSORB: G' through the absorbed attention, as catalog.generate); knobs as
    catalog.families / catalog.generate (head_dim for usp, carried for ring)"""
    full = name
    if C.ABSORB in name:
        choice, name = {**C.through(case, C.absorbed(case)), **(choice or {})}, name.replace(C.ABSORB, "")
    L = _Layouts(case, mesh, choice)
    R = L.R
    if name == "domino-layer":
        p = _tp(L, R.attn + R.mlp, "domino")
    elif name == C.MERCURY_HYBRID:
        p = _merge([_block(L, ops, part) for ops, part in ((R.attn, name), (R.mlp, "sp")) if ops])
    elif "|" in name:
        a, m = name.split("|")
        p = _merge([_block(L, R.attn, a, **{k: v for k, v in knobs.items() if k in ("head_dim", "carried")}),
                    _block(L, R.mlp, m)])
    else:
        p = _block(L, R.attn or R.mlp, name, **knobs)
    p.name, p.choice = f"ir_a:{full}", dict(L.R.choice)
    return p


# ----------------------------------------------------------------------------------------------- outside the catalog
def tpcp(case, mesh, head_dim):
    """Megatron TP x CP on a 2-D mesh: model axes over `head_dim`, every op's sequence over the other dim (norms and
    residuals over both: sequence parallel inside the TP group), the attention a ring over the other dim"""
    L = _Layouts(case, mesh)
    R = L.R
    ring, = [u for u, _ in L.mesh if u != head_dim]
    sched = {}
    for op in R.attn + R.mlp:
        m = L.model(op)
        sched[op] = L.sched(L.over(m, dims=(head_dim,)), L.sp(op, gap=(head_dim,))) if m else L.sched(L.sp(op))
    if R.attention:
        base = sched[R.attention]
        sp = dict(base.split)[R.seq]
        r = [u for u, _ in L.mesh][:len(sp)].index(ring)
        sched[R.attention] = Sched.of({**dict(base.split), R.key: sp}, dict(base.mesh), [(R.key, r)],
                                      {(R.key, r): (R.seq, r)})
    return Program(case, L.mesh, sched, name="ir_a:tpcp")


def headpipe(case, mesh):
    """Ulysses with the attention and the output projection in one loop over query-head chunks (the head axis minor
    to the KV head): the all-to-all of Q and of the attention output run per chunk, overlapping the attention and
    the projection, whose head contraction accumulates over the loop"""
    L = _Layouts(case, mesh)
    R = L.R
    p = _attention(L, R.attn, "ulysses")
    att, qg = R.attention, R.heads[1]
    proj = next(op for op in R.attn if L.gemm(op) == "row")
    for op in (att, proj):
        base = p.sched[op]
        p.sched[op] = Sched.of({**dict(base.split), qg: (2,)}, dict(base.mesh), [(qg, 0)])
    p.at[proj] = att
    if R.mlp:
        p = _merge([p, _block(L, R.mlp, "sp")])
    p.name = "ir_a:headpipe"
    return p


def collmm(case, mesh):
    """collective-matmul TP for the MLP block: the column projections loop over the sequence blocks shifted by their
    model-axis coordinate, their input rotating; the row projection the same loop with its partial sums rotating
    (partial rotation) instead of a reduce-scatter"""
    L = _Layouts(case, mesh)
    R = L.R
    n = len(L.sizes)
    p = _tp(L, R.mlp, "tpsp")
    for op in R.mlp:
        kind, m = L.gemm(op), L.model(op)
        if kind in ("column", "row"):
            p.sched[op] = Sched.of({m: tuple(L.sizes), R.seq: tuple(L.sizes)}, dict(L.over(m)[1]),
                                   [(R.seq, i) for i in range(n)], {(R.seq, i): (m, i) for i in range(n)})
        if kind == "row":
            p.write[(op, case.class_of[L.op(op).outputs[0]])] = (n, "next")
    p.name = "ir_a:collmm"
    return p


def fsdp_stream(case, mesh):
    """FSDP MLP block whose ops over the inner (model) axis share one loop over 2 chunks of it: the weight chunks are
    all-gathered per iteration and the down projection accumulates over the loop"""
    L = _Layouts(case, mesh)
    R = L.R
    p = _block(L, R.mlp, "fsdp")
    inner = [op for op in R.mlp if L.model(op)]
    for op in inner:
        base, m = p.sched[op], L.model(op)
        p.sched[op] = Sched.of({**dict(base.split), m: (2,)}, dict(base.mesh), [(m, 0)])
        p.at[op] = inner[0]
    p.name = "ir_a:fsdp_stream"
    return p


def rewritten_sp(case, mesh):
    """`sp` with G' = every class with alternatives computed by its other producer (the e-graph's alternative cut)"""
    L = _Layouts(case, mesh)
    choice = {c: next(n for n in ns if n != case.choice[c]) for c, ns in case.alternatives.items() if len(ns) > 1}
    ops = computed(case, {**case.choice, **choice})
    return Program(case, L.mesh, {op: L.sched(L.sp(op)) for op in ops}, choice=choice, name="ir_a:sp+rewrite")


# ----------------------------------------------------------------------------------------------- egraph-v2 forms
def packed_projection(case):
    """(op, axis, weight class): the first packed projection -- an einsum reading a packed weight (a class with a
    resident parameter) -- with a direct-sum output axis every component of which the world divides (MLA's
    q_a (+) kv_a: no axis shared outside the sum)"""
    g, res = case.g, case.g.extraction.residents
    op, axis = next((n, a) for n in case.ops for a in g.op_by_name(n).iter_axes if g.op_by_name(n).kind == "einsum"
                    and set(g.op_by_name(n).inputs) & set(res) and sum_split(g, g.op_by_name(n), a)
                    and math.gcd(*components(g, a)) % WORLD == 0)
    w, = [t for t in g.op_by_name(op).inputs if t in res]
    return op, axis, w


def packed(case, mesh, resident=True):
    """(b) agkv (MLP block sp) with G' through the packed projection: that projection column-parallel component by
    component over all devices (`sumsplit`, its input all-gathered), the components restricted out of it
    sequence-sharded (an all-to-all); the packed weight taken as its resident parameter (placed where read), or
    computed replicated"""
    op, axis, w = packed_projection(case)
    choice = {**C.through(case, op), **({w: case.g.extraction.residents[w]} if resident else {})}
    p = family_program(case, mesh, "agkv|sp" if C.roles(case).mlp else "agkv", choice=choice)
    L = _Layouts(case, mesh, choice)
    p.sched[op] = L.sched(L.over(axis))
    p.name = f"ir_a:packed{'+resident' if resident else ''}"
    return p


def products(case):
    """the precomputed weight products: resident classes all of whose producers are contractions (W_UQ W_UK,
    W_UV W_O), as catalog.through defines them"""
    g = case.g
    return {c for c in g.extraction.residents if c in case.alternatives
            and all(g.op_by_name(n).contract_axes for n in case.alternatives[c])}


def derived(case, mesh, name, shard=False):
    """(c) family `name` under G' through the absorbed attention with every precomputed weight product taken as its
    resident parameter and read through the alternative that reads it; the residents start where their readers use
    them, or (shard, FSDP-style) block-sharded over all devices along their first non-inner axis that is not a model
    axis and the world divides, gathered for the readers (IR A's `weights`)"""
    g, res, prods = case.g, case.g.extraction.residents, products(case)
    choice = C.through(case, C.absorbed(case))
    for n in case.ops:
        read = set(g.op_by_name(n).inputs) & prods
        if read:
            choice.update({case.class_of[x]: n for x in g.op_by_name(n).outputs})
            choice.update({t: res[t] for t in read})
    p = family_program(case, mesh, name, choice=choice)
    if shard:
        model = C.roles(case, choice).model
        p.weights.update({res[c]: next(a for a in leaves(g, c) if a not in model and not g.axes[a].has("inner")
                                        and g.axes[a].size % WORLD == 0) for c in prods})
    p.name = f"ir_a:{name}+derived{'+shard' if shard else ''}"
    return p


def splitkv(case, mesh, head_dim=None, loop=False):
    """(d) the decode step under G' through the absorbed attention (k = v = the written latent cache): every op
    replicated but the attention, whose cache key axis splits over all dims -- or over the dim other than `head_dim`,
    the heads over `head_dim` (flash-decoding x TP); its partials reduced into its replicated readers.  loop: the
    heads over all dims and the keys a 2-step time loop on every device (partials folded locally each step)"""
    choice = C.through(case, C.absorbed(case))
    L = _Layouts(case, mesh, choice)
    R = L.R
    p = Program(case, L.mesh, {op: Sched() for op in R.attn + R.mlp}, choice=dict(R.choice),
                name=f"ir_a:splitkv{'-loop' if loop else ''}{'-' + head_dim if head_dim else ''}")
    if loop:
        p.sched[R.attention] = L.sched(L.over(R.heads[0]), ({R.key: (2,)}, {}), time=[(R.key, 0)])
    elif head_dim:
        other = tuple(u for u, _ in L.mesh if u != head_dim)
        p.sched[R.attention] = L.sched(L.over(R.heads[0], dims=(head_dim,)), L.over(R.key, dims=other))
    else:
        p.sched[R.attention] = L.sched(L.over(R.key))
    return p
