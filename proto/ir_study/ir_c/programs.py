"""Evaluation programs: the catalog families (common/catalog.py, NOTES_catalog.md section 2), the Mercury hybrid and a
few compositions outside the catalog, written as IR C programs.  Roles (attention, sequence, key, hidden, heads, model
axes, column / row projections) come from common.catalog's graph-derived role helpers, as the catalog's own generators
use them; nothing here is used by the space generator (space.py).
"""
from __future__ import annotations

from proto.ir_study.common import catalog as C
from proto.ir_study.ir_c.ir import LOCAL, Digit, Family, Program


def over(mesh, axis, zigzag=False, role=None):
    """digits splitting `axis` over every mesh dim in rank order (role: one role for all of them instead)"""
    return tuple(Digit(axis, n, role or u, zigzag=zigzag and i == 0) for i, (u, n) in enumerate(mesh))


class Writer:
    def __init__(self, case, mesh):
        self.case, self.g, self.mesh = case, case.g, tuple(tuple(d) for d in mesh)
        self.R = C.roles(case)
        self.W = 1
        for _, n in self.mesh:
            self.W *= n

    def iterates(self, op, axis):
        return axis in self.g.op_by_name(op).iter_axes

    def sp(self, op, zigzag=False):
        return over(self.mesh, self.R.seq, zigzag) if self.iterates(op, self.R.seq) else ()

    def model(self, op):
        return C._model_axes(self.R, self.g, op)

    def tp(self, op, sp=True):
        m = self.model(op)
        if m:
            return over(self.mesh, m[0])
        return self.sp(op) if sp else ()

    def gemm(self, op):
        return C._gemm_kind(self.R, self.g, op, self.case.params)

    def kv(self):
        o = self.g.op_by_name(self.R.attention)
        return [t for t in dict.fromkeys(o.inputs) if self.R.key in set(o.spec.get("rename", {}).get(t, {}).values())]

    def q(self):
        return [t for t in dict.fromkeys(self.g.op_by_name(self.R.attention).inputs) if t not in self.kv()]

    def weights(self, ops):
        return sorted({t for op in ops for t in self.g.op_by_name(op).inputs if t in self.case.params})

    def fsdp(self, ops):
        return tuple((w, over(self.mesh, self.R.hidden)) for w in self.weights(ops))


# ----------------------------------------------------------------------------------------------- attention
def attention(w, kind, zigzag=False, carried=False, head_dim=None):
    """the attention op's family under attention family `kind`"""
    R, mesh, att = w.R, w.mesh, w.R.attention
    heads = R.heads[0]
    if kind == "ulysses":
        return Family(att, over(mesh, heads))
    if kind == "agkv":
        return Family(att, w.sp(att, zigzag))
    if kind == "ring":
        s = over(mesh, R.seq, zigzag)
        key = Digit(R.key, w.W, "t0", shift=tuple(range(len(s))), zigzag=zigzag)
        return Family(att, s + (key,), merge="chain", kernel="carry" if carried else "own",
                      routes=tuple((t, "relay") for t in w.kv()))
    if kind == "passq":
        k = over(mesh, R.key, zigzag)
        q = Digit(R.seq, w.W, "t0", shift=tuple(range(len(k))), zigzag=zigzag)
        return Family(att, k + (q,), routes=tuple((t, "relay") for t in w.q()))
    if kind == "usp":
        # queries: the union of the head-dim group's sequence blocks (rank order): the head dim's digit is local
        s = [Digit(R.seq, n, LOCAL if u == head_dim else u) for u, n in mesh]
        while s[-1].role == LOCAL:
            s.pop()
        ring = next(i for i, d in enumerate(s) if d.role != LOCAL)
        key = [Digit(R.key, d.n, LOCAL if d.role == LOCAL else "t0", shift=() if d.role == LOCAL else (ring,))
               for d in s]
        h = Digit(heads, dict(mesh)[head_dim], head_dim)
        return Family(att, tuple(s) + tuple(key) + (h,), merge="chain", routes=tuple((t, "relay") for t in w.kv()))
    if kind == C.MERCURY_HYBRID:
        return Family(att, mercury_digits(w), merge="chain", routes=tuple((t, "hoist") for t in w.q() + w.kv()))
    raise ValueError(kind)


def mercury_digits(w):
    """NOTES_catalog.md section 3 (Q, K, V redistributed once before the loop: hoisted).  2x4: heads in 4 blocks (H00 on
    a, H01 on b), keys in 2 halves (KV0 on b, after H01), queries in 4 chunks: Q00 shifted by H01, Q01 by KV0.  4x2 / flat 8: heads in 4 blocks on the 4-way part,
    keys on the 2-way part, queries in 2 chunks shifted by KV0."""
    R, mesh = w.R, w.mesh
    sizes = tuple(n for _, n in mesh)
    heads, key, seq = R.heads[0], R.key, R.seq
    if sizes == (2, 4):
        (a, _), (b, _) = mesh
        return (Digit(heads, 2, a), Digit(heads, 2, b), Digit(key, 2, b),
                Digit(seq, 2, "t0", shift=(1,)), Digit(seq, 2, "t1", shift=(2,)))
    if sizes == (4, 2):
        (a, _), (b, _) = mesh
        return Digit(heads, 4, a), Digit(key, 2, b), Digit(seq, 2, "t0", shift=(1,))
    (u, _), = mesh
    return Digit(heads, 4, u), Digit(key, 2, u), Digit(seq, 2, "t0", shift=(1,))


def attention_block(w, ops, kind, fsdp=False, zigzag=False, carried=False, head_dim=None):
    fams = [attention(w, kind, zigzag, carried, head_dim) if op == w.R.attention else Family(op, w.sp(op, zigzag))
            for op in ops]
    return fams, w.fsdp(ops) if fsdp else ()


# ----------------------------------------------------------------------------------------------- tensor parallel
def tpsp(w, ops):
    return [Family(op, w.tp(op)) for op in ops], ()


def asynctp(w, ops, chunks=2):
    """column / row projections in `chunks` time chunks of every device's sequence block (strided: a local digit over
    the W blocks outside the time digit), the rest as TP+SP"""
    loop = (Digit(w.R.seq, w.W, LOCAL), Digit(w.R.seq, chunks, "t0"))
    return [Family(op, w.tp(op) + (loop if w.gemm(op) in ("column", "row") else ())) for op in ops], ()


def domino(w, ops, chunks=2):
    """TP without sequence sharding, every op in `chunks` contiguous sequence chunks"""
    return [Family(op, w.tp(op, sp=False) + (Digit(w.R.seq, chunks, "t0"),)) for op in ops], ()


def sp_block(w, ops, fsdp=False):
    return [Family(op, w.sp(op)) for op in ops], w.fsdp(ops) if fsdp else ()


def block_program(w, ops, name, knobs):
    if name in ("tpsp", "asynctp", "domino"):
        return dict(tpsp=tpsp, asynctp=asynctp, domino=domino)[name](w, ops, **{k: v for k, v in knobs.items()
                                                                              if k == "chunks"})
    if name in ("sp", "fsdp"):
        return sp_block(w, ops, fsdp=name == "fsdp")
    fsdp, _, kind = name.rpartition("+")
    return attention_block(w, ops, kind, fsdp=fsdp == "fsdp", **{k: v for k, v in knobs.items() if k != "chunks"})


def program(case, mesh, name, **knobs):
    """the IR C program of catalog family `name` (or MERCURY_HYBRID) with the catalog generator's knobs"""
    w = Writer(case, mesh)
    R = w.R
    if name == "domino-layer":
        fams, params = domino(w, R.attn + R.mlp, **knobs)
        return Program(tuple(fams), params)
    if name == C.MERCURY_HYBRID:
        parts = [(R.attn, C.MERCURY_HYBRID), (R.mlp, "sp")]
    elif "|" in name:
        a, m = name.split("|")
        parts = [(R.attn, a), (R.mlp, m)]
    else:
        parts = [(R.attn or R.mlp, name)]
    fams, params, fences = [], [], []
    for k, (ops, part) in enumerate(p for p in parts if p[0]):
        f, p = block_program(w, ops, part, knobs)
        fams += f
        params += p
        if k:
            fences.append(ops[0])
    return Program(tuple(fams), tuple(params), fences=tuple(fences))


# ----------------------------------------------------------------------------------------------- outside the catalog
def heads_x_agkv(case, mesh):
    """2-D mesh: the attention split over its heads along dims[0] and over the queries along dims[1], K / V of its heads
    all-gathered (Ulysses x AG-KV); every other op sequence-sharded"""
    w = Writer(case, mesh)
    (a, na), (b, nb) = w.mesh
    att = Family(w.R.attention, (Digit(w.R.heads[0], na, a), Digit(w.R.seq, nb, b)))
    fams = [att if op == w.R.attention else Family(op, w.sp(op)) for op in w.R.attn]
    if w.R.mlp:
        fams += sp_block(w, w.R.mlp)[0]
    return Program(tuple(fams), fences=(w.R.mlp[0],) if w.R.mlp else ())


def tp_x_sp(case, mesh):
    """2-D mesh: TP over dims[0] (model axes) x sequence parallel over dims[1] for every op (2-D tensor x sequence)"""
    w = Writer(case, mesh)
    (a, na), (b, nb) = w.mesh
    fams = []
    for op in w.R.attn + w.R.mlp:
        m = w.model(op)
        d = (Digit(m[0], na, a),) if m else (Digit(w.R.seq, na, a),) if w.iterates(op, w.R.seq) else ()
        if w.iterates(op, w.R.seq):
            d += (Digit(w.R.seq, nb, b),)
        fams.append(Family(op, d))
    return Program(tuple(fams))


def head_chunked_ulysses(case, mesh, chunks=2):
    """Ulysses whose head-parallel part runs in `chunks` time chunks of the query heads per KV head, shared by every op
    that iterates them (Q projection, Q RoPE, attention, O projection): the all-to-alls of chunk k overlap the compute
    of chunk k +- 1; the O projection's partials over the chunks fold on the device (chain)"""
    w = Writer(case, mesh)
    qh = w.R.heads[1]
    fams = []
    for op in w.R.attn:
        loop = (Digit(qh, chunks, "t0"),) if w.iterates(op, qh) else ()
        if op == w.R.attention:
            fams.append(Family(op, over(w.mesh, w.R.heads[0]) + loop))
        else:
            fams.append(Family(op, w.sp(op) + loop, merge="chain" if qh in w.g.op_by_name(op).contract_axes else "consumer"))
    return Program(tuple(fams))


def cm_asynctp(case, mesh):
    """collective-matmul async TP (the form the catalog does not generate): every column projection walks the sequence
    blocks in rotated order (time digit shifted by its model-axis digit), its input relayed around the ring; every row
    projection likewise, its partial outputs passed along the ring (chain); the rest as TP+SP"""
    w = Writer(case, mesh)
    fams = []
    for op in w.R.attn or w.R.mlp:
        d = w.tp(op)
        if w.gemm(op) in ("column", "row"):
            d += (Digit(w.R.seq, w.W, "t0", shift=tuple(range(len(d)))),)
            src = [t for t in w.g.op_by_name(op).inputs if t not in case.params]
            fams.append(Family(op, d, merge="chain" if w.gemm(op) == "row" else "consumer",
                               routes=tuple((t, "relay") for t in src) if w.gemm(op) == "column" else ()))
        else:
            fams.append(Family(op, d))
    return Program(tuple(fams))


def ring_merged_qkv(case, mesh):
    """the ring family with G' = the merged QKV projection (every class whose alternative slices one tensor an einsum
    makes takes that alternative; the einsum's fused weight starts as its resident parameter): the catalog's ring plus
    an e-graph rewrite, not a new pattern"""
    from proto.ir_study.ir_c.lower import computed
    w, g = Writer(case, mesh), case.g
    choice = {}
    for c, ns in case.alternatives.items():
        alt = [n for n in ns if n != case.choice.get(c) and len(set(g.op_by_name(n).inputs)) == 1]
        src = case.choice.get(g.op_by_name(alt[0]).inputs[0]) if alt else None
        if src in case.ops and g.op_by_name(src).kind == "einsum":
            choice[c] = alt[0]
            for t in g.op_by_name(src).inputs:
                if t in g.extraction.residents:
                    choice[t] = g.extraction.residents[t]
    base = {f.op: f for f in program(case, mesh, "ring").families}
    ops = computed(case, {**case.choice, **choice})
    return Program(tuple(base.get(op, Family(op, w.sp(op))) for op in ops), choice=tuple(sorted(choice.items())))
