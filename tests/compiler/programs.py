"""Evaluation programs: the catalog families (common/catalog.py, NOTES_catalog.md section 2), the Mercury hybrid and a
few compositions outside the catalog, written as IR C programs.  Roles (attention, sequence, key, hidden, heads, model
axes, column / row projections) come from common.catalog's graph-derived role helpers, as the catalog's own generators
use them; nothing here is used by the space generator (space.py).
"""
from __future__ import annotations

from tests.compiler import catalog as C
from autokernel.compiler.ir.geometry import Builder
from autokernel.compiler.ir.block import LOCAL, AxisSplit, OpMapping, BlockProgram


def over(mesh, axis, zigzag=False, role=None):
    """digits splitting `axis` over every mesh dim in rank order (role: one role for all of them instead)"""
    return tuple(AxisSplit(axis, n, role or u, zigzag=zigzag and i == 0) for i, (u, n) in enumerate(mesh))


class Writer:
    def __init__(self, case, mesh, choice=None):
        self.case, self.g, self.mesh = case, case.g, tuple(tuple(d) for d in mesh)
        self.R = C.roles(case, choice)
        self.W = 1
        for _, n in self.mesh:
            self.W *= n
        o = self.g.op_by_name(self.R.attention) if self.R.attention else None
        renamed = o is not None and any(ren.get(self.R.seq) == self.R.key for ren in o.spec.get("rename", {}).values())
        self.alias = self.R.key if renamed else None    # as catalog._Ctx: the key axis when the attention renames seq

    def iterates(self, op, axis):
        return axis in self.g.op_by_name(op).iter_axes

    def sp(self, op, zigzag=False):
        """sequence-sharded: the token axis, or the key axis of an op that iterates the sequence only as keys"""
        a = self.R.seq if self.iterates(op, self.R.seq) else self.alias if self.alias and self.iterates(op, self.alias) \
            else None
        return over(self.mesh, a, zigzag) if a else ()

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
        """the attention's inputs whose view holds the key axis (renamed, or natively: a decode cache)"""
        o = self.g.op_by_name(self.R.attention)
        return [t for t in dict.fromkeys(o.inputs) if self.R.key in C._view(self.g, o, t)]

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
        return OpMapping(att, over(mesh, heads))
    if kind in ("agkv", "aglatent"):
        return OpMapping(att, w.sp(att, zigzag))
    if kind == "ring":
        s = over(mesh, R.seq, zigzag)
        key = AxisSplit(R.key, w.W, "t0", shift=tuple(range(len(s))), zigzag=zigzag)
        return OpMapping(att, s + (key,), reduction="chain", kernel="carry" if carried else "own",
                      routing=tuple((t, "relay") for t in w.kv()))
    if kind == "passq":
        k = over(mesh, R.key, zigzag)
        q = AxisSplit(R.seq, w.W, "t0", shift=tuple(range(len(k))), zigzag=zigzag)
        return OpMapping(att, k + (q,), routing=tuple((t, "relay") for t in w.q()))
    if kind == "usp":
        # queries: the union of the head-dim group's sequence blocks (rank order): the head dim's digit is local
        s = [AxisSplit(R.seq, n, LOCAL if u == head_dim else u) for u, n in mesh]
        while s[-1].role == LOCAL:
            s.pop()
        ring = next(i for i, d in enumerate(s) if d.role != LOCAL)
        key = [AxisSplit(R.key, d.n, LOCAL if d.role == LOCAL else "t0", shift=() if d.role == LOCAL else (ring,))
               for d in s]
        h = AxisSplit(heads, dict(mesh)[head_dim], head_dim)
        return OpMapping(att, tuple(s) + tuple(key) + (h,), reduction="chain", routing=tuple((t, "relay") for t in w.kv()))
    if kind == C.MERCURY_HYBRID:
        return OpMapping(att, mercury_digits(w), reduction="chain", routing=tuple((t, "hoist") for t in w.q() + w.kv()))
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
        return (AxisSplit(heads, 2, a), AxisSplit(heads, 2, b), AxisSplit(key, 2, b),
                AxisSplit(seq, 2, "t0", shift=(1,)), AxisSplit(seq, 2, "t1", shift=(2,)))
    if sizes == (4, 2):
        (a, _), (b, _) = mesh
        return AxisSplit(heads, 4, a), AxisSplit(key, 2, b), AxisSplit(seq, 2, "t0", shift=(1,))
    (u, _), = mesh
    return AxisSplit(heads, 4, u), AxisSplit(key, 2, u), AxisSplit(seq, 2, "t0", shift=(1,))


def attention_block(w, ops, kind, fsdp=False, zigzag=False, carried=False, head_dim=None):
    """every op but the attention sequence-sharded; aglatent: the ops with a head axis that reach the attention only
    through its K / V (catalog._kv_side) replicated -- K / V recomputed from the gathered latent"""
    side = C._kv_side(C._Ctx(Builder(w.case, w.mesh, "roles", w.R.choice), w.R), ops) if kind == "aglatent" else ()
    fams = [attention(w, kind, zigzag, carried, head_dim) if op == w.R.attention else
            OpMapping(op, () if op in side else w.sp(op, zigzag)) for op in ops]
    return fams, w.fsdp(ops) if fsdp else ()


# ----------------------------------------------------------------------------------------------- tensor parallel
def tpsp(w, ops):
    return [OpMapping(op, w.tp(op)) for op in ops], ()


def asynctp(w, ops, chunks=2):
    """column / row projections in `chunks` time chunks of every device's sequence block (strided: a local digit over
    the W blocks outside the time digit), the rest as TP+SP"""
    loop = (AxisSplit(w.R.seq, w.W, LOCAL), AxisSplit(w.R.seq, chunks, "t0"))
    return [OpMapping(op, w.tp(op) + (loop if w.gemm(op) in ("column", "row") else ())) for op in ops], ()


def domino(w, ops, chunks=2):
    """TP without sequence sharding, every op in `chunks` contiguous sequence chunks"""
    return [OpMapping(op, w.tp(op, sp=False) + (AxisSplit(w.R.seq, chunks, "t0"),)) for op in ops], ()


def sp_block(w, ops, fsdp=False):
    return [OpMapping(op, w.sp(op)) for op in ops], w.fsdp(ops) if fsdp else ()


def tp_block(w, ops):
    """TP without token sharding (decode): ops with model axes split over them, every other op replicated"""
    return [OpMapping(op, w.tp(op, sp=False)) for op in ops], ()


def dp_attention(w, ops):
    """every op token-sharded except the ops writing a case output (the cache writes): replicated, from their
    gathered inputs, so the caches stay where the contract holds them"""
    outs = set(w.case.outputs)
    return [OpMapping(op, () if outs & {w.case.class_of[t] for t in w.g.op_by_name(op).outputs} else w.sp(op))
            for op in ops], ()


TP_BLOCKS = dict(tpsp=tpsp, asynctp=asynctp, domino=domino, tp=tp_block, dpattn=dp_attention)
CHUNKED = ("asynctp", "domino")


def block_program(w, ops, name, knobs):
    if name in TP_BLOCKS:                       # chunks: only the chunked blocks (catalog's other parts ignore it)
        return TP_BLOCKS[name](w, ops, **{k: v for k, v in knobs.items() if k == "chunks" and name in CHUNKED})
    if name in ("sp", "fsdp", "dp"):
        return sp_block(w, ops, fsdp=name == "fsdp")
    fsdp, _, kind = name.rpartition("+")
    return attention_block(w, ops, kind, fsdp=fsdp == "fsdp", **{k: v for k, v in knobs.items() if k != "chunks"})


def program(case, mesh, name, choice=None, **knobs):
    """the IR C program of catalog family `name` (or MERCURY_HYBRID) with the catalog generator's knobs, under G' =
    case.choice overridden by `choice`; `name` with catalog.ABSORB: G' through the absorbed attention, as
    catalog.generate.  A single family name (no "|") is that family's block rule on every block of the case: on a
    full layer the MLP block takes the same rule (tpsp: TP+SP; an attention family: every op but the attention
    sequence-sharded, as its attention block does), fenced as a composition "a|m" is; on a one-block case (llama_prefill_attention / llama_prefill_mlp / deepseek_v3_prefill_attention)
    the one block, as catalog.generate"""
    if C.ABSORB in name:
        choice, name = {**C.through(case, C.absorbed(case)), **(choice or {})}, name.replace(C.ABSORB, "")
    w = Writer(case, mesh, choice)
    R = w.R
    pick = tuple(sorted(R.choice.items())) if choice else ()
    if name == "domino-layer":
        fams, params = domino(w, R.attn + R.mlp, **knobs)
        return BlockProgram(tuple(fams), params, graph_selection=pick)
    if name == C.MERCURY_HYBRID:
        parts = [(R.attn, C.MERCURY_HYBRID), (R.mlp, "sp")]
    elif "|" in name:
        a, m = name.split("|")
        parts = [(R.attn, a), (R.mlp, m)]
    else:
        parts = [(R.attn, name), (R.mlp, name)]
    fams, params, fences = [], [], []
    for k, (ops, part) in enumerate(p for p in parts if p[0]):
        f, p = block_program(w, ops, part, knobs)
        fams += f
        params += p
        if k:
            fences.append(ops[0])
    return BlockProgram(tuple(fams), tuple(params), graph_selection=pick, fences=tuple(fences))


# ----------------------------------------------------------------------------------------------- outside the catalog
def block_fence(w):
    """the fence of a program covering both blocks of a full layer: the MLP block's first op, as program() fences the
    second block of a composition "a|m" (catalog.generate: a barrier between the blocks); none on a one-block case"""
    return (w.R.mlp[0],) if w.R.attn and w.R.mlp else ()


def two_d(w, name):
    if len(w.mesh) != 2:
        raise ValueError(f"{name}: a 2-D mesh program, not applicable on the flat mesh {w.mesh}")
    return w.mesh


def heads_x_agkv(case, mesh):
    """2-D mesh: the attention split over its heads along dims[0] and over the queries along dims[1], K / V of its heads
    all-gathered (Ulysses x AG-KV); every other op sequence-sharded.  Not applicable on a flat mesh (by definition)"""
    w = Writer(case, mesh)
    (a, na), (b, nb) = two_d(w, "heads_x_agkv")
    att = OpMapping(w.R.attention, (AxisSplit(w.R.heads[0], na, a), AxisSplit(w.R.seq, nb, b)))
    fams = [att if op == w.R.attention else OpMapping(op, w.sp(op)) for op in w.R.attn]
    if w.R.mlp:
        fams += sp_block(w, w.R.mlp)[0]
    return BlockProgram(tuple(fams), fences=(w.R.mlp[0],) if w.R.mlp else ())


def tp_x_sp(case, mesh):
    """2-D mesh: TP over dims[0] (model axes) x sequence parallel over dims[1] for every op (2-D tensor x sequence).
    Not applicable on a flat mesh (by definition)"""
    w = Writer(case, mesh)
    (a, na), (b, nb) = two_d(w, "tp_x_sp")
    fams = []
    for op in w.R.attn + w.R.mlp:
        m = w.model(op)
        d = (AxisSplit(m[0], na, a),) if m else (AxisSplit(w.R.seq, na, a),) if w.iterates(op, w.R.seq) else ()
        if w.iterates(op, w.R.seq):
            d += (AxisSplit(w.R.seq, nb, b),)
        fams.append(OpMapping(op, d))
    return BlockProgram(tuple(fams))


def head_chunked_ulysses(case, mesh, chunks=2):
    """Ulysses whose head-parallel part runs in `chunks` time chunks of the query heads per KV head, shared by every op
    that iterates them (Q projection, Q RoPE, attention, O projection): the all-to-alls of chunk k overlap the compute
    of chunk k +- 1; the O projection's partials over the chunks fold on the device (chain).  On a full layer the MLP
    block takes Ulysses' rule for every op but the attention (sequence-sharded; it iterates no query head: no chunk
    loop), fenced as a composition "a|m" is.  Not applicable to an attention without a query-head-per-KV-head axis
    (roles heads[1]: grouped-query attention only, by definition)"""
    w = Writer(case, mesh)
    if len(w.R.heads) < 2:
        raise ValueError(f"head_chunked_ulysses: {case.name}'s attention has no query-head-per-KV-head axis (heads "
                         f"{w.R.heads}); defined for grouped-query attention only")
    qh = w.R.heads[1]
    fams = []
    for op in w.R.attn + w.R.mlp:
        loop = (AxisSplit(qh, chunks, "t0"),) if w.iterates(op, qh) else ()
        if op == w.R.attention:
            fams.append(OpMapping(op, over(w.mesh, w.R.heads[0]) + loop))
        else:
            fams.append(OpMapping(op, w.sp(op) + loop, reduction="chain" if qh in w.g.op_by_name(op).contract_axes else "consumer"))
    return BlockProgram(tuple(fams), fences=block_fence(w))


def cm_asynctp(case, mesh):
    """collective-matmul async TP (the form the catalog does not generate): every column projection walks the sequence
    blocks in rotated order (time digit shifted by its model-axis digit), its input relayed around the ring; every row
    projection likewise, its partial outputs passed along the ring (chain); the rest as TP+SP.  On a full layer the
    rule covers every block: the MLP's column / row projections (catalog._gemm_kind) as attention's, fenced as a
    composition "a|m" is"""
    w = Writer(case, mesh)
    fams = []
    for op in w.R.attn + w.R.mlp:
        d = w.tp(op)
        if w.gemm(op) in ("column", "row"):
            d += (AxisSplit(w.R.seq, w.W, "t0", shift=tuple(range(len(d)))),)
            src = [t for t in w.g.op_by_name(op).inputs if t not in case.params]
            fams.append(OpMapping(op, d, reduction="chain" if w.gemm(op) == "row" else "consumer",
                               routing=tuple((t, "relay") for t in src) if w.gemm(op) == "column" else ()))
        else:
            fams.append(OpMapping(op, d))
    return BlockProgram(tuple(fams), fences=block_fence(w))


def ring_merged_qkv(case, mesh):
    """the ring family with G' = the merged QKV projection (every class whose alternative slices one tensor an einsum
    makes takes that alternative; the einsum's fused weight starts as its resident parameter): the catalog's ring plus
    an e-graph rewrite, not a new pattern"""
    from autokernel.compiler.lower import computed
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
    base = {f.op: f for f in program(case, mesh, "ring").mappings}
    ops = computed(case, {**case.choice, **choice})
    return BlockProgram(tuple(base.get(op, OpMapping(op, w.sp(op))) for op in ops), graph_selection=tuple(sorted(choice.items())))


# ----------------------------------------------------------------------------------------------- e-graph v2 forms
def precomputed(case, choice):
    """G' `choice` with every class that has a producer reading a precomputed weight product (a resident class all of
    whose producers contract: catalog.through's rule) taken through that producer, the product as its resident"""
    g, res = case.g, case.g.extraction.residents
    product = {c for c in res if c in case.alternatives and all(g.op_by_name(n).contract_axes
                                                                 for n in case.alternatives[c])}
    out = dict(choice)
    for c, ns in case.alternatives.items():
        for n in ns:
            hit = product & set(g.op_by_name(n).inputs)
            if hit:
                out[c] = n
                out.update((p, res[p]) for p in hit)
    return out


def column_split(case, mesh):
    """TP+SP where every projection of the hidden axis (an einsum contracting it with a parameter) is split over its
    non-inner output axes other than the token axis, each projection in its own blocks (replicated when it has none).
    On a full layer the rule covers every block (the MLP's projections of the hidden axis too), fenced as a
    composition "a|m" is"""
    w = Writer(case, mesh)
    fams = []
    for f in tpsp(w, w.R.attn + w.R.mlp)[0]:
        o = w.g.op_by_name(f.op)
        if o.kind == "einsum" and w.R.hidden in o.contract_axes and set(o.inputs) & set(case.params):
            cols = [a for a in o.iter_axes if a not in o.contract_axes and a != w.R.seq
                    and not w.g.axes[a].has("inner")]
            f = OpMapping(f.op, over(w.mesh, cols[0]) if cols else ())
        fams.append(f)
    return BlockProgram(tuple(fams), fences=block_fence(w))


def split_kv(case, mesh, choice=None):
    """decode: the attention split over its key axis (the cache) along the last mesh dim and over its heads along the
    others (flat mesh: keys over all of it), every other op as `tp`; the attention's partials folded where they are
    read (flash-decoding across devices)"""
    w = Writer(case, mesh, choice)
    *rest, (u, n) = w.mesh
    att = OpMapping(w.R.attention, tuple(AxisSplit(w.R.heads[0], k, v) for v, k in rest) + (AxisSplit(w.R.key, n, u),))
    fams = [att if f.op == w.R.attention else f for f in tp_block(w, w.R.attn)[0]]
    fams += tp_block(w, w.R.mlp)[0]
    return BlockProgram(tuple(fams), graph_selection=tuple(sorted(w.R.choice.items())) if choice else (),
                   fences=(w.R.mlp[0],) if w.R.mlp else ())
