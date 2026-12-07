"""The catalog families (Llama; MLA naive and absorbed), the Mercury hybrid and uncatalogued compositions written as
IR-D programs (evaluation only, NOTES.md sections 3 and 11).  Roles (attention op, head axes, sequence / key / hidden
axes, model axes, column / row projections) come from common.catalog under the program's G', as the catalog's own
generators derive them from the graph; the space generator (space.py) never reads this module.  Each program states
types, loops, residents and realizations only; the lowering derives every move."""
from __future__ import annotations

from proto.ir_study.common import catalog as C
from proto.ir_study.ir_d.ir import Factor, Loop, Program, Split, mesh_factors

COMPOSITIONS = ("flat-usp", "tp-mlp-loop", "fsdp-stream-mlp")
DECODE_COMPOSITIONS = ("splitkv|tp", "hybrid-splitkv|tp")


class _P:
    def __init__(self, case, mesh, choice=None):
        self.case, self.g, self.mesh = case, case.g, mesh
        self.R = C.roles(case, choice)
        self.mf = tuple(mesh_factors(mesh))
        self.types, self.loops, self.resident, self.via, self.kernels, self.carried = {}, [], {}, {}, {}, set()
        self.fences = set()

    def phase(self):
        return f"t{len(self.loops)}"

    def all(self, zigzag=False):
        return Split(tuple(Factor(2, f) for f in self.mf), zigzag)

    def factors_of(self, u):
        return tuple(f for f, (d, _) in mesh_factors(self.mesh).items() if d == u)

    def spread(self, axes, factors):
        """the factors laid over `axes` major first, each axis taking factors while its size allows"""
        out, fs = {}, list(factors)
        for a in axes:
            take, n = [], self.g.axes[a].size
            while fs and n % (2 ** (len(take) + 1)) == 0:
                take.append(Factor(2, fs.pop(0)))
            if take:
                out[a] = Split(tuple(take))
        if fs:
            raise ValueError(f"{axes} cannot take {fs}")
        return out

    def sp(self, op, zigzag=False):
        return {self.R.seq: self.all(zigzag)} if self.R.seq in self.g.op_by_name(op).iter_axes else {}

    def tp(self, op, seq=True):
        m = C._model_axes(self.R, self.g, op)
        return self.spread(m, self.mf) if m else (self.sp(op) if seq else {})

    def weights(self, op):
        """the parameters op reads: parameters, and the resident parameter of a class G' takes as resident"""
        res = {c: w for c, w in self.g.extraction.residents.items() if self.R.choice.get(c) == w}
        return [res.get(t, t) for t in self.g.op_by_name(op).inputs if res.get(t, t) in self.case.params]

    def fsdp(self, ops):
        for op in ops:
            for w in self.weights(op):
                self.resident[w] = {self.R.hidden: self.all()}

    def loop(self, phases, members):
        self.loops.append(Loop(tuple(phases), tuple(members)))

    def program(self, name):
        return Program(self.case.name, self.mesh, self.types, tuple(self.loops), self.resident, self.via, self.kernels,
                       frozenset(self.carried), self.R.choice, name, frozenset(self.fences))


# ----------------------------------------------------------------------------------------------- attention
def _io(P):
    """(query-side inputs, key-side inputs, output classes) of the attention"""
    o = P.g.op_by_name(P.R.attention)
    kv = [t for t in dict.fromkeys(o.inputs) if P.R.key in C._view(P.g, o, t)]
    return [t for t in dict.fromkeys(o.inputs) if t not in kv], kv, [P.case.class_of[t] for t in o.outputs]


def _ring_type(P, ring_dims, zigzag):
    """queries over the mesh factors of ring_dims (the other dims' factors free), keys rotating over them: one phase
    factor skewed by the ring's factors where the ring dims stand in the mesh order (they are contiguous)"""
    t, ring = P.phase(), tuple(f for u in ring_dims for f in P.factors_of(u))
    q, k = [], []
    for u, _ in P.mesh:
        fs = P.factors_of(u)
        q += [Factor(2, f if u in ring_dims else None) for f in fs]
        if u not in ring_dims:
            k += [Factor(2, None) for _ in fs]
        elif not any(f.on == t for f in k):
            k.append(Factor(2 ** len(ring), t, ring))
    return {P.R.seq: Split(tuple(q), zigzag), P.R.key: Split(tuple(k), zigzag)}, (t, 2 ** len(ring))


def _attention(P, kind, zigzag=False, carried=False, head_dim=None):
    R, att = P.R, P.R.attention
    dims = tuple(u for u, _ in P.mesh)
    q_in, _, outs = _io(P)
    if kind == "ulysses":
        P.types[att] = P.spread(R.heads, P.mf)
    elif kind in ("agkv", "aglatent"):
        P.types[att] = {R.seq: P.all(zigzag)}
    elif kind in ("ring", "usp"):
        ring = dims if kind == "ring" else tuple(u for u in dims if u != head_dim)
        typ, phase = _ring_type(P, ring, zigzag)
        heads = P.spread(R.heads, P.factors_of(head_dim)) if kind == "usp" else {}
        P.types[att] = {**heads, **typ}
        P.loop([phase], [att])
        if carried:
            P.kernels[att] = "ring"
            P.carried.add("ring")
    elif kind == "passq":
        t = P.phase()
        P.types[att] = {R.key: P.all(zigzag), R.seq: Split((Factor(8, t, P.mf),), zigzag)}
        P.loop([(t, 8)], [att])
        P.via.update({c: "drain" for c in outs})
    elif kind == C.MERCURY_HYBRID:
        _mercury(P, q_in, outs)
    else:
        raise ValueError(kind)


def _mercury(P, q_in, outs):
    """NOTES_catalog.md section 3: heads over the two major binary factors, keys over the minor one; queries in
    chunks visited in an order shifted by the key factor (2x4: also by the intra-node head factor, two levels)"""
    R, att, (h1, h0, kv) = P.R, P.R.attention, P.mf
    heads = P.spread(R.heads, (h1, h0))
    if dict(P.mesh) == {"a": 2, "b": 4}:
        P.types[att] = {**heads, R.key: Split((Factor(2, kv),)),
                        R.seq: Split((Factor(2, "t0", (h0,)), Factor(2, "t1", (kv,))))}
        P.loop([("t0", 2), ("t1", 2)], [att])
    else:
        t = P.phase()
        P.types[att] = {**heads, R.key: Split((Factor(2, kv),)), R.seq: Split((Factor(2, t, (kv,)),))}
        P.loop([(t, 2)], [att])
    P.via.update({(c, att): "hoist" for c in q_in})
    P.via.update({c: "chain" for c in outs})


def _kv_side(P, ops):
    """the ops carrying a head axis whose outputs reach the attention only through its key / value inputs (the per-head
    K / V computed from the latent: aglatent computes them replicated over every key)"""
    g, R, (_, kv, _) = P.g, P.R, _io(P)
    side = set()
    for x in reversed(ops):
        made = {P.case.class_of[t] for t in g.op_by_name(x).outputs}
        uses = [(y, t) for y in ops for t in g.op_by_name(y).inputs if t in made]
        if x != R.attention and uses and all(y in side or y == R.attention and t in kv for y, t in uses):
            side.add(x)
    return {x for x in side if set(R.heads) & set(g.op_by_name(x).iter_axes)}


def _attention_block(P, ops, kind, fsdp=False, zigzag=False, **knobs):
    side = _kv_side(P, ops) if kind == "aglatent" else set()
    for op in ops:
        if op != P.R.attention:
            P.types[op] = {} if op in side else P.sp(op, zigzag)
    if fsdp:
        P.fsdp(ops)
    _attention(P, kind, zigzag=zigzag, **knobs)


# ----------------------------------------------------------------------------------------------- tensor parallel
def _tpsp(P, ops, **_):
    for op in ops:
        P.types[op] = P.tp(op)


def _asynctp(P, ops, chunks=2, **_):
    """column projections reading one input share a chunk loop over the sequence (chunk k of every device's block);
    each row projection a chunk loop whose partial is drained to the sequence owners every chunk"""
    R, g, params = P.R, P.g, P.case.params
    done = set()
    for op in ops:
        kind = C._gemm_kind(R, g, op, params)
        if op in done:
            continue
        P.types[op] = P.tp(op)
        if kind is None:
            continue
        if kind == "column":
            src = [t for t in g.op_by_name(op).inputs if t not in params]
            group = [x for x in ops if x not in done and C._gemm_kind(R, g, x, params) == "column"
                     and set(src) <= set(g.op_by_name(x).inputs)]
        else:
            group = [op]
            P.via[P.case.class_of[g.op_by_name(op).outputs[0]]] = "drain"
        t = P.phase()
        for x in group:
            P.types[x] = {**P.tp(x), R.seq: Split((Factor(8, None), Factor(chunks, t)))}
        P.loop([(t, chunks)], group)
        done |= set(group)


def _domino(P, ops, chunks=2, **_):
    """TP without sequence sharding, every op in one chunk loop over the sequence (a causal op reads its key prefix)"""
    R, t = P.R, P.phase()
    for op in ops:
        P.types[op] = {**P.tp(op, seq=False), R.seq: Split((Factor(chunks, t),))}
        if P.g.op_by_name(op).spec.get("causal"):
            P.types[op][R.key] = Split((), prefix=True)
    P.loop([(t, chunks)], ops)


def _tp(P, ops, **_):
    """TP without token sharding (a decode step): model axes split, every other op replicated"""
    for op in ops:
        P.types[op] = P.tp(op, seq=False)


def _dpattn(P, ops, **_):
    """every op token-sharded except the ops writing a case output (the cache writes), replicated"""
    outs = set(P.case.outputs)
    for op in ops:
        made = {P.case.class_of[t] for t in P.g.op_by_name(op).outputs}
        P.types[op] = {} if made & outs else P.sp(op)


def _sp(P, ops, fsdp=False, **_):
    for op in ops:
        P.types[op] = P.sp(op)
    if fsdp:
        P.fsdp(ops)


_TP = dict(tpsp=_tpsp, asynctp=_asynctp, domino=_domino, tp=_tp, dpattn=_dpattn)


def _part(P, ops, name, knobs):
    if name in _TP:
        _TP[name](P, ops, **knobs)
    elif name in ("sp", "fsdp", "dp"):
        _sp(P, ops, fsdp=name == "fsdp")
    else:
        fsdp, _, kind = name.rpartition("+")
        _attention_block(P, ops, kind, fsdp=fsdp == "fsdp", **knobs)


# ----------------------------------------------------------------------------------------------- compositions
def _mlp_loop(P, ops, stream_weights):
    """the MLP's projections and the ops between them in one chunk loop: tensor parallel with the sequence chunked
    (input all-gather streamed, the down projection's partial drained), or sequence parallel with the MLP inner axis
    chunked (weights all-gathered per chunk, the down projection accumulated over the chunks)"""
    R, g, params = P.R, P.g, P.case.params
    kinds = {op: C._gemm_kind(R, g, op, params) for op in ops}
    first = next(i for i, op in enumerate(ops) if kinds[op] == "column")
    last = max(i for i, op in enumerate(ops) if kinds[op] == "row")
    members, t = ops[first:last + 1], P.phase()
    if stream_weights:
        _sp(P, ops, fsdp=True)
        for op in members:
            inner, = C._model_axes(R, g, op)
            P.types[op] = {**P.types[op], inner: Split((Factor(2, t),))}
    else:
        _tpsp(P, ops)
        for op in members:
            P.types[op] = {**P.types[op], R.seq: Split((Factor(8, None), Factor(2, t)))}
        P.via[P.case.class_of[g.op_by_name(ops[last]).outputs[0]]] = "drain"
    P.loop([(t, 2)], members)


def program(case, mesh, name, choice=None, **knobs):
    """the IR-D program of catalog family `name` (knobs as catalog.generate), of MERCURY_HYBRID, or of a composition,
    under G' = case.choice overridden by `choice`; `name` with catalog.ABSORB: G' through the absorbed attention"""
    mesh = tuple(tuple(d) for d in mesh)
    full = name
    if C.ABSORB in name:
        choice, name = {**C.through(case, C.absorbed(case)), **(choice or {})}, name.replace(C.ABSORB, "")
    P = _P(case, mesh, choice)
    R = P.R
    if name == "domino-layer":
        _domino(P, R.attn + R.mlp, **knobs)
    elif name == "flat-usp":            # heads over the two major factors of the flat dim, a key ring over the minor
        if len(mesh) != 1:
            raise ValueError("flat-usp is the flat-mesh composition")
        for op in R.attn:
            P.types[op] = P.sp(op)
        q = Split((Factor(2, None), Factor(2, None), Factor(2, P.mf[2])))
        k = Split((Factor(2, None), Factor(2, None), Factor(2, "t0", (P.mf[2],))))
        P.types[R.attention] = {**P.spread(R.heads, P.mf[:2]), R.seq: q, R.key: k}
        P.loop([("t0", 2)], [R.attention])
        _sp(P, R.mlp)
    elif name in DECODE_COMPOSITIONS:
        # the attention over the cache's key axis (a split-KV decode): on every factor with the rest of the block
        # replicated, or on the minor factor with its heads on the two major ones and the rest of the block TP; its
        # partials reduced by their readers; the MLP block TP after a fence
        if name.startswith("hybrid"):
            _tp(P, R.attn)
            P.types[R.attention] = {**P.spread(R.heads, P.mf[:2]), R.key: Split((Factor(2, P.mf[2]),))}
        else:
            P.types.update({op: {} for op in R.attn})
            P.types[R.attention] = {R.key: P.all()}
        P.fences.add(R.mlp[0])
        _tp(P, R.mlp)
    elif name in ("tp-mlp-loop", "fsdp-stream-mlp"):
        if R.attn:
            _attention_block(P, R.attn, "ulysses")
        _mlp_loop(P, list(R.mlp), stream_weights=name == "fsdp-stream-mlp")
    else:
        if name == C.MERCURY_HYBRID:
            parts = [(R.attn, C.MERCURY_HYBRID), (R.mlp, "sp")]
        elif "|" in name:
            a, m = name.split("|")
            parts = [(R.attn, a), (R.mlp, m)]
        else:
            parts = [(R.attn or R.mlp, name)]
        for k, (ops, part) in enumerate(p for p in parts if p[0]):
            if k:                               # the catalog's products: the MLP block after a barrier
                P.fences.add(ops[0])
            _part(P, list(ops), part, knobs)
    return P.program(full)
