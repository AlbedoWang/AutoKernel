"""The expert-pattern catalog of the IR study (evaluation only: no IR's space generator may use it, hard constraint 3).

Every family is defined per case x mesh by a set of structural signatures (signature.Signature.key) and has a generator
of one instance plan on the small instance; definitions in NOTES_catalog.md section 2.  `family(case, plan)` names the
catalog family whose set holds the plan's signature, or None (a candidate new pattern).  MERCURY_HYBRID is not a catalog
family: it is the positive control (NOTES_catalog.md section 3).

Generators state where and when work runs; builders.Builder derives the direct moves (gathers, reductions), and ring
patterns write their forwarding and partial passing out.  Ops play roles derived from the graph under G', not from
names: the stream (the case input with the leaf axes of its first output: the residual stream), the hidden axis (the
stream axis some op contracts), the token axis `seq` (the other stream axis: the sequence of a prefill, the batch of a
decode step), the attention op (an op with a key axis), its key axis, its head axes (the non-inner axes of its output
that its query carries and it does not contract, stream axes excepted, major first), and the model axes tensor
parallelism splits (non-inner axes that some op contracts and only einsums reading a parameter do: heads, the MLP's
inner axis; not a latent rank a norm reduces).  The layer splits into an attention block and an MLP block at the first
tensor after the attention that alone separates the rest of the graph from the inputs.

Families per model (NOTES_catalog.md section 2): the Llama prefill families; on the DeepSeek-V3 (MLA) prefill the TP,
Ulysses, all-gather-KV, ring and latent all-gather families on the naive (declared) attention; on its decode step TP and
DP attention x TP and DP MLP.  `<family>[absorb]` is the family with G' through the absorbed attention (k = v = the
latent, K / V without a head axis), cataloged only when the e-graph has that alternative.
"""
from __future__ import annotations

from dataclasses import dataclass

from proto.ir_study.common.builders import (Builder, block, chunk_of, coverage, make_box, masked, merge_ivs, project,
                                            split)
from proto.ir_study.common.cases import leaves
from proto.ir_study.common.signature import signature

ATTENTION_FAMILIES = ("ulysses", "ring", "agkv", "passq", "usp")      # with every other op sequence-sharded
TP_FAMILIES = ("tpsp", "asynctp", "domino")
MLP_FAMILIES = ("sp", "fsdp") + TP_FAMILIES
MLA_FAMILIES = ("tpsp", "ulysses", "agkv", "ring", "aglatent")        # MLA prefill attention block, naive attention
DECODE_FAMILIES = ("tp", "dpattn")                                    # decode attention block
DECODE_MLP_FAMILIES = ("tp", "dp")
ABSORBED = {"deepseek_v3_prefill": ("tpsp", "agkv", "ring"), "deepseek_v3_decode": ("tp", "dpattn")}
ABSORB = "[absorb]"
MERCURY_HYBRID = "mercury"


# ----------------------------------------------------------------------------------------------- roles
@dataclass(frozen=True)
class Roles:
    choice: dict          # G' = G (case.choice): every class with alternatives -> the specification's op
    attn: tuple           # the attention block's computed ops, in case order
    mlp: tuple            # the MLP block's computed ops
    attention: str | None
    seq: str
    key: str | None
    hidden: str
    heads: tuple
    model: frozenset      # the axes tensor parallelism splits


def _computed(case, choice):
    """the ops G' (`choice`: class -> op or resident parameter) computes to produce the case outputs, in case order"""
    need, seen, keep = list(case.outputs), set(), set()
    while need:
        t = need.pop()
        if t in seen or choice.get(t) not in case.ops:
            continue
        seen.add(t)
        keep.add(choice[t])
        need.extend(case.g.op_by_name(choice[t]).inputs)
    return tuple(o for o in case.ops if o in keep)


def _view(g, op, t):
    """op's names of t's leaf axes (op.spec["rename"])"""
    ren = op.spec.get("rename", {}).get(t, {})
    return tuple(ren.get(a, a) for a in leaves(g, t))


def _made(case, op):
    return {case.class_of[o] for o in case.g.op_by_name(op).outputs}


def _blocks(case, ops, attention):
    """(attention block, MLP block): the MLP block is everything downstream of the first tensor after the attention
    whose downstream ops read nothing else but parameters and tensors they produce"""
    if attention is None:
        return (), ops
    g = case.g

    def downstream(t):
        out, frontier = [], {t}
        for op in ops:
            if frontier & set(g.op_by_name(op).inputs):
                out.append(op)
                frontier |= _made(case, op)
        return out, frontier
    after = downstream(case.class_of[g.op_by_name(attention).outputs[0]])[0]
    for op in after:
        for t in sorted(_made(case, op)):
            down, inside = downstream(t)
            if down and all(x in inside or x in case.params for d in down for x in g.op_by_name(d).inputs):
                return tuple(o for o in ops if o not in down), tuple(down)
    return ops, ()


def roles(case, choice=None):
    """the roles under G' = case.choice overridden by `choice`"""
    g = case.g
    pick = {**case.choice, **(choice or {})}
    choice = {c: n for c, n in pick.items() if len(case.alternatives.get(c, ())) > 1 or n not in case.ops}
    ops = _computed(case, pick)
    out0 = set(leaves(g, case.outputs[0]))
    stream = leaves(g, next(t for t in case.inputs if set(leaves(g, t)) == out0))
    static = set(case.params) | {c for c, n in choice.items() if n not in case.ops}
    for n in ops:                               # weights: parameters, residents and what G' computes from them alone
        if all(t in static for t in g.op_by_name(n).inputs):
            static |= _made(case, n)
    by = {}                                     # axis -> whether each op contracting it is an einsum reading a weight
    for n in ops:
        o = g.op_by_name(n)
        for a in o.contract_axes:
            by.setdefault(a, set()).add(o.kind == "einsum" and any(t in static for t in o.inputs))
    hidden, = [a for a in stream if a in by]
    seq, = [a for a in stream if a != hidden]
    model = frozenset(a for a, w in by.items() if w == {True} and not g.axes[a].has("inner"))
    att = [n for n in ops if g.op_by_name(n).spec.get("key_axis")]
    attention = att[0] if att else None
    key, heads = None, ()
    if attention:
        o = g.op_by_name(attention)
        key = o.spec["key_axis"]
        q = _view(g, o, o.inputs[0])
        heads = tuple(a for a in leaves(g, o.outputs[0]) if a in q and a not in o.contract_axes and a not in stream
                      and not g.axes[a].has("inner"))
    attn, mlp = _blocks(case, ops, attention)
    return Roles(choice, attn, mlp, attention, seq, key, hidden, heads, model)


def _model_axes(R, g, op):
    o = g.op_by_name(op)
    axes = [a for a in o.iter_axes if a in R.model]
    return sorted(axes, key=lambda a: (R.heads.index(a) if a in R.heads else len(R.heads), o.iter_axes.index(a)))


def _gemm_kind(R, g, op, params):
    """'column' (a projection producing its model axes) | 'row' (a projection contracting them) | None"""
    o = g.op_by_name(op)
    m = _model_axes(R, g, op)
    if o.kind != "einsum" or not m or not any(t in params for t in o.inputs):
        return None
    if set(m) <= set(o.contract_axes):
        return "row"
    return "column" if not set(m) & set(o.contract_axes) else None


# ----------------------------------------------------------------------------------------------- regions
class _Ctx:
    def __init__(self, b, R):
        self.b, self.R, self.g = b, R, b.g
        self.W = b.mesh.world
        self.S = self.g.axes[R.seq].size
        o = self.g.op_by_name(R.attention) if R.attention else None
        renamed = o is not None and any(ren.get(R.seq) == R.key for ren in o.spec.get("rename", {}).values())
        self.alias = R.key if renamed else None      # the key axis when the attention reads the sequence as keys

    def blk(self, dev, zigzag=False):
        return block(dev, self.W, self.S, zigzag)

    def sp(self, op, dev, zigzag=False):
        """sequence-sharded: the token axis split, or the key axis of an op that iterates the sequence only as keys"""
        axes = self.g.op_by_name(op).iter_axes
        a = self.R.seq if self.R.seq in axes else self.alias if self.alias in axes else None
        return {a: self.blk(dev, zigzag)} if a else {}

    def heads(self, i, n):
        return split([(a, self.g.axes[a].size) for a in self.R.heads], i, n)

    def tp(self, op, dev, sp=True):
        m = _model_axes(self.R, self.g, op)
        if m:
            return split([(a, self.g.axes[a].size) for a in m], dev, self.W)
        return self.sp(op, dev) if sp else {}

    def place_weights(self, ops, region, fsdp):
        """weights start where `region` uses them, or (FSDP) every weight block-sharded over all devices along the
        hidden axis"""
        g, b = self.g, self.b
        for op in ops:
            o = g.op_by_name(op)
            for w in o.inputs:
                if w not in self.b.case.params or w in b.plan.inputs:
                    continue
                for dev in b.devices:
                    if fsdp:
                        box = make_box(g, {self.R.hidden: block(dev, self.W, g.axes[self.R.hidden].size)})
                    else:
                        box = project(g, o, make_box(g, region(op, dev)), w)
                    b.place(w, dev, box)

    def spmd(self, ops, region):
        """every op on every device over `region`, each input fetched for all devices in one collective step"""
        g = self.g
        for op in ops:
            o = g.op_by_name(op)
            boxes = {d: make_box(g, region(op, d)) for d in self.b.devices}
            for t in dict.fromkeys(o.inputs):
                self.b.fetch(t, {d: project(g, o, box, t) for d, box in boxes.items()})
            for d, box in boxes.items():
                self.b.compute(d, op, box)


# ----------------------------------------------------------------------------------------------- attention
def _kv_inputs(c):
    o = c.g.op_by_name(c.R.attention)
    return [t for t in dict.fromkeys(o.inputs) if c.R.key in _view(c.g, o, t)]


def _kv_side(c, ops):
    """the ops of `ops` carrying a head axis whose outputs reach the attention only through its key / value inputs
    (the per-head K / V computation from the latent)"""
    g, R, kv = c.g, c.R, set(_kv_inputs(c))
    side = set()
    for x in reversed(ops):
        made = _made(c.b.case, x)
        uses = [(y, t) for y in ops for t in g.op_by_name(y).inputs if t in made]
        if x != R.attention and uses and all(y in side or y == R.attention and t in kv for y, t in uses):
            side.add(x)
    return {x for x in side if set(R.heads) & set(g.op_by_name(x).iter_axes)}


def _start(c, region):
    """fetch every device's step-0 inputs of the attention (derived moves); -> the first loop step"""
    g, b = c.g, c.b
    o = g.op_by_name(c.R.attention)
    x = b.floor
    for d in b.devices:
        r0 = make_box(g, region(d, 0))
        for t in dict.fromkeys(o.inputs):
            x = max(x, b.ensure(d, t, project(g, o, r0, t)))
    return x


def _partial_outs(c):
    """(output, class) of the attention's outputs that a block of keys leaves partial"""
    o = c.g.op_by_name(c.R.attention)
    return [(t, cls) for t, cls in c.b.written(c.R.attention) if c.R.key in o.out_contract(t)]


def _fold(c, d, box, step, kernel=None):
    """merge, at `step`, the attention's partial pieces over `box` on d when there are two or more to fold or they
    hold every contribution the mask keeps; -> whether it merged"""
    o = c.g.op_by_name(c.R.attention)
    done = False
    for t, cls in _partial_outs(c):
        pb = project(c.g, o, box, t)
        if len(c.b.partials(d, cls, pb, step)) > 1 or c.b.complete(d, cls, pb, step):
            c.b.merge(d, cls, pb, step, kernel=kernel)
            done = True
    return done


def _attend(c, d, region, step, kernel=None):
    """compute the attention over `region` on d at `step` unless the causal mask removes all of it; -> computed"""
    box = make_box(c.g, region)
    if masked(c.g, c.g.op_by_name(c.R.attention), box):
        return False
    c.b.compute(d, c.R.attention, box, at=step, fetch=False, kernel=kernel)
    return True


def _ring(c, ring_of, base, kv_of, carried=False):
    """K/V rotate: device d (index j in its ring of n) computes `base(d)` against the key block kv_of(ring[(j - i) % n])
    at loop step i (unless masked), passes the K/V blocks of that step on to ring[(j + 1) % n], and folds its partial
    state every step"""
    g, b, R = c.g, c.b, c.R
    o = g.op_by_name(R.attention)

    def region(d, i):
        ring, j = ring_of(d)
        return {**base(d), R.key: kv_of(ring[(j - i) % len(ring)])}
    x = _start(c, region)
    n = len(ring_of(0)[0])
    kern = {d: b.kernel(d) for d in b.devices} if carried else {}
    for i in range(n):
        for d in b.devices:
            _attend(c, d, region(d, i), x + i, kern.get(d))
        for d in b.devices:
            ring, j = ring_of(d)
            box = make_box(g, region(d, i))
            if i + 1 < n:
                for t in _kv_inputs(c):
                    b.move(t, project(g, o, box, t), d, ring[(j + 1) % n], x + i)
            _fold(c, d, box, x + i + 1, kern.get(d))


def _att_ulysses(c, **_):
    for d in c.b.devices:
        c.b.compute(d, c.R.attention, c.heads(d, c.W))


def _att_agkv(c, zigzag=False, **_):
    for d in c.b.devices:
        c.b.compute(d, c.R.attention, {c.R.seq: c.blk(d, zigzag)})


def _att_ring(c, zigzag=False, carried=False, **_):
    _ring(c, lambda d: (list(c.b.devices), d), lambda d: {c.R.seq: c.blk(d, zigzag)}, lambda m: c.blk(m, zigzag),
          carried)


def _att_usp(c, head_dim, **_):
    """heads over `head_dim` (all-to-all inside its groups), ring over the other dim"""
    mesh = c.b.mesh
    ring_dim, = [u for u in mesh.names if u != head_dim]

    def queries(d):
        return merge_ivs(iv for m in mesh.group(d, (head_dim,)) for iv in c.blk(m))
    _ring(c, lambda d: (mesh.group(d, (ring_dim,)), mesh.index_in(d, (ring_dim,))),
          lambda d: {**c.heads(mesh.index_in(d, (head_dim,)), mesh.size(head_dim)), c.R.seq: queries(d)}, queries)


def _att_passq(c, zigzag=False, **_):
    """K/V stay, Q rotates; each partial result goes back to its query block's owner, who folds it"""
    g, b, R, W = c.g, c.b, c.R, c.W
    o = g.op_by_name(R.attention)

    def region(d, i):
        return {R.seq: c.blk((d - i) % W, zigzag), R.key: c.blk(d, zigzag)}
    x = _start(c, region)
    q_inputs = [t for t in dict.fromkeys(o.inputs) if t not in _kv_inputs(c)]
    for i in range(W):
        done = {d: _attend(c, d, region(d, i), x + i) for d in b.devices}
        for d in b.devices:
            box = make_box(g, region(d, i))
            if i + 1 < W:
                for t in q_inputs:
                    b.move(t, project(g, o, box, t), d, (d + 1) % W, x + i)
            if i >= 1 and done[d]:
                for t, cls in _partial_outs(c):
                    b.move(cls, project(g, o, box, t), d, (d - i) % W, x + i + 1, cov=coverage(g, o, t, box))
    for step in range(x + 2, x + W + 2):
        for p in b.devices:
            _fold(c, p, make_box(g, region(p, 0)), step)


def _mercury_layout(c):
    """per device: (head block of 4, key half, partner, order of query chunks, query chunks).  2x4 (fig. 13): Parallel
    H00 on a, Parallel (H01 KV0) on b, Shift Q00 by H01, Shift Q01 by KV0.  4x2 and flat: Parallel H0 on the 4-way part,
    Parallel KV0 on the 2-way part, Shift Q0 by KV0 (NOTES_catalog.md section 3)."""
    mesh = c.b.mesh
    sizes = tuple(s for _, s in mesh.dims)
    out = {}
    for d in c.b.devices:
        co = mesh.coords(d)
        if sizes == (2, 4):
            a, bb = co
            h01, kv0 = bb // 2, bb % 2
            partner = mesh.rank((a, bb ^ 1))
            order = [((t0 + h01) % 2) * 2 + (t1 + kv0) % 2 for t0 in (0, 1) for t1 in (0, 1)]
            out[d] = (a * 2 + h01, kv0, partner, order, 4)
        elif sizes in ((4, 2), (8,)):
            hb, kv0 = d // 2, d % 2
            out[d] = (hb, kv0, d ^ 1, [(t1 + kv0) % 2 for t1 in (0, 1)], 2)
        else:
            raise ValueError(f"mercury hybrid: no interpretation on mesh {mesh.dims}")
    return out


def _att_mercury(c, **_):
    """heads over 4 blocks x the key axis over 2 halves; each pair of devices sharing a head block walks the query
    chunks in shifted order, passes the partial of the chunk it started to its partner, who folds it into its own"""
    g, b, R = c.g, c.b, c.R
    o = g.op_by_name(R.attention)
    lay = _mercury_layout(c)

    def region(d, i):
        hb, kv0, _, order, nq = lay[d]
        return {**c.heads(hb, 4), R.seq: block(order[i], nq, c.S), R.key: block(kv0, 2, c.S)}
    q = [t for t in dict.fromkeys(o.inputs) if t not in _kv_inputs(c)]
    for d in b.devices:                                    # every query of the device's heads, up front
        for t in q:
            b.ensure(d, t, project(g, o, make_box(g, {**c.heads(lay[d][0], 4), R.key: block(lay[d][1], 2, c.S)}), t))
    x = _start(c, region)
    for i in range(len(lay[0][3])):
        done = {d: _attend(c, d, region(d, i), x + i) for d in b.devices}
        for d in b.devices:
            box = make_box(g, region(d, i))
            if _fold(c, d, box, x + i + 1) or i % 2 or not done[d]:
                continue
            for t, cls in _partial_outs(c):
                b.move(cls, project(g, o, box, t), d, lay[d][2], x + i + 1, cov=coverage(g, o, t, box))


_ATTENTION = dict(ulysses=_att_ulysses, ring=_att_ring, agkv=_att_agkv, passq=_att_passq, usp=_att_usp,
                  mercury=_att_mercury, aglatent=_att_agkv)


def _attention_block(c, ops, kind, fsdp=False, zigzag=False, **knobs):
    """every op but the attention sequence-sharded (zigzag: in zigzag order, the block output back to block order);
    aglatent: the per-head K / V ops computed replicated over every key from the gathered latent"""
    side = _kv_side(c, ops) if kind == "aglatent" else set()

    def region(op, dev):
        return {} if op in side else c.sp(op, dev, zigzag)
    c.place_weights(ops, region, fsdp)
    i = ops.index(c.R.attention)
    c.spmd(ops[:i], region)
    _ATTENTION[kind](c, zigzag=zigzag, **knobs)
    c.spmd(ops[i + 1:], region)
    if zigzag:
        (_, out), = c.b.written(ops[-1])
        c.b.gather(out, {d: make_box(c.g, {c.R.seq: c.blk(d)}) for d in c.b.devices})


# ----------------------------------------------------------------------------------------------- tensor parallel
def _tpsp(c, ops, **_):
    c.place_weights(ops, c.tp, False)
    c.spmd(ops, c.tp)


def _asynctp(c, ops, chunks=2, **_):
    """TP+SP; the projections next to the all-gather / reduce-scatter run in `chunks` sequence chunks, the collective
    of each chunk overlapping the projection of the previous one"""
    g, b, R = c.g, c.b, c.R
    c.place_weights(ops, c.tp, False)
    params = b.case.params
    blocks = tuple(iv for p in b.devices for iv in c.blk(p))
    done = set()
    for op in ops:
        if op in done:
            continue
        kind = _gemm_kind(R, g, op, params)
        o = g.op_by_name(op)
        if kind == "column":
            src = [t for t in o.inputs if t not in params]
            group = [x for x in ops if x not in done and _gemm_kind(R, g, x, params) == "column"
                     and set(src) <= set(g.op_by_name(x).inputs)]
            for k in range(chunks):
                for x in group:
                    for d in b.devices:
                        b.compute(d, x, {**c.tp(x, d), R.seq: chunk_of(blocks, k, chunks)})
            done |= set(group)
        elif kind == "row":
            for k in range(chunks):
                for d in b.devices:
                    b.compute(d, op, {**c.tp(op, d), R.seq: chunk_of(blocks, k, chunks)})
                (_, out), = b.written(op)
                b.reduce(out, {d: make_box(g, {R.seq: chunk_of(c.blk(d), k, chunks)}) for d in b.devices})
            done.add(op)
        else:
            for d in b.devices:
                b.compute(d, op, c.tp(op, d))
            done.add(op)


def _domino(c, ops, chunks=2, **_):
    """TP without sequence sharding: every op runs in `chunks` sequence chunks (a causal op over the key prefix its
    mask keeps), so the all-reduce (and the input all-gather) of chunk k overlaps the compute of chunk k+1 of the
    following ops"""
    g, R = c.g, c.R

    def region(op, dev):
        return c.tp(op, dev, sp=False)
    c.place_weights(ops, region, False)
    for k in range(chunks):
        rows = chunk_of(((0, c.S),), k, chunks)
        for op in ops:
            sp = g.op_by_name(op).spec
            prefix = {sp["key_axis"]: ((0, rows[-1][1]),)} if sp.get("causal") else {}
            for d in c.b.devices:
                c.b.compute(d, op, {**region(op, d), R.seq: rows, **prefix})


def _sp_block(c, ops, fsdp=False, **_):
    c.place_weights(ops, c.sp, fsdp)
    c.spmd(ops, c.sp)


def _tp(c, ops, **_):
    """TP without token sharding: ops with model axes split over them, every other op replicated; a row projection's
    partial all-reduced into its replicated reader"""
    def region(op, dev):
        return c.tp(op, dev, sp=False)
    c.place_weights(ops, region, False)
    c.spmd(ops, region)


def _dp_attention(c, ops, **_):
    """every op token-sharded (a decode step: batch-parallel attention) except the ops writing a case output the
    contract holds replicated (the cache writes), computed replicated from their gathered inputs"""
    outs = set(c.b.case.outputs)

    def region(op, dev):
        return {} if _made(c.b.case, op) & outs else c.sp(op, dev)
    c.place_weights(ops, region, False)
    c.spmd(ops, region)


_TP = dict(tpsp=_tpsp, asynctp=_asynctp, domino=_domino, tp=_tp, dpattn=_dp_attention)


def _run(c, ops, name, knobs):
    if name in _TP:
        _TP[name](c, ops, **knobs)
    elif name in ("sp", "fsdp", "dp"):
        _sp_block(c, ops, fsdp=name == "fsdp")
    else:
        fsdp, _, kind = name.rpartition("+")
        _attention_block(c, ops, kind, fsdp=fsdp == "fsdp", **knobs)


# ----------------------------------------------------------------------------------------------- catalog
def families(case, mesh):
    """family name -> the generator knobs of each signature in its set (several only for USP: the head dim)"""
    R = roles(case)
    decode = case.model == "deepseek_v3_decode"
    attn = {}
    if case.model == "llama_prefill":
        for a in ATTENTION_FAMILIES:
            if a == "usp" and len(mesh) != 2:
                continue
            variants = [dict(head_dim=u) for u, _ in mesh] if a == "usp" else [{}]
            attn[a] = attn["fsdp+" + a] = variants
        attn.update({t: [{}] for t in TP_FAMILIES})
    else:
        attn = {a: [{}] for a in (DECODE_FAMILIES if decode else MLA_FAMILIES)}
    if absorbed(case) is not None:
        attn.update({a + ABSORB: [{}] for a in ABSORBED[case.model]})
    mlp = {m: [{}] for m in (DECODE_MLP_FAMILIES if decode else MLP_FAMILIES)}
    if not R.mlp:
        return attn
    if not R.attn:
        return mlp
    out = {f"{a}|{m}": [dict(**va, **vm) for va in attn[a] for vm in mlp[m]] for a in attn for m in mlp}
    if case.model == "llama_prefill":
        out["domino-layer"] = [{}]
    return out


def absorbed(case):
    """the absorbed attention among the case's ops, or None: an op with a key axis, other than the specification's
    attention, none of whose key / value inputs carries a head axis of the specification's attention (k = v = the
    latent: the absorbed MLA form)"""
    g, R = case.g, roles(case)
    for n in case.ops:
        o = g.op_by_name(n)
        key = o.spec.get("key_axis")
        if key and n != R.attention:
            kv = [t for t in dict.fromkeys(o.inputs) if key in _view(g, o, t)]
            if kv and not any(set(R.heads) & set(_view(g, o, t)) for t in kv):
                return n
    return None


def through(case, target):
    """G' computing op `target`, otherwise as close to the specification as the e-graph allows: a class one of whose
    producers depends on `target` (through any alternative) takes its specification producer when that one does, else
    the first that does (case order); a class the specification does not produce takes its first producer that reads
    no precomputed weight product (a resident class made by a contraction: the separate static-precomputation rewrite)
    """
    g, dep, out = case.g, set(), dict(case.choice)
    for n in case.ops:                                      # topological order
        if n == target or any(p in dep for t in g.op_by_name(n).inputs for p in case.alternatives.get(t, ())):
            dep.add(n)
    product = {c for c in g.extraction.residents
               if c in case.alternatives and all(g.op_by_name(n).contract_axes for n in case.alternatives[c])}
    for c, ns in case.alternatives.items():
        hit = [n for n in ns if n in dep]
        if hit:
            out[c] = case.choice[c] if case.choice.get(c) in hit else hit[0]
        elif c not in out:
            plain = [n for n in ns if not product & set(g.op_by_name(n).inputs)]
            out[c] = (plain or ns)[0]
    return out


def generate(case, mesh, name, choice=None, **knobs):
    """the instance plan of family `name` (or MERCURY_HYBRID) on `case` and `mesh`, under G' = case.choice
    overridden by `choice` (a family plus a rewrite when it differs).  `name` with ABSORB: G' through the absorbed
    attention.  Knobs: zigzag, carried (ring family: one kernel carrying the state across the ring steps), chunks
    (asynctp, domino), head_dim (usp).  Every case output ends where the contract holds it."""
    mesh = tuple(tuple(d) for d in mesh)
    full = name
    if ABSORB in name:
        att = absorbed(case)
        if att is None:
            raise ValueError(f"{case.name}: the e-graph has no absorbed attention (an attention alternative whose "
                             f"key / value inputs carry no head axis)")
        choice, name = {**through(case, att), **(choice or {})}, name.replace(ABSORB, "")
    R = roles(case, choice)
    b = Builder(case, mesh, full, R.choice)
    c = _Ctx(b, R)
    if name == "domino-layer":
        _domino(c, R.attn + R.mlp, **knobs)
        return b.plan
    if name == MERCURY_HYBRID:
        if R.attention is None:
            raise ValueError(f"{case.name}: the Mercury hybrid is an attention schedule")
        parts = [(R.attn, MERCURY_HYBRID), (R.mlp, "sp")]
    elif "|" in name:
        a, m = name.split("|")
        parts = [(R.attn, a), (R.mlp, m)]
    else:
        parts = [(R.attn or R.mlp, name)]
    for k, (ops, part) in enumerate(p for p in parts if p[0]):
        if k:
            b.barrier()
        _run(c, ops, part, knobs)
    for t, places in case.io(mesh)[1].items():
        b.fetch(t, dict(places))
    return b.plan


_CATALOG = {}


def catalog(case, mesh):
    """family name -> frozenset of Signature.key, from the generators' plans (cached per case, graph and mesh)"""
    mesh = tuple(tuple(d) for d in mesh)
    k = (case.name, id(case.g), mesh)
    if k not in _CATALOG:
        _CATALOG[k] = {name: frozenset(signature(case, generate(case, mesh, name, **v)).key for v in variants)
                       for name, variants in families(case, mesh).items()}
    return _CATALOG[k]


def family(case, plan):
    """the catalog family whose signature set holds the plan's signature, or None"""
    key = signature(case, plan).key
    for name, keys in catalog(case, plan.mesh).items():
        if key in keys:
            return name
    return None
