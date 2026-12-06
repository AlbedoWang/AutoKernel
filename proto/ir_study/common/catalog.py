"""The expert-pattern catalog of the IR study (evaluation only: no IR's space generator may use it, hard constraint 3).

Every family is defined per case x mesh by a set of structural signatures (signature.Signature.key) and has a generator
of one instance plan on the small instance; definitions in NOTES_catalog.md section 2.  `family(case, plan)` names the
catalog family whose set holds the plan's signature, or None (a candidate new pattern).  MERCURY_HYBRID is not a catalog
family: it is the positive control (NOTES_catalog.md section 3).

Generators state where and when work runs; builders.Builder derives the direct moves (gathers, reductions), and ring
patterns write their forwarding and partial passing out.  Ops play roles derived from the graph, not from names: the
attention op (kind attention), its head axes (the non-inner axes of its output other than the query and key axes, major
first), the sequence axis (registry.SEQ_AXIS), the hidden axis (the other axis of the block's sequence input), and an op's
model axes (its non-inner iteration axes other than those three: heads or the MLP's inner axis), which tensor parallelism
splits.  The layer splits into an attention block and an MLP block at the first tensor after the attention that alone
separates the rest of the graph from the inputs.
"""
from __future__ import annotations

from dataclasses import dataclass

from autokernel.workloads.registry import SEQ_AXIS
from proto.ir_study.common.builders import (Builder, block, chunk_of, coverage, make_box, masked, merge_ivs, project,
                                            split)
from proto.ir_study.common.cases import leaves
from proto.ir_study.common.signature import signature

ATTENTION_FAMILIES = ("ulysses", "ring", "agkv", "passq", "usp")      # with every other op sequence-sharded
TP_FAMILIES = ("tpsp", "asynctp", "domino")
MLP_FAMILIES = ("sp", "fsdp") + TP_FAMILIES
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


def _computed(case):
    """the ops case.choice computes to produce the case outputs, in case order"""
    need, seen, keep = list(case.outputs), set(), set()
    while need:
        t = need.pop()
        if t in seen or t not in case.choice:
            continue
        seen.add(t)
        keep.add(case.choice[t])
        need.extend(case.g.op_by_name(case.choice[t]).inputs)
    return tuple(o for o in case.ops if o in keep)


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


def roles(case):
    g = case.g
    choice = {c: n for c, n in case.choice.items() if len(case.alternatives.get(c, ())) > 1}
    ops = _computed(case)
    att = [o for o in ops if g.op_by_name(o).kind == "attention"]
    attention = att[0] if att else None
    key = g.op_by_name(attention).spec.get("key_axis") if attention else None
    seq_in = next(t for t in case.inputs if SEQ_AXIS in leaves(g, t))
    hidden, = [a for a in leaves(g, seq_in) if a != SEQ_AXIS]
    heads = ()
    if attention:
        out = g.op_by_name(attention).outputs[0]
        heads = tuple(a for a in leaves(g, out) if a not in (SEQ_AXIS, key) and not g.axes[a].has("inner"))
    attn, mlp = _blocks(case, ops, attention)
    return Roles(choice, attn, mlp, attention, SEQ_AXIS, key, hidden, heads)


def _model_axes(R, g, op):
    o = g.op_by_name(op)
    axes = [a for a in o.iter_axes if not g.axes[a].has("inner") and a not in (R.seq, R.key, R.hidden)]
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

    def blk(self, dev, zigzag=False):
        return block(dev, self.W, self.S, zigzag)

    def sp(self, op, dev, zigzag=False):
        return {self.R.seq: self.blk(dev, zigzag)} if self.R.seq in self.g.op_by_name(op).iter_axes else {}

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
    return [t for t in dict.fromkeys(o.inputs) if c.R.key in set(o.spec.get("rename", {}).get(t, {}).values())]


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
                  mercury=_att_mercury)


def _attention_block(c, ops, kind, fsdp=False, zigzag=False, **knobs):
    """every op but the attention sequence-sharded (zigzag: in zigzag order, the block output back to block order)"""
    def region(op, dev):
        return c.sp(op, dev, zigzag)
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


_TP = dict(tpsp=_tpsp, asynctp=_asynctp, domino=_domino)


def _run(c, ops, name, knobs):
    if name in _TP:
        _TP[name](c, ops, **knobs)
    elif name in ("sp", "fsdp"):
        _sp_block(c, ops, fsdp=name == "fsdp")
    else:
        fsdp, _, kind = name.rpartition("+")
        _attention_block(c, ops, kind, fsdp=fsdp == "fsdp", **knobs)


# ----------------------------------------------------------------------------------------------- catalog
def families(case, mesh):
    """family name -> the generator knobs of each signature in its set (several only for USP: the head dim)"""
    R = roles(case)
    two_d = len(mesh) == 2
    attn = {}
    for a in ATTENTION_FAMILIES:
        if a == "usp" and not two_d:
            continue
        variants = [dict(head_dim=u) for u, _ in mesh] if a == "usp" else [{}]
        attn[a] = attn["fsdp+" + a] = variants
    attn.update({t: [{}] for t in TP_FAMILIES})
    mlp = {m: [{}] for m in MLP_FAMILIES}
    if not R.mlp:
        return attn
    if not R.attn:
        return mlp
    out = {f"{a}|{m}": [dict(**va, **vm) for va in attn[a] for vm in mlp[m]] for a in attn for m in mlp}
    out["domino-layer"] = [{}]
    return out


def generate(case, mesh, name, **knobs):
    """the instance plan of family `name` (or MERCURY_HYBRID) on `case` and `mesh`.  Knobs: zigzag, carried (ring
    family: one kernel carrying the state across the ring steps), chunks (asynctp, domino), head_dim (usp)."""
    mesh = tuple(tuple(d) for d in mesh)
    R = roles(case)
    b = Builder(case, mesh, name, R.choice)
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
