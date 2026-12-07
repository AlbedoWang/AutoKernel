"""The catalog families, the Mercury hybrid and compositions outside the catalog, written as IR-E programs (evaluation
only: the space generator, rules.py, never imports this module).  Roles (attention op, sequence / key / hidden / head
/ model axes, GEMM kinds) come from the graph under G' through common.catalog, as the catalog's own definitions do;
an `[absorb]` family runs under G' = catalog.through(the absorbed attention).  The programs of the four execution forms
of the new e-graph (NOTES.md section 11): packed_term (b), resident_product_term (c), splitkv_term (d); (a) and the
ring / pass-Q / Mercury partials of (d) are family terms under the absorbed G'."""
from __future__ import annotations

from proto.ir_study.common import catalog as C
from proto.ir_study.common.cases import leaves
from proto.ir_study.ir_e.rules import sum_axes
from proto.ir_study.ir_e.tile import Choice, Tiling, atoms, computed, loc, m, program, t


def _made(case, op):
    return {case.class_of[y] for y in case.g.op_by_name(op).outputs}


def _strided(ats, local, part):
    """the sequence chain of the 8-way rank-order split with the atoms in `local` collapsed (every block of them) and
    the others bound by part(run of atoms): trailing local parts dropped"""
    out, run = [], []
    for k in ats:
        if k in local:
            if run:
                out.append(part(run))
                run = []
            out.append(loc(2))
        else:
            run.append(k)
    if run:
        out.append(part(run))
    while out and out[-1].kind == "l":
        out.pop()
    merged = []
    for p in out:
        if merged and p.kind == "l" and merged[-1].kind == "l":
            merged[-1] = loc(merged[-1].size * p.size)
        else:
            merged.append(p)
    return merged


class _Spec:
    def __init__(self, case, mesh, choice=None):
        self.case, self.mesh, self.g = case, tuple(mesh), case.g
        self.choice = dict(choice or {})
        self.R = C.roles(case, self.choice)
        self.A = tuple(range(len(atoms(mesh))))
        self.choose, self.supply, self.weights = {}, {}, {}
        att = self.g.op_by_name(self.R.attention) if self.R.attention else None
        renamed = att is not None and any(ren.get(self.R.seq) == self.R.key
                                          for ren in att.spec.get("rename", {}).values())
        self.alias = self.R.key if renamed else None     # the key axis when the attention reads the sequence as keys

    def dims(self, u):
        return tuple(k for k, x in enumerate(atoms(self.mesh)) if x == u)

    def seq(self, op):
        """the op's token axis, or the key axis of an op that iterates the sequence only as keys (None: neither)"""
        axes = self.g.op_by_name(op).iter_axes
        return self.R.seq if self.R.seq in axes else self.alias if self.alias in axes else None

    def sp(self, op, zigzag=False):
        a = self.seq(op)
        return Tiling.of(zigzag=(a,) if zigzag and a else (), **({a: [m(*self.A)]} if a else {}))

    def tp(self, op, extra=None, sp=True):
        ma = C._model_axes(self.R, self.g, op)
        a = self.seq(op)
        chains = {ma[0]: [m(*self.A)]} if ma else ({a: [m(*self.A)]} if sp and a else {})
        return Tiling.of(**chains, **(extra or {}))

    def fsdp(self, ops):
        for op in ops:
            for w in self.g.op_by_name(op).inputs:
                if w in self.case.params and self.R.hidden in leaves(self.g, w):
                    self.weights[w] = Tiling.of(**{self.R.hidden: [m(*self.A)]})

    def term(self, name):
        return program(self.case, self.mesh, self.choose, self.weights, self.choice, self.supply, name)


def _kv(s):
    """the attention's inputs holding its key axis (in their view): K, V (the latent, k_pe, a cache)"""
    att = s.g.op_by_name(s.R.attention)
    return [x for x in dict.fromkeys(att.inputs) if s.R.key in C._view(s.g, att, x)]


def _kv_side(s):
    """the attention block's ops carrying a head axis whose outputs reach the attention only through its K / V inputs
    (the per-head K / V computed from the latent): the definition of catalog._kv_side"""
    g, R, kv, side = s.g, s.R, set(_kv(s)), set()
    for x in reversed(R.attn):
        made = _made(s.case, x)
        uses = [(y, u) for y in R.attn for u in g.op_by_name(y).inputs if u in made]
        if x != R.attention and uses and all(y in side or y == R.attention and u in kv for y, u in uses):
            side.add(x)
    return {x for x in side if set(R.heads) & set(g.op_by_name(x).iter_axes)}


def _attention(s, kind, zigzag=False, carried=False, head_dim=None):
    R, A = s.R, s.A
    att = R.attention
    kv = _kv(s)
    q = [x for x in dict.fromkeys(s.g.op_by_name(att).inputs) if x not in kv]
    zz = (R.seq, R.key) if zigzag else ()
    n = 1 << len(A)
    if kind == "ulysses":
        return Choice(Tiling.of(**{R.heads[0]: [m(*A)]}))
    if kind == "agkv":
        return Choice(Tiling.of(zigzag=zz, **{R.seq: [m(*A)]}))
    if kind == "ring":
        s.supply.update({(att, x): "rotate" for x in kv})
        return Choice(Tiling.of(zigzag=zz, **{R.seq: [m(*A)], R.key: [t(n, 0, A)]}), kernel=carried)
    if kind == "passq":
        s.supply.update({(att, x): "rotate" for x in q})
        return Choice(Tiling.of(zigzag=zz, **{R.key: [m(*A)], R.seq: [t(n, 0, A)]}),
                      ("reduce", Tiling.of(zigzag=zz, **{R.seq: [m(*A)]})))
    if kind == "usp":
        H = s.dims(head_dim)
        s.supply.update({(att, x): "rotate" for x in kv})
        return Choice(Tiling.of(**{R.heads[0]: [m(*H)], R.seq: _strided(A, H, lambda r: m(*r)),
                                   R.key: _strided(A, H, lambda r: t(1 << len(r), 0, tuple(r)))}))
    if kind == "mercury":
        # 4 head blocks x 2 key halves; the query chunks shifted along the pair atom (and, on 2x4, the inner head atom)
        H, K = A[:2], A[2:]
        two_d = tuple(n for _, n in s.mesh) == (2, 4)
        seq = [t(2, 0, (A[1],)), t(2, 1, K)] if two_d else [t(2, 0, K)]
        s.supply.update({(att, x): "resident" for x in q})
        return Choice(Tiling.of(**{R.heads[0]: [m(*H)], R.key: [m(*K)], R.seq: seq}), ("chain", int(two_d), K))
    raise ValueError(kind)


def _attention_block(s, kind, **knobs):
    """every op of the attention block sequence-sharded, the attention as `kind`; aglatent: agkv with the per-head
    K / V ops computed whole from the gathered latent"""
    fsdp, _, kind = kind.rpartition("+")
    zigzag = knobs.get("zigzag", False)
    side = _kv_side(s) if kind == "aglatent" else set()
    for op in s.R.attn:
        s.choose[op] = Choice(Tiling() if op in side else s.sp(op, zigzag))
    s.choose[s.R.attention] = _attention(s, "agkv" if kind == "aglatent" else kind, **knobs)
    if fsdp:
        s.fsdp(s.R.attn)


TENSOR_KINDS = ("tpsp", "asynctp", "domino", "sp", "fsdp", "tp", "dpattn", "dp")


def _tensor_block(s, ops, kind, chunks=2):
    R = s.R
    for op in ops:
        if kind == "tpsp":
            s.choose[op] = Choice(s.tp(op))
        elif kind == "tp":                  # no token sharding: the ops without a model axis whole
            s.choose[op] = Choice(s.tp(op, sp=False))
        elif kind == "dpattn":              # token-sharded but the ops writing a case output (held replicated)
            s.choose[op] = Choice(Tiling() if _made(s.case, op) & set(s.case.outputs) else s.sp(op))
        elif kind == "asynctp":
            gk = C._gemm_kind(R, s.g, op, s.case.params)
            if gk is None:
                s.choose[op] = Choice(s.tp(op))
            else:
                T = s.tp(op, {R.seq: [loc(1 << len(s.A)), t(chunks)]})
                s.choose[op] = Choice(T, ("reduce", Tiling.of(**{R.seq: [m(*s.A)]})) if gk == "row" else ("local",))
        elif kind == "domino":
            s.choose[op] = Choice(s.tp(op, {R.seq: [t(chunks)]}, sp=False))
        elif kind in ("sp", "fsdp", "dp"):
            s.choose[op] = Choice(s.sp(op))
        else:
            raise ValueError(kind)
    if kind == "fsdp":
        s.fsdp(ops)


def _spec(case, mesh, name, choice=None):
    """(the program under G' -- through the absorbed attention for an [absorb] family, then `choice` --, the family
    name without the suffix)"""
    if C.ABSORB in name:
        choice = {**C.through(case, C.absorbed(case)), **(choice or {})}
        name = name.replace(C.ABSORB, "")
    return _Spec(case, mesh, choice), name


def _fill(s, name, knobs):
    """the op nodes and supplies of family `name` (or 'mercury')"""
    R = s.R
    if name == "domino-layer":
        _tensor_block(s, R.attn + R.mlp, "domino", knobs.get("chunks", 2))
        return
    if "|" in name or name == "mercury" and R.mlp:
        a, mm = name.split("|") if "|" in name else ("mercury", "sp")
        parts = [(R.attn, a), (R.mlp, mm)]
    else:
        parts = [(R.attn or R.mlp, name)]
    for ops, part in parts:
        if part in TENSOR_KINDS:
            _tensor_block(s, ops, part, knobs.get("chunks", 2))
        else:
            _attention_block(s, part, **{k: v for k, v in knobs.items() if k != "chunks"})
    if R.attn and R.mlp:            # the MLP block reads the attention block's output as a value (no shared loop)
        made = set().union(*(_made(s.case, op) for op in R.attn))
        for op in R.mlp:
            for x in s.g.op_by_name(op).inputs:
                if x in made:
                    s.supply.setdefault((op, x), "value")


def family_term(case, mesh, name, choice=None, **knobs):
    """the IR-E program of catalog family `name` (or 'mercury') on case x mesh, under G' = case.choice overridden by
    the absorbed G' (an [absorb] name) and `choice`"""
    s, base = _spec(case, mesh, name, choice)
    _fill(s, base, knobs)
    return s.term(name)


# ----------------------------------------------------------------------------------------------- outside the catalog
def collective_matmul_term(case, mesh):
    """C3: tensor parallel MLP whose input all-gather is a rotation inside the gate / up projections' shifted loop and
    whose reduce-scatter is a partial chain inside the down projection's shifted loop (the collective-matmul form of
    async TP, NOTES_catalog.md section 2: no family)"""
    s = _Spec(case, mesh)
    R, A = s.R, s.A
    n = 1 << len(A)
    for op in R.mlp:
        gk = C._gemm_kind(R, case.g, op, case.params)
        if gk is None:
            s.choose[op] = Choice(s.tp(op))
        else:
            T = s.tp(op, {R.seq: [t(n, 0, A)]})
            s.choose[op] = Choice(T, ("chain", 0, A) if gk == "row" else ("local",))
            for x in case.g.op_by_name(op).inputs:
                if gk == "column" and x not in case.params:
                    s.supply[(op, x)] = "rotate"
    return s.term("collective-matmul")


def flat_usp_term(case, mesh):
    """C2 on the flat mesh: USP (heads over the 4-way major atoms, ring over the minor atom) -- the catalog has no USP
    on a 1-D mesh; the mesh's atoms make the 2-D view without a 2-D mesh"""
    s = _Spec(case, mesh)
    R, A = s.R, s.A
    for op in R.attn:
        s.choose[op] = Choice(s.sp(op))
    H = A[:2]
    s.supply.update({(R.attention, x): "rotate" for x in _kv(s)})
    s.choose[R.attention] = Choice(Tiling.of(**{R.heads[0]: [m(*H)], R.seq: _strided(A, H, lambda r: m(*r)),
                                                R.key: _strided(A, H, lambda r: t(1 << len(r), 0, tuple(r)))}))
    return s.term("flat-usp")


def agkv_ring_term(case, mesh):
    """C2 on a 2-D mesh: queries split over both dims; keys all-gathered over the inner dim and rotated over the outer
    one.  Its signature is the ring's (the inner all-gather is read as part of the rotation): not a new family"""
    s = _Spec(case, mesh)
    R, A = s.R, s.A
    for op in R.attn:
        s.choose[op] = Choice(s.sp(op))
    outer = s.dims(s.mesh[0][0])
    s.supply.update({(R.attention, x): "rotate" for x in _kv(s)})
    s.choose[R.attention] = Choice(Tiling.of(**{R.seq: [m(*A)], R.key: [t(1 << len(outer), 0, outer)]}))
    return s.term("agkv-ring")


def usp_passq_term(case, mesh):
    """C2: heads over the inner dim (the 4-way major atoms on the flat mesh), pass-Q over the rest: the keys split,
    the queries rotating, each partial output sent to its query block's owner (USP with pass-Q instead of the ring)"""
    s = _Spec(case, mesh)
    R, A = s.R, s.A
    for op in R.attn:
        s.choose[op] = Choice(s.sp(op))
    H = s.dims(s.mesh[1][0]) if len(s.mesh) == 2 else A[:2]
    s.supply.update({(R.attention, x): "rotate" for x in dict.fromkeys(s.g.op_by_name(R.attention).inputs)
                     if x not in _kv(s)})
    owner = _strided(A, H, lambda r: m(*r))
    s.choose[R.attention] = Choice(Tiling.of(**{R.heads[0]: [m(*H)], R.key: owner,
                                                R.seq: _strided(A, H, lambda r: t(1 << len(r), 0, tuple(r)))}),
                                   ("reduce", Tiling.of(**{R.heads[0]: [m(*H)], R.seq: owner})))
    return s.term("usp-passq")


def rewritten_ulysses_term(case, mesh):
    """C2: Ulysses over another member of the algebraic e-graph -- the packed QKV projection, the einsum the
    specification does not compute (the new e-graph's only rewrite of the Llama attention block): the same
    distribution, a different G' (family + rewrite)"""
    spec = computed(case, case.choice)
    packed = next(n for n in case.ops if n not in spec and case.g.op_by_name(n).kind == "einsum")
    s = _Spec(case, mesh, C.through(case, packed))
    for op in s.R.attn:
        s.choose[op] = Choice(s.sp(op))
    s.choose[s.R.attention] = _attention(s, "ulysses")
    return s.term("ulysses+rewrite")


# ----------------------------------------------------------------------------------------------- the e-graph v2 forms
def packed_einsum(case):
    """(the packed projection, its direct-sum axis): an einsum reading a class with a resident parameter (sibling
    packing's concatenated weight) whose output has a rule-S axis (MLA: q_a (+) kv_a (+) k_pe)"""
    g, res = case.g, case.g.extraction.residents
    return next((n, a) for n in case.ops for a in sum_axes(g, g.op_by_name(n))
                if g.op_by_name(n).kind == "einsum" and any(x in res for x in g.op_by_name(n).inputs))


def packed_term(case, mesh, name):
    """form (b): family `name` with G' through the packed projection P (P, the member restrictions reading it, the
    packed weight as its resident parameter), P split over its direct-sum axis component by component on all atoms
    (proportional blocks per component, tile._block), and every op downstream of P up to the first op with a model axis
    computed whole (the members all-gathered: column-parallel latent projections)"""
    g = case.g
    P, a = packed_einsum(case)
    o = g.op_by_name(P)
    out = case.class_of[o.outputs[0]]
    over = {out: P, **{case.class_of[g.op_by_name(n).outputs[0]]: n for n in case.ops
                       if out in g.op_by_name(n).inputs}}
    over.update({x: g.extraction.residents[x] for x in o.inputs if x in g.extraction.residents})
    s, base = _spec(case, mesh, name, over)
    _fill(s, base, {})
    s.choose[P] = Choice(Tiling.of(**{a: [m(*s.A)]}))
    made = _made(case, P)
    for op in s.R.attn + s.R.mlp:
        if made & set(g.op_by_name(op).inputs) and not C._model_axes(s.R, g, op):
            s.choose[op] = Choice(Tiling())
            made |= _made(case, op)
    return s.term(name + "+packed")


def products(case):
    """the classes with a resident parameter made by a contraction: the weight products the e-graph precomputes
    (static precomputation: W_UQ W_UK, W_UV W_O), as catalog.through defines them"""
    g = case.g
    return [c for c in g.extraction.residents
            if c in case.alternatives and all(g.op_by_name(n).contract_axes for n in case.alternatives[c])]


def resident_product_term(case, mesh, name):
    """form (c): family `name` with every weight product taken as its resident parameter and read by its reader
    alternative (an einsum reading it); the resident starts where its reader's op node uses it"""
    g, res = case.g, case.g.extraction.residents
    over = {}
    for p in products(case):
        for n in case.ops:
            if p in g.op_by_name(n).inputs:
                over[case.class_of[g.op_by_name(n).outputs[0]]] = n
        over[p] = res[p]
    s, base = _spec(case, mesh, name, over)
    _fill(s, base, {})
    return s.term(name + "+products")


def splitkv_term(case, mesh, name):
    """form (d) on the decode step: family `name` with the attention split over its key axis (the cache) on all atoms
    instead: every device attends its block of the cache, the partials (online-softmax state over the keys of a
    multi-part score) reduced into the attention's readers (flash-decoding)"""
    s, base = _spec(case, mesh, name)
    _fill(s, base, {})
    s.choose[s.R.attention] = Choice(Tiling.of(**{s.R.key: [m(*s.A)]}))
    return s.term(name + "+splitkv")
