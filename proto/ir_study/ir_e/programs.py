"""The catalog families, the Mercury hybrid and three compositions outside the catalog, written as IR-E programs
(evaluation only: the space generator, rules.py, never imports this module).  Roles (attention op, sequence / key /
hidden / head axes) come from the graph through common.catalog.roles, as the catalog's own definitions do."""
from __future__ import annotations

from proto.ir_study.common.catalog import roles
from proto.ir_study.common.cases import leaves
from proto.ir_study.ir_e.tile import Choice, Tiling, atoms, computed, loc, m, program, t


def _model_axes(R, g, op):
    o = g.op_by_name(op)
    axes = [a for a in o.iter_axes if not g.axes[a].has("inner") and a not in (R.seq, R.key, R.hidden)]
    return sorted(axes, key=lambda a: (R.heads.index(a) if a in R.heads else len(R.heads), o.iter_axes.index(a)))


def _gemm(R, case, op):
    """'column' | 'row' | None: an einsum reading a parameter that produces / contracts its model axes"""
    o = case.g.op_by_name(op)
    ma = _model_axes(R, case.g, op)
    if o.kind != "einsum" or not ma or not any(x in case.params for x in o.inputs):
        return None
    if set(ma) <= set(o.contract_axes):
        return "row"
    return "column" if not set(ma) & set(o.contract_axes) else None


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
    def __init__(self, case, mesh):
        self.case, self.mesh, self.g, self.R = case, tuple(mesh), case.g, roles(case)
        self.A = tuple(range(len(atoms(mesh))))
        self.choose, self.supply, self.weights = {}, {}, {}

    def dims(self, u):
        return tuple(k for k, x in enumerate(atoms(self.mesh)) if x == u)

    def has(self, op, axis):
        return axis in self.g.op_by_name(op).iter_axes

    def sp(self, op, zigzag=False):
        R = self.R
        return Tiling.of(zigzag=(R.seq,) if zigzag else (), **({R.seq: [m(*self.A)]} if self.has(op, R.seq) else {}))

    def tp(self, op, extra=None, sp=True):
        ma = _model_axes(self.R, self.g, op)
        chains = {ma[0]: [m(*self.A)]} if ma else ({self.R.seq: [m(*self.A)]} if sp else {})
        return Tiling.of(**chains, **(extra or {}))

    def fsdp(self, ops):
        for op in ops:
            for w in self.g.op_by_name(op).inputs:
                if w in self.case.params and self.R.hidden in leaves(self.g, w):
                    self.weights[w] = Tiling.of(**{self.R.hidden: [m(*self.A)]})

    def term(self, name):
        return program(self.case, self.mesh, self.choose, self.weights, supply=self.supply, name=name)


def _attention(s, kind, zigzag=False, carried=False, head_dim=None):
    R, A, g = s.R, s.A, s.g
    att = R.attention
    o = g.op_by_name(att)
    kv = [x for x in dict.fromkeys(o.inputs) if R.key in set(o.spec.get("rename", {}).get(x, {}).values())]
    q = [x for x in dict.fromkeys(o.inputs) if x not in kv]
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
    fsdp, _, kind = kind.rpartition("+")
    zigzag = knobs.get("zigzag", False)
    for op in s.R.attn:
        s.choose[op] = Choice(s.sp(op, zigzag))
    s.choose[s.R.attention] = _attention(s, kind, **knobs)
    if fsdp:
        s.fsdp(s.R.attn)


def _tensor_block(s, ops, kind, chunks=2):
    R = s.R
    for op in ops:
        if kind == "tpsp":
            s.choose[op] = Choice(s.tp(op))
        elif kind == "asynctp":
            gk = _gemm(R, s.case, op)
            if gk is None:
                s.choose[op] = Choice(s.tp(op))
            else:
                T = s.tp(op, {R.seq: [loc(1 << len(s.A)), t(chunks)]})
                s.choose[op] = Choice(T, ("reduce", Tiling.of(**{R.seq: [m(*s.A)]})) if gk == "row" else ("local",))
        elif kind == "domino":
            s.choose[op] = Choice(s.tp(op, {R.seq: [t(chunks)]}, sp=False))
        elif kind in ("sp", "fsdp"):
            s.choose[op] = Choice(s.sp(op))
        else:
            raise ValueError(kind)
    if kind == "fsdp":
        s.fsdp(ops)


def family_term(case, mesh, name, **knobs):
    """the IR-E program of catalog family `name` (or 'mercury') on case x mesh"""
    s = _Spec(case, mesh)
    R = s.R
    if name == "domino-layer":
        _tensor_block(s, R.attn + R.mlp, "domino", knobs.get("chunks", 2))
        return s.term(name)
    if "|" in name or name == "mercury" and R.mlp:
        a, mm = name.split("|") if "|" in name else ("mercury", "sp")
        parts = [(R.attn, a), (R.mlp, mm)]
    else:
        parts = [(R.attn or R.mlp, name)]
    for ops, part in parts:
        if part in ("tpsp", "asynctp", "domino", "sp", "fsdp"):
            _tensor_block(s, ops, part, knobs.get("chunks", 2))
        else:
            _attention_block(s, part, **{k: v for k, v in knobs.items() if k != "chunks"})
    if R.attn and R.mlp:            # the MLP block reads the attention block's output as a value (no shared loop)
        made = {case.class_of[y] for op in R.attn for y in case.g.op_by_name(op).outputs}
        for op in R.mlp:
            for x in case.g.op_by_name(op).inputs:
                if x in made:
                    s.supply.setdefault((op, x), "value")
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
        gk = _gemm(R, case, op)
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
    att = s.g.op_by_name(R.attention)
    kv = [x for x in dict.fromkeys(att.inputs) if R.key in set(att.spec.get("rename", {}).get(x, {}).values())]
    H = A[:2]
    s.supply.update({(R.attention, x): "rotate" for x in kv})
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
    att = s.g.op_by_name(R.attention)
    s.supply.update({(R.attention, x): "rotate" for x in dict.fromkeys(att.inputs) if x not in _kv(s)})
    owner = _strided(A, H, lambda r: m(*r))
    s.choose[R.attention] = Choice(Tiling.of(**{R.heads[0]: [m(*H)], R.key: owner,
                                                R.seq: _strided(A, H, lambda r: t(1 << len(r), 0, tuple(r)))}),
                                   ("reduce", Tiling.of(**{R.heads[0]: [m(*H)], R.seq: owner})))
    return s.term("usp-passq")


def rewritten_ulysses_term(case, mesh):
    """C2: Ulysses over another member of the algebraic e-graph (case.alternatives): the sum of squares as a
    contraction and the attention over the rotary halves -- the same distribution, a different G' (family + rewrite)"""
    s = _Spec(case, mesh)
    g, R = s.g, s.R
    choice = {}
    for c, alts in case.alternatives.items():
        other = [o for o in alts if o != case.choice.get(c) and g.op_by_name(o).kind in ("einsum", "attention")]
        if other:
            choice[c] = other[0]
    full = {**case.choice, **choice}
    for op in computed(case, full):
        o = g.op_by_name(op)
        seq = R.seq if R.seq in o.iter_axes else R.key          # the rotary key halves iterate over the keys
        s.choose[op] = Choice(Tiling.of(**{R.heads[0] if o.kind == "attention" else seq: [m(*s.A)]}))
    return program(case, s.mesh, s.choose, choice=choice, name="ulysses+rewrite")


def _kv(s):
    att = s.g.op_by_name(s.R.attention)
    return [x for x in dict.fromkeys(att.inputs) if s.R.key in set(att.spec.get("rename", {}).get(x, {}).values())]
