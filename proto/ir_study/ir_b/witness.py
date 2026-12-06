"""Evaluation side: the catalog families (common/catalog.py), the Mercury hybrid and uncatalogued compositions written
as IR-B programs.  Roles (attention op, head / model axes, column / row projections) come from common/catalog.roles,
as the catalog's own generators take them; the space generator (space.py) never uses this module.

Every program below is a choice of IR-B primitives per op (digits on mesh / time / local, skews, folds, merge site,
fetch level, kernel carry), a nest (shared level-1 loops) and parameter starts; test_ir_b.py checks that each op's
map is a member of the bounded space space.op_maps enumerates.
"""
from __future__ import annotations

from proto.ir_study.common import catalog as C
from proto.ir_study.ir_b.ir import LOCAL, MESH, TIME, AxisMap, Digit, OpMap, Program
from proto.ir_study.ir_b.lower import computed

UNCATALOGUED = ("collective-matmul", "usp-on-flat", "passq-carry", "tpsp-merged-qkv")


def _whole(mesh):
    return tuple((n,) for _, n in mesh)


def _over(mesh, dims=None):
    """one digit per mesh dim of `dims` (all: the rank order)"""
    size = dict(mesh)
    return [Digit(size[u], (MESH, u, 0)) for u in (dims or [u for u, _ in mesh])]


def _all_skew(mesh):
    return tuple((u, 0) for u, _ in mesh)


def _opmap(mesh, axes, **kw):
    return OpMap(tuple(sorted((a, am if isinstance(am, AxisMap) else AxisMap(tuple(am))) for a, am in axes.items()
                              if am)), kw.pop("mesh_digits", _whole(mesh)), **kw)


def _model(cs, R, op):
    return C._model_axes(R, cs.g, op)


def _split(cs, axes, mesh, extra=None):
    """the composite of `axes` (major first) over every mesh dim in rank order, as digits per axis"""
    out, left = {a: [] for a in axes}, {a: cs.g.axes[a].size for a in axes}
    for d in _over(mesh) if axes else ():
        a = next(a for a in axes if left[a] % d.size == 0)
        out[a].append(d)
        left[a] //= d.size
    for a, ds in (extra or {}).items():
        out[a] = out.get(a, []) + ds
    return out


class _W:
    """writes the per-op maps of one family over a block of ops"""

    def __init__(self, cs, mesh, R):
        self.cs, self.mesh, self.R, self.g = cs, mesh, R, cs.g
        self.W = 1
        for _, n in mesh:
            self.W *= n

    def iters(self, op, a):
        return a in self.g.op_by_name(op).iter_axes

    def seq(self, op, zigzag=False):
        if not self.iters(op, self.R.seq):
            return _opmap(self.mesh, {})
        ds = ([Digit(2, (LOCAL,))] if zigzag else []) + _over(self.mesh)
        return _opmap(self.mesh, {self.R.seq: AxisMap(tuple(ds), zigzag)})

    def tp(self, op, time=None):
        """model axes over all dims (tensor parallel), else sequence-sharded; time: digits added to the sequence axis"""
        m = _model(self.cs, self.R, op)
        if not m:
            return self.seq(op)
        return _opmap(self.mesh, _split(self.cs, m, self.mesh, {self.R.seq: time} if time else None))

    def weights(self, ops, fsdp):
        if not fsdp:
            return {}
        return {t: self.R.hidden for op in ops for t in self.g.op_by_name(op).inputs if t in self.cs.params}


def _attention(w, ops, kind, zigzag=False, carried=False, head_dim=None):
    R, mesh, W = w.R, w.mesh, w.W
    att = R.attention
    out = {op: w.seq(op, zigzag) for op in ops if op != att}
    s, k = R.seq, R.key
    fold = [Digit(2, (LOCAL,))] if zigzag else []
    if kind == "ulysses":
        out[att] = _opmap(mesh, _split(w.cs, list(R.heads), mesh))
    elif kind == "agkv":
        out[att] = w.seq(att, zigzag)
    elif kind == "ring":
        out[att] = _opmap(mesh, {s: AxisMap(tuple(fold + _over(mesh)), zigzag),
                                 k: AxisMap(tuple(fold + [Digit(W, (TIME, 1), _all_skew(mesh))]), zigzag)},
                          carry=(1,) if carried else ())
    elif kind == "passq":
        out[att] = _opmap(mesh, {k: AxisMap(tuple(fold + _over(mesh)), zigzag),
                                 s: AxisMap(tuple(fold + [Digit(W, (TIME, 1), _all_skew(mesh))]), zigzag)})
    elif kind == "usp":
        ring, = [u for u, _ in mesh if u != head_dim]
        size = dict(mesh)
        sd = [Digit(n, (MESH, u, 0)) if u == ring else Digit(n, (LOCAL,)) for u, n in mesh]
        kd = [Digit(n, (TIME, 1), ((u, 0),)) if u == ring else Digit(n, (LOCAL,)) for u, n in mesh]
        out[att] = _opmap(mesh, {R.heads[0]: [Digit(size[head_dim], (MESH, head_dim, 0))], s: sd, k: kd},
                          merge="carry")
    elif kind == C.MERCURY_HYBRID:
        sizes = tuple(n for _, n in mesh)
        if sizes == (2, 4):              # fig. 13: H00 on a, (H01, KV0) on b, Q00 shifted by H01, Q01 by KV0
            (a2, _), (b4, _) = mesh
            md = ((2,), (2, 2))
            axes = {R.heads[0]: [Digit(2, (MESH, a2, 0)), Digit(2, (MESH, b4, 0))], k: [Digit(2, (MESH, b4, 1))],
                    s: [Digit(2, (TIME, 1), ((b4, 0),)), Digit(2, (TIME, 2), ((b4, 1),))]}
        else:                            # 4x2 and flat: H0 on the 4-way part, KV0 on the 2-way part, Q0 shifted by KV0
            u4, k4 = (mesh[0][0], 0)
            u2, k2 = (mesh[1][0], 0) if len(mesh) == 2 else (mesh[0][0], 1)
            md = ((4,), (2,)) if len(mesh) == 2 else ((4, 2),)
            axes = {R.heads[0]: [Digit(4, (MESH, u4, k4))], k: [Digit(2, (MESH, u2, k2))],
                    s: [Digit(2, (TIME, 1), ((u2, k2),))]}
        out[att] = _opmap(mesh, axes, mesh_digits=md, merge="carry",       # every input fetched before the loop
                          comm=tuple((t, 0) for t in dict.fromkeys(w.g.op_by_name(att).inputs)))
    else:
        raise ValueError(kind)
    return out


def _block(w, ops, name, knobs):
    """(maps, nest, params) of family `name` over the ops of one block"""
    R, g = w.R, w.g
    if name in ("sp", "fsdp"):
        return {op: w.seq(op) for op in ops}, (), w.weights(ops, name == "fsdp")
    if name == "tpsp":
        return {op: w.tp(op) for op in ops}, (), {}
    chunks = knobs.get("chunks", 2)
    if name == "asynctp":
        maps, nest, done = {op: w.tp(op) for op in ops}, [], set()
        loop = [Digit(chunks, (TIME, 1))]
        for op in ops:
            kind = C._gemm_kind(R, g, op, w.cs.params)
            if op in done or kind is None:
                continue
            group = [op]
            if kind == "column":
                src = [t for t in g.op_by_name(op).inputs if t not in w.cs.params]
                group = [x for x in ops if x not in done and C._gemm_kind(R, g, x, w.cs.params) == "column"
                         and set(src) <= set(g.op_by_name(x).inputs)]
            for x in group:
                maps[x] = w.tp(x, loop)
            done |= set(group)
            if len(group) > 1:
                nest.append(tuple(group))
        return maps, tuple(nest), {}
    if name == "domino":
        loop = [Digit(chunks, (TIME, 1))]
        maps = {op: _opmap(w.mesh, _split(w.cs, _model(w.cs, R, op), w.mesh, {R.seq: loop})) for op in ops}
        return maps, (tuple(ops),), {}
    fsdp, _, kind = name.rpartition("+")
    knobs = {k: v for k, v in knobs.items() if k in ("zigzag", "carried", "head_dim")}
    return _attention(w, ops, kind, **knobs), (), w.weights(ops, fsdp == "fsdp")


def program(cs, mesh, name, **knobs):
    """the IR-B program of catalog family `name` (or MERCURY_HYBRID, or an UNCATALOGUED composition)"""
    mesh = tuple(tuple(d) for d in mesh)
    R = C.roles(cs)
    w = _W(cs, mesh, R)
    if name in UNCATALOGUED:
        return _uncatalogued(w, name)
    if name == "domino-layer":
        parts = [(R.attn + R.mlp, "domino")]
    elif name == C.MERCURY_HYBRID:
        parts = [(R.attn, name), (R.mlp, "sp")]
    elif "|" in name:
        a, m = name.split("|")
        parts = [(R.attn, a), (R.mlp, m)]
    else:
        parts = [(R.attn or R.mlp, name)]
    maps, nest, params = {}, (), {}
    for ops, fam in parts:
        if ops:
            mp, ns, pa = _block(w, ops, fam, knobs)
            maps.update(mp)
            nest += ns
            params.update(pa)
    return Program(cs.name, mesh, maps, dict(R.choice), nest, params, f"ir_b:{name}")


def uncatalogued(cs, mesh):
    """the UNCATALOGUED compositions that apply to the case and mesh"""
    att = C.roles(cs).attention is not None
    return [n for n in UNCATALOGUED if (att or n not in ("usp-on-flat", "passq-carry"))
            and (n != "usp-on-flat" or len(mesh) == 1)]


def _uncatalogued(w, name):
    cs, R, mesh, g = w.cs, w.R, w.mesh, w.g
    ops = list(R.attn + R.mlp)
    if name == "collective-matmul":
        # tensor parallel; every projection loops over the sequence blocks in a rotation (skewed by the device):
        # column projections take the rows from the next device each step, row projections pass partial rows on
        if len(mesh) == 1:
            loop = [Digit(w.W, (TIME, 1), _all_skew(mesh))]
        else:
            loop = [Digit(n, (TIME, lv), ((u, 0),)) for lv, (u, n) in enumerate(mesh, 1)]
        maps = {op: w.tp(op, loop if C._gemm_kind(R, g, op, cs.params) else None) for op in ops}
        return Program(cs.name, mesh, maps, dict(R.choice), (), {}, f"ir_b:{name}")
    if name == "usp-on-flat":
        # the flat dim factorized into digits (2, 4): heads over the 2-digit, a key ring over the 4-digit
        (u, n), = mesh
        maps = {op: w.seq(op) for op in ops if op != R.attention}
        maps[R.attention] = _opmap(mesh, {R.heads[0]: [Digit(2, (MESH, u, 0))],
                                          R.seq: [Digit(2, (LOCAL,)), Digit(4, (MESH, u, 1))],
                                          R.key: [Digit(2, (LOCAL,)), Digit(4, (TIME, 1), ((u, 1),))]},
                                   mesh_digits=((2, 4),), merge="carry")
        return Program(cs.name, mesh, maps, dict(R.choice), (), {}, f"ir_b:{name}")
    if name == "passq-carry":
        # pass-Q whose partial outputs travel with the queries (carry) instead of returning to their owner
        maps = _attention(w, ops, "passq")
        a = maps[R.attention]
        maps[R.attention] = OpMap(a.axes, a.mesh_digits, merge="carry")
        return Program(cs.name, mesh, maps, dict(R.choice), (), {}, f"ir_b:{name}")
    if name == "tpsp-merged-qkv":
        # tensor + sequence parallel with G' = the merged column projections (one GEMM over the concatenated
        # weights, then its slices: QKV, gate / up): a catalog family plus a rewrite
        column = [op for op in ops if C._gemm_kind(R, g, op, cs.params) == "column"]
        rewrite = {c: n for op in column for c in {cs.class_of[o] for o in g.op_by_name(op).outputs}
                   for n in cs.alternatives[c] if n != op}
        choice = {**R.choice, **rewrite}
        maps = {op: w.tp(op) for op in computed(cs, {**cs.choice, **choice})}
        return Program(cs.name, mesh, maps, choice, (), {}, f"ir_b:{name}")
    raise ValueError(name)
