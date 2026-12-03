"""AutoKernel core IR.

One decision type at every level: a `Tiling` maps unit dims of a level (mesh devices, CTA grid dims, warps)
to iteration axes of an op.  Everything else is derived from tilings: tensor layouts (projection), reshards
(reshard.py), backward ops (autodiff.py), live ranges and memory (schedule.py).  Nothing in this package names
a parallelism pattern.

Op kinds and their iteration spaces (axes are named; a composite axis has `parts`, row-major):
  einsum          out[axes] = sum over contract axes of prod(inputs)        (any arity, incl. reductions)
  rowwise         reduction along one axis with elementwise prologue/epilogue (rmsnorm, softmax stats, lse)
  elementwise     output axes = union of input axes (broadcast by name)
  attention       Q[s,h,d] K[k,h,d] V[k,h,d] -> O[s,h,d], L[s,h]; contract k with the lse merge; d is inner
  attention_bwd   Q K V O dO L -> dQ dK dV; per-output contract: dQ over k (sum), dK/dV over s
  grouped_einsum  X[s,e] We[x,e,f] -> Y[s,f]; token axis s is routed to the expert axis x by an index
  gather/scatter  index-routed copies (used for MoE combine weights)
  local_map       an opaque library function (runtime/local_map.py, spec['fn']) run on each unit's shards, as PyTorch's
                  local_map: the search sees only its shard specs -- the iteration axes it may cut (spec['shard_axes'])
                  and the projection of the declared axes / contraction onto its tensors -- never its internals
"""
from __future__ import annotations

import hashlib
import json
import math
import weakref
from dataclasses import dataclass, field
from typing import Optional

INNER, CAUSAL, ROUTED = "inner", "causal", "routed"
ROLES = ("param", "state", "act", "grad", "opt_state", "input")
KINDS = ("einsum", "rowwise", "elementwise", "attention", "attention_bwd", "grouped_einsum", "gather", "scatter", "local_map")
DTYPE_BYTES = {"bf16": 2, "fp16": 2, "fp32": 4, "int32": 4, "int64": 8, "int16": 2}


class Illegal(ValueError):
    """an assignment the IR rules reject (never an error in the code path)"""


class Unsupported(Illegal, NotImplementedError):
    """a point of the space that is not implemented yet (no derivation / no executor for it).  The search rejects it like
    an illegal point (it is an Illegal); any other caller sees a NotImplementedError."""


# ----------------------------------------------------------------------------------------------- program
@dataclass(frozen=True)
class Axis:
    name: str
    size: int
    parts: tuple = ()                 # composite axis (h, d): row-major, size = product
    flags: frozenset = frozenset()    # subset of {inner, causal, routed}
    sum_of: tuple = ()               # direct sum of INNER axes; storage concatenates them in this order

    def has(self, f):
        return f in self.flags


@dataclass(frozen=True)
class Tensor:
    name: str
    axes: tuple                       # axis names
    dtype: str = "bf16"
    role: str = "act"

    @property
    def esize(self):
        return DTYPE_BYTES[self.dtype]


@dataclass
class Op:
    name: str
    kind: str
    inputs: tuple
    outputs: tuple
    iter_axes: tuple                  # every axis of the iteration space (incl. contract)
    contract_axes: tuple = ()         # axes not present in (all) outputs
    spec: dict = field(default_factory=dict)
    linear_in: tuple = ()             # inputs that can carry deferred sum partials
    phase: str = "fwd"                # fwd | bwd | opt
    roots: dict = field(default_factory=dict, repr=False)
    stats: dict = field(default_factory=dict, repr=False)

    def out_contract(self, out):
        """contract axes of one output (attention_bwd differs per output)"""
        if out in self.roots:
            from autokernel.kernel.expr import Reduce, walk
            return tuple(dict.fromkeys(n.axis for n in walk(self.roots[out]) if isinstance(n, Reduce)))
        pc = self.spec.get("contract_of")
        if pc and out in pc:
            return tuple(pc[out])
        return tuple(self.contract_axes)

    def merge_of(self, axis):
        """how partial results over `axis` are merged: sum | lse | max"""
        return self.spec.get("merge", {}).get(axis, "sum")


@dataclass(frozen=True)
class Mesh:
    """dims high to low: rank = mixed-radix number of the coordinates, dims[0] most significant.  link: the link
    class of each dim ((name, class), ...); empty = one class for all dims."""
    dims: tuple                       # ((name, size), ...)
    link: tuple = ()

    def __post_init__(self):
        sz = dict(self.dims)
        names = tuple(n for n, _ in self.dims)
        world = math.prod(s for _, s in self.dims)
        coords = []
        for r in range(world):
            out, x = [], r
            for _, n in reversed(self.dims):
                out.append(x % n)
                x //= n
            coords.append(tuple(reversed(out)))
        object.__setattr__(self, "_sz", sz)
        object.__setattr__(self, "_names", names)
        object.__setattr__(self, "_world", world)
        object.__setattr__(self, "_coords", tuple(coords))
        object.__setattr__(self, "_memo", {})

    def size(self, u):
        return self._sz[u]

    @property
    def names(self):
        return self._names

    @property
    def world(self):
        return self._world

    def coords(self, r):
        return self._coords[r]

    def coord(self, r, u):
        return self.coords(r)[self.names.index(u)]

    def rank(self, c):
        r = 0
        for (_, n), x in zip(self.dims, c):
            r = r * n + x
        return r

    def ordered(self, D):
        """the dims of D in mesh order (high to low)"""
        return tuple(u for u in self._names if u in D)

    def gsize(self, D):
        return math.prod(self._sz[u] for u in D)

    def index_in(self, r, D):
        """index of rank r in its D-subgroup: mixed radix of its D coordinates in mesh order"""
        key = ("i", r, tuple(D))
        v = self._memo.get(key)
        if v is None:
            c = dict(zip(self._names, self._coords[r]))
            v = 0
            for u in self.ordered(D):
                v = v * self._sz[u] + c[u]
            self._memo[key] = v
        return v

    def group(self, r, D):
        """the gsize(D) ranks sharing r's coordinates outside D, ordered by index_in"""
        key = ("g", r, tuple(D))
        v = self._memo.get(key)
        if v is None:
            v = self._memo[key] = self._group(r, D)
        return v

    def _group(self, r, D):
        c = dict(zip(self.names, self.coords(r)))
        D = self.ordered(D)
        out = []
        for i in range(self.gsize(D)):
            cc, j = dict(c), i
            for u in reversed(D):
                cc[u] = j % self.size(u)
                j //= self.size(u)
            out.append(self.rank(tuple(cc[u] for u in self.names)))
        return tuple(out)

    def groups(self, D):
        """every D-subgroup once"""
        seen, out = set(), []
        for r in range(self.world):
            g = self.group(r, D)
            if g not in seen:
                seen.add(g)
                out.append(g)
        return out

    def link_of(self, D):
        """the slowest link class among dims D (classes are listed outermost first by factor_mesh)"""
        cls = dict(self.link)
        if not cls:
            return "link"
        for u in self.names:                    # outermost dim with the slowest class comes first
            if u in D:
                return cls[u]
        return "local"


def prime_factors(n):
    out, p = [], 2
    while n > 1:
        while n % p == 0:
            out.append(p)
            n //= p
        p += 1
    return out


# Scope: meshes of at most two dims.  Three or more dims make the AutoParallel-style formulation intractable; the fix
# for that is AutoParallel-specific and not implemented.
MAX_MESH_DIMS = 2


def check_mesh(mesh: "Mesh"):
    if len(mesh.dims) > MAX_MESH_DIMS:
        raise Unsupported(f"mesh {mesh.dims}: meshes of more than {MAX_MESH_DIMS} dims are not implemented")
    return mesh


def mesh_shapes(world: int, max_dims: int = MAX_MESH_DIMS):
    """the mesh shapes of `world` ranks with at most max_dims dims, dims high to low: 8 -> (8,), (2, 4), (4, 2).
    Which dim is high matters: a shard over both dims nests in mesh order, and a library collective over one dim is
    a contiguous rank group only when that dim is the low one."""
    out = [(world,)]
    if max_dims >= 2:
        out += [(p, world // p) for p in range(2, world) if world % p == 0]
    return out


def make_mesh(shape, link_class="link"):
    names = "ab" if len(shape) == 2 else ("u",)
    if len(shape) == 1:
        return Mesh((("u", shape[0]),))
    return check_mesh(Mesh(tuple(zip(names, shape)), tuple((n, link_class) for n in names)))


def factor_mesh(levels):
    """levels from outer to inner, e.g. [(8, "nvsw")] or [(2, "eth"), (8, "nvsw")] -> one dim per level (at most two)"""
    if len(levels) > MAX_MESH_DIMS:
        raise Unsupported(f"{len(levels)} mesh levels: meshes of more than {MAX_MESH_DIMS} dims are not implemented")
    dims, link = [], []
    for count, cls in levels:
        name = "ab"[len(dims)]
        dims.append((name, count))
        link.append((name, cls))
    return Mesh(tuple(dims), tuple(link))


@dataclass(frozen=True)
class Dist:
    kind: str = "block"               # block | cyclic | zigzag | routed
    arg: str = ""                     # routed: histogram name
    rot: int = 0                      # the unit with group index i holds block (i + rot) mod f (a ring step's view)

    def __str__(self):
        s = self.kind if not self.arg else f"{self.kind}({self.arg})"
        return s + (f"+{self.rot}" if self.rot else "")

    def __hash__(self):                # unrotated: hash of (kind, arg) only (keeps set order, so solver tie-breaking)
        return hash((self.kind, self.arg)) if not self.rot else hash((self.kind, self.arg, self.rot))

    def rotated(self, rot):
        return Dist(self.kind, self.arg, rot)


BLOCK, CYCLIC, ZIGZAG = Dist("block"), Dist("cyclic"), Dist("zigzag")


def ROUTED_D(hist):
    return Dist("routed", hist)


# ----------------------------------------------------------------------------------------------- decisions
@dataclass(frozen=True)
class Tiling:
    """the single decision: unit dim -> (iteration axis, Dist); unmapped unit dims replicate the op.
    accept_partial: (unit dim, input tensor) pairs the op consumes as Partial(sum) (deferred merge).
    serial at the mesh level: ((axis x, chunks c, along D, Dist),) -- the op needs all of x along the mesh dims D
    but consumes it in gsize(D) * c steps (ring / streamed); at the gpu / cta levels: ((axis, tile), ...)."""
    level: str
    op: str
    map: tuple = ()                   # ((unit_dim, axis, Dist), ...) sorted by unit dim
    serial: tuple = ()
    accept_partial: tuple = ()        # ((unit_dim, tensor), ...)

    def axis_of(self, u):
        for uu, a, d in self.map:
            if uu == u:
                return a, d
        return None, None

    def units_of(self, axis):
        return tuple(u for u, a, _ in self.map if a == axis)

    @property
    def mesh_serial(self):
        """(x, c, D, Dist) of a mesh-level serial loop, or None"""
        return self.serial[0] if (self.level == "mesh" and self.serial) else None

    def base(self):
        """the tiling without its serial loop"""
        return Tiling(self.level, self.op, self.map, (), self.accept_partial)

    def describe(self):
        m = ",".join(f"{u}->{a}" + ("" if d.kind == "block" else f"[{d}]") for u, a, d in self.map) or "repl"
        ap = ";".join(f"{u}:{t}P" for u, t in self.accept_partial)
        s = ""
        if self.mesh_serial:
            x, c, D, dist = self.mesh_serial
            s = f" ser {x}" + ("" if dist.kind == "block" else f"[{dist}]") + f"/{''.join(D)}x{c}"
        return m + (f" ({ap})" if ap else "") + s


@dataclass(frozen=True)
class State:
    """layout of a tensor along one unit dim.  A partial (P) also records the contraction axis it is partial over
    (`over`: needed to derive its merge); it does not take part in equality, so deferred-merge requirements (an
    accepted P(sum) input) match any sum partial."""
    kind: str                         # R | S | P
    axis: Optional[str] = None        # S: the (canonical, non-composite) sharded axis
    dist: Optional[Dist] = None       # S
    merge: Optional[str] = None       # P: sum | lse | max
    over: Optional[str] = field(default=None, compare=False)

    def __str__(self):
        if self.kind == "R":
            return "R"
        if self.kind == "S":
            return f"S({self.axis}" + ("" if (self.dist.kind == "block" and not self.dist.rot) else f",{self.dist}") + ")"
        return f"P({self.merge})"


R = State("R")


def S(axis, dist=BLOCK):
    return State("S", axis, dist)


def P(merge="sum", over=None):
    return State("P", merge=merge, over=over)


@dataclass(frozen=True)
class Layout:
    tensor: str
    level: str
    per_unit: tuple                   # ((unit_dim, State), ...) sorted by unit dim

    def state(self, u):
        for uu, s in self.per_unit:
            if uu == u:
                return s
        return R

    @property
    def partial(self):
        return any(s.kind == "P" for _, s in self.per_unit)

    def with_state(self, u, st):
        d = dict(self.per_unit)
        d[u] = st
        return Layout(self.tensor, self.level, tuple(sorted(d.items())))

    def __str__(self):
        return "/".join(f"{u}:{s}" for u, s in self.per_unit) or "R"


@dataclass(frozen=True)
class ParamStorage:
    param: str
    resident: Layout
    flat: bool = False                # stored as one 1-D axis ("flat") -- the FSDP/ZeRO-3 storage layout
    master_dtype: str = "fp32"
    opt_states: tuple = ("fp32", "fp32")      # Adam m, v
    bucket: Optional[str] = None


# ----------------------------------------------------------------------------------------------- graph
class Graph:
    numerics_version = 0

    def __init__(self, name, mesh: Mesh):
        self.name = name
        self.mesh = mesh
        self.axes: dict[str, Axis] = {}
        self.tensors: dict[str, Tensor] = {}
        self.ops: list[Op] = []
        self.params: dict[str, ParamStorage] = {}
        self.inputs: list[str] = []
        self.outputs: list[str] = []
        self.saved: dict[str, tuple] = {}         # bwd op -> tensors it reads from the forward pass
        self.extraction = None
        self.definitions = {}                   # derived resident tensor -> global expression
        self._prod = {}

    # ---- construction
    def axis(self, name, size, parts=(), flags=(), sum_of=()):
        if sum_of:
            if parts or len(set(sum_of)) != len(sum_of) or any(not self.axes[p].has(INNER) for p in sum_of):
                raise Illegal(f"{name}: a direct sum requires distinct INNER components and no product parts")
            size = sum(self.axes[p].size for p in sum_of)
            flags = (*flags, INNER)
        if parts:
            size = math.prod(self.axes[p].size for p in parts)
        a = Axis(name, size, tuple(parts), frozenset(flags), tuple(sum_of))
        self.axes[name] = a
        return a

    def tensor(self, name, axes, dtype="bf16", role="act"):
        for a in axes:
            assert a in self.axes, (name, a)
        t = Tensor(name, tuple(axes), dtype, role)
        self.tensors[name] = t
        if role == "input":
            self.inputs.append(name)
        elif role == "state":
            resident = Layout(name, "mesh", tuple((u, R) for u in self.mesh.names))
            self.params[name] = ParamStorage(name, resident)
        return t

    def op(self, name, kind, inputs, outputs, contract=(), spec=None, linear_in=None, phase="fwd"):
        assert kind in KINDS, kind
        for t in list(inputs) + list(outputs):
            assert t in self.tensors, (name, t)
        # spec['rename'][tensor] = {tensor axis: op axis} lets one tensor play two roles (K[s] read as K[k])
        ren = (spec or {}).get("rename", {})
        iter_axes = []
        for t in list(inputs) + list(outputs):
            for a in self.tensors[t].axes:
                for b in self.leaf_axes(a):
                    b = ren.get(t, {}).get(b, b)
                    assert b in self.axes, (name, t, b)
                    if b not in iter_axes:
                        iter_axes.append(b)
        if linear_in is None:
            flt = tuple(t for t in inputs if not self.tensors[t].dtype.startswith("int"))     # indices are not operands
            linear_in = flt if kind == "grouped_einsum" else ()
        o = Op(name, kind, tuple(inputs), tuple(outputs), tuple(iter_axes), tuple(contract), dict(spec or {}),
               tuple(linear_in), phase)
        from autokernel.mesh.semantics import expr_of, linear_inputs
        from autokernel.kernel.expr import Reduce, walk
        o.roots, o.stats = expr_of(self, o)
        if o.roots:
            o.contract_axes = tuple(dict.fromkeys(n.axis for n in walk(o.roots.values()) if isinstance(n, Reduce)))
            o.linear_in = linear_inputs(self, o)
        self.ops.append(o)
        for t in outputs:
            assert t not in self._prod, f"{t} produced twice"
            self._prod[t] = o
        return o

    def param(self, name, axes, resident=None, flat=False, dtype="bf16"):
        self.tensor(name, axes, dtype, "param")
        if resident is None:
            resident = Layout(name, "mesh", tuple((u, R) for u in self.mesh.names))
        self.params[name] = ParamStorage(name, resident, flat)
        return self.tensors[name]

    # ---- queries
    def leaf_axes(self, a):
        ax = self.axes[a]
        return ax.parts if ax.parts else (a,)

    def tensor_axis_containing(self, tname, a, op=None):
        """Physical dimension containing logical axis `a`, and whether it is the leading leaf.

        When an input has several read views, all of them must locate `a` in the same position.
        """
        if op is not None and op.roots and tname in op.inputs:
            from autokernel.mesh.semantics import _read_views

            views = _read_views(self, op).get(tname, ())
            if views:
                axes = self.tensors[tname].axes
                storage = tuple((axis, i == 0) for axis in axes for i, _ in enumerate(self.leaf_axes(axis)))
                if any(len(view) != len(storage) for view in views):
                    raise Illegal(f"{op.name}: reads of {tname} do not match its storage rank")
                positions = {view.index(a) if a in view else None for view in views}
                if len(positions) != 1:
                    raise Illegal(f"{op.name}: reads of {tname} disagree on the storage position of {a}")
                pos, = positions
                if pos is not None:
                    return storage[pos]
                if len(views) == 1 and a in axes and self.axes[a].parts:
                    return a, True
                return None, False
        ren = op.spec.get("rename", {}).get(tname, {}) if op is not None else {}
        for ta in self.tensors[tname].axes:
            if ren.get(ta, ta) == a:
                return ta, True
            parts = tuple(ren.get(p, p) for p in self.axes[ta].parts)
            if a in parts:
                return ta, parts[0] == a
        return None, False

    def producer(self, t):
        return self._prod.get(t)

    def consumers(self, t):
        return [o for o in self.ops if t in o.inputs]

    def numel(self, t):
        return math.prod(self.axes[a].size for a in self.tensors[t].axes)

    def nbytes(self, t):
        return self.numel(t) * self.tensors[t].esize

    def op_by_name(self, n):
        # a name index of self.ops, rebuilt when the list is replaced or grows (ops are never replaced in place);
        # the first op of a name, as a scan would find it
        index = self.__dict__.get("_op_index")
        if index is None or index[0] is not self.ops or index[1] != len(self.ops):
            names = {}
            for o in self.ops:
                names.setdefault(o.name, o)
            index = self._op_index = (self.ops, len(self.ops), names)
        try:
            return index[2][n]
        except KeyError:
            raise KeyError(n) from None

    def key(self):
        """Identify graph expressions and storage using stable slots for tensor references."""
        from autokernel.kernel.expr import to_json

        slots = {name: i for i, name in enumerate(self.tensors)}

        def port(name):
            if name in slots:
                return slots[name]
            # Adam's implicit state ports belong to the corresponding parameter.
            weight, _, field = name.rpartition(":")
            if weight in self.params:
                return slots[weight], field
            raise KeyError(name)

        def expressions(roots):
            dag = to_json(list(roots.values()))
            for leaf in dag["nodes"]:
                if leaf["k"] == "T":
                    leaf["name"] = port(leaf["name"])
            return tuple(port(t) for t in roots), dag

        body = [self.mesh.dims, tuple((t.axes, t.dtype, t.role) for t in self.tensors.values()),
                tuple(slots[t] for t in self.inputs), tuple(slots[t] for t in self.outputs), expressions(self.definitions)]
        for o in self.ops:
            if o.roots:
                views = o.spec.get("rename", {})
                storage = tuple((slots[t], views[t]) for t in o.outputs if views.get(t))
                semantics = expressions(o.roots), tuple(slots[t] for t in o.stats), storage
            else:                                    # indexed leaves retain their declared contract
                semantics = o.kind, o.contract_axes, o.spec
            body.append((o.phase, tuple(slots[t] for t in o.inputs), tuple(slots[t] for t in o.outputs), semantics))
        body.append(tuple(sorted((a.name, a.size, a.parts, tuple(sorted(a.flags)), a.sum_of) for a in self.axes.values())))
        if self.numerics_version:
            body.append(("numerics_version", self.numerics_version))
        return hashlib.sha1(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()[:12]


# ----------------------------------------------------------------------------------------------- projection
def _project_map(g: Graph, tname: str, tiling: Tiling, role: str = "in") -> Layout:
    """project the map (and accept_partial) of an op tiling onto one of its tensors"""
    op = g.op_by_name(tiling.op)
    mesh_units = g.mesh.names if tiling.level == "mesh" else tuple(u for u, _, _ in tiling.map)
    additive = ()
    if role == "in" and tiling.accept_partial:
        from autokernel.mesh.semantics import _tensor_sum_inputs
        additive = _tensor_sum_inputs(op)
    per = {}
    for u in mesh_units:
        a, d = tiling.axis_of(u)
        if a is None:
            st = R
        else:
            ta, leading = g.tensor_axis_containing(tname, a, op)
            tok = op.spec.get("token_axis")
            if ta is None and op.kind == "grouped_einsum" and a == op.spec.get("expert_axis") and tok is not None \
                    and g.tensor_axis_containing(tname, tok, op)[0] is not None:
                # expert-sharded grouped einsum: token tensors are routed to the expert's owner
                st = S(tok, ROUTED_D(op.spec.get("hist", "hist")))
            elif ta is not None:
                if (tiling.level == "mesh" and role == "out" and tname in op.roots
                        and a in op.contract_axes and a in op.out_contract(tname)):
                    raise Illegal(f"{op.name}: {tname} retains {a} but requires its full reduction")
                if not leading:
                    raise Illegal(f"{tname}: axis {a} is not the leading part of composite {ta}")
                parts = g.axes[ta].parts
                if parts and d.kind != "block":
                    raise Illegal(f"{tname}: composite axis {ta} only shards Block")
                # a routed tiling of the expert axis partitions the experts (the weights) in blocks; a routed
                # tiling of the token axis (an op working on routed pair rows in place) keeps the routed Dist
                if d.kind == "routed" and a == op.spec.get("expert_axis"):
                    st = S(parts[0] if parts else ta, BLOCK)
                else:
                    st = S(parts[0] if parts else ta, d)
            elif role == "out" and a in op.out_contract(tname):
                st = P(merge_label_of(g, op, tname, a), over=a)
            else:
                st = R
        if role == "in":
            for uu, tt in tiling.accept_partial:
                if uu != u:
                    continue
                # a deferred merge makes *every* operand of a linear add partial over u (the other operands
                # are embedded: owner contributes, others zero); a bilinear op defers one operand only
                if tt == tname or tname in additive:
                    if st.kind == "S" and tt == tname:
                        raise Illegal(f"{tname}: accept_partial on a mapped unit dim {u}")
                    st = P("sum")
        per[u] = st
    if role == "out":                                    # deferred merge: partial inputs make partial outputs
        for uu, tt in tiling.accept_partial:
            if per.get(uu, R).kind == "R":
                per[uu] = P("sum")
            elif per[uu].kind == "S":
                raise Illegal("accept_partial on a unit dim the op maps")
    return Layout(tname, tiling.level, tuple(sorted(per.items())))


def merge_label_of(g: Graph, op: Op, tname: str, axis: str) -> str:
    """merge kind of `tname` partial over contraction `axis`: derived from the op's expression (mesh/partial.py),
    the op's declared merge for ops that do not lower to an expression"""
    from autokernel.mesh.partial import merge_label
    return merge_label(g, op, tname, axis)


def visiting(g: Graph, op: Op, tiling: Tiling, x: str, D) -> list:
    """tensors of `op` whose blocks change from step to step of a serial loop over `x` along mesh dims D: they carry
    x and no axis the map cuts along D (so on D each unit would need all of x)"""
    out = []
    for t in op.inputs + op.outputs:
        if g.tensors[t].dtype.startswith("int"):
            continue
        if g.tensor_axis_containing(t, x, op)[0] is None:
            continue
        cut = False
        for u in D:
            a, _ = tiling.axis_of(u)
            if a is not None and g.tensor_axis_containing(t, a, op)[0] is not None:
                cut = True
        if not cut:
            out.append(t)
    return out


def serial_leaf(g: Graph, op: Op, t: str, x: str) -> str:
    """the canonical (leading leaf) axis of tensor t that holds the op axis x"""
    ta, leading = g.tensor_axis_containing(t, x, op)
    if not leading:
        raise Illegal(f"{t}: serial axis {x} is not the leading part of {ta}")
    return g.leaf_axes(ta)[0]


_LAYOUTS = weakref.WeakKeyDictionary()       # graph -> {(tensor, tiling, role, step, merge_site): Layout | Illegal}


def layout_of(g: Graph, tname: str, tiling: Tiling, role: str = "in", step: int = 0, merge_site: str = None) -> Layout:
    """_layout_of memoized per graph (a fixed graph's projection: serial step programs ask for the same one per step)"""
    memo = _LAYOUTS.get(g)
    if memo is None:
        memo = _LAYOUTS[g] = {}
    key = (tname, tiling, role, step, merge_site)
    hit = memo.get(key)
    if hit is None:
        try:
            hit = _layout_of(g, tname, tiling, role, step, merge_site)
        except Illegal as e:
            hit = e
        memo[key] = hit
    if isinstance(hit, Illegal):
        raise type(hit)(*hit.args)
    return hit


def _layout_of(g: Graph, tname: str, tiling: Tiling, role: str = "in", step: int = 0, merge_site: str = None) -> Layout:
    """project an op tiling onto one of its tensors.  role: 'in' (required) | 'out' (produced).
    With a mesh-level serial loop (x, c, D, dist): a visiting input is required, at `step`, as the block rotated
    by step // c of x along D; a visiting output that is partial over a mapped contraction (rule 3, steps.py)
    ends as the base partial (merge_site collective), complete at its block owner (owner_acc, rot 0) or at the
    unit that folded it last (carry, rot gsize(D) - 1).  Every other tensor gets the map's projection."""
    lay = _project_map(g, tname, tiling, role)
    ser = tiling.mesh_serial
    if ser is None:
        return lay
    op = g.op_by_name(tiling.op)
    x, c, D, dist = ser
    if tname not in visiting(g, op, tiling, x, D):
        return lay
    leaf = serial_leaf(g, op, tname, x)
    f = g.mesh.gsize(D)
    if role == "in":
        for u in D:
            lay = lay.with_state(u, S(leaf, dist.rotated((step // c) % f)))
        return lay
    if not any(lay.state(u).kind == "P" for u in D) or merge_site in (None, "collective"):
        return lay
    rot = 0 if merge_site == "owner_acc" else f - 1
    for u in D:
        lay = lay.with_state(u, S(leaf, dist.rotated(rot)))
    return lay


def check_tiling(g: Graph, tiling: Tiling):
    """legality of one tiling on its own (mapping, divisibility and Dist rules, and the deferred-merge rule)"""
    op = g.op_by_name(tiling.op)
    seen_u = set()
    routed_token, routed_slot = None, None
    for u, a, d in tiling.map:
        if u in seen_u:
            raise Illegal(f"unit dim {u} mapped twice")
        seen_u.add(u)
        if a not in op.iter_axes:
            raise Illegal(f"{op.name}: {a} not an iteration axis")
        if "shard_axes" in op.spec and a not in op.spec["shard_axes"]:
            raise Illegal(f"{op.name}: {a} is not a declared shard axis")
        if op.kind == "scatter" and a == g.tensors[op.inputs[0]].axes[op.spec["dim"]]:
            if d.kind != "block" or op.spec.get("fn") != "index_copy" or not (op.spec.get("inplace") and op.spec.get("point")):
                raise Illegal(f"{op.name}: indexed sharding requires a Block-sharded in-place point index_copy")
        ax = g.axes[a]
        if ax.has(INNER) and tiling.level == "mesh":
            raise Illegal(f"{a} is inner")
        f = g.mesh.size(u) if tiling.level == "mesh" else None
        if f is not None and d.kind != "routed" and ax.size % f:
            raise Illegal(f"{a} ({ax.size}) not divisible by {f}")
        if d.kind == "zigzag" and not ax.has(CAUSAL):
            raise Illegal(f"zigzag on non-causal axis {a}")
        if d.kind == "routed":
            from autokernel.mesh.shapes import _routed_pair_rows, routing_meta

            routing = routing_meta(g)
            if routing is not None and a == routing[0]:
                if not _routed_pair_rows(g, op):
                    raise Illegal(f"{op.name}: routed token rows must be independent token/slot pairs")
                routed_token, routed_slot = routing[:2]
            elif not ax.has(ROUTED):
                raise Illegal(f"routed on non-routed axis {a}")
        if d.kind == "cyclic" and g.axes[a].parts:
            raise Illegal("cyclic on a composite axis")
    if tiling.level == "mesh":
        by_axis = {}
        for u, a, d in tiling.map:
            by_axis.setdefault(a, []).append((u, d))
            if d.rot:
                raise Illegal("a tiling never maps a rotated Dist (rotations are step views)")
        if routed_slot in by_axis:
            raise Illegal(f"{op.name}: routed pair rows already contain their slots")
        for a, ents in by_axis.items():
            if len({(d.kind, d.arg) for _, d in ents}) != 1:
                raise Illegal(f"{a}: one Dist across the mesh dims it occupies")
            if a != routed_token and g.axes[a].size % math.prod(g.mesh.size(u) for u, _ in ents):
                raise Illegal(f"{a} ({g.axes[a].size}) not divisible by the product of its mesh dims")
            if ents[0][1].kind == "zigzag" and g.axes[a].size % (2 * math.prod(g.mesh.size(u) for u, _ in ents)):
                raise Illegal(f"zigzag {a} needs 2 x units pieces")
        if len(tiling.serial) > 1:
            raise Unsupported("not implemented: more than one mesh-level serial loop per op")
        if tiling.serial:
            x, c, D, dist = tiling.serial[0]
            if not op.roots:
                raise Illegal(f"{op.name}: no expression for a serial loop")
            if x not in op.iter_axes or g.axes[x].has(INNER) or g.axes[x].parts:
                raise Illegal(f"serial axis {x}")
            if not D or tuple(D) != g.mesh.ordered(D) or len(set(D)) != len(D):
                raise Illegal("serial dims: a non-empty set in mesh order")
            if any(a == x for _, a, _ in tiling.map):
                raise Unsupported(f"not implemented: the serial axis {x} also mapped")
            if dist.kind not in ("block", "zigzag") or dist.rot:
                raise Illegal(f"serial Dist {dist}")
            if dist.kind == "zigzag" and not g.axes[x].has(CAUSAL):
                raise Illegal(f"zigzag on non-causal axis {x}")
            f = g.mesh.gsize(D)
            if c < 1 or g.axes[x].size % (f * c) or (dist.kind == "zigzag" and g.axes[x].size % (2 * f)):
                raise Illegal(f"{x} ({g.axes[x].size}) not divisible into {f} x {c} steps")
            if tiling.accept_partial:
                raise Unsupported("not implemented: a serial op deferring merges")
            if not visiting(g, op, tiling, x, D):
                raise Illegal("no tensor changes from step to step: the serial loop is a no-op")
    if tiling.level == "mesh":
        # every operand must have a layout: an axis cut on a mesh dim must be a whole tensor axis or the leading
        # part of a composite one (GQA: mapping the group axis r of h = (g r) leaves h unprojectable)
        for t in op.inputs:
            _project_map(g, t, tiling, "in")
        for t in op.outputs:
            _project_map(g, t, tiling, "out")
    for u, t in tiling.accept_partial:
        from autokernel.mesh.semantics import accepts_sum_partial
        if not accepts_sum_partial(g, op, t):
            raise Illegal(f"{op.name}: cannot defer a sum through {t}'s rounding boundary")
        if t not in op.linear_in:
            raise Illegal(f"{op.name} is not linear in {t}: cannot defer its merge")
        if tiling.axis_of(u)[0] is not None:
            raise Illegal(f"accept_partial on mapped unit dim {u}")
        others = [x for x in op.inputs if x != t]
        for x in others:
            if (u, x) in tiling.accept_partial:
                from autokernel.mesh.semantics import _tensor_sum_inputs
                if not _tensor_sum_inputs(op):
                    raise Illegal("two partial operands only in a linear add")
    return True


def bytes_local(g: Graph, lay: Layout) -> int:
    """bytes one unit holds under `lay` (Repl and Partial hold the full tensor; routed rows at their expected count)"""
    from autokernel.mesh.shapes import tile_bytes
    return tile_bytes(g, lay, expected=True)


def alloc_bytes(g: Graph, lay: Layout) -> int:
    """Physical allocation bytes, including routed capacity rather than expected token counts."""
    from autokernel.mesh.shapes import tile_shape
    return math.prod(tile_shape(g, lay)) * g.tensors[lay.tensor].esize


def replicated(g: Graph, tname: str, level="mesh") -> Layout:
    return Layout(tname, level, tuple((u, R) for u in g.mesh.names))


def sharded(g: Graph, tname: str, u: str, axis: str, dist=BLOCK, level="mesh") -> Layout:
    """Block/zigzag shard of one tensor axis along unit dim u (composite axes name their leading part)"""
    parts = g.axes[axis].parts
    per = {uu: R for uu in g.mesh.names}
    per[u] = S(parts[0] if parts else axis, dist)
    return Layout(tname, level, tuple(sorted(per.items())))


def local_size(g: Graph, op: Op, tiling: Tiling, axis: str) -> int:
    """Local axis extent, with token/slot pairs flattened into the routed row capacity (mesh/shapes.axis_extent)."""
    from autokernel.mesh.shapes import axis_extent
    return axis_extent(g, op, tiling, axis)
