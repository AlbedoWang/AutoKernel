"""PyTorch front end: a module's torch.export trace (ATen) as the search's named-axis Graph (mesh/ir.py).

Every dimension of a traced tensor is a sequence of leaf axes.  The ops constrain them -- the two sides of a contraction,
aligned broadcast operands, a normalization's gain -- and the constraints unify leaves (union-find); a reshape regroups
the leaves of its input (a split refines a leaf into its row-major parts, a merge makes a product axis, mesh/ir
Axis.parts).  Views are therefore not ops: view / reshape / flatten / permute / transpose / (un)squeeze / expand /
contiguous / casts only relabel, and a consumer reads its producer's tensor through the leaves.  Two kinds of axis must
be one leaf: an attention's query, key and head axes, and a row reduction's axis.  A view that splits or merges such an
axis is materialized instead (the `view` local function, runtime/local_map.py, whose output dimensions are fresh axes):
the trace is repeated with those views cut.

The ATen ops and what they become:
  linear, mm, bmm, matmul, addmm         einsum (+ an elementwise add of the bias)
  conv2d with stride = kernel, no pad    einsum over the refined spatial leaves (a patchify)
  layer_norm, native_layer_norm          rowwise layernorm;  rms_norm: rowwise rmsnorm, or its primitives if eps differs
  scaled_dot_product_attention           attention (a self-attention's keys renamed to a fresh key axis; K / V heads an
                                         expand repeated: GQA)
  embedding                              rowwise embed with the vocabulary ids input vid (as workloads/head_tail.py)
  sum / mean / amax over one dimension   rowwise sum / max (+ scale);  softmax: its rowwise and elementwise primitives
  add, sub, mul, div, neg, pow 2 / +-0.5 elementwise (a scalar operand: scale / addc) and the pointwise unary functions
  exp, log, sqrt, rsqrt, sigmoid, tanh,
  relu, gelu, silu, erf, cos, sin
  softplus (threshold >= 20)             (relu(y) + log(1 + exp(-|y|))) / beta, y = beta x (pointwise primitives)
  repeat_interleave(x, r, dim)           a broadcast leaf of size r after the dimension's leaves (an expand: no copy)
  cat of distinct one-axis dimensions    elementwise concat over a direct-sum axis (an input one wide: a point component)
  slice (step 1) of one axis             a Restrict (kernel/expr) of the axis at its start over a fresh part axis of the
                                         slice's length (one position: a point read); a slice of the whole axis relabels
  slice o::s (every s-th position)       the axis refined into (size / s, s), the inner part read at o (a point read)
  unbind / select of an activation axis  point reads of the axis
  select of a size-1 dimension           relabels
  conv1d: depthwise, stride 1, no pad    per tap, the input's window (a Restrict) times the weight's column (a point read)
  chunk / split / unbind of a linear's   the linear split into one per piece, each with its rows of the weight (and bias)
  output features (leading part)
  split_with_sizes, uneven, of one axis  pieces on their own axes, pushed back through elementwise ops, windows and concats
                                         to linears (weight rows) and inputs / parameters (their rows): separate tensors
  copy_ of a whole tensor (in place)     the values are SSA: the tensor's traced views are rebound to the written value
  new_empty / empty_like, then copy_     the concat of the written values, once the slices cover one dimension of it;
  into slices                            writes of every s-th position from offsets 0 .. s-1: their interleave (a concat
                                         of point components over an s-wide axis, merged into the dimension by a view)
  zeros_like                             a constant parameter of zeros
  factory ops, ops of constants only     evaluated here; a constant tensor enters as a parameter with its value
Others raise Unsupported naming the op.

trace() returns the Graph with g.meta['torch']: where every input / parameter tensor comes from (an argument index, or a
state-dict entry and the rows a split weight takes), the constants' values and the outputs (per module output, its
tensor, or its pieces and the rows (dimension, start, end) each holds when an uneven split cut its axis); reference()
evaluates the graph op by op against the module."""
from __future__ import annotations

import math
import operator
import re
from dataclasses import dataclass, field
from itertools import accumulate

import torch
from torch.export.graph_signature import OutputKind
from torch.multiprocessing.reductions import StorageWeakRef

from autokernel.mesh.ir import CAUSAL, INNER, Graph, Mesh, Unsupported

_EPS = 1e-6          # mesh/semantics.EPS: the rmsnorm leaf's epsilon
_VIEWS = {"view", "reshape", "_unsafe_view", "flatten", "unflatten"}
_SHAPES = {"squeeze", "unsqueeze"}
_IDENTITY = {"contiguous", "clone", "alias", "detach", "lift_fresh_copy", "dropout", "_assert_tensor_metadata"}
_CASTS = {"_to_copy", "to", "type_as"}
_UNARY = {"exp", "log", "sqrt", "rsqrt", "sigmoid", "tanh", "relu", "erf", "cos", "sin", "silu", "neg"}
_FACTORY = {"arange", "zeros", "ones", "full", "empty", "scalar_tensor", "triu_indices", "tril_indices"}


@torch.library.custom_op("autokernel::stream", mutates_args=())
def stream(x: torch.Tensor, sides: list[torch.Tensor]) -> torch.Tensor:
    """the boundary of a model's repeated layers (Stream): x the residual stream entering them, sides the other tensors
    each layer reads (DiT's conditioning)"""
    return x.clone()


@stream.register_fake
def _(x, sides):
    return torch.empty_like(x)


class Stream(torch.nn.Module):
    """stands for a model's list of repeated layers when its ends are traced (trace part='head' | 'tail'): the call a
    layer receives -- the stream first, then its other tensor arguments"""
    def forward(self, x, *args, **kwargs):
        # (an argument may be a tuple of tensors: a DiT block's rotary tables)
        sides = [a for a in torch.utils._pytree.tree_leaves((args, kwargs)) if isinstance(a, torch.Tensor)]
        return torch.ops.autokernel.stream(x, sides)


class _Leaf:
    """one axis class: union-find over unified leaves; a refined leaf stands for its parts (row-major); comps: a
    direct-sum axis's components (a cat's output, a chunk of an activation: mesh/ir Axis.sum_of)"""
    __slots__ = ("size", "hint", "rank", "up", "parts", "flags", "serial", "comps")
    _n = 0

    def __init__(self, size, hint, rank=1):
        self.size, self.hint, self.rank, self.up, self.parts, self.flags = size, hint, rank, None, None, set()
        self.comps = None
        _Leaf._n += 1
        self.serial = _Leaf._n


def _find(x):
    while x.up is not None:
        if x.up.up is not None:
            x.up = x.up.up
        x = x.up
    return x


def _expand(leaves):
    out = []
    for x in leaves:
        x = _find(x)
        out += _expand(x.parts) if x.parts else [x]
    return out


def _refine(x, sizes):
    x = _find(x)
    if x.parts or x.comps or math.prod(sizes) != x.size:
        raise Unsupported(f"cannot refine axis {x.hint} ({x.size}) into {sizes}")
    x.parts = tuple(_Leaf(s, f"{x.hint}{i}", x.rank) for i, s in enumerate(sizes))
    for p in x.parts:
        p.flags |= x.flags
    return x.parts


def _union(a, b):
    a, b = _find(a), _find(b)
    if a is b:
        return
    if a.parts or b.parts:
        _unify([a], [b])
        return
    if a.size != b.size:
        raise Unsupported(f"axes {a.hint} ({a.size}) and {b.hint} ({b.size}) unified with different sizes")
    keep, drop = (a, b) if (a.rank, -a.serial) >= (b.rank, -b.serial) else (b, a)
    keep.flags |= drop.flags
    drop.up = keep
    # direct sums: the same components, in order (a rotation's cat over a chunk's components)
    if drop.comps and keep.comps:
        if [c.size for c in drop.comps] != [c.size for c in keep.comps]:
            raise Unsupported(f"axis {keep.hint}: two direct-sum decompositions with different components")
        for c, d in zip(drop.comps, keep.comps):
            _union(c, d)
    elif drop.comps:
        keep.comps = drop.comps


def _unify(xs, ys):
    """two leaf sequences of equal total size: refined to a common factorization, then unified pairwise (a size-1
    dimension, None, has no leaves)"""
    xs, ys = _expand(xs or ()), _expand(ys or ())
    if math.prod(x.size for x in xs) != math.prod(y.size for y in ys):
        raise Unsupported("unified dimensions of different sizes")
    while xs and ys:
        x, y = _find(xs.pop(0)), _find(ys.pop(0))
        if x.size == y.size:
            _union(x, y)
        elif x.size % y.size == 0:
            head, rest = _refine(x, (y.size, x.size // y.size))
            _union(head, y)
            xs.insert(0, rest)
        elif y.size % x.size == 0:
            head, rest = _refine(y, (x.size, y.size // x.size))
            _union(x, head)
            ys.insert(0, rest)
        else:
            raise Unsupported(f"axes {x.hint} ({x.size}) and {y.hint} ({y.size}) have no common factorization")


class _Dim:
    """a dimension of several leaves named as one (product) axis at emission (a norm's reduce axis over a merged
    dimension)"""
    __slots__ = ("leaves",)

    def __init__(self, leaves):
        self.leaves = tuple(leaves)


@dataclass
class _Window:
    """the expression of a window op: tensor's axis `axis` read at offset + i for i along `part` (kernel/expr Restrict:
    any sub-range of the axis, not only a component of a direct sum; part None: the point read of index offset), built
    at emission"""
    tensor: str
    axis: _Leaf
    part: _Leaf
    offset: int


@dataclass
class _V:
    """a traced tensor: the graph tensor holding it (None for a constant: `const` is its value), its dimensions (each
    a tuple of leaves, None for size 1), and `bcast`: the leaves an expand added (read, not stored)"""
    tensor: str | None
    dims: list
    dtype: str
    const: torch.Tensor | None = None
    bcast: frozenset = frozenset()


@dataclass
class _PositionLE:
    """A broadcast comparison of key coordinates to query coordinates."""
    key: _V
    query: _V


@dataclass
class _Empty:
    """an uninitialized tensor (new_empty): it has no value until in-place writes into slices of one of its dimensions
    cover that dimension, when it is their concatenation"""
    writes: dict = field(default_factory=dict)       # (dimension, start, end) -> the value written there


@dataclass
class _Hole:
    """a step-1 slice of an uninitialized tensor: where one write goes"""
    base: torch.fx.Node
    place: tuple


@dataclass
class _Unsummed:
    """the gradient of an attention operand read along broadcast leaves (GQA's repeated K / V heads), which the trace
    holds per broadcast position: `value`'s tensor is its sum over value.bcast, and that sum is all the trace may take
    of it"""
    value: _V


@dataclass
class _Padded:
    """zero-extended slices of one dimension (slice_backward): (dimension, start, end) -> the value there, zero
    elsewhere; it has a value once sums of such slices cover the dimension (their concatenation)"""
    places: dict


@dataclass
class _Rec:
    """an op to emit; leaves in it resolve to axis names at emission"""
    name: str
    kind: str
    ins: list
    outs: list
    contract: list = field(default_factory=list)
    spec: dict = field(default_factory=dict)
    phase: str = "fwd"


def _sanitize(s):
    s = re.sub(r"[^0-9A-Za-z_]", "_", s)
    return s if s[:1].isalpha() else "t_" + s


def _is_int(t):
    return t.dtype in (torch.int64, torch.int32, torch.int16, torch.uint8, torch.bool)


class _Cut(Exception):
    """an axis that must be one leaf is several: the trace stops, and is repeated with the views that made it cut"""


class _Tracer:
    def __init__(self, ep, names, act_dtype, cuts, preserve_float_casts=False):
        self.ep, self.names, self.act_dtype, self.cuts = ep, names or {}, act_dtype, cuts
        self.preserve_float_casts = preserve_float_casts
        self.vals = {}
        self.tensors = {}           # graph tensor -> dict(dims, dtype, role)
        self.recs, self.prod = [], {}
        self.linear = {}            # graph tensor -> (x, weight, bias, output-feature dimension) of a linear's output
        self.ew = {}                # graph tensor -> (fn, operand values, spec) of an elementwise op's output
        self.split_sides = {}       # head part: side index -> pieces the layers read it in (build_graph)
        self.sources = {}           # input / parameter tensor -> ("input", argument index) | ("param", name, rows) | ...
        self.lead = {}              # input / parameter tensor -> index of its first dimension of size > 1
        self.src_dims = {}          # input / parameter tensor -> the source's index of each of its stored dimensions
        self.remake = {}            # window / concat output -> (its op re-emitted on given operands, its operands)
        self.cut = {}               # (leaf, sizes) -> the leaves of its pieces (split_sizes)
        self.pieces = {}            # (tensor, leaf, sizes) -> the tensors of its pieces (pieces_of)
        self.consts = {}            # constant parameter tensor -> value
        self.view_touch = {}        # view node -> leaves it split or merged
        self.atomic = []            # dimensions that must be one leaf
        self.flags = []             # (leaf, flag) applied at emission
        self.int_range = {}         # integer input -> the exclusive bound of its values (the rows it indexes)
        self.index_reads = {}
        self.mutations = {}
        self.outputs = []
        self.marker = None          # (stream value, side values, ops before it) at the Stream of a traced model's ends
        self.pos = {}               # fx node -> its position in the program
        self.input_dtypes = {}      # argument index -> dtype of a floating input other than act_dtype (an fp32 state)
        self.phase = "fwd"          # of the node being walked (a joint graph: bwd for what its loss does not read)
        self.flat = False           # a joint graph: an op's output is stored one axis per leaf of its view (out)
        self.grads = []             # a joint graph: (output index, parameter tensor) of every parameter's gradient
        self.varlen = {}            # packed-document attention output -> its (Q, K, V) views (op_varlen_attn)
        self.n = 0

    # ---------------------------------------------------------------------------------------------- values
    def fresh(self, dims, dtype, role="act", base="t"):
        self.n += 1
        name = _sanitize(f"{base}{self.n}" if role == "act" else base)
        while name in self.tensors:
            name += "_"
        self.tensors[name] = dict(dims=[d for d in dims if d is not None], dtype=dtype, role=role)
        return name

    def new_dims(self, shape, hint, rank=1, given=None):
        dims = []
        for i, s in enumerate(shape):
            if s == 1:
                dims.append(None)
                continue
            named = given and i < len(given) and given[i]
            dims.append((_Leaf(int(s), given[i] if named else f"{hint}{i}", 3 if named else rank),))
        return dims

    def stored(self, v):
        """v's dimensions as stored: the leaves an expand added dropped"""
        out = []
        for d in v.dims:
            kept = tuple(x for x in d if x not in v.bcast) if d is not None else ()
            if kept:
                out.append(kept)
        return out

    def tensor_of(self, v, base="const"):
        """the graph tensor of a value; a constant becomes a parameter holding its value"""
        if v.tensor is None:
            v.tensor = self.fresh(v.dims, self.constant_dtype(v.const), "param",
                                  base=f"{base}{len(self.consts)}")
            self.consts[v.tensor] = v.const
        return v.tensor

    def constant_dtype(self, value):
        if _is_int(value):
            return self.storage_dtype(value)
        if self.preserve_float_casts and value.dtype == torch.float32:
            return "fp32"
        return self.act_dtype

    def out(self, dims, dtype, base, bcast=frozenset()):
        """an op's output.  A joint graph flattens the batch dimensions around every matrix product (matmul's
        decomposition: view, mm, view), and a product axis is sharded only by its leading part: there the output is
        stored one axis per leaf of its view (the same storage), so each stays an axis of its own"""
        v = _V(None, dims, dtype, bcast=bcast)
        stored = self.stored(v)
        v.tensor = self.fresh([(x,) for d in stored for x in d] if self.flat else stored, dtype, base=base)
        return v

    def rec(self, kind, ins, outs, contract=(), **spec):
        r = _Rec(f"{kind}{len(self.recs)}", kind, list(ins), list(outs), list(contract), spec, self.phase)
        self.recs.append(r)
        for o in outs:
            self.prod[o] = r
        return r

    # ---------------------------------------------------------------------------------------------- the walk
    def run(self):
        sig = self.ep.graph_signature
        params = {**sig.inputs_to_parameters, **sig.inputs_to_buffers}
        user = list(sig.user_inputs)
        self.pos = {n: i for i, n in enumerate(self.ep.graph.nodes)}
        forward = self.forward_nodes()
        self.flat = forward is not None
        for n in self.ep.graph.nodes:
            if forward is not None:
                self.phase = "fwd" if n in forward else "bwd"
            if n.op == "placeholder":
                self.placeholder(n, params, user)
            elif n.op == "call_function":
                self.call(n)
            elif n.op == "output":
                self.outputs = [self.output_pieces(n, self.vals[a]) if isinstance(a, torch.fx.Node) else a
                                for a in n.args[0]]
                if any(isinstance(value, _PositionLE) for value in self.outputs):
                    raise Unsupported("exporting a position predicate as a dense tensor")
                self.gradients(params)

    def forward_nodes(self):
        """a joint graph's forward: the nodes its loss output is computed from (None: not a joint graph)"""
        loss = {s.arg.name for s in self.ep.graph_signature.output_specs if s.kind == OutputKind.LOSS_OUTPUT}
        if not loss:
            return None
        seen, need = set(), [n for n in self.ep.graph.nodes if n.name in loss]
        while need:
            n = need.pop()
            if n not in seen:
                seen.add(n)
                need += n.all_input_nodes
        return seen

    def gradients(self, params):
        """a joint graph's gradient outputs: each has its parameter's axes, and is stored as the parameter is when it
        holds the same leaves in the same order (the product of a flattened view: the same storage)"""
        at = {params[n.name]: self.vals[n] for n in self.ep.graph.nodes if n.op == "placeholder" and n.name in params}
        for i, (spec, v) in enumerate(zip(self.ep.graph_signature.output_specs, self.outputs)):
            if spec.kind != OutputKind.GRADIENT_TO_PARAMETER:
                continue
            w = at[spec.target]
            for a, b in zip(v.dims, w.dims):
                if a is not None:
                    _unify(a, b)
            own, stored = self.tensors[v.tensor]["dims"], self.stored(v)
            if _expand([x for d in own for x in d]) == _expand([x for d in stored for x in d]):
                self.tensors[v.tensor]["dims"] = stored
            self.grads.append((i, w.tensor))

    def output_pieces(self, n, v):
        """a module output: v, or -- when the trace cut one of its axes into pieces (split_sizes: GatedDeltaNet's new
        conv state across q / k / v channels) -- [(piece, (its dimension in the output, start, end))], so the uncut
        producers are not computed for it (a traced model's ends keep their outputs whole)"""
        if self.marker is not None or not isinstance(v, _V):
            return v
        for dim, d in enumerate(v.dims):
            x = _find(_expand(d)[0]) if d is not None and len(_expand(d)) == 1 else None
            sizes = next((s for (y, s) in self.cut if y is x), None)
            if sizes is not None:
                starts = [sum(sizes[:i]) for i in range(len(sizes))]
                return [(self.piece(n, v, x, sizes, i), (dim, a, a + s)) for i, (a, s) in enumerate(zip(starts, sizes))]
        return v

    def placeholder(self, n, params, user):
        val = n.meta.get("val")
        if not isinstance(val, torch.Tensor):
            self.vals[n] = val
            return
        lifted = self.ep.graph_signature.inputs_to_lifted_tensor_constants
        target = lifted.get(n.name) or params.get(n.name)
        value = self.ep.constants.get(target) if target is not None else None
        if value is None and n.name in params:
            value = self.ep.state_dict.get(target)
        if n.name in lifted or (n.name in params and _is_int(val)):
            # a constant of the program (a tensor built in forward, an index buffer): its value enters as a constant
            if value is None or value.is_meta:
                raise Unsupported(f"{n.name}: an integer buffer without a value (trace the module with it on the CPU)")
            self.vals[n] = _V(None, self.new_dims(value.shape, "k"), self.constant_dtype(value),
                              const=value.detach().cpu())
            return
        if n.name in params:
            target = params[n.name]
            name = _sanitize(target)
            dims = self.new_dims(val.shape, "_".join(target.split(".")[-2:]), rank=2)
            dtype = self.storage_dtype(val)
            self.tensors[name] = dict(dims=[d for d in dims if d is not None], dtype=dtype, role="param")
            self.sources[name] = ("param", target, None)
            self.lead[name] = next((i for i, d in enumerate(dims) if d is not None), 0)
        else:
            i = user.index(n.name)
            name = _sanitize(n.name)
            dims = self.new_dims(val.shape, name, given=self.names.get(i, self.names.get(n.name)))
            dtype = self.input_dtypes.get(i, self.storage_dtype(val))
            self.tensors[name] = dict(dims=[d for d in dims if d is not None], dtype=dtype, role="input")
            self.sources[name] = ("input", i, None)
            self.lead[name] = next((j for j, d in enumerate(dims) if d is not None), 0)
        self.src_dims[name] = [j for j, d in enumerate(dims) if d is not None]
        self.vals[n] = _V(name, dims, self.tensors[name]["dtype"])

    def storage_dtype(self, val):
        if _is_int(val):
            if self.preserve_float_casts and val.dtype == torch.int64:
                return "int64"
            return "int32"
        if self.preserve_float_casts:
            return {torch.float32: "fp32", torch.bfloat16: "bf16", torch.float16: "fp16"}.get(val.dtype, self.act_dtype)
        return self.act_dtype

    def arg(self, a):
        if isinstance(a, torch.fx.Node):
            return self.vals[a]
        if isinstance(a, (list, tuple)):
            return type(a)(self.arg(x) for x in a)
        return a

    def call(self, n):
        t = n.target
        if t is operator.getitem:
            self.vals[n] = self.arg(n.args[0])[n.args[1]]
            return
        name = t._overloadpacket.__name__ if hasattr(t, "_overloadpacket") else getattr(t, "__name__", str(t))
        args, kwargs = self.arg(n.args), {k: self.arg(v) for k, v in n.kwargs.items()}
        flat = [x for a in (*args, *kwargs.values()) for x in (a if isinstance(a, (list, tuple)) else [a])]
        if any(isinstance(v, _PositionLE) for v in flat) and name not in {
            "expand", "expand_as", "scaled_dot_product_attention", "where", "_scaled_dot_product_flash_attention_for_cpu",
            "_scaled_dot_product_flash_attention_for_cpu_backward",
        }:
            self.vals[n] = self.same_predicate(n, name, flat)
            return
        if any(isinstance(v, (_Empty, _Hole)) for v in flat) and name not in {"slice", "copy_", "fill"}:
            raise Unsupported(f"{n.name}: applying {t} to an uninitialized tensor")
        if any(isinstance(v, _Unsummed) for v in flat) and name not in _VIEWS | {"sum"}:
            raise Unsupported(f"{n.name}: applying {t} to a broadcast operand's gradient before its sum")
        if any(isinstance(v, _Padded) for v in flat) and name != "add":
            raise Unsupported(f"{n.name}: applying {t} to a zero-extended slice")
        values = [x for x in flat if isinstance(x, _V)]
        if t == torch.ops.aten.le.Tensor:
            k, q = args
            if (all(isinstance(v, _V) and v.dtype in ("int32", "int64") for v in (k, q))
                    and len(k.dims) >= 2 and len(q.dims) >= 2 and k.dims[-2] is None and q.dims[-1] is None
                    and all(d is None for d in (*k.dims[:-2], *q.dims[:-2]))):
                self.vals[n] = _PositionLE(k, q)
                return
        if name in _FACTORY or (values and all(x.const is not None for x in values)
                                and not any(isinstance(x, _PositionLE) for x in flat)):
            self.vals[n] = self.fold(n)
            return
        if name in _VIEWS:
            handler = self.op_view
        elif name in _SHAPES:
            handler = self.op_shape
        elif name in _IDENTITY:
            handler = self.op_identity
        elif name in _CASTS:
            handler = self.op_cast
        elif name in _UNARY:
            handler = self.op_unary
        else:
            handler = getattr(self, "op_" + name.lstrip("_"), None)
        if handler is None:
            raise Unsupported(f"ATen op {t} has no lowering to the named-axis IR")
        self.vals[n] = handler(n, args, kwargs)

    def same_predicate(self, n, name, operands):
        """the position predicate an op leaves unchanged: an assertion on it, a cast of it to bool, or its conjunction
        with constants true everywhere (p & True = p) that broadcast it over no new query or key coordinates"""
        preds = [v for v in operands if isinstance(v, _PositionLE)]
        others = [v for v in operands if isinstance(v, _V)]
        val = n.meta.get("val")
        if len(preds) == 1 and (name in _IDENTITY or (name in _CASTS and val.dtype == torch.bool)):
            return preds[0]
        if (len(preds) == 1 and name in ("__and__", "bitwise_and", "logical_and")
                and all(v.const is not None and v.const.dtype == torch.bool and bool(v.const.all()) for v in others)
                and len(preds) + len(others) == len(n.args)):
            arg, = (a for a in n.args if isinstance(self.vals.get(a), _PositionLE))
            if val.shape[-2:] == arg.meta["val"].shape[-2:]:
                return preds[0]
        raise Unsupported(f"{n.name}: applying {n.target} to a position predicate")

    def fold(self, n):
        """an op of constants only, evaluated: its result is a constant value"""
        def real(a):
            if isinstance(a, torch.fx.Node):
                v = self.vals[a]
                return v.const if isinstance(v, _V) else v
            if isinstance(a, (list, tuple)):
                return type(a)(real(x) for x in a)
            return a
        kwargs = {k: real(v) for k, v in n.kwargs.items()}
        if "device" in kwargs:
            kwargs["device"] = "cpu"
        res = n.target(*real(n.args), **kwargs)
        if res is None:                                  # (an assertion on a constant)
            return None
        if isinstance(res, (list, tuple)):
            return type(res)(_V(None, self.new_dims(r.shape, "k"), self.constant_dtype(r), const=r)
                             for r in res)
        return _V(None, self.new_dims(res.shape, "k"), self.constant_dtype(res), const=res)

    # ---------------------------------------------------------------------------------------------- views
    def op_identity(self, n, args, kwargs):
        return args[0]

    def op_cast(self, n, args, kwargs):
        """casts relabel: floating activations are act_dtype (as the built-in workloads: a normalization's fp32 upcast is
        the leaf's own internal precision) unless an input is declared fp32 (trace input_dtypes) -- a cast to float32
        keeps the operand's precision, a cast to a 16-bit float is act_dtype (of an fp32 operand: a copy, its rounding);
        an integer tensor read as floating is an act_dtype operand"""
        v, val = args[0], n.meta["val"]
        if _is_int(val):
            if self.preserve_float_casts and v.dtype == "int64":
                if val.dtype != torch.int64:
                    raise Unsupported(f"{n.name}: integer cast from int64 to {val.dtype}")
                return v
            return _V(v.tensor, v.dims, "int32", v.const, v.bcast)
        if self.preserve_float_casts and val.dtype in (torch.float32, torch.bfloat16, torch.float16):
            dtype = self.storage_dtype(val)
            if v.dtype == dtype:
                return v
            return self.elementwise(n, "copy", [v], dtype=dtype)
        if val.dtype in (torch.bfloat16, torch.float16) and v.dtype == "fp32":
            y = self.out(v.dims, self.act_dtype, "cast", v.bcast)
            self.rec("elementwise", [self.tensor_of(v)], [y.tensor], fn="copy")
            return y
        low = val.dtype in (torch.bfloat16, torch.float16) or v.dtype == "int32"
        return _V(v.tensor, v.dims, self.act_dtype if low else v.dtype, v.const, v.bcast)

    def wide(self, vals, dtype):
        """an op's output dtype: fp32 when one of its non-constant operands is fp32 (a declared fp32 input or what it
        reaches), else `dtype`"""
        return "fp32" if any(isinstance(v, _V) and v.dtype == "fp32"
                             and (v.const is None or self.preserve_float_casts) for v in vals) else dtype

    def op_shape(self, n, args, kwargs):
        """squeeze / unsqueeze: the same dimensions with size-1 dimensions where the output shape has them"""
        v = args[0]
        real = [d for d in v.dims if d is not None]
        shape = n.meta["val"].shape
        if sum(s != 1 for s in shape) != len(real):
            raise Unsupported(f"{n.name}: {n.target} has an inconsistent input view for output shape {tuple(shape)}")
        dims = [None if s == 1 else real.pop(0) for s in shape]
        return _V(v.tensor, dims, v.dtype, v.const, v.bcast)

    def op_view(self, n, args, kwargs):
        v = args[0]
        shape = [int(s) for s in n.meta["val"].shape]
        if isinstance(v, _Unsummed):
            return _Unsummed(self.regroup(n.name, v.value, shape))
        if n.name in self.cuts:
            return self.materialize(n, v, shape)
        return self.regroup(n.name, v, shape)

    def regroup(self, key, v, shape):
        """v's leaves regrouped into `shape` (row-major): a dimension split refines a leaf, merged ones make a product"""
        leaves = _expand([x for d in v.dims if d is not None for x in d])
        dims, touched = [], set()
        for s in shape:
            if s == 1:
                dims.append(None)
                continue
            take, size = [], 1
            while size < s:
                x = _find(leaves.pop(0))
                if size * x.size > s:
                    need = s // size
                    if s % size or x.size % need:
                        raise Unsupported(f"{key}: reshape to {shape} does not regroup its axes")
                    touched.add(x)
                    head, rest = _refine(x, (need, x.size // need))
                    leaves.insert(0, rest)
                    x = head
                take.append(x)
                size *= x.size
            if len(take) > 1:
                touched.update(take)
            dims.append(tuple(take))
        self.view_touch[key] = touched
        bcast = v.bcast | {x for d in dims if d for x in d if any(_find(x) is _find(b) for b in v.bcast)}
        return _V(v.tensor, dims, v.dtype, v.const, frozenset(bcast))

    def materialize(self, n, v, shape):
        """a cut view: the `view` local function from the stored tensor to fresh output axes; its leading dimensions
        that pass through unchanged (one leaf each) are the shard axes"""
        src = self.tensor_of(v)
        stored = self.tensors[src]["dims"]
        view = [d for d in v.dims if d is not None]
        dims = self.new_dims(shape, n.name)
        keep = []
        for a, b, c in zip(view, stored, [d for d in dims if d is not None]):
            if len(_expand(a)) == 1 and _expand(a) == _expand(b) and a[0].size == c[0].size:
                _union(a[0], c[0])
                keep.append(a[0])
            else:
                break
        y = self.out(dims, v.dtype, "view")
        self.rec("local_map", [src], [y.tensor], fn="view", shard_axes=keep, src=_expand([x for d in stored for x in d]),
                 perm=_expand([x for d in view for x in d]), shape=[s for s in shape if s != 1])
        return y

    def op_permute(self, n, args, kwargs):
        v, order = args[0], args[1]
        return _V(v.tensor, [v.dims[i % len(v.dims)] for i in order], v.dtype, v.const, v.bcast)

    def op_transpose(self, n, args, kwargs):
        v = args[0]
        a, b = args[1] % len(v.dims), args[2] % len(v.dims)
        dims = list(v.dims)
        dims[a], dims[b] = dims[b], dims[a]
        return _V(v.tensor, dims, v.dtype, v.const, v.bcast)

    def op_t(self, n, args, kwargs):
        return self.op_transpose(n, (args[0], 0, 1), {})

    def op_expand(self, n, args, kwargs):
        v = args[0]
        if isinstance(v, _PositionLE):
            # The position operands already broadcast over batch and heads.
            if n.meta["val"].shape[-2:] != n.args[0].meta["val"].shape[-2:]:
                raise Unsupported(f"{n.name}: expanding query or key coordinates of a position mask")
            return v
        shape = [int(s) for s in n.meta["val"].shape]
        dims = [None] * (len(shape) - len(v.dims)) + list(v.dims)
        bcast = set(v.bcast)
        for i, s in enumerate(shape):
            if dims[i] is None and s != 1:
                dims[i] = (_Leaf(s, f"{n.name}{i}"),)
                bcast.add(dims[i][0])
        return _V(v.tensor, dims, v.dtype, v.const, frozenset(bcast))

    op_expand_as = op_expand

    def op_repeat_interleave(self, n, args, kwargs):
        """x.repeat_interleave(r, dim): element i of the dimension repeated r times in a row is the expand-and-merge
        x.unsqueeze(dim + 1).expand(.., r, ..).flatten(dim, dim + 1): the dimension's leaves followed by a broadcast
        leaf of size r (output index i * r + j reads i; GQA's grouped heads)"""
        v, r = args[0], args[1]
        dim = args[2] if len(args) > 2 else kwargs.get("dim")
        if dim is None or not isinstance(r, int):
            raise Unsupported(f"{n.name}: repeat_interleave of the flattened tensor or by a tensor of repeats")
        dim %= len(v.dims)
        if r == 1:
            return v
        rep = _Leaf(r, f"{n.name}r")
        dims = list(v.dims)
        dims[dim] = (*(v.dims[dim] or ()), rep)
        return _V(v.tensor, dims, v.dtype, v.const, v.bcast | {rep})

    # ---------------------------------------------------------------------------------------------- contractions
    def op_linear(self, n, args, kwargs):
        x, w = args[0], args[1]
        b = args[2] if len(args) > 2 else kwargs.get("bias")
        _unify(x.dims[-1], w.dims[1])
        if b is not None:
            _unify(b.dims[0], w.dims[0])
        return self.linear_of(x, self.tensor_of(w, "w"), self.tensor_of(b, "b") if b is not None else None, w.dims[0])

    def linear_of(self, x, wt, bt, feat):
        dims = list(x.dims[:-1]) + [feat]
        y = self.out(dims, x.dtype, "lin", x.bcast)
        xt = self.tensor_of(x)
        if bt is None:
            self.rec("einsum", [xt, wt], [y.tensor], contract=list(x.dims[-1]))
        else:
            mid = self.out(dims, x.dtype, "mm", x.bcast)
            self.rec("einsum", [xt, wt], [mid.tensor], contract=list(x.dims[-1]))
            self.rec("elementwise", [mid.tensor, bt], [y.tensor], fn="add")
        self.linear[y.tensor] = (x, wt, bt, feat)
        return y

    def op_addmm(self, n, args, kwargs):
        return self.binary(n, "add", self.op_matmul(n, (args[1], args[2]), {}), args[0])

    def op_mm(self, n, args, kwargs):
        return self.op_matmul(n, args, kwargs)

    def op_bmm(self, n, args, kwargs):
        return self.op_matmul(n, args, kwargs)

    def renamed_copy(self, v, dim):
        """v read through a copy whose leaves of dimension `dim` are fresh (an operand has one view of its tensor)"""
        t = self.tensor_of(v)
        fresh = tuple(_Leaf(x.size, x.hint + "_r") for x in _expand(v.dims[dim]))
        ren = dict(zip(_expand(v.dims[dim]), fresh))
        c = self.fresh([tuple(ren.get(x, x) for x in _expand(d)) for d in self.tensors[t]["dims"]], v.dtype, base="view")
        self.rec("elementwise", [t], [c], fn="copy", rename={t: ren})
        dims = [tuple(ren.get(x, x) for x in _expand(d)) if d is not None else None for d in v.dims]
        return _V(c, dims, v.dtype, bcast=v.bcast)

    def op_matmul(self, n, args, kwargs):
        a, b = args[0], args[1]
        if len(a.dims) < 2 or len(b.dims) < 2:
            raise Unsupported(f"{n.name}: matmul with a vector")
        if b.dims[-2] is not None and set(_expand(b.dims[-2])) & {x for d in a.dims[:-1] if d is not None
                                                                   for x in _expand(d)}:
            # b's contracted rows are an axis a keeps (a self-attention's weights @ v: v's rows are the token axis the
            # weights' query side carries, its key side a renamed copy): b is read with those rows renamed
            b = self.renamed_copy(b, -2)
        _unify(a.dims[-1], b.dims[-2])
        batch = []
        for i in range(1, max(len(a.dims), len(b.dims)) - 1):
            da = a.dims[-2 - i] if i + 2 <= len(a.dims) else None
            db = b.dims[-2 - i] if i + 2 <= len(b.dims) else None
            if da is not None and db is not None:
                _unify(da, db)
            batch.insert(0, da if da is not None else db)
        if a.dims[-2] is not None and b.dims[-1] is not None and set(_expand(a.dims[-2])) & set(_expand(b.dims[-1])):
            # the two free sides share an axis -- a tensor contracted with itself (F F^T), a self-attention's q k^T:
            # the second operand is a copy with that side's leaves renamed
            b = self.renamed_copy(b, -1)
        at, bt = self.tensor_of(a), self.tensor_of(b)
        right = b.dims[-1]
        y = self.out(batch + [a.dims[-2], right], self.wide([a, b], a.dtype), "mm")
        self.rec("einsum", [at, bt], [y.tensor], contract=list(a.dims[-1]))
        return y

    def op_conv2d(self, n, args, kwargs):
        x, w = args[0], args[1]
        b = args[2] if len(args) > 2 else None
        nd = len(w.dims) - 2
        stride, padding = list(args[3]) if len(args) > 3 else [1] * nd, list(args[4]) if len(args) > 4 else [0] * nd
        dilation, groups = list(args[5]) if len(args) > 5 else [1] * nd, args[6] if len(args) > 6 else 1
        kernel = [d[0].size if d is not None else 1 for d in w.dims[2:]]
        if len(stride) == 1:
            stride = stride * nd
        if len(padding) == 1:
            padding = padding * nd
        if len(dilation) == 1:
            dilation = dilation * nd
        if stride != kernel or any(padding) or dilation != [1] * nd or groups != 1:
            raise Unsupported(f"{n.name}: a convolution other than a patchify (stride = kernel, no padding)")
        _unify(x.dims[1], w.dims[1])
        grid, contract = [], list(x.dims[1])
        for d, k, wd in zip(x.dims[2:], kernel, w.dims[2:]):
            if k == 1:
                grid.append(d)
                continue
            g_, p_ = _refine(d[0], (d[0].size // k, k))
            _union(p_, wd[0])
            grid.append((g_,))
            contract.append(p_)
        if b is not None:
            _unify(b.dims[0], w.dims[0])
        dims = [x.dims[0], w.dims[0]] + grid
        xt, wt = self.tensor_of(x), self.tensor_of(w, "w")
        y = self.out(dims, x.dtype, "conv")
        if b is None:
            self.rec("einsum", [xt, wt], [y.tensor], contract=contract)
            return y
        mid = self.out(dims, x.dtype, "conv")
        self.rec("einsum", [xt, wt], [mid.tensor], contract=contract)
        self.rec("elementwise", [mid.tensor, self.tensor_of(b, "b")], [y.tensor], fn="add")
        return y

    def op_conv3d(self, n, args, kwargs):
        return self.op_conv2d(n, args, kwargs)

    def op_conv1d(self, n, args, kwargs):
        """a depthwise convolution (groups = channels, one filter w[c, 0, :] of K >= 2 taps per channel; stride 1,
        dilation 1, no padding) of x[..., C, T]: out[..., c, t] = sum_j x[..., c, t + j] w[c, 0, j] (+ b[c]) over the
        To = T - K + 1 output positions -- tap j is x's window at offset j (a Restrict over To; one output position: a
        point read) times the weight's column j (a point read of its kernel axis)"""
        x, w = args[0], args[1]
        b = args[2] if len(args) > 2 else kwargs.get("bias")
        stride, padding = list(args[3]) if len(args) > 3 else [1], args[4] if len(args) > 4 else [0]
        dilation, groups = list(args[5]) if len(args) > 5 else [1], args[6] if len(args) > 6 else 1
        xs, ws = n.args[0].meta["val"].shape, n.args[1].meta["val"].shape
        C, K = int(ws[0]), int(ws[-1])
        if (len(ws) != 3 or ws[1] != 1 or groups != C or xs[-2] != C or stride != [1] or dilation != [1]
                or padding not in ([0], (0,), "valid")):
            raise Unsupported(f"{n.name}: a convolution other than a depthwise one of stride 1 without padding")
        To = int(xs[-1]) - K + 1
        if To < 1 or K < 2:
            raise Unsupported(f"{n.name}: a depthwise convolution of one tap or of a kernel longer than its input")
        _unify(x.dims[-2], w.dims[0])
        t, k = self.one_axis(n, x.dims[-1]), self.one_axis(n, w.dims[-1])
        part = _Leaf(To, f"{n.name}t") if To > 1 else None
        out = None
        for j in range(K):
            col = self.window(n, w, k, None, j)
            col = _V(col.tensor, [col.dims[0], None], col.dtype, bcast=col.bcast)      # (w[c, 0, j] as [c, 1])
            term = self.elementwise(n, "mul", [self.window(n, x, t, part, j), col])
            out = term if out is None else self.elementwise(n, "add", [out, term])
        if b is None:
            return out
        _unify(b.dims[0], w.dims[0])
        return self.elementwise(n, "add", [out, _V(self.tensor_of(b, "b"), [b.dims[0], None], b.dtype)])

    # ---------------------------------------------------------------------------------------------- splits
    def split(self, n, v, dim, pieces, keep):
        """v cut into `pieces` equal parts along `dim`:
          - a linear's output features (the linear once per part, on its rows of the weight and bias) or an input /
            parameter's first dimension (one input / parameter per part, its rows): the split leaf must lead them;
          - an elementwise op's output: the op once per part, on the parts of its operands (split the same way; an
            operand broadcast along the split dimension is read whole);
          - another activation, or a linear's output along an inner part of its features (a rotary embedding's
            rotate-half over the head dimension of q_proj's output): the dimension (one axis) becomes a direct sum of
            the parts, each read by an elementwise restrict (mesh/semantics)"""
        t = v.tensor
        rows = t in self.linear or (self.sources.get(t, ("",))[0] in ("input", "param") and self.tensors[t]["dims"])
        if rows and t in self.linear and v.dims[dim] is not None:
            feat = _expand(self.linear[t][3])
            if feat and _find(_expand(v.dims[dim])[0]) is not _find(feat[0]):
                rows = False
        if not rows and t in self.ew:
            return self.split_elementwise(n, v, dim, pieces, keep)
        if not rows:
            return self.split_restrict(n, v, dim, pieces, keep)
        lead = _expand(v.dims[dim])[0]
        if lead.size != pieces:
            if lead.size % pieces:
                raise Unsupported(f"{n.name}: an uneven split")
            _refine(lead, (pieces, lead.size // pieces))
            lead = _expand(v.dims[dim])[0]
        if v.tensor in self.linear:
            x, wt, bt, feat = self.linear[v.tensor]
            whole = _expand(feat)
        elif self.sources.get(v.tensor, ("",))[0] in ("input", "param") and self.tensors[v.tensor]["dims"]:
            whole = _expand(self.tensors[v.tensor]["dims"][0])
        else:
            raise Unsupported(f"{n.name}: a split of a tensor that is neither a linear's output nor an input / parameter")
        if _find(whole[0]) is not _find(lead):
            raise Unsupported(f"{n.name}: a split along an inner part of its producer's leading dimension")
        rest = tuple(whole[1:])
        rows = math.prod(r.size for r in rest)

        def rows_of(t, i, dims):
            kind, src, prior = self.sources[t]
            start = prior[1] if prior else 0                  # (rows of a piece of a piece: offset by the first's)
            # (rows of the source's first dimension of size > 1)
            d = prior[0] if prior else self.lead.get(t, 0)
            name = self.fresh(dims, self.tensors[t]["dtype"], self.tensors[t]["role"], f"{t}p{i}")
            self.sources[name] = (kind, src, (d, start + i * rows, start + (i + 1) * rows))
            return name
        out = []
        for i in range(pieces):
            if v.tensor in self.linear:
                wi = rows_of(wt, i, [rest] + self.tensors[wt]["dims"][1:])
                bi = rows_of(bt, i, [rest]) if bt is not None else None
                t = self.linear_of(x, wi, bi, rest).tensor
            else:
                t = rows_of(v.tensor, i, ([rest] if rest else []) + self.tensors[v.tensor]["dims"][1:])
            dims = list(v.dims)
            if keep:
                dims[dim] = tuple(_expand(v.dims[dim])[1:]) or None
            else:
                del dims[dim]
            out.append(_V(t, dims, v.dtype, bcast=v.bcast))
        return out

    def piece_dims(self, v, dim, keep, leaves):
        dims = list(v.dims)
        if keep:
            dims[dim] = tuple(leaves) or None
        else:
            del dims[dim]
        return dims

    def split_elementwise(self, n, v, dim, pieces, keep):
        fn, vals, spec = self.ew[v.tensor]
        lead = _expand(v.dims[dim])[0]
        if lead.size != pieces:
            if lead.size % pieces:
                raise Unsupported(f"{n.name}: an uneven split")
            _refine(lead, (pieces, lead.size // pieces))
            lead = _expand(v.dims[dim])[0]
        rest = _expand(v.dims[dim])[1:]
        operands = []
        for u in vals:
            at = [i for i, d in enumerate(u.dims) if d is not None and any(_find(x) is _find(lead) for x in _expand(d))]
            if not at or _find(lead) in {_find(b) for b in u.bcast}:
                operands.append([u] * pieces)              # broadcast along the split dimension
            elif _find(_expand(u.dims[at[0]])[0]) is not _find(lead):
                raise Unsupported(f"{n.name}: a split of an elementwise operand along an inner part of its dimension")
            else:
                operands.append(self.split(n, u, at[0], pieces, keep=True))
        out = []
        for i in range(pieces):
            y = self.elementwise(n, fn, [ops[i] for ops in operands],
                                 dtype=v.dtype if self.preserve_float_casts else None, **spec)
            out.append(_V(y.tensor, self.piece_dims(v, dim, keep, rest), v.dtype, bcast=v.bcast))
        return out

    def split_restrict(self, n, v, dim, pieces, keep):
        leaves = _expand(v.dims[dim]) if v.dims[dim] is not None else []
        if len(leaves) != 1 or leaves[0].size % pieces:
            raise Unsupported(f"{n.name}: a split of an activation along other than one axis in equal parts")
        x = _find(leaves[0])
        size = x.size // pieces
        if size == 1 and x.comps is None:
            # single positions (a fused projection's q / k / v or gate / up, a part of its output features): each a
            # point read of the axis (window), the dimension kept with size 1 or dropped
            out = []
            for i in range(pieces):
                w = self.window(n, v, x, None, i)
                out.append(w if keep else _V(w.tensor, w.dims[:dim] + w.dims[dim + 1:], w.dtype, bcast=w.bcast))
            return out
        if not keep and size != 1 or keep and size == 1:
            raise Unsupported(f"{n.name}: a split of an activation into single rows")
        if size == 1:
            # single rows (unbind, select): point reads of the axis, the dimension dropped
            return [_V(w.tensor, w.dims[:dim] + w.dims[dim + 1:], w.dtype, bcast=w.bcast)
                    for w in (self.window(n, v, x, None, i) for i in range(pieces))]
        if x.comps is None:
            x.comps = tuple(_Leaf(size, f"{x.hint}c{i}", x.rank) for i in range(pieces))
            self.flags += [(c, INNER) for c in x.comps]
        elif [c.size for c in x.comps] != [size] * pieces:
            raise Unsupported(f"{n.name}: a split of a direct-sum axis other than into its components")
        src = self.tensor_of(v)
        out = []
        for c in x.comps:
            stored = [tuple(c if _find(y) is x else y for y in _expand(d)) for d in self.tensors[src]["dims"]]
            y = self.fresh(stored, v.dtype, base="part")
            self.rec("elementwise", [src], [y], fn="restrict", axis=x, part=c)
            out.append(_V(y, self.piece_dims(v, dim, keep, [c]), v.dtype, bcast=v.bcast))
        return out

    def op_select(self, n, args, kwargs):
        v, dim, i = args[0], args[1] % len(args[0].dims), args[2]
        if v.dims[dim] is None:
            # (a dimension of size 1: its one index is the value itself)
            return _V(v.tensor, v.dims[:dim] + v.dims[dim + 1:], v.dtype, bcast=v.bcast)
        size = math.prod(x.size for x in _expand(v.dims[dim]))
        return self.split(n, v, dim, size, keep=False)[i % size]

    def op_slice(self, n, args, kwargs):
        """x[.., start:end, ..] (step 1): the whole dimension relabels; a sub-range of one axis is a window (Restrict at
        start over a fresh part axis; one position: a point read, the dimension of size 1).  x[.., o::s, ..] (every s-th
        position from an offset o < s, s dividing the size): the dimension refined into (size / s, s), the inner axis
        read at o (a point read)"""
        v = args[0]
        shape = n.args[0].meta["val"].shape
        dim = (args[1] if len(args) > 1 else kwargs.get("dim", 0)) % len(shape)
        size = int(shape[dim])
        bound = [args[i] if len(args) > i else kwargs.get(k, d) for i, k, d in ((2, "start", None), (3, "end", None),
                                                                                  (4, "step", 1))]
        start, end, step = slice(*bound).indices(size)
        if end <= start or step != 1 and (size % step or start >= step or len(range(start, end, step)) != size // step):
            raise Unsupported(f"{n.name}: a slice of no position, or with a step other than every step-th position")
        if isinstance(v, _Empty):
            return _Hole(n.args[0], (dim, start, end, step))
        if isinstance(v, _Hole):
            raise Unsupported(f"{n.name}: a slice of a slice of an uninitialized tensor")
        if step != 1:
            inner = _Leaf(step, f"{n.name}i")
            _unify(list(v.dims[dim]), [_Leaf(size // step, f"{n.name}o"), inner])
            return self.window(n, v, _find(inner), None, start)
        if end - start == size:
            return v
        part = _Leaf(end - start, n.name) if end - start > 1 else None
        return self.window(n, v, self.one_axis(n, v.dims[dim]), part, start)

    def window(self, n, v, x, part, offset):
        """v with its axis x read at offset + i for i along `part` (the elementwise expression Restrict, built at
        emission; part None: the point read of index offset, x dropped); the axes are INNER (a window across the units an
        axis is sharded over is not local) and one leaf each (one_axis: x by the caller; a view that later splits the
        part is cut)"""
        src = self.tensor_of(v)
        if not any(_find(y) is x for d in self.tensors[src]["dims"] for y in _expand(d)):
            raise Unsupported(f"{n.name}: a window of an axis the tensor does not store (a broadcast)")

        def read(d):
            return tuple(part if _find(z) is x else z for z in _expand(d) if part is not None or _find(z) is not x)
        y = self.fresh([read(d) for d in self.tensors[src]["dims"] if read(d)], v.dtype, base="win")
        self.rec("elementwise", [src], [y], fn="expr", expr=_Window(src, x, part, offset))
        self.flags.append((x, INNER))
        if part is not None:
            self.atomic.append((part,))
            self.flags.append((part, INNER))
        self.remake[y] = (lambda us: self.window(n, us[0], x, part, offset), [v])
        return _V(y, [(read(d) or None) if d is not None else None for d in v.dims], v.dtype, bcast=v.bcast)

    def op_unbind(self, n, args, kwargs):
        v, dim = args[0], (args[1] if len(args) > 1 else 0) % len(args[0].dims)
        return self.split(n, v, dim, len(n.meta["val"]), keep=False)

    def op_chunk(self, n, args, kwargs):
        v, dim = args[0], (args[2] if len(args) > 2 else 0) % len(args[0].dims)
        return self.split(n, v, dim, len(n.meta["val"]), keep=True)

    def op_split(self, n, args, kwargs):
        v, dim = args[0], (args[2] if len(args) > 2 else 0) % len(args[0].dims)
        sizes = [int(o.shape[dim]) for o in n.meta["val"]]
        if len(set(sizes)) != 1:
            return self.split_sizes(n, v, dim, sizes)
        return self.split(n, v, dim, len(n.meta["val"]), keep=True)

    def split_sizes(self, n, v, dim, sizes):
        """v cut along `dim` (one axis x) into pieces of these sizes (uneven: GatedDeltaNet's q / k / v channels of its
        convolution's output), piece i on its own axis -- one leaf per piece, the same for every tensor cut this way.
        The cut is pushed back to where x originates (pieces_of), so the pieces are separate tensors with their own
        axes (each can be sharded)"""
        leaves = _expand(v.dims[dim]) if v.dims[dim] is not None else []
        if len(leaves) != 1:
            raise Unsupported(f"{n.name}: an uneven split of a dimension that is not one axis")
        x = _find(leaves[0])
        if not self.carries(v.tensor, x):
            # (x is an inner part of what produced it -- a fused projection's q / k / v interleaved per KV group within
            # its output features: no producer cuts it) each piece a window of x at its offset, as a slice
            starts = [sum(sizes[:i]) for i in range(len(sizes))]
            return [self.window(n, v, x, _Leaf(s, f"{n.name}p{i}") if s > 1 else None, a)
                    for i, (a, s) in enumerate(zip(starts, sizes))]
        self.cut.setdefault((x, tuple(sizes)), [_Leaf(s, f"{x.hint}s{i}", x.rank) for i, s in enumerate(sizes)])
        return [self.piece(n, v, x, sizes, i) for i in range(len(sizes))]

    def carries(self, t, x):
        """whether pieces_of can cut tensor t along its axis x: x is the output features of the linear producing t
        (and so a dimension of its weight), a dimension of an input / parameter t, or carried through the elementwise
        op, window or concat producing t by every operand storing it"""
        at = any([_find(z) for z in _expand(d)] == [x] for d in self.tensors[t]["dims"])
        if t in self.linear:
            xin, wt, bt, feat = self.linear[t]
            return [_find(z) for z in _expand(feat)] == [x] and self.carries(wt, x) and (bt is None or self.carries(bt, x))
        if self.sources.get(t, ("",))[0] in ("input", "param"):
            return at
        if t in self.ew or t in self.remake:
            vals = self.ew[t][1] if t in self.ew else self.remake[t][1]
            return all(self.carries(self.tensor_of(u), x) for u in vals
                       if any(_find(z) is x for d in self.stored(u) for z in _expand(d)))
        return False

    def piece(self, n, u, x, sizes, i):
        """piece i of value u cut along its axis x (split_sizes): u's view of the piece tensor, x read as the piece's axis"""
        leaf = self.cut[(x, tuple(sizes))][i]
        dims = [tuple(leaf if _find(z) is x else z for z in _expand(d)) if d is not None else None for d in u.dims]
        return _V(self.pieces_of(n, u.tensor, x, sizes)[i], dims, u.dtype, bcast=u.bcast)

    def pieces_of(self, n, t, x, sizes):
        """tensor t cut along its axis x into pieces of these sizes, by its producer: a linear with output features x --
        one linear per piece, on its weight's (and bias's) rows; an input / parameter storing x as a dimension -- its
        rows along it (sources rows); an elementwise op, a window or a concat carrying x through -- the op once per
        piece, on its operands' pieces (an operand without x read whole).  Memoized: one set of pieces per tensor"""
        key = (t, x, tuple(sizes))
        if key in self.pieces:
            return self.pieces[key]
        leaves = self.cut[(x, tuple(sizes))]
        stored = self.tensors[t]["dims"]
        at = next((j for j, d in enumerate(stored) if [_find(z) for z in _expand(d)] == [x]), None)
        if t in self.linear and [_find(z) for z in _expand(self.linear[t][3])] == [x]:
            xin, wt, bt, _ = self.linear[t]
            ws = self.pieces_of(n, wt, x, sizes)
            bs = self.pieces_of(n, bt, x, sizes) if bt is not None else [None] * len(sizes)
            out = [self.linear_of(xin, w, b, (leaf,)).tensor for w, b, leaf in zip(ws, bs, leaves)]
        elif self.sources.get(t, ("",))[0] in ("input", "param") and at is not None:
            kind, src, prior = self.sources[t]
            d = self.src_dims[t][at]
            if prior is not None and prior[0] != d:
                raise Unsupported(f"{n.name}: a cut of rows of {t} along another of its dimensions")
            out, start = [], prior[1] if prior else 0
            for i, (leaf, size) in enumerate(zip(leaves, sizes)):
                dims = [tuple(leaf if _find(z) is x else z for z in _expand(dd)) for dd in stored]
                name = self.fresh(dims, self.tensors[t]["dtype"], self.tensors[t]["role"], f"{t}s{i}")
                self.sources[name] = (kind, src, (d, start, start + size))
                self.src_dims[name], self.lead[name] = self.src_dims[t], self.lead[t]
                out.append(name)
                start += size
        elif t in self.ew or t in self.remake:
            if t in self.ew:
                fn, vals, spec = self.ew[t]
                make = lambda us: self.elementwise(n, fn, us, **spec)     # noqa: E731
            else:
                make, vals = self.remake[t]
            out = []
            for i in range(len(sizes)):
                ops = [self.piece(n, u, x, sizes, i) if any(_find(z) is x for d in self.stored(u) for z in _expand(d))
                       else u for u in vals]
                out.append(make(ops).tensor)
        else:
            raise Unsupported(f"{n.name}: a cut of {t} along an axis its producer does not carry through")
        self.pieces[key] = out
        return out

    def op_split_with_sizes(self, n, args, kwargs):
        return self.op_split(n, args, kwargs)

    # ---------------------------------------------------------------------------------------------- elementwise
    def elementwise(self, n, fn, vals, *, dtype=None, **spec):
        rank = max(len(v.dims) for v in vals)
        dims = []
        for i in range(1, rank + 1):
            ds = [v.dims[-i] for v in vals if i <= len(v.dims) and v.dims[-i] is not None]
            for d in ds[1:]:
                _unify(ds[0], d)
            dims.insert(0, ds[0] if ds else None)
        held = {_find(x) for v in vals for x in _expand([y for d in self.stored(v) for y in d])}
        bcast = frozenset(x for d in dims if d is not None for x in _expand(d) if x not in held)
        y = self.out(dims, dtype or self.wide(vals, vals[0].dtype), fn, bcast)
        self.rec("elementwise", [self.tensor_of(v) for v in vals], [y.tensor], fn=fn, **spec)
        self.ew[y.tensor] = (fn, list(vals), dict(spec))
        return y

    def scalar(self, n, fn, v, c):
        if fn == "add":
            return v if c == 0 else self.elementwise(n, "addc", [v], c=float(c))
        return v if c == 1 else self.elementwise(n, "scale", [v], c=float(c))

    def binary(self, n, fn, a, b, alpha=1):
        ta, tb = isinstance(a, _V), isinstance(b, _V)
        if not (ta or tb):
            raise Unsupported(f"{n.name}: {fn} of two scalars")
        if fn in ("add", "sub"):
            sign = 1 if fn == "add" else -1
            if not tb:
                return self.scalar(n, "add", a, sign * alpha * b)
            if alpha != 1:
                b = self.scalar(n, "mul", b, alpha)
            if not ta:
                return self.scalar(n, "add", b if sign > 0 else self.scalar(n, "mul", b, -1), a)
            return self.elementwise(n, fn, [a, b])
        if fn == "mul":
            if not (ta and tb):
                return self.scalar(n, "mul", a if ta else b, b if ta else a)
            return self.elementwise(n, "mul", [a, b])
        if not tb:
            return self.scalar(n, "mul", a, 1.0 / b)
        if not ta:
            raise Unsupported(f"{n.name}: a scalar divided by a tensor")
        return self.elementwise(n, "div", [a, b])

    def op_add(self, n, args, kwargs):
        if any(isinstance(a, _Padded) for a in args[:2]):
            return self.padded_sum(n, *args[:2])
        return self.binary(n, "add", args[0], args[1], kwargs.get("alpha", 1))

    def op_slice_backward(self, n, args, kwargs):
        """a slice's gradient: the value at [start, end) of a dimension of zeros (step 1); the whole dimension: itself"""
        v, shape, dim = args[0], args[1], args[2] % len(args[1])
        start, end, step = slice(*args[3:6]).indices(shape[dim])
        if step != 1:
            raise Unsupported(f"{n.name}: the gradient of a slice with a step")
        return v if end - start == shape[dim] else _Padded({(dim, start, end): v})

    def padded_sum(self, n, a, b):
        """the sum of zero-extended slices of one dimension that do not overlap (a rotation's two halves): once they
        cover the dimension, their concatenation in position order"""
        if not (isinstance(a, _Padded) and isinstance(b, _Padded)):
            raise Unsupported(f"{n.name}: a zero-extended slice added to a dense tensor")
        places = {**a.places, **b.places}
        order = sorted(places)
        dim = order[0][0]
        if (len(places) != len(a.places) + len(b.places) or any(d != dim for d, _, _ in order)
                or any(s < e for (_, _, e), (_, s, _) in zip(order, order[1:]))):
            raise Unsupported(f"{n.name}: a sum of zero-extended slices that overlap or lie along several dimensions")
        if [s for _, s, _ in order] == [0, *(e for _, _, e in order)][:-1] and order[-1][2] == n.meta["val"].shape[dim]:
            return self.cat(n, [places[k] for k in order], dim)
        return _Padded(places)

    def op_sub(self, n, args, kwargs):
        return self.binary(n, "sub", args[0], args[1], kwargs.get("alpha", 1))

    def op_rsub(self, n, args, kwargs):
        return self.binary(n, "sub", args[1], args[0])

    def op_mul(self, n, args, kwargs):
        return self.binary(n, "mul", args[0], args[1])

    def op_div(self, n, args, kwargs):
        return self.binary(n, "div", args[0], args[1])

    def op_pow(self, n, args, kwargs):
        v, p = args[0], args[1]
        fns = {0.5: "sqrt", -0.5: "rsqrt"}
        if p in fns:
            return self.elementwise(n, fns[p], [v])
        if p != int(p) or p < 1:
            raise Unsupported(f"{n.name}: pow {p}")
        y = v
        for _ in range(int(p) - 1):                      # (a positive integer power: its products)
            y = self.elementwise(n, "mul", [y, v])
        return y

    def filled(self, n, c):
        """a tensor of one value (ones_like, a filled empty_like): that scalar constant, which its readers broadcast"""
        val = n.meta["val"]
        value = torch.full((), c, dtype=val.dtype)
        return _V(None, [None] * val.dim(), self.constant_dtype(value), const=value)

    def op_ones_like(self, n, args, kwargs):
        return self.filled(n, 1)

    def op_empty_like(self, n, args, kwargs):
        return _Empty()

    def op_fill(self, n, args, kwargs):
        return self.filled(n, args[1])

    def op_where(self, n, args, kwargs):
        """where(p, 0, -inf) of a position predicate: the same mask in its additive form"""
        p, a, b = args
        if not (isinstance(p, _PositionLE) and all(isinstance(x, _V) and x.const is not None and x.const.numel() == 1
                                                   for x in (a, b)) and float(a.const) == 0 and float(b.const) == -math.inf):
            raise Unsupported(f"{n.name}: where other than a position predicate's additive mask (0 / -inf)")
        return p

    def op_unary(self, n, args, kwargs):
        name = n.target._overloadpacket.__name__
        return self.elementwise(n, name, [args[0]])

    def op_gelu(self, n, args, kwargs):
        return self.elementwise(n, "gelu", [args[0]], approximate=kwargs.get("approximate", "none"))

    def op_softplus(self, n, args, kwargs):
        """softplus(x) = log(1 + exp(y)) / beta, y = beta x, as relu(y) + log(1 + exp(-|y|)) with |y| = relu(y) +
        relu(-y): the same function, and exp never overflows.  torch returns x where y > threshold; for threshold >= 20
        that is this value to fp32 rounding (the dropped log(1 + exp(-y)) < 2.1e-9 is under half an fp32 ulp of y)"""
        x = args[0]
        beta = args[1] if len(args) > 1 else kwargs.get("beta", 1)
        threshold = args[2] if len(args) > 2 else kwargs.get("threshold", 20)
        if beta <= 0 or threshold < 20:
            raise Unsupported(f"{n.name}: softplus with beta {beta}, threshold {threshold}")
        y = self.scalar(n, "mul", x, beta)
        pos = self.elementwise(n, "relu", [y])
        mag = self.elementwise(n, "add", [pos, self.elementwise(n, "relu", [self.elementwise(n, "neg", [y])])])
        e = self.elementwise(n, "exp", [self.elementwise(n, "neg", [mag])])
        tail = self.elementwise(n, "log", [self.scalar(n, "add", e, 1)])
        return self.scalar(n, "mul", self.elementwise(n, "add", [pos, tail]), 1.0 / beta)

    def op_cat(self, n, args, kwargs):
        """the concatenated dimension is a direct sum: each input's leaf is read under its own component axis (an op
        rename), so components stay distinct even when two inputs carry the same axis (cat([cos(x), sin(x)]))"""
        vs, dim = args[0], (args[1] if len(args) > 1 else kwargs.get("dim", 0))
        nonempty = [v for v, node in zip(vs, n.args[0]) if tuple(node.meta["val"].shape) != (0,)]
        if len(nonempty) != len(vs):
            # ATen accepts a one-dimensional empty operand in a concat of any rank.
            if any(node.meta["val"].dtype != n.meta["val"].dtype for node in n.args[0]):
                raise Unsupported(f"{n.name}: cat with dtype promotion from an empty operand")
            if len(nonempty) <= 1:
                return nonempty[0] if nonempty else vs[0]
            vs = nonempty
        return self.cat(n, vs, dim % len(vs[0].dims))

    def cat(self, n, vs, d):
        for v in vs[1:]:
            for i, (a, b) in enumerate(zip(vs[0].dims, v.dims)):
                if i != d and a is not None and b is not None:
                    _unify(a, b)
        vs = list(vs)
        seen = set()
        for i, v in enumerate(vs):
            t = self.tensor_of(v)
            if t in seen:
                # Each component needs its own axis rename in the concat's operand binding.
                vs[i] = self.elementwise(n, "copy", [v], dtype=v.dtype)
            seen.add(t)
        parts = []
        for v in vs:
            leaves = _expand(v.dims[d]) if v.dims[d] is not None else []
            if v.dims[d] is not None and len(leaves) != 1:
                raise Unsupported(f"{n.name}: cat of a dimension that is not one axis")
            parts.append(_Leaf(leaves[0].size if leaves else 1, f"{n.name}_{len(parts)}"))
        total = _Leaf(sum(p.size for p in parts), n.name)
        total.comps = tuple(parts)
        self.flags += [(p, INNER) for p in parts]
        return self.concat(n, vs, d, total)

    def concat(self, n, vs, d, total):
        """the concat of vs along dimension d over the direct-sum axis total (its components, in order); an input of size
        1 along d (one token) is a point component, read without an axis for it (kernel/expr Concat)"""
        ts = [self.tensor_of(v) for v in vs]
        rename = {t: {_expand(v.dims[d])[0]: part} for v, t, part in zip(vs, ts, total.comps) if v.dims[d] is not None}
        dims = list(vs[0].dims)
        dims[d] = (total,)
        y = self.out(dims, self.wide(vs, vs[0].dtype), "cat")
        self.rec("elementwise", ts, [y.tensor], fn="concat", axis=total, parts=list(total.comps), rename=rename)
        self.remake[y.tensor] = (lambda us: self.concat(n, us, d, total), list(vs))
        return y

    # ---------------------------------------------------------------------------------------------- rows
    def one_axis(self, n, d):
        """a dimension that must be one leaf (attention, row reduction): otherwise the trace is cut and repeated"""
        self.atomic.append(d)
        leaves = _expand(d)
        if len(leaves) != 1:
            raise _Cut(n.name)
        return leaves[0]

    def reduction(self, n, fn, v, dim, keepdim):
        dim %= len(v.dims)
        r = self.one_axis(n, v.dims[dim])
        dims = list(v.dims)
        if keepdim:
            dims[dim] = None
        else:
            del dims[dim]
        y = self.out(dims, v.dtype, fn, v.bcast)       # (a broadcast leaf of v, as repeated heads, stays one)
        self.rec("rowwise", [self.tensor_of(v)], [y.tensor], contract=[r], fn=fn, reduce_axis=r)
        return y

    def reduce_dim(self, n, args, kwargs):
        dims = args[1] if len(args) > 1 else kwargs.get("dim")
        keep = args[2] if len(args) > 2 else kwargs.get("keepdim", False)
        if dims is None or len(dims) != 1:
            raise Unsupported(f"{n.name}: a reduction over other than one dimension")
        return dims[0], keep

    def contraction(self, n, v, dims, keepdim):
        """the sum of v over several dimensions: the one-operand einsum contracting their axes"""
        drop = {d % len(v.dims) for d in dims}
        leaves = _expand([x for d in drop if v.dims[d] is not None for x in v.dims[d]])
        if set(leaves) & set(_expand(list(v.bcast))):
            raise Unsupported(f"{n.name}: a sum over a broadcast dimension")
        kept = [None if i in drop else d for i, d in enumerate(v.dims) if keepdim or i not in drop]
        y = self.out(kept, v.dtype, "sum", v.bcast)
        self.rec("einsum", [self.tensor_of(v)], [y.tensor], contract=leaves)
        return y

    def op_sum(self, n, args, kwargs):
        """over one dimension: the rowwise sum; over several: the one-operand einsum; of a broadcast operand's gradient
        (_Unsummed) over the broadcast: its tensor, which holds that sum"""
        v = args[0]
        dims = args[1] if len(args) > 1 else kwargs.get("dim")
        keep = args[2] if len(args) > 2 else kwargs.get("keepdim", False)
        if isinstance(v, _Unsummed):
            u = v.value
            drop = {d % len(u.dims) for d in dims or ()}
            if set(_expand([x for d in drop if u.dims[d] is not None for x in u.dims[d]])) != set(_expand(list(u.bcast))):
                raise Unsupported(f"{n.name}: a sum of a broadcast operand's gradient over other than the broadcast")
            return _V(u.tensor, [None if i in drop else d for i, d in enumerate(u.dims) if keep or i not in drop], u.dtype)
        if dims is not None and len(dims) > 1:
            return self.contraction(n, v, dims, keep)
        return self.reduction(n, "sum", v, *self.reduce_dim(n, args, kwargs))

    def op_mean(self, n, args, kwargs):
        d, keep = self.reduce_dim(n, args, kwargs)
        size = math.prod(x.size for x in _expand(args[0].dims[d % len(args[0].dims)]))
        return self.scalar(n, "mul", self.reduction(n, "sum", args[0], d, keep), 1.0 / size)

    def op_amax(self, n, args, kwargs):
        return self.reduction(n, "max", args[0], *self.reduce_dim(n, args, kwargs))

    def op_softmax(self, n, args, kwargs):
        v, d = args[0], args[1]
        e = self.elementwise(n, "exp", [self.elementwise(n, "sub", [v, self.reduction(n, "max", v, d, True)])])
        return self.elementwise(n, "div", [e, self.reduction(n, "sum", e, d, True)])

    def op_log_softmax(self, n, args, kwargs):
        v, d = args[0], args[1]
        return self.elementwise(n, "sub", [v, self.reduction(n, "logsumexp", v, d, True)])

    def op_log_softmax_backward_data(self, n, args, kwargs):
        """y = log_softmax(x):  dx = dy - exp(y) sum(dy) along the dimension"""
        dy, y, d = args[0], args[1], args[2]
        total = self.elementwise(n, "mul", [self.elementwise(n, "exp", [y]), self.reduction(n, "sum", dy, d, True)])
        return self.elementwise(n, "sub", [dy, total])

    def nll(self, n, x, target, weight, reduction):
        """the mean negative log-likelihood's operands: no class weights, every target a class (int_init declares the
        labels' range over the classes: ignore_index is never hit).  Returns the class axis and the token count"""
        if weight is not None or reduction != 1:
            raise Unsupported(f"{n.name}: nll_loss with class weights or a reduction other than the mean")
        for a, b in zip(x.dims[:-1], target.dims):
            if a is not None:
                _unify(a, b)
        r = self.one_axis(n, x.dims[-1])
        self.int_range[self.tensor_of(target)] = r.size
        return r, math.prod(y.size for d in target.dims if d is not None for y in _expand(d))

    def op_nll_loss_forward(self, n, args, kwargs):
        """loss = -(1 / N) sum_t logp[t, target[t]]: the rowwise pick of every token's entry, the one-operand einsum
        over the tokens, a scale; and the total weight N"""
        x, target = args[0], args[1]
        r, N = self.nll(n, x, target, *args[2:4])
        picked = self.out(list(x.dims[:-1]), x.dtype, "pick", x.bcast)
        self.rec("rowwise", [self.tensor_of(x), self.tensor_of(target), self.row_ids(r)], [picked.tensor], contract=[r],
                 fn="pick", reduce_axis=r)
        loss = self.scalar(n, "mul", self.contraction(n, picked, range(len(picked.dims)), False), -1.0 / N)
        return loss, _V(None, [], "fp32", const=torch.tensor(float(N)))

    def op_nll_loss_backward(self, n, args, kwargs):
        """d loss / d logp[t, v] = -(1 / N) (target[t] == v) d loss: pick_bwd of the loss's gradient, a scale"""
        grad, x, target = args[0], args[1], args[2]
        r, N = self.nll(n, x, target, *args[3:5])
        y = self.out(list(x.dims), x.dtype, "nll", x.bcast)
        self.rec("elementwise", [self.row_ids(r), self.tensor_of(target), self.tensor_of(grad)], [y.tensor], fn="pick_bwd")
        return self.scalar(n, "mul", y, -1.0 / N)

    def norm(self, n, fn, x, extra, **spec):
        """a row normalization over the last dimension: the output keeps every dimension.  The dimension need not stay
        one axis (Wan's q / k RMSNorm across the heads, then the heads): _emit computes a normalization whose dimension
        a view split from one-axis reductions (_split_row_norms)"""
        y = self.out(list(x.dims), x.dtype, fn, x.bcast)
        self.rec("rowwise", [self.tensor_of(x)] + extra, [y.tensor], fn=fn, reduce_leaves=tuple(_expand(x.dims[-1])),
                 **spec)
        return y

    def op_layer_norm(self, n, args, kwargs):
        x, shape = args[0], args[1]
        w = args[2] if len(args) > 2 else kwargs.get("weight")
        b = args[3] if len(args) > 3 else kwargs.get("bias")
        eps = args[4] if len(args) > 4 else kwargs.get("eps", 1e-5)
        if len(shape) != 1:
            raise Unsupported(f"{n.name}: layer_norm over more than one dimension")
        extra = []
        for p in (w, b):
            if p is not None:
                _unify(p.dims[0], x.dims[-1])
                extra.append(self.tensor_of(p, "g"))
        return self.norm(n, "layernorm", x, extra, eps=float(eps), gain=w is not None, bias=b is not None)

    def op_native_layer_norm(self, n, args, kwargs):
        return (self.op_layer_norm(n, args, kwargs), None, None)

    def op_rms_norm(self, n, args, kwargs):
        x, shape = args[0], args[1]
        w = args[2] if len(args) > 2 else kwargs.get("weight")
        eps = args[3] if len(args) > 3 else kwargs.get("eps")
        if len(shape) != 1:
            raise Unsupported(f"{n.name}: rms_norm over more than one dimension")
        if w is not None:
            _unify(w.dims[0], x.dims[-1])
        if eps is not None and abs(eps - _EPS) > 1e-12:
            ms = self.op_mean(n, (self.elementwise(n, "mul", [x, x]), [-1], True), {})
            y = self.elementwise(n, "mul", [x, self.elementwise(n, "rsqrt", [self.scalar(n, "add", ms, eps)])])
            return y if w is None else self.elementwise(n, "mul", [y, w])
        return self.norm(n, "rmsnorm", x, [self.tensor_of(w, "g")] if w is not None else [])

    # ---------------------------------------------------------------------------------------------- attention
    def op_scaled_dot_product_attention(self, n, args, kwargs):
        mask = args[3] if len(args) > 3 else kwargs.get("attn_mask")
        dropout = args[4] if len(args) > 4 else kwargs.get("dropout_p", 0.0)
        causal = args[5] if len(args) > 5 else kwargs.get("is_causal", False)
        scale = kwargs.get("scale", args[6] if len(args) > 6 else None)
        return self.attention(n, *args[:3], mask, dropout, causal, scale)[0]

    def op_scaled_dot_product_flash_attention_for_cpu(self, n, args, kwargs):
        """the attention as a joint graph has it (the kernel scaled_dot_product_attention dispatches to): (O, its lse)"""
        dropout = args[3] if len(args) > 3 else kwargs.get("dropout_p", 0.0)
        causal = args[4] if len(args) > 4 else kwargs.get("is_causal", False)
        return self.attention(n, *args[:3], kwargs.get("attn_mask"), dropout, causal, kwargs.get("scale"))

    def op_scaled_dot_product_flash_attention_for_cpu_backward(self, n, args, kwargs):
        """the backward of the attention that computed `o` (its operands, mask and scale are that op's): attention_bwd,
        Q K V O dO L -> dQ dK dV.  dK / dV are summed over the query leaves K / V do not store (GQA's repeated heads,
        read along a broadcast), where the trace holds them per repeated head and sums next (_Unsummed)"""
        return self.attention_backward(n, *args[:6], args[6])

    def op_varlen_attn(self, n, args, kwargs):
        """torch.nn.attention.varlen's packed-document attention over tokens [T, H, D] (TorchTitan's language models).
        One document spanning every token (cu_seq_q = cu_seq_k = [0, T], constants) is the attention over the token
        axis: causal for the window (-1, 0) or is_causal, full for (-1, -1).  Under enable_gqa, K / V with Hk < Hq heads
        serve query head h from KV head h // (Hq / Hk): read along a broadcast leaf of size Hq / Hk after their head
        leaf, as repeat_interleave.  Returns (O [T, H, D], its lse [H, T], the rng state)"""
        q, k, v, cq, ck = args[:5]
        get = lambda i, key, default=None: args[i] if len(args) > i else kwargs.get(key, default)   # noqa: E731
        causal = self.window_causal(n, get(7, "is_causal", False), get(9, "window_size"))
        self.one_document(n, q, cq, ck)
        views = [_V(x.tensor, [x.dims[1], x.dims[0], x.dims[2]], x.dtype, x.const, x.bcast) for x in (q, k, v)]
        hq, hk = (math.prod(y.size for y in _expand(x.dims[0])) if x.dims[0] is not None else 1 for x in views[:2])
        if hq != hk:
            if not get(10, "enable_gqa", False) or hq % hk:
                raise Unsupported(f"{n.name}: K / V with {hk} heads for {hq} query heads without enable_gqa")
            for i in (1, 2):
                x = views[i]
                rep = _Leaf(hq // hk, f"{n.name}r{i}")
                views[i] = _V(x.tensor, [(*(x.dims[0] or ()), rep), *x.dims[1:]], x.dtype, x.const, x.bcast | {rep})
        o, lse = self.attention(n, *views, None, 0.0, causal, get(8, "scale"))
        self.varlen[o.tensor] = views
        rng = _V(None, [None], "int64", const=torch.zeros(2, dtype=torch.int64))
        return _V(o.tensor, [o.dims[1], o.dims[0], o.dims[2]], o.dtype, bcast=o.bcast), lse, rng

    def op_varlen_attn_backward(self, n, args, kwargs):
        """the backward of a packed-document attention of this trace (op_varlen_attn): attention_bwd on the forward's
        views; dK / dV come back with K / V's own heads (summed over each KV head's query group)"""
        do, q, k, v, o, lse, cq, ck = args[:8]
        get = lambda i, key, default=None: args[i] if len(args) > i else kwargs.get(key, default)   # noqa: E731
        self.window_causal(n, get(10, "is_causal", False), get(13, "window_size"))
        self.one_document(n, q, cq, ck)
        views = self.varlen.get(o.tensor)
        if views is None:
            raise Unsupported(f"{n.name}: the backward of a packed-document attention this trace did not compute")
        perm = lambda x: _V(x.tensor, [x.dims[1], x.dims[0], x.dims[2]], x.dtype, x.const, x.bcast)    # noqa: E731
        grads = self.attention_backward(n, perm(do), *views, perm(o), lse, 0.0)
        out = []
        for gr in grads:
            u = gr.value if isinstance(gr, _Unsummed) else gr
            dims = [tuple(y for y in d if y not in u.bcast) or None if d is not None else None for d in u.dims]
            out.append(_V(u.tensor, [dims[1], dims[0], dims[2]], u.dtype))
        return tuple(out)

    def window_causal(self, n, causal, window):
        """causal of a packed-document attention: is_causal, or the window (-1, 0); (-1, -1) / none: full"""
        window = tuple(window) if window is not None else (-1, -1)
        if window not in ((-1, -1), (-1, 0)):
            raise Unsupported(f"{n.name}: a sliding-window attention ({window})")
        return bool(causal) or window == (-1, 0)

    def one_document(self, n, q, cq, ck):
        """the cumulative document boundaries of a packed-document attention: constants [0, T] for queries and keys"""
        tokens = math.prod(y.size for y in _expand(q.dims[0])) if q.dims[0] is not None else 1
        for c in (cq, ck if ck is not None else cq):
            if not (isinstance(c, _V) and c.const is not None
                    and torch.equal(c.const.reshape(-1).long(), torch.tensor([0, tokens]))):
                raise Unsupported(f"{n.name}: a packed attention over other than one document of every token")

    def attention_backward(self, n, do, q, k, v, o, lse, dropout):
        fwd = self.prod.get(o.tensor)
        ins = [self.tensor_of(x) for x in (q, k, v)]
        if (fwd is None or fwd.kind != "attention" or fwd.ins != ins or fwd.outs[1] != lse.tensor or dropout
                or set(_expand(list(k.bcast))) != set(_expand(list(v.bcast)))):
            raise Unsupported(f"{n.name}: the backward of other than a softmax attention of this trace (without a "
                              "position mask or dropout, K and V broadcast alike)")
        for a, b in zip(do.dims, o.dims):
            if a is not None:
                _unify(a, b)
        s, kk = _find(fwd.spec["query_axis"]), _find(fwd.spec["key_axis"])
        held = set(_expand([x for d in self.tensors[ins[1]]["dims"] for x in d]))
        extra = [x for x in _expand([x for d in self.tensors[ins[0]]["dims"] for x in d]) if x not in held and x is not s]
        self.atomic += [(x,) for x in extra]
        # (each gradient stored as its operand is: the library leaf writes it in the operand's shape)
        dq, dk, dv = (_V(self.fresh(self.tensors[t]["dims"], x.dtype, base=base), x.dims, x.dtype,
                         bcast=frozenset(y for d in x.dims if d is not None for y in d if y in x.bcast))
                      for x, t, base in zip((q, k, v), ins, ("dq", "dk", "dv")))
        dot = self.tensor_of(do)
        rename = dict(fwd.spec["rename"])
        rename.update({grad: rename[t] for grad, t in zip((dq.tensor, dk.tensor, dv.tensor, dot), (*ins, o.tensor))
                       if t in rename})
        spec = {key: fwd.spec[key] for key in ("causal", "query_axis", "key_axis", "gqa", "scale") if key in fwd.spec}
        # (each output's contraction -- dQ over the keys, dK / dV over the queries and the extra query leaves -- is in the
        # op's expression, mesh/semantics: no contract_of)
        self.rec("attention_bwd", [*ins, o.tensor, dot, lse.tensor], [dq.tensor, dk.tensor, dv.tensor],
                 contract=[kk, s, *extra], rename=rename, **spec)
        return dq, *(_Unsummed(x) if x.bcast else x for x in (dk, dv))

    def attention(self, n, q, k, v, mask, dropout, causal, scale):
        if dropout or (mask is not None and (causal or not isinstance(mask, _PositionLE))):
            raise Unsupported(f"{n.name}: attention with an explicit mask or dropout")
        kk, d, dv = (self.one_axis(n, x) for x in (k.dims[-2], q.dims[-1], v.dims[-1]))
        s = _Leaf(1, n.name + "_q") if mask is not None and q.dims[-2] is None else self.one_axis(n, q.dims[-2])
        positions = []
        key_start = None
        if mask is not None:
            kp, qp = mask.key, mask.query
            for view, dim, seq in ((kp, -1, k.dims[-2]), (qp, -2, q.dims[-2])):
                _unify(view.dims[dim], seq)
            if kp.const is not None and qp.const is not None:
                keys = kp.const.reshape(-1)
                queries = qp.const.reshape(-1)
                # Comparing identical increasing coordinates gives the ordinary causal triangle.
                if (q.dims[-2] is not None and keys.numel() == queries.numel() and torch.equal(keys, queries)
                        and bool((keys[1:] > keys[:-1]).all())):
                    causal, mask = True, None
                elif int(keys.max()) <= int(queries.min()) and q.dims[-2] is not None:
                    mask = None
            if mask is not None:
                if kp.const is not None and kp.const.numel() and s.size == 1:
                    keys = kp.const.reshape(-1).to(torch.int64)
                    start = int(keys[0])
                    if (torch.iinfo(torch.int64).min < start <= torch.iinfo(torch.int64).max - keys.numel()
                            and torch.equal(keys, torch.arange(keys.numel(), dtype=torch.int64) + start)):
                        key_start = start
                operands = (kp, qp) if key_start is None else (qp,)
                positions = [self.tensor_of(v) for v in operands]
                self.index_storage(n, *zip(operands, positions))
        _unify(q.dims[-1], k.dims[-1])
        _unify(k.dims[-2], v.dims[-2])
        gqa = False
        for i in range(3, len(q.dims) + 1):
            for x in (k, v):
                if q.dims[-i] is not None and x.dims[-i] is not None:
                    _unify(q.dims[-i], x.dims[-i])
                    gqa |= any(_find(y) in {_find(b) for b in x.bcast} for y in _expand(x.dims[-i]))
        s, kk, d = _find(s), _find(kk), _find(d)
        self.flags += [(d, INNER), (dv, INNER)]
        qt, kt, vt = self.tensor_of(q), self.tensor_of(k), self.tensor_of(v)
        rename = {}
        if s is kk:
            kk = _Leaf(s.size, s.hint + "_k")
            rename = {kt: {s: kk}, vt: {s: kk}}
        if causal:
            self.flags += [(s, CAUSAL), (kk, CAUSAL)]
        o = self.out(list(q.dims[:-1]) + [v.dims[-1]], self.wide([q, k, v], q.dtype), "attn")
        lse = self.fresh([x for x in q.dims[:-1] if x is not None and not set(_expand(x)) <= set(_expand(list(q.bcast)))],
                         "fp32", base="lse")
        spec = dict(causal=bool(causal), merge={kk: "lse"}, rename=rename, stats=(lse,), query_axis=s, key_axis=kk)
        if gqa:
            spec["gqa"] = True
        if scale is not None:
            spec["scale"] = float(scale)
        if positions:
            spec["position_mask"] = True        # shared integer K and Q coordinates, or Q with a fixed K range
            if key_start is not None:
                spec["key_position_start"] = key_start
            spec["shard_axes"] = list(dict.fromkeys(a for v in (q, k, v) for dim in v.dims[:-2]
                                                   if dim is not None for a in _expand(dim)))
            if key_start is not None:
                spec["shard_axes"].append(kk)
        self.rec("attention", [qt, kt, vt, *positions], [o.tensor, lse], contract=[kk], **spec)
        return o, _V(lse, [None if d is None or set(_expand(d)) <= set(_expand(list(q.bcast))) else d for d in q.dims[:-1]],
                     "fp32")

    def op_stream(self, n, args, kwargs):
        """the boundary between a model's ends and its layers: each dimension of the stream and of the sides is one
        axis, as a layer graph's inputs are (its own trace), so the parts' boundary tensors agree"""
        sides = []
        for j, v in enumerate(args[1]):
            k = self.split_sides.get(j)
            if k:
                # the layers read this side in k pieces along its first dimension (their inputs are its rows): the
                # pieces are the boundary tensors
                sides += self.split(n, v, next(i for i, d in enumerate(v.dims) if d is not None), k, keep=True)
            else:
                sides.append(v)
        ends = []
        for v in [args[0], *sides]:
            t = self.tensor_of(v)
            if [_expand(d) for d in self.stored(v)] != [_expand(d) for d in self.tensors[t]["dims"]]:
                # stored in another order than the layers read it (a patchify's channel-first output): a copy in the
                # layers' order is the boundary tensor
                y = self.out(v.dims, v.dtype, "copy", v.bcast)
                self.rec("elementwise", [t], [y.tensor], fn="copy")
                v = y
            ends.append(v)
        self.marker = (ends[0], ends[1:], len(self.recs))
        self.atomic += [d for v in ends for d in self.stored(v)]
        return ends[0]

    # ---------------------------------------------------------------------------------------------- embeddings
    def op_embedding(self, n, args, kwargs):
        """the table's row ids enter as an arange input (one per table axis: vid, vid2, ...); the indices' values range
        over the table's rows (int_init)"""
        w, idx = args[0], args[1]
        voc = _expand(w.dims[0])[0]
        ids = self.row_ids(voc)
        it = self.tensor_of(idx)
        self.int_range[it] = voc.size
        y = self.out(list(idx.dims) + [w.dims[1]], self.act_dtype, "emb")
        self.rec("rowwise", [self.tensor_of(w, "w"), it, ids], [y.tensor], contract=[voc], fn="embed", reduce_axis=voc)
        return y

    def row_ids(self, voc):
        """the arange input holding the ids of axis voc's rows (one per such axis: vid, vid2, ...)"""
        ids = next((t for t, (k, a, _) in self.sources.items() if k == "arange" and _find(a) is _find(voc)), None)
        if ids is None:
            ids = "vid" + (str(sum(k == "arange" for k, _, _ in self.sources.values()) + 1)
                           if any(k == "arange" for k, _, _ in self.sources.values()) else "")
            self.tensors[ids] = dict(dims=[(voc,)], dtype="int32", role="input")
            self.sources[ids] = ("arange", voc, None)
        return ids

    def op_embedding_dense_backward(self, n, args, kwargs):
        """the gradient of the table an embedding of these indices read (the one of that many rows): dW[v, e] =
        sum_t grad[t, e] (index[t] == v), the einsum embed_dw"""
        grad, idx, rows, pad, by_freq = args[:5]
        it = self.tensor_of(idx)
        vocs = {_find(r.spec["reduce_axis"]) for r in self.recs if r.kind == "rowwise" and r.spec.get("fn") == "embed"
                and r.ins[1] == it and _find(r.spec["reduce_axis"]).size == rows}
        if len(vocs) != 1 or pad >= 0 or by_freq:
            raise Unsupported(f"{n.name}: the gradient of other than one embedding of these indices (without a padding "
                              "row or frequency scaling)")
        voc, = vocs
        for a, b in zip(grad.dims, idx.dims):
            if a is not None:
                _unify(a, b)
        y = self.out([(voc,), grad.dims[-1]], grad.dtype, "dw")
        self.rec("einsum", [self.tensor_of(grad), it, self.row_ids(voc)], [y.tensor],
                 contract=[x for d in idx.dims if d is not None for x in d], fn="embed_dw")
        return y

    def op_embedding_bag(self, n, args, kwargs):
        """bags of one size (offsets = arange(0, N, k)): the embedding of the indices viewed as [N / k, k], summed
        (mode 0) or averaged (mode 1) over the bag"""
        w, idx, offsets = args[0], args[1], args[2]
        mode = args[4] if len(args) > 4 else 0
        weights = args[6] if len(args) > 6 else None
        last = args[7] if len(args) > 7 else False
        if offsets is None or offsets.const is None or weights is not None or last or mode not in (0, 1):
            raise Unsupported(f"{n.name}: embedding_bag other than equal bags without per-sample weights (sum / mean)")
        total = math.prod(x.size for x in _expand([y for d in idx.dims if d is not None for y in d]))
        off = offsets.const.long().reshape(-1)
        k = total // max(1, off.numel())
        if not torch.equal(off, torch.arange(0, total, k)):
            raise Unsupported(f"{n.name}: embedding_bag with bags of different sizes")
        e = self.op_embedding(n, (w, self.regroup(n.name, idx, [total // k, k] if k > 1 else [total])), {})
        if k == 1:
            return (e, None, None, None)
        y = self.reduction(n, "sum", e, 1, False)
        return (y if mode == 0 else self.scalar(n, "mul", y, 1.0 / k), None, None, None)

    def op_stack(self, n, args, kwargs):
        """the `stack` local function (a new axis over the inputs); its leading dimensions shared by every input are
        the shard axes"""
        vs, dim = args[0], (args[1] if len(args) > 1 else kwargs.get("dim", 0))
        for v in vs[1:]:
            for a, b in zip(vs[0].dims, v.dims):
                _unify(a, b)
        ts = [self.tensor_of(v) for v in vs]
        for v, t in zip(vs, ts):
            if [_expand(d) for d in self.stored(v)] != [_expand(d) for d in self.tensors[t]["dims"]]:
                raise Unsupported(f"{n.name}: stack of a view in another dimension order")
        d = dim % (len(vs[0].dims) + 1)
        dims = list(vs[0].dims)
        dims.insert(d, (_Leaf(len(vs), n.name),))
        keep = [x[0] for x in vs[0].dims[:d] if x is not None and len(_expand(x)) == 1]
        y = self.out(dims, self.wide(vs, vs[0].dtype), "stack")
        self.rec("local_map", ts, [y.tensor], fn="stack", shard_axes=keep, dim=len([x for x in dims[:d] if x is not None]))
        return y

    def op_index(self, n, args, kwargs):
        """Advanced indexing of consecutive dimensions by broadcast integer indices."""
        x, idx = args[0], list(args[1])
        pos = [i for i, t in enumerate(idx) if t is not None]
        if not pos or pos != list(range(pos[0], pos[-1] + 1)):
            raise Unsupported(f"{n.name}: indexing of non-consecutive dimensions")
        if x.bcast or any(x.dims[i] is None for i in pos):
            raise Unsupported(f"{n.name}: advanced indexing requires stored axes")
        if any(n.args[1][i].meta["val"].dtype not in (torch.int32, torch.int64) for i in pos):
            raise Unsupported(f"{n.name}: indexing requires integer coordinates")
        xt = self.tensor_of(x)
        ivs = [idx[i] for i in pos]
        if any(v.bcast for v in ivs):
            raise Unsupported(f"{n.name}: advanced indexing of expanded coordinates")
        for v in ivs[1:]:
            for a, b in zip(ivs[0].dims[::-1], v.dims[::-1]):
                _unify(a, b)
        its = [self.tensor_of(v, "ix") for v in ivs]
        self.index_storage(n, (x, xt), *zip(ivs, its))
        dims = list(x.dims[:pos[0]]) + list(ivs[0].dims) + list(x.dims[pos[-1] + 1:])
        keep = [d[0] for d in x.dims[:pos[0]] if d is not None and len(_expand(d)) == 1]
        first = len([d for d in x.dims[:pos[0]] if d is not None])
        key = (xt, tuple(its), first)
        if key in self.index_reads:
            return self.index_reads[key]
        y = self.out(dims, x.dtype, "index")
        self.rec("gather", [xt] + its, [y.tensor], fn="index", shard_axes=keep, first=first)
        self.index_reads[key] = y
        return y

    def op_index_select(self, n, args, kwargs):
        if n.target != torch.ops.aten.index_select.default:
            raise Unsupported(f"{n.name}: index_select requires the tensor-returning overload")
        x, dim, idx = args
        xt, it = (self.tensor_of(v) for v in (x, idx))
        dim = self.index_axis(n, x, dim)
        if (len(idx.dims) != 1 or idx.bcast or x.bcast
                or n.args[2].meta["val"].dtype not in (torch.int32, torch.int64)):
            raise Unsupported(f"{n.name}: index_select requires a vector of integer coordinates")
        self.index_storage(n, (x, xt), (idx, it))
        first = sum(d is not None for d in x.dims[:dim])
        key = (xt, it, first)
        if key in self.index_reads:
            return self.index_reads[key]
        dims = [*x.dims]
        dims[dim] = idx.dims[0]
        y = self.out(dims, x.dtype, "index")
        self.rec("gather", [xt, it], [y.tensor], fn="index_select", dim=first, point=idx.dims[0] is None,
                 shard_axes=[a for i, d in enumerate(x.dims) if i != dim and d is not None for a in _expand(d)])
        self.index_reads[key] = y
        return y

    def index_axis(self, n, v, dim):
        if not -len(v.dims) <= dim < len(v.dims) or v.dims[dim] is None:
            raise Unsupported(f"{n.name}: indexing requires a stored axis")
        return dim % len(v.dims)

    def index_storage(self, n, *operands):
        for v, t in operands:
            if [_expand(d) for d in self.stored(v)] != [_expand(d) for d in self.tensors[t]["dims"]]:
                raise Unsupported(f"{n.name}: indexing of reordered storage")

    def op_scatter(self, n, args, kwargs):
        return self.scatter(n, args, kwargs, inplace=False)

    def op_scatter_(self, n, args, kwargs):
        return self.scatter(n, args, kwargs, inplace=True)

    def op_index_copy(self, n, args, kwargs):
        return self.index_copy(n, args, inplace=False)

    def op_index_copy_(self, n, args, kwargs):
        return self.index_copy(n, args, inplace=True)

    def index_copy(self, n, args, *, inplace):
        if n.target not in (torch.ops.aten.index_copy.default, torch.ops.aten.index_copy_.default):
            raise Unsupported(f"{n.name}: index_copy requires the tensor-returning overload")
        x, dim, idx, src = args
        xt, it, st = (self.tensor_of(v) for v in (x, idx, src))
        dim = self.index_axis(n, x, dim)
        shape, ishape, sshape = (tuple(arg.meta["val"].shape) for arg in (n.args[0], *n.args[2:]))
        if (len(ishape) != 1 or len(sshape) != len(shape) or ishape[0] != sshape[dim]
                or n.args[2].meta["val"].dtype != torch.int64 or x.dtype != src.dtype
                or any(a != b for i, (a, b) in enumerate(zip(shape, sshape)) if i != dim)
                or x.bcast or src.bcast or idx.bcast or self.tensors[it]["dtype"] != "int64"):
            raise Unsupported(f"{n.name}: index_copy requires full non-indexed axes and a preserved int64 index")
        self.index_storage(n, (x, xt), (idx, it))
        if [_expand(d) for d in self.stored(src)] != [_expand(d) for d in self.tensors[st]["dims"]]:
            src = self.elementwise(n, "copy", [src], dtype=src.dtype)
            st = src.tensor
        for i, (a, b) in enumerate(zip(x.dims, src.dims)):
            if i != dim and a is not None:
                _unify(a, b)
        if idx.dims[0] is not None:
            _unify(idx.dims[0], src.dims[dim])
        return self.indexed_write(n, x, (xt, it, st), dim, inplace, fn="index_copy", point=ishape[0] == 1)

    def scatter(self, n, args, kwargs, *, inplace):
        """Tensor-source scatter with complete non-indexed dimensions."""
        source_ops = (torch.ops.aten.scatter.src, torch.ops.aten.scatter_.src)
        if n.target not in source_ops or len(args) != 4 or kwargs:
            raise Unsupported(f"{n.name}: scatter requires a tensor source and no reduction")
        x, dim, idx, src = args
        xt, it, st = (self.tensor_of(v) for v in (x, idx, src))
        shape, ishape, sshape = (tuple(arg.meta["val"].shape) for arg in (n.args[0], *n.args[2:]))
        dim = self.index_axis(n, x, dim)
        if (len(ishape) != len(shape) or ishape != sshape or src.dtype != x.dtype
                or n.args[2].meta["val"].dtype != torch.int64 or shape[dim] < 2
                or any(a != b for i, (a, b) in enumerate(zip(shape, ishape)) if i != dim)):
            raise Unsupported(f"{n.name}: scatter requires matching source and index shapes and full non-indexed axes")
        self.index_storage(n, (x, xt), (idx, it), (src, st))
        if x.bcast or src.bcast:
            raise Unsupported(f"{n.name}: scatter destination and source must have dense storage")
        if self.tensors[it]["dtype"] != "int64":
            raise Unsupported(f"{n.name}: scatter requires a preserved int64 index")
        for i, (a, b, c) in enumerate(zip(x.dims, src.dims, idx.dims)):
            if i != dim and a is not None:
                _unify(a, b)
            if b is not None:
                _unify(b, c)
        source_dims = [tuple(map(_find, _expand(d))) for d in self.stored(src)]
        index_dims = [tuple(map(_find, _expand(d))) for d in self.stored(idx)]
        index_broadcast = tuple(i for i, d in enumerate(source_dims) if d not in index_dims)
        if index_dims != [d for i, d in enumerate(source_dims) if i not in index_broadcast]:
            raise Unsupported(f"{n.name}: scatter index broadcasts part of a stored axis")
        return self.indexed_write(n, x, (xt, it, st), dim, inplace, fn="scatter", point=ishape[dim] == 1,
                                  index_broadcast=index_broadcast)

    def indexed_write(self, n, x, inputs, dim, inplace, **spec):
        xt, it, st = inputs
        if inplace:
            val = n.args[0].meta["val"]
            storage = StorageWeakRef(val.untyped_storage())
            owners = [v.tensor for m, v in self.vals.items() if m.op == "placeholder" and isinstance(v, _V)
                      and StorageWeakRef(m.meta["val"].untyped_storage()) == storage]
            if (owners != [xt] or self.tensors[xt]["role"] != "input"
                    or val.numel() * val.element_size() != val.untyped_storage().nbytes()
                    or xt in (it, st) or any(xt in r.ins for r in self.recs)):
                raise Unsupported(f"{n.name}: in-place scatter requires an unshared input destination")
        kept = [d for i, d in enumerate(x.dims) if i != dim and d is not None]
        indexed = x.dims[dim]
        if inplace and spec["fn"] == "index_copy" and spec["point"] and indexed is not None and len(_expand(indexed)) == 1:
            kept.append(indexed)
        y = self.out(x.dims, x.dtype, "scatter")
        self.rec("scatter", inputs, [y.tensor], inplace=inplace, dim=sum(d is not None for d in x.dims[:dim]),
                 shard_axes=[a for d in kept for a in _expand(d)], **spec)
        if inplace:
            self.mutations[xt] = y.tensor
            self.rebind_storage(n, x, y)
        return y

    # ---------------------------------------------------------------------------------------------- in-place writes
    def op_add_(self, n, args, kwargs):
        """Elide writes to a private temporary whose updated storage no later node observes."""
        if n.users:
            raise Unsupported(f"{n.name}: a live in-place add")
        storage = StorageWeakRef(n.args[0].meta["val"].untyped_storage())
        for m in self.vals:
            val = m.meta.get("val")
            if isinstance(val, torch.Tensor) and StorageWeakRef(val.untyped_storage()) == storage:
                if m.op == "placeholder" or any(self.pos[u] > self.pos[n] for u in m.users):
                    raise Unsupported(f"{n.name}: an observable in-place add")
        return args[0]

    def op_zeros_like(self, n, args, kwargs):
        """zeros of its argument's shape: a constant parameter holding them, taken as a tensor (its views relabel it, not
        evaluated as constants), so a write into one of its views (copy_: the recurrent rule's output buffer) rebinds
        them all"""
        val = n.meta["val"]
        v = _V(None, self.new_dims(val.shape, n.name), "int32" if _is_int(val) else self.wide(args[:1], self.act_dtype),
               const=torch.zeros(val.shape, dtype=val.dtype))
        t = self.tensor_of(v, "zeros")
        self.tensors[t]["dtype"] = v.dtype
        return _V(t, v.dims, v.dtype)

    def op_copy_(self, n, args, kwargs):
        """dst.copy_(src), an in-place write.  The trace's values are SSA: every traced view of dst's storage (the nodes
        whose fake values share it -- dst's base and its views) is rebound to src broadcast into its dimensions, for the
        readers after the write and the outputs (a state returned after its update).  The write must cover the whole
        storage; a write of part of a tensor, or a view of part of the storage read after the write, is Unsupported"""
        dst, src = args[0], args[1]
        val = n.args[0].meta["val"]
        if isinstance(dst, _Hole):
            return self.fill(n, dst, src)
        store = val.untyped_storage()
        if val.numel() * val.element_size() != store.nbytes():
            raise Unsupported(f"{n.name}: an in-place write of part of a tensor")
        if not isinstance(src, _V) or _is_int(val) != _is_int(n.args[1].meta["val"]):
            raise Unsupported(f"{n.name}: an in-place write of a scalar, or across integer and floating types")
        for a, b in zip(reversed(dst.dims), reversed(src.dims)):
            if a is not None and b is not None:
                _unify(a, b)
        t = self.tensor_of(src)
        if self.tensors[t]["dtype"] != dst.dtype:
            # (stored in dst's precision: an fp32 value written into an act_dtype buffer is a copy, its rounding)
            c = self.out(src.dims, dst.dtype, "cast", src.bcast)
            self.rec("elementwise", [t], [c.tensor], fn="copy")
            t = c.tensor
        self.rebind_storage(n, dst, _V(t, src.dims, dst.dtype, bcast=src.bcast))
        return self.vals[n.args[0]]

    def op_new_empty(self, n, args, kwargs):
        return _Empty()

    op_empty_like = op_new_empty

    def fill(self, n, hole, src):
        """One write into a slice of an uninitialized tensor (a floating value in another precision: a copy into the
        tensor's, as copy_).  When the writes cover the sliced dimension, the tensor is their concatenation in position
        order -- or, for writes of every s-th position from the offsets 0 .. s-1, their interleave: the dimension as
        (positions, s), the s-wide axis a concat of the writes as point components, merged into the dimension by a view
        (cut, so materialized, when the dimension must be one axis); a tensor left partly unwritten keeps no value, so
        reading it is an error."""
        whole = n.args[0].args[0].meta["val"]
        writes = self.vals[hole.base].writes
        dim, start, end, step = hole.place
        if (isinstance(src, _V) and self.preserve_float_casts and not _is_int(whole)
                and src.dtype != self.storage_dtype(whole)):
            src = self.elementwise(n, "copy", [src], dtype=self.storage_dtype(whole))
        if (not isinstance(src, _V) or src.dtype != self.storage_dtype(whole) or len(src.dims) != whole.dim()
                or any(d != dim or st != step or (start < e and s < end if step == 1 else s == start)
                       for d, s, e, st in writes)):
            raise Unsupported(f"{n.name}: a write into an uninitialized tensor that is not one slice of one dimension, "
                              "written once with a value of the tensor's rank and dtype")
        writes[hole.place] = src
        order = sorted(writes)
        if step == 1 and [s for _, s, _, _ in order] == [0, *(e for _, _, e, _ in order)][:-1] \
                and order[-1][2] == whole.shape[dim]:
            self.vals[hole.base] = self.cat(n, [writes[k] for k in order], dim)
        elif step != 1 and [s for _, s, _, _ in order] == list(range(step)):
            y = self.cat(n, [_V(w.tensor, w.dims[:dim + 1] + [None] + w.dims[dim + 1:], w.dtype, bcast=w.bcast)
                             for w in (writes[k] for k in order)], dim + 1)
            merged = (*_expand(y.dims[dim]), *y.dims[dim + 1])
            v = _V(y.tensor, y.dims[:dim] + [merged] + y.dims[dim + 2:], y.dtype, bcast=y.bcast)
            if n.name in self.cuts:
                v = self.materialize(n, v, list(whole.shape))
            else:
                self.view_touch[n.name] = set(merged)
            self.vals[hole.base] = v
        return hole

    def rebind_storage(self, n, dst, value):
        store = n.args[0].meta["val"].untyped_storage()
        space = {_find(x) for d in dst.dims if d is not None for x in _expand(d)}
        held = {_find(x) for d in self.stored(value) for x in _expand(d)}
        key = StorageWeakRef(store)
        for m, v in list(self.vals.items()):
            mv = m.meta.get("val")
            if not isinstance(v, _V) or not isinstance(mv, torch.Tensor) or StorageWeakRef(mv.untyped_storage()) != key:
                continue
            if mv.numel() * mv.element_size() == store.nbytes() and {_find(x) for d in self.stored(v)
                                                                      for x in _expand(d)} <= space:
                bcast = frozenset(x for d in v.dims if d is not None for x in _expand(d) if _find(x) not in held)
                self.vals[m] = _V(value.tensor, v.dims, v.dtype, bcast=bcast)
            elif any(self.pos[u] > self.pos[n] for u in m.users):
                raise Unsupported(f"{n.name}: {m.name}, a view of part of the written tensor, is read after the write")


def _joint(ep, loss):
    """the exported program's joint forward-backward graph (AOTAutograd) with no decomposition table, so an attention
    and its backward stay one op each (torch.export.experimental._export_forward_backward builds the same program with
    the core ATen table, which splits the attention's forward)"""
    from torch.export.experimental import _copy_graph_module_and_signature, _remove_detach_pass
    from torch.export.exported_program import _decompose_exported_program
    joint = _decompose_exported_program(ep, cia_to_decomp={}, python_decomp_table={}, joint_loss_index=loss,
                                        decompose_custom_triton_ops=False)
    gm, signature = _copy_graph_module_and_signature(joint)
    _remove_detach_pass(gm, signature)
    return joint._update(gm, signature)


def trace(module, args, kwargs=None, *, mesh=(("u", 8),), names=None, act_dtype="bf16", name=None, input_names=None,
          output_names=None, layer=False, int_ranges=None, part=None, boundary=None, split_sides=None,
          input_dtypes=None, preserve_float_casts=False, joint_loss=None):
    """module(*args) as a Graph over `mesh`.  The module may live on the meta device (shapes only; an integer buffer
    must have its values).
      names        {argument index or placeholder name: axis names of its dimensions} (None entries: generated)
      input_names  {argument index: graph tensor name}; output_names {output index: graph tensor name}
      layer        the graph is one layer of a periodic stack (search/periodic.stitch): every other op / tensor name
                   ends in the layer token _0 and carries no other '_<digits>' token
      int_ranges   {argument index: exclusive bound of an integer argument's values} (tools/run's random inputs)
      input_dtypes {argument index: dtype} of a floating argument other than act_dtype ("fp32": a recurrent state kept
                   in fp32); what it reaches is fp32 (_Tracer.wide) until a cast to a 16-bit float
      part         'head' | 'tail': the module's repeated layers replaced by a Stream, the graph of what precedes it
                   (its outputs: the stream and the sides) or of what follows it (its inputs: those and any other tensor
                   the head computed)
      boundary     with part: [(graph tensor name, axis names, {axis: flags})] of the stream and each side, in the
                   Stream's order: the layer graph's names of their stored axes and the flags it gives them (CAUSAL
                   from its attention); a side in split_sides is k entries, its pieces; an axis the layer stores as a
                   product (a strided slice refined it) is (name, ((part name, size), ...)), refined so in the end
      split_sides  with part: {side index: k}: the layers read that side in k row pieces of its first dimension
      joint_loss   the index of the module's scalar loss output: the graph is one training step -- the forward (phase
                   fwd), the backward AOTAutograd derives from it (bwd: the loss's gradient of every parameter) and an
                   Adam update of every parameter (opt, mesh/semantics.ADAM); its outputs are the module's"""
    if joint_loss is not None and not preserve_float_casts:
        raise Unsupported("a joint graph is traced with preserve_float_casts (_merge_chains merges forward ops only)")
    if joint_loss is None:
        module.eval()
    ep = torch.export.export(module, tuple(args), kwargs=kwargs or {}, strict=False)
    if joint_loss is not None:
        ep = _joint(ep, joint_loss)
    cuts = set()
    while True:
        tr = _Tracer(ep, names, act_dtype, cuts, preserve_float_casts)
        tr.split_sides = split_sides or {}
        tr.input_dtypes = input_dtypes or {}
        try:
            tr.run()
            # (a view after an attention may still have split or merged its axes)
            if all(len(_expand(d)) == 1 for d in tr.atomic):
                break
        except _Cut:
            pass
        # a view that made such an axis several leaves is materialized: the last one (in program order, the nearest to
        # the reader) whose touched leaves hold all of the axis's -- else the last that touched any of them
        found = set()
        for d in tr.atomic:
            leaves = set(_expand(d))
            if len(leaves) > 1:
                views = [(v, set(_expand(list(touched)))) for v, touched in reversed(tr.view_touch.items())]
                found |= {next((v for v, touched in views if leaves <= touched),
                               next((v for v, touched in views if leaves & touched), None))}
        found.discard(None)
        if not found - cuts:
            raise Unsupported("an attention or row axis is split or merged by no view this trace can materialize")
        cuts |= found
    if part is not None and tr.marker is None:
        raise Unsupported("part: the module has no Stream in place of its layers")
    g = _emit(tr, mesh, name or type(module).__name__, input_names or {}, output_names or {}, layer,
              int_ranges or {}, part, boundary or [])
    if part is None and not layer:
        g = _share_axes(g)
    return g if preserve_float_casts else _merge_chains(g)


def _separate_contractions(tr):
    """a contraction whose contracted axis is also a free axis of its output (unification made a square weight's two
    features one axis: Wan's time projection, whose input and output features are both the model dimension): the
    weight's contracted dimension takes a fresh axis, and the activation is read through a copy under that axis (a
    library operand has one view of its tensor).  Contractions of one activation over the same axis (the time
    projection's row pieces, tracer.split) share that copy and so that axis: identical copies, and a kernel fusing
    several of them contracts one axis, not one independent axis per piece"""
    recs, cut = [], tr.marker[2] if tr.marker else None
    shared = {}                         # (activation, contracted leaf, before the cut) -> (fresh leaf, its copy)
    for i, r in enumerate(tr.recs):
        if r.kind == "einsum":
            free = {_find(x) for t in r.outs for d in tr.tensors[t]["dims"] for x in _expand(d)}
            for leaf in [x for x in dict.fromkeys(_find(y) for y in _expand(r.contract)) if x in free]:
                def hits_of(t):
                    return [j for j, d in enumerate(tr.tensors[t]["dims"]) if any(_find(x) is leaf for x in _expand(d))]
                acts = [t for t in r.ins if hits_of(t) and tr.tensors[t]["role"] != "param"]
                key = (acts[0], leaf, cut is not None and i < cut) if len(acts) == 1 else None
                fresh, copy = shared.get(key, (None, None))
                if fresh is None:
                    fresh = _Leaf(leaf.size, leaf.hint + "_c", leaf.rank)
                    fresh.flags |= leaf.flags
                ins = []
                for t in r.ins:
                    dims = tr.tensors[t]["dims"]
                    hits = hits_of(t)
                    if not hits:
                        ins.append(t)
                    elif tr.tensors[t]["role"] == "param":
                        # (a weight: its last dimension of that axis is the contracted one, [out, in])
                        j = hits[-1]
                        dims[j] = tuple(fresh if _find(x) is leaf else x for x in _expand(dims[j]))
                        ins.append(t)
                    elif copy is not None:
                        ins.append(copy)
                    else:
                        c = tr.fresh([tuple(fresh if _find(x) is leaf else x for x in _expand(d)) for d in dims],
                                     tr.tensors[t]["dtype"], base="view")
                        cp = _Rec(f"elementwise{len(tr.recs) + len(recs)}c", "elementwise", [t], [c],
                                  spec=dict(fn="copy", rename={t: {leaf: fresh}}), phase=r.phase)
                        recs.append(cp)
                        tr.prod[c] = cp
                        if cut is not None and i < cut:
                            cut += 1
                        if key is not None:
                            shared[key] = (fresh, c)
                        ins.append(c)
                r.ins = ins
                r.contract = [fresh if _find(x) is leaf else x for x in _expand(r.contract)]
        recs.append(r)
    tr.recs = recs
    if tr.marker:
        tr.marker = (tr.marker[0], tr.marker[1], cut)


def _split_row_norms(tr):
    """a layernorm / rmsnorm whose normalized dimension is several axes (a view split it after the norm): the mean
    (square) as one rowwise sum per axis, in fp32, then the elementwise normalization -- the same function; one-axis
    norms keep the rowwise layernorm / rmsnorm leaf"""
    from autokernel.mesh.semantics import EPS
    recs, cut = [], tr.marker[2] if tr.marker else None
    for i, r in enumerate(tr.recs):
        if "reduce_leaves" not in r.spec:
            recs.append(r)
            continue
        leaves = _expand(list(r.spec.pop("reduce_leaves")))
        if len(leaves) == 1:
            r.spec = dict(fn=r.spec.pop("fn"), reduce_axis=leaves[0], **r.spec)     # (the one-axis norm as before)
            recs.append(r)
            continue
        # the axes stored as one dimension of both the input and the output (a q / k projection's features, split into
        # heads by a later view): one norm over that product axis (mesh/semantics: the mean over all its parts)
        same = [_find(x) for x in leaves]

        def stored_as_one(t):
            return any([_find(y) for y in _expand(d)] == same for d in tr.tensors[t]["dims"])
        if stored_as_one(r.ins[0]) and stored_as_one(r.outs[0]):
            r.spec = dict(fn=r.spec.pop("fn"), reduce_axis=_Dim(leaves), **r.spec)
            recs.append(r)
            continue
        new = []
        x, rest, y = r.ins[0], list(r.ins[1:]), r.outs[0]
        dims, dt = tr.tensors[x]["dims"], tr.tensors[x]["dtype"]
        N = math.prod(x_.size for x_ in leaves)

        def op(kind, ins, out_dims, dtype, base, **spec):
            t = tr.fresh(out_dims, dtype, base=base)
            rec = _Rec(f"{r.name}{base}{len(new)}", kind, list(ins), [t], list(spec.pop("contract", [])), spec, r.phase)
            new.append(rec)
            tr.prod[t] = rec
            return t

        def mean(t):
            cur, cur_dims = t, dims
            for leaf in reversed(leaves):
                cur_dims = [d for d in ([y_ for y_ in _expand(d) if _find(y_) is not _find(leaf)] for d in cur_dims) if d]
                cur = op("rowwise", [cur], cur_dims, "fp32", "sum", contract=[leaf], fn="sum", reduce_axis=leaf)
            return op("elementwise", [cur], cur_dims, "fp32", "mean", fn="scale", c=1.0 / N), cur_dims

        if r.spec["fn"] == "rmsnorm":
            eps = EPS
            sq = op("elementwise", [x, x], dims, "fp32", "sq", fn="mul")
            ms, sd = mean(sq)
            xc = x
        else:
            eps = float(r.spec.get("eps", EPS))
            mu, sd = mean(x)
            xc = op("elementwise", [x, mu], dims, dt, "xc", fn="sub")
            ms, sd = mean(op("elementwise", [xc, xc], dims, "fp32", "sq", fn="mul"))
        rstd = op("elementwise", [op("elementwise", [ms], sd, "fp32", "eps", fn="addc", c=eps)], sd, "fp32", "rstd",
                  fn="rsqrt")
        gain = rest.pop(0) if (r.spec["fn"] == "rmsnorm" and rest) or r.spec.get("gain") else None
        bias = rest.pop(0) if r.spec.get("bias") else None
        last = [z for z in (gain, bias) if z is not None]
        cur = op("elementwise", [xc, rstd], dims, dt, "norm", fn="mul") if last else None
        if gain is not None:
            cur = op("elementwise", [cur, gain], dims, dt, "gain", fn="mul") if bias is not None else cur
        # the last op writes the norm's own output tensor
        if bias is not None:
            fin = _Rec(f"{r.name}fin", "elementwise", [cur, bias], [y], [], dict(fn="add"), r.phase)
        elif gain is not None:
            fin = _Rec(f"{r.name}fin", "elementwise", [cur, gain], [y], [], dict(fn="mul"), r.phase)
        else:
            fin = _Rec(f"{r.name}fin", "elementwise", [xc, rstd], [y], [], dict(fn="mul"), r.phase)
        new.append(fin)
        tr.prod[y] = fin
        recs += new
        if cut is not None and i < cut:
            cut += len(new) - 1
    tr.recs = recs
    if tr.marker:
        tr.marker = (tr.marker[0], tr.marker[1], cut)


def _integer_zero_aliases(tr, cut, visible):
    """Replace internal additions of scalar integer zero with their other operand."""
    aliases = {}
    for r in tr.recs[cut:]:
        r.ins[:] = [aliases.get(t, t) for t in r.ins]
        if r.kind != "elementwise" or r.spec != {"fn": "add"} or len(r.ins) != 2 or len(r.outs) != 1:
            continue
        y, = r.outs
        dtype = tr.tensors[y]["dtype"]
        if y in visible or dtype not in ("int32", "int64") or any(
                tr.tensors[t]["dims"] or tr.tensors[t]["dtype"] != dtype for t in (*r.ins, y)):
            continue
        for zero, x in (r.ins, r.ins[::-1]):
            c = tr.consts.get(zero)
            if x not in tr.mutations and c is not None and c.item() == 0:
                aliases[y] = x
                break
    return aliases


def _fold_index_copy_views(tr, cut, order):
    """Let a point index_copy split product dimensions without materializing its source view."""
    for r in tr.recs[cut:]:
        if r.kind != "scatter" or r.spec["fn"] != "index_copy" or not r.spec["point"]:
            continue
        state, _, value = r.ins
        copy = tr.prod.get(value)
        if copy is None or order[value] < cut or copy.kind != "elementwise" or copy.spec != {"fn": "copy"}:
            continue
        source, = copy.ins
        if source in tr.mutations or tr.tensors[source]["dtype"] != tr.tensors[value]["dtype"]:
            continue
        dim = r.spec["dim"]
        dst = [_expand(d) for d in tr.tensors[state]["dims"]]
        axes = dst[:dim] + dst[dim + 1:]
        stored = [_expand(d) for d in tr.tensors[source]["dims"]]
        if axes != [_expand(d) for d in tr.tensors[value]["dims"]] or len(stored) >= len(axes):
            continue
        if [a for d in stored for a in d] != [a for d in axes for a in d]:
            continue
        if not set(accumulate(map(len, stored))) <= set(accumulate(map(len, axes))):
            continue
        # A non-leading leaf of a product dimension cannot be sharded by this source port.
        sharded = set(_expand(r.spec["shard_axes"]))
        if any(a in sharded and INNER not in a.flags for d in stored for a in d[1:]):
            continue
        r.ins[2] = source


def _emit(tr, mesh, name, input_names, output_names, layer, int_ranges, part, boundary):
    _split_row_norms(tr)
    g = Graph(name, Mesh(tuple(mesh)))
    g.numerics_version = int(tr.preserve_float_casts)
    for leaf, flag in tr.flags:
        for x in _expand([leaf]):
            x.flags.add(flag)
    cut = 0
    fixed = {}
    if part is not None:
        x, sides, _ = tr.marker
        ends = [x] + sides
        named = {}
        for (tname, axes, flags), v in zip(boundary, ends):
            fixed[tr.tensor_of(v)] = tname
            for d, a in zip(tr.stored(v), axes):
                if isinstance(a, tuple):
                    parts = [_Leaf(size, p) for p, size in a[1]]
                    _unify(list(d), parts)
                    pairs = [(p, x) for (p, _), x in zip(a[1], parts)]
                else:
                    pairs = [(a, leaf) for leaf in _expand(d)]
                for a, leaf in pairs:
                    # one layer axis, one axis: the layer graph unified them (an end may never combine the two tensors)
                    if a in named:
                        _union(named[a], leaf)
                    named[a] = leaf
                    leaf = _find(leaf)
                    leaf.hint, leaf.rank = a, 4
                    leaf.flags |= set(flags.get(a, ()))
    _separate_contractions(tr)
    if part is not None:
        cut = tr.marker[2]
        # tensors the head computes and the tail reads besides the boundary (DiT's / Wan's timestep embedding in the
        # final layer): head outputs and tail inputs under one name
        at = {o: i for i, r in enumerate(tr.recs) for o in r.outs}
        live_all, need = set(), [v.tensor for v in tr.outputs if isinstance(v, _V) and v.tensor is not None]
        while need:
            t = need.pop()
            if t not in live_all:
                live_all.add(t)
                if t in tr.prod:
                    need += tr.prod[t].ins
        bound = {v.tensor for v in ends}
        crossing = sorted({t for i, r in enumerate(tr.recs) if i >= cut and any(o in live_all for o in r.outs)
                           for t in r.ins if at.get(t, cut) < cut and t not in bound})
        for t in crossing:
            fixed[t] = "end_" + re.sub(r"_(\d+)(?=_|$)", r"\1", t)
        if part == "head":
            tr.outputs = ends + [_V(t, list(tr.tensors[t]["dims"]), tr.tensors[t]["dtype"]) for t in crossing]
            cut = 0
    order = {o: i for i, r in enumerate(tr.recs) for o in r.outs}
    outputs, module = [], []                     # graph outputs; per module output, its tensor or [(piece, rows)]
    for entry in tr.outputs:
        pieces = []
        for v, rows in (entry if isinstance(entry, list) else [(entry, None)]):
            stored, own = tr.stored(v), tr.tensors[v.tensor]["dims"]
            if [_expand(d) for d in stored] != [_expand(d) for d in own] or v.tensor in outputs:
                # the output's dimension order is not its tensor's (or one tensor is two outputs): a copy in the order
                # the module returns
                y = tr.fresh(stored, v.dtype, base="out")
                tr.rec("elementwise", [v.tensor], [y], fn="copy")
                order[y] = len(tr.recs) - 1
                if v.tensor in fixed:
                    fixed[y] = fixed.pop(v.tensor)
                outputs.append(y)
            else:
                outputs.append(v.tensor)
            pieces.append((outputs[-1], rows))
        module.append(pieces if isinstance(entry, list) else outputs[-1])
    for i, _ in tr.grads:
        tr.tensors[module[i]]["role"] = "grad"
    if any(t not in outputs for t in tr.mutations.values()):
        raise Unsupported("an in-place indexed update must directly return its updated state")
    aliases = _integer_zero_aliases(tr, cut, set(outputs) | fixed.keys())
    _fold_index_copy_views(tr, cut, order)
    # what the graph computes: back from its outputs; a tail stops at the Stream (what precedes it is an input)
    live, need, entering = set(), list(outputs), set()
    while need:
        t = need.pop()
        if t in live:
            continue
        live.add(t)
        r = tr.prod.get(t)
        if r is not None and order[t] >= cut:
            need += r.ins + r.outs
        elif r is not None:
            entering.add(t)
    for t in entering:
        tr.tensors[t]["role"] = "input"
        tr.sources[t] = ("input", None, None)
    # graph names: the given input / output / boundary names; the others without '_<digits>' tokens, and in a layer
    # graph each with the layer token _0 (search/periodic.layer_rename maps it to _l)
    fixed.update({t: input_names[s[1]] for t, s in tr.sources.items()
                  if s[0] == "input" and s[1] in input_names and not s[2]})
    # an input read in row pieces: piece i is <its name>p<i> (a head part produces them under these names)
    fixed.update({t: f"{input_names[s[1]]}p{s[2][1] // (s[2][2] - s[2][1])}" for t, s in tr.sources.items()
                  if s[0] == "input" and s[1] in input_names and s[2]})
    fixed.update({t: output_names[i] for i, t in enumerate(module) if i in output_names and isinstance(t, str)})

    def plain(x):
        x = re.sub(r"_(\d+)(?=_|$)", r"\1", x)
        if part is not None:
            x = part + x                         # (a head's and a tail's names stay distinct in one model)
        return x + "_0" if layer else x
    tn = {t: fixed.get(t) or plain(t) for t in tr.tensors}
    if len(set(tn[t] for t in live)) != len(live):
        raise Unsupported("two graph tensors would share a name")
    names = {}

    def nm(x):
        x = _find(x)
        if x not in names:
            base = cand = re.sub(r"_(\d+)(?=_|$)", r"\1", _sanitize(x.hint))
            if part is not None and x.rank < 4:
                # an end's own axis (not a boundary axis, which the layer graph names): prefixed like the end's tensor
                # names, so the parts of one model never define one axis name two ways (search/periodic.stitch)
                base = cand = part + base
            i = 1
            while cand in g.axes:
                cand, i = f"{base}x{i}", i + 1
            names[x] = cand
            if x.comps:
                comps = tuple(nm(c) for c in x.comps)
                g.axis(cand, 0, sum_of=comps, flags=tuple(sorted(x.flags)))
            else:
                g.axis(cand, x.size, flags=tuple(sorted(x.flags)))
        return names[x]

    def axis(d):
        leaves = _expand(d)
        if len(leaves) == 1:
            return nm(leaves[0])
        parts = tuple(nm(x) for x in leaves)
        pname = "".join(parts) if len("".join(parts)) < 40 else f"prod{len(g.axes)}"
        while pname in g.axes and g.axes[pname].parts != parts:
            pname += "p"
        if pname not in g.axes:
            g.axis(pname, 0, parts=parts)
        return pname

    # the boundary tensors' axes first: they take their given names
    for t in [t for t in tr.tensors if t in fixed and t in live]:
        for d in tr.tensors[t]["dims"]:
            axis(d)
    recs = [r for i, r in enumerate(tr.recs) if i >= cut and any(o in live for o in r.outs)]
    sources, consts, int_init = {}, {}, {}
    for t, info in tr.tensors.items():
        if t not in live:
            continue
        axes = tuple(axis(d) for d in info["dims"])
        if info["role"] == "param":
            g.param(tn[t], axes, dtype=info["dtype"])
        else:
            g.tensor(tn[t], axes, dtype=info["dtype"], role=info["role"])
        if t in tr.sources:
            kind, src, rows = tr.sources[t]
            sources[tn[t]] = (kind, None if kind == "arange" else src, rows)
            if kind == "arange":
                int_init[tn[t]] = "arange"
            elif kind == "input" and info["dtype"].startswith("int"):
                bound = tr.int_range.get(t, int_ranges.get(src))
                if bound is not None:
                    int_init[tn[t]] = bound
        if t in tr.consts:
            consts[tn[t]] = tr.consts[t]

    def resolve(x):
        if isinstance(x, _Leaf):
            return nm(x)
        if isinstance(x, _Dim):
            return axis(x.leaves)
        if isinstance(x, _Window):
            from autokernel.kernel.expr import Restrict, Tensor, to_json
            read = Tensor(tn[x.tensor], tuple(nm(y) for d in tr.tensors[x.tensor]["dims"] for y in _expand(d)))
            return to_json([Restrict(read, nm(x.axis), None if x.part is None else nm(x.part), x.offset)])
        if isinstance(x, str) and x in tn:
            return tn[aliases.get(x, x)]
        if isinstance(x, dict):
            return {resolve(k): resolve(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return type(x)(resolve(y) for y in x)
        return x

    for r in recs:
        spec = {k: resolve(v) for k, v in r.spec.items() if k not in ("parts", "fn") and v != {}}
        if "fn" in r.spec:
            spec["fn"] = r.spec["fn"]
        g.op(plain(r.name), r.kind, tuple(tn[t] for t in r.ins), tuple(tn[t] for t in r.outs),
             contract=tuple(dict.fromkeys(nm(x) for x in _expand(r.contract))), spec=spec, phase=r.phase)
    if tr.grads:
        # a training step (as mesh/autodiff.py builds one): what the backward reads of the forward is saved, and every
        # parameter's gradient ends in its optimizer op, not in an output
        forward = {t for o in g.ops if o.phase == "fwd" for t in o.inputs + o.outputs}
        g.saved = {o.name: tuple(t for t in o.inputs if t in forward) for o in g.ops if o.phase == "bwd"}
        for i, w in tr.grads:
            g.tensor(tn[w] + "_next", g.tensors[tn[w]].axes, g.tensors[tn[w]].dtype, "param")
            g.op(f"opt_{tn[w]}", "elementwise", (tn[w], tn[module[i]]), (tn[w] + "_next",), spec=dict(fn="adam"),
                 phase="opt")
        ends = {module[i] for i, _ in tr.grads}
        outputs, module = ([t for t in ts if t not in ends] for ts in (outputs, module))
    g.outputs = [tn[t] for t in outputs]
    module = [tn[t] if isinstance(t, str) else [(tn[p], rows) for p, rows in t] for t in module]
    g.meta = dict(torch=dict(sources=sources, consts=consts, outputs=module), int_init=int_init)
    return g


def _merge_chains(g):
    """canonicalization: an elementwise op whose only reader is an elementwise op (and whose output is not a graph
    output) is inlined into that reader, so a chain of them is one elementwise op over the composed expression (fn
    expr, mesh/semantics) -- the granularity of the built-in graphs (rmsnorm, silu_mul), with the windows over fewer
    ops.  Concats and ops that read a tensor under renamed axes stay as they are."""
    from autokernel.kernel.expr import Tensor, replace as replace_expr, to_json, walk
    ops = [dict(name=o.name, kind=o.kind, inputs=list(o.inputs), outputs=list(o.outputs), contract=o.contract_axes,
                spec=dict(o.spec), phase=o.phase, root=o.roots.get(o.outputs[0]) if len(o.outputs) == 1 else None)
           for o in g.ops]

    def inlinable(d):
        return (d["kind"] == "elementwise" and d["root"] is not None and not d["spec"].get("rename")
                and d["spec"].get("fn") != "concat")
    merged = True
    while merged:
        merged = False
        readers = {}
        for d in ops:
            for t in set(d["inputs"]):
                readers.setdefault(t, []).append(d)
        for a in ops:
            t = a["outputs"][0] if a["outputs"] else None
            rs = readers.get(t, [])
            if not inlinable(a) or t in g.outputs or len(rs) != 1 or not inlinable(rs[0]):
                continue
            b = rs[0]
            # b reads t on t's own leaf axes (no rename): a's expression has exactly those free axes
            b["root"] = replace_expr(b["root"], {n.id: a["root"] for n in walk(b["root"])
                                                 if isinstance(n, Tensor) and n.name == t})
            b["inputs"] = list(dict.fromkeys([x for x in b["inputs"] if x != t] + a["inputs"]))
            b["spec"] = dict(fn="expr", expr=to_json([b["root"]]))
            ops.remove(a)
            merged = True
            break
    if len(ops) == len(g.ops):
        return g
    used = {t for d in ops for t in d["inputs"] + d["outputs"]} | set(g.outputs)
    h = Graph(g.name, g.mesh)
    h.numerics_version = g.numerics_version
    h.axes = dict(g.axes)
    h.tensors = {t: x for t, x in g.tensors.items() if t in used}
    h.inputs = [t for t in g.inputs if t in used]
    h.params = {t: x for t, x in g.params.items() if t in used}
    for d in ops:
        h.op(d["name"], d["kind"], tuple(d["inputs"]), tuple(d["outputs"]), contract=d["contract"], spec=d["spec"],
             phase=d["phase"])
    h.outputs = list(g.outputs)
    h.meta = g.meta
    return h


def compose(parts, mesh, name):
    """one Graph of several (graph, rename, module path) parts -- a model's head, its layers, its tail
    (search/periodic.layer_rename / end_rename map each part's op / tensor names into the model's; the module path
    prefixes its parameters' state-dict names): tensors of the same name are one tensor (the stream between parts); an
    axis of a part that another part defines differently is renamed for that part"""
    from dataclasses import replace
    g = Graph(name, Mesh(tuple(mesh)))
    meta = dict(torch=dict(sources={}, consts={}, outputs=[]), int_init={})
    produced = set()
    for k, (p, ren, path) in enumerate(parts):
        g.numerics_version = max(g.numerics_version, p.numerics_version)
        amap = {}
        for a, ax in p.axes.items():
            key = lambda x: (x.size, tuple(amap.get(q, q) for q in x.parts), x.flags, tuple(amap.get(q, q) for q in x.sum_of))  # noqa: E731
            b = a
            while b in g.axes and key(g.axes[b]) != key(ax):
                b = f"{b}q{k}"
            amap[a] = b
            if b not in g.axes:
                g.axes[b] = replace(ax, name=b, parts=tuple(amap[q] for q in ax.parts),
                                    sum_of=tuple(amap[q] for q in ax.sum_of))
        for t, ten in p.tensors.items():
            nt = ren(t)
            if nt in g.tensors:
                continue
            axes = tuple(amap[a] for a in ten.axes)
            role = ten.role
            if t in p.params:
                g.param(nt, axes, dtype=ten.dtype)
            else:
                g.tensor(nt, axes, dtype=ten.dtype, role=role)
        for o in p.ops:
            spec = _rename_spec(o.spec, ren, amap)
            g.op(ren(o.name), o.kind, tuple(map(ren, o.inputs)), tuple(map(ren, o.outputs)),
                 contract=tuple(amap[a] for a in o.contract_axes), spec=spec, phase=o.phase)
            produced.update(map(ren, o.outputs))
        pm = getattr(p, "meta", None) or {}
        meta["int_init"].update({ren(t): v for t, v in pm.get("int_init", {}).items()})
        meta["torch"]["consts"].update({ren(t): v for t, v in pm.get("torch", {}).get("consts", {}).items()})
        for t, (kind, src, rows) in pm.get("torch", {}).get("sources", {}).items():
            if kind == "param":
                meta["torch"]["sources"][ren(t)] = (kind, path + src, rows)
            elif kind == "arange" or src is not None:          # (a part's boundary inputs have no source)
                meta["torch"]["sources"].setdefault(ren(t), (kind, src, rows))
        if k == len(parts) - 1:
            meta["torch"]["outputs"] = g.outputs = [ren(t) for t in p.outputs]
    # a stream tensor produced by one part and read by the next is not an input of the model
    for t in produced:
        meta["torch"]["sources"].pop(t, None)
        if t in g.inputs:
            g.inputs.remove(t)
            g.tensors[t] = replace(g.tensors[t], role="act")
    g.meta = meta
    return g


def _share_axes(g):
    """a module traced whole (a training step's joint graph: every layer's forward and backward in one trace): leaf axes
    of one structural role that no op iterates together become one axis, as the layers of a model traced layer by layer
    and composed share theirs (compose).  No op's iteration space loses an axis, so the graph computes the same function;
    repeated layers then carry the same axis names, which subgraph clustering (search/repeated.py) compares.
    The role: colour refinement (one-dimensional Weisfeiler-Leman) -- an axis starts from its size and flags; an op's
    colour is its kind, phase, fn, port dtypes and the colours of the axes it reads and writes at each port (in the op's
    own view) and contracts; an axis's colour is refined by the multiset of (op colour, port, dimension) of its
    occurrences, until the number of colours stops growing.  Within a colour, axes are taken in order of first
    occurrence, each joining the first group none of whose members shares an op with it.  A direct sum joins with its
    components (in order; neither it nor they may share an op with the group's), which follow it."""
    from autokernel.mesh.semantics import _leaf_axes
    ids = {}

    def intern(key):
        return ids.setdefault(key, len(ids))
    leaves = [a for a, ax in g.axes.items() if not ax.parts]
    component = {c for ax in g.axes.values() for c in ax.sum_of}
    views = [[(t, _leaf_axes(g, t, op)) for t in (*op.inputs, *op.outputs)] for op in g.ops]
    occ = {a: [] for a in leaves}
    for i, ports in enumerate(views):
        for j, (_, axes) in enumerate(ports):
            for d, a in enumerate(axes):
                occ[a].append((i, j, d))
    colour = {a: intern(("axis", g.axes[a].size, tuple(sorted(g.axes[a].flags)),
                         tuple(g.axes[c].size for c in g.axes[a].sum_of))) for a in leaves}
    while True:
        ops = [intern((op.kind, op.phase, op.spec.get("fn"), tuple(g.tensors[t].dtype for t, _ in ports),
                       tuple(tuple(colour[a] for a in axes) for _, axes in ports),
                       tuple(colour[a] for a in op.contract_axes if a in colour), len(op.inputs)))
               for op, ports in zip(g.ops, views)]
        new = {a: intern((colour[a], tuple(sorted((ops[i], j, d) for i, j, d in occ[a])))) for a in leaves}
        done = len(set(new.values())) == len(set(colour.values()))
        colour = new
        if done:
            break
    # (an axis with its components: the ops of all of them)
    together = {a: {i for x in (a, *g.axes[a].sum_of) for i, _, _ in occ[x]} for a in leaves}
    groups, amap = {}, {}
    for a in sorted((a for a in leaves if together[a] and a not in component), key=lambda a: min(together[a])):
        for members in groups.setdefault(colour[a], []):
            if all(not together[a] & together[b] for b in members):
                members.append(a)
                amap[a] = members[0]
                amap.update(zip(g.axes[a].sum_of, g.axes[members[0]].sum_of))
                break
        else:
            groups[colour[a]].append([a])
    if not amap:
        return g
    # (an op spec names tensors as the keys of its "rename" and "contract_of" maps, axes elsewhere: an axis renamed
    # there would rename a tensor of its name too)
    keyed = {t for op in g.ops for field in ("rename", "contract_of") for t in (op.spec.get(field) or {})}
    if set(amap) & keyed:
        raise Unsupported(f"axes {sorted(set(amap) & keyed)} share the name of a tensor an op's spec names")
    h = Graph(g.name, g.mesh)
    h.numerics_version = g.numerics_version
    by_parts = {}
    for a, ax in g.axes.items():
        if a in amap:
            continue
        if ax.parts:
            parts = tuple(amap.get(p, p) for p in ax.parts)
            if parts in by_parts:
                amap[a] = by_parts[parts]
                continue
            by_parts[parts] = a
            h.axis(a, 0, parts=parts, flags=tuple(ax.flags))
        else:
            h.axis(a, ax.size, flags=tuple(ax.flags), sum_of=tuple(amap.get(c, c) for c in ax.sum_of))
    for t, x in g.tensors.items():
        axes = tuple(amap.get(a, a) for a in x.axes)
        if t in g.params:
            h.param(t, axes, dtype=x.dtype)
        else:
            h.tensor(t, axes, x.dtype, x.role)
    for op in g.ops:
        new = h.op(op.name, op.kind, op.inputs, op.outputs, contract=tuple(amap.get(a, a) for a in op.contract_axes),
                   spec=_rename_spec(op.spec, lambda t: t, amap), phase=op.phase)
        if len(set(new.iter_axes)) != len(set(op.iter_axes)):
            raise AssertionError(f"{op.name}: sharing axes merged two of its axes")
    h.inputs, h.outputs = list(g.inputs), list(g.outputs)
    h.saved, h.meta = dict(g.saved), g.meta
    return h


def _rename_spec(spec, ren, amap):
    def r(x):
        if isinstance(x, str):
            return amap.get(x, ren(x))
        if isinstance(x, dict):
            return {r(k): r(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return type(x)(r(y) for y in x)
        return x
    return {k: (v if k in ("fn", "approximate") else r(v)) for k, v in spec.items()}


def reference(module, args, g, kwargs=None):
    """the graph evaluated op by op (runtime/lib.reference, fp32 on the CPU) on the module's parameters and these
    arguments, against module(*args): {output tensor: max |difference| / max |module output|} (an output in pieces:
    each piece against its rows of the module's output)"""
    from autokernel.runtime.lib import reference as run_reference
    module = module.float().eval()
    state = {**dict(module.named_parameters()), **dict(module.named_buffers())}
    values = {}
    for t, (kind, src, rows) in g.meta["torch"]["sources"].items():
        if kind == "arange":
            values[t] = torch.arange(g.axes[g.tensors[t].axes[0]].size, dtype=torch.int32)
            continue
        x = args[src] if kind == "input" else state[src].detach()
        if rows is not None:
            d, a, b = rows
            x = x.narrow(d, a, b - a)
        values[t] = x.reshape([g.axes[a].size for a in g.tensors[t].axes]).clone()
    for t, x in g.meta["torch"]["consts"].items():
        values[t] = x.reshape([g.axes[a].size for a in g.tensors[t].axes]).clone()
    vals = run_reference(g, values, dtype=torch.float32, device="cpu")
    with torch.no_grad():
        out = module(*args, **(kwargs or {}))
    outs = out if isinstance(out, (list, tuple)) else [out]
    err = {}
    for t, o in zip(g.meta["torch"]["outputs"], outs):
        for name, rows in (t if isinstance(t, list) else [(t, None)]):
            o_ = o if rows is None else o.narrow(rows[0], rows[1], rows[2] - rows[1])
            err[name] = float((vals[name].float().reshape(o_.shape) - o_.float()).abs().max()
                              / o_.float().abs().max().clamp_min(1e-12))
    return err
