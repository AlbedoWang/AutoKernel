"""Fused groups for the H100 executor (execute.py): one launch-group of S1 -- a compute node of several tasks, the
contraction-free ops milp.fuse put in one "group:" kernel -- run as ONE PyTorch Inductor-compiled function inside
execute.py's outer CUDA graph, so the fusion S1 prices (compiler/cost.py: ScheduledGraph.durations / fused) is realized.

build_fused_callable(g, tasks, ext_in_keys, ext_out_keys, meta_per_task) -> (fn(ext_ins, ext_outs), FusedGroupPlan)
  tasks          the member Compute tasks, the node's task order (each an op of the group, distinct ops)
  ext_in_keys    [(tensor class, box)]: the pieces the members read that no member makes (ext_ins[k]: its value as
                 a leaf-shaped tensor over the box, execute.py's Executor.read)
  ext_out_keys   [(tensor class, box)]: the pieces members make that something outside the group reads or the plan
                 outputs (ext_outs[k]: the preallocated arena view, leaf-shaped over the box)
  meta_per_task  per task dict(reads={input tensor: need box}, writes={output tensor: box}) -- the replay's boxes
Build time resolves everything (rule 1): every member op's expression roots (autokernel.kernel.expr, op.roots) are
walked once and emitted as straight-line Python over torch tensors -- leaf-axis permutes / broadcast reshapes,
narrows / selects of a Restrict, the concat of a Concat, scalar constants as literals, the reduce dims of a Reduce, the
casts of Cast nodes and of every member output to its declared dtype -- with every shape fixed by the boxes; values
are computed in fp32 as autokernel.runtime.expression._evaluate does (a Tensor read .float(), a Cast rounds), and each
member output is rounded to its declared dtype, as the unfused executor stores it.  A group-internal value (made and
read inside the group) is a local of that function: no arena buffer, read or write (rule 1).  The function ends with
ext_outs[k].copy_(value) per external output (rule 3: the arena views passed in, no intermediate buffer).  Compiled by
torch.compile(fn, backend="inductor", fullgraph=True, dynamic=False, options={"triton.cudagraphs": False,
"emulate_precision_casts": True}) -- mode "default" by omission (torch.compile refuses mode and options together); the
declared roundings kept inside fused kernels (COMPILE) -- (rule 2: no inner CUDA graphs; execute.py captures the whole
iteration).  The
generated function is exec'd per cache key, so each compiled callable has its own code object (no shared Dynamo
cache, no recompiles); callables are cached process-wide by the key (rule 4): member ops, the generated source (the
expression structure with every shape, offset and constant), and the external inputs' / outputs' shapes, dtypes,
strides and 16-byte alignment (`layouts`; Inductor specializes on alignment).  Unsupported expression nodes (Mask), a
Restrict / Concat over a cut axis or a member read that is neither made in the group nor an external input raise
NotImplementedError at build time (never a silent fallback)."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from autokernel.kernel.expr import Binary, Cast, Concat, Const, Mask, Reduce, Restrict, Tensor, Unary, mul_factors, walk
from autokernel.runtime.expression import TORCH_DT
from autokernel.compiler.ir.geometry import covers, ivs
from autokernel.compiler.ir.tasks import leaves
from autokernel.compiler.ir.signature import CONTRACTING

# mode "default" (torch.compile's mode None: Inductor's "default" mode options are empty) with triton.cudagraphs off;
# torch.compile refuses `mode` and `options` together, so the mode is the default by omission.  emulate_precision_casts:
# Inductor keeps every .to(bf16) inside a fused kernel as a rounding (by default it drops the round trip of an
# intermediate and carries fp32 on), so each member output is rounded to its declared dtype as the unfused executor
# stores it (p2_fused/box/out/p1_c4_codelog_noemulate: without it the fused output differs from the unfused one by
# 1.6e-2 relative, the size of the bf16 reference's own error)
COMPILE = dict(backend="inductor", fullgraph=True, dynamic=False,
               options={"triton.cudagraphs": False, "emulate_precision_casts": True})
_CACHE = {}
_UNARY = {"inv": "torch.reciprocal", "neg": "torch.neg", "silu": "torch.nn.functional.silu",
          "relu": "torch.relu", "erf": "torch.erf"}
_DT = {torch.bfloat16: "torch.bfloat16", torch.float16: "torch.float16", torch.float32: "torch.float32"}


@dataclass(frozen=True)
class FusedGroupPlan:
    ops: tuple                  # member ops, task order
    ext_in_specs: tuple         # ((tensor, shape, dtype), ...): ext_ins[k]
    ext_out_specs: tuple        # ((tensor, shape, dtype), ...): ext_outs[k]
    internal_classes: tuple     # classes made and read inside the group: locals of the function
    cache_key: tuple
    source: str                 # the generated function


def extents(g, t, box):
    """per leaf axis of t (storage order) the box's extent"""
    return tuple(sum(hi - lo for lo, hi in ivs(g, box, x)) for x in leaves(g, t))


def op_axes(g, op, t):
    """leaf axes of tensor t as op names them (lib._op_axes)"""
    ren = op.spec.get("rename", {}).get(t, {})
    return [ren.get(a, a) for a in leaves(g, t)]


class _Gen:
    def __init__(self):
        self.lines, self.n = [], 0

    def emit(self, expr):
        name = f"v{self.n}"
        self.n += 1
        self.lines.append(f"    {name} = {expr}")
        return name


def _align(gen, var, axes, sizes, order):
    """var (axes) permuted into `order` with size-1 dims for the axes it lacks (expression._evaluate's align)"""
    present = [a for a in order if a in axes]
    perm = [axes.index(a) for a in present]
    if perm != list(range(len(axes))):
        var = gen.emit(f"{var}.permute({perm})")
    shape = [sizes[a] if a in axes else 1 for a in order]
    if shape != [sizes[a] for a in present]:
        var = gen.emit(f"{var}.reshape({shape})")
    return var


def _compile_root(g, op, root, region, read, gen, memo):
    """emit the expression `root` of op over its block; read(tensor) -> (var, axes, sizes) of a Tensor read;
    -> (var or float literal, axes tuple, sizes dict)"""
    def rec(node):
        if node.id in memo:
            return memo[node.id]
        if isinstance(node, Tensor):
            var, sizes = read(node.name, node.axes)
            out = (var, tuple(node.axes), sizes)
        elif isinstance(node, Const):
            v = float(node.value)
            out = (repr(v) if math.isfinite(v) else f"float('{v}')", (), {})
        elif isinstance(node, Binary):
            a, aa, sa = rec(node.a)
            b, ba, sb = rec(node.b)
            axes = tuple(dict.fromkeys((*aa, *ba)))
            sizes = {**sa, **sb}
            av = _align(gen, a, list(aa), sa, list(axes)) if aa else a
            bv = _align(gen, b, list(ba), sb, list(axes)) if ba else b
            sym = dict(add="+", sub="-", mul="*", div="/")
            if node.op == "eq":
                var = gen.emit(f"({av} == {bv}).float()")
            else:
                var = gen.emit(f"{av} {sym[node.op]} {bv}")
            out = (var, axes, sizes)
        elif isinstance(node, Unary):
            x, ax, sx = rec(node.x)
            if not ax:
                raise NotImplementedError(f"{op.name}: {node.fn} of a scalar")
            fn = _UNARY.get(node.fn, f"torch.{node.fn}")
            out = (gen.emit(f"{fn}({x})"), ax, sx)
        elif isinstance(node, Cast):
            x, ax, sx = rec(node.x)
            if not ax:
                raise NotImplementedError(f"{op.name}: a cast of a scalar")
            out = (gen.emit(f"{x}.to({_DT[TORCH_DT[node.dst_dtype]]}).float()"), ax, sx)
        elif isinstance(node, Reduce):
            if node.op == "sum":
                bound, operand = [], node
                while isinstance(operand, Reduce) and operand.op == "sum" and operand.axis not in bound:
                    bound.append(operand.axis)
                    operand = operand.x
                factors = [rec(f) for f in mul_factors(operand)]
                labels = list(dict.fromkeys(a for _, ax, _ in factors for a in ax))
                sizes = {a: s for _, _, sx in factors for a, s in sx.items()}
                axes = tuple(a for a in labels if a not in bound)
                if len(factors) == 1:
                    x, ax, _ = factors[0]
                    dims = [ax.index(a) for a in bound if a in ax]
                    var = gen.emit(f"torch.sum({x}, dim={tuple(dims)})") if dims else x
                    keep = [a for a in ax if a not in bound]
                    if keep != list(axes):
                        var = _align(gen, var, keep, sizes, list(axes))
                else:
                    letters = {a: chr(ord("a") + i) for i, a in enumerate(labels)}
                    eq = ",".join("".join(letters[a] for a in ax) for _, ax, _ in factors) + "->" + \
                        "".join(letters[a] for a in axes)
                    var = gen.emit(f"torch.einsum({eq!r}, {', '.join(x for x, _, _ in factors)})")
                missing = math.prod(sum(hi - lo for lo, hi in ivs(g, region, a)) for a in bound if a not in labels)
                if missing != 1:
                    var = gen.emit(f"{var} * {float(missing)!r}")
                out = (var, axes, {a: sizes[a] for a in axes})
            else:
                x, ax, sx = rec(node.x)
                if node.axis in ax:
                    var = gen.emit(f"torch.amax({x}, dim={ax.index(node.axis)})")
                    ax = tuple(a for a in ax if a != node.axis)
                    out = (var, ax, {a: sx[a] for a in ax})
                else:
                    out = (x, ax, sx)
        elif isinstance(node, Restrict):
            x, ax, sx = rec(node.x)
            if sx[node.axis] != g.axes[node.axis].size:
                raise NotImplementedError(f"{op.name}: a restrict of {node.axis} cut to {sx[node.axis]}")
            d = ax.index(node.axis)
            if node.part is None:
                var = gen.emit(f"{x}.select({d}, {node.offset})")
                ax2 = tuple(a for a in ax if a != node.axis)
                out = (var, ax2, {a: sx[a] for a in ax2})
            else:
                n = g.axes[node.part].size
                var = gen.emit(f"{x}.narrow({d}, {node.offset}, {n})")
                ax2 = tuple(node.part if a == node.axis else a for a in ax)
                s2 = {(node.part if a == node.axis else a): (n if a == node.axis else sx[a]) for a in ax}
                out = (var, ax2, s2)
        elif isinstance(node, Concat):
            pieces = []
            for part, child in node.parts:
                x, ax, sx = rec(child)
                ax = tuple(node.axis if a == part else a for a in ax)
                sx = {(node.axis if a == part else a): s for a, s in sx.items()}
                pieces.append((x, ax, sx))
            axes = tuple(dict.fromkeys((*(a for _, ax, _ in pieces for a in ax), node.axis)))
            full = {}
            for _, ax, sx in pieces:
                for a in ax:
                    if a != node.axis:
                        full[a] = max(full.get(a, 1), sx[a])
            vars_, total = [], 0
            for x, ax, sx in pieces:
                v = _align(gen, x, list(ax), sx, list(axes))
                psz = sx.get(node.axis, 1)
                shape = [psz if a == node.axis else full[a] for a in axes]
                have = [sx.get(a, 1) if a in ax else 1 for a in axes]
                if have != shape:
                    v = gen.emit(f"{v}.expand({shape})")
                vars_.append(v)
                total += psz
            if total != g.axes[node.axis].size:
                raise NotImplementedError(f"{op.name}: a concat over a cut {node.axis} ({total})")
            var = gen.emit(f"torch.cat([{', '.join(vars_)}], dim={axes.index(node.axis)})")
            out = (var, axes, {**full, node.axis: total})
        elif isinstance(node, Mask):
            raise NotImplementedError(f"{op.name}: a Mask node (positions) in a fused group")
        else:
            raise NotImplementedError(f"{op.name}: {type(node).__name__}")
        memo[node.id] = out
        return out
    return rec(root)


def plan_group(g, tasks, ext_in_keys, ext_out_keys, meta_per_task, layouts=((), ())):
    """the FusedGroupPlan of a group: its generated source and cache key.  meta_per_task[k]: dict(reads={input: need
    box}, writes={output: box}, classes={output: tensor class}); layouts: per external input / output (stride,
    16-byte aligned)"""
    for t in tasks:
        op = g.op_by_name(t.op)
        if op.kind == "scatter" and op.spec["fn"] == "index_copy":
            continue
        if op.kind in CONTRACTING or not op.roots:
            raise NotImplementedError(f"{t.op}: not a contraction-free op with expression roots")
    if len({t.op for t in tasks}) != len(tasks):
        raise NotImplementedError("a fused group with two blocks of one op")
    gen = _Gen()
    ext_in = {key: k for k, key in enumerate(ext_in_keys)}
    ext_out = {key: k for k, key in enumerate(ext_out_keys)}
    made = {}                                       # (class, box) -> (var, leaf sizes) of a member output
    loaded = {}
    for task, meta in zip(tasks, meta_per_task):
        op = g.op_by_name(task.op)
        reads = meta["reads"]

        def typed(t):
            # A fused consumer can read a subregion of its producer's output. Preserve the
            # producer's declared dtype and take the view before converting to float.
            box = reads[t]
            key = t, box
            if key in made:
                var, sizes = made[key]
                if tuple(sizes) != extents(g, t, box):
                    raise ValueError(f"{op.name}: inconsistent internal shape for {t}")
                return var
            if key in ext_in:
                return f"ext_ins[{ext_in[key]}]"
            sources = [b for name, b in made if name == t and covers(g, [b], box)]
            if len(sources) != 1:
                raise NotImplementedError(f"{op.name}: expected one covering producer of {t} over {box}")
            from autokernel.compiler.physical.layout import axis_map
            outer, = sources
            var, _ = made[t, outer]
            for dim, x in enumerate(leaves(g, t)):
                region = ivs(g, box, x)
                if region != ivs(g, outer, x):
                    slices = axis_map(ivs(g, outer, x), region, region)
                    parts = [f"{var}.narrow({dim}, {a}, {n})" for a, _, n in slices]
                    var = gen.emit(parts[0] if len(parts) == 1 else f"torch.cat([{', '.join(parts)}], dim={dim})")
            return var

        def read(t, axes):
            box = reads[t]
            ext = extents(g, t, box)
            if len(axes) != len(ext):
                raise NotImplementedError(f"{op.name}: reads {t} under {len(axes)} axes, stored under {len(ext)}")
            key = (t, box)
            if key not in loaded:
                loaded[key] = gen.emit(f"{typed(t)}.float()")
            return loaded[key], dict(zip(axes, ext))

        if op.kind == "scatter":
            state, index, update = op.inputs
            o, = op.outputs
            dim = op.spec["dim"]
            axis = leaves(g, state)[dim]
            if ivs(g, reads[state], axis) != ((0, g.axes[axis].size),):
                raise NotImplementedError(f"{op.name}: fused index_copy needs the full indexed axis")

            dst = typed(state)
            idx = typed(index)
            src = typed(update)
            shape = list(extents(g, state, reads[state]))
            shape[dim] = math.prod(extents(g, index, reads[index]))
            if not op.spec["point"] and tuple(shape) != extents(g, update, reads[update]):
                raise ValueError(f"{op.name}: index_copy update does not match indexed region")
            var = gen.emit(f"torch.index_copy({dst}, {dim}, {idx}.reshape(-1), {src}.reshape({tuple(shape)}))")
            box = meta["writes"][o]
            made[(meta["classes"][o], box)] = (var, extents(g, o, box))
            continue
        memo = {}
        for o, root in op.roots.items():
            if o not in meta["writes"]:
                continue
            var, axes, sizes = _compile_root(g, op, root, task.region, read, gen, memo)
            want = op_axes(g, op, o)
            if set(axes) != set(want):
                raise NotImplementedError(f"{op.name}: expression axes {axes} vs output axes {want}")
            # An all-axis reduction returns a zero-dimensional tensor, with the same cast and copy contract.
            if not axes and not any(isinstance(node, Tensor) for node in walk([root])):
                raise NotImplementedError(f"{op.name}: a scalar literal output")
            var = _align(gen, var, list(axes), sizes, want)
            dt = TORCH_DT[g.tensors[o].dtype]
            var = gen.emit(f"{var}.to({_DT[dt]})")
            cls = meta["classes"][o]
            box = meta["writes"][o]
            made[(cls, box)] = (var, extents(g, o, box))
    for (cls, box), k in ext_out.items():
        if (cls, box) not in made:
            raise NotImplementedError(f"external output {cls} not made by the group")
        gen.lines.append(f"    ext_outs[{k}].copy_({made[(cls, box)][0]})")
    internal = tuple(sorted({c for c, _ in made} - {c for c, _ in ext_out}))
    src = "def fused_group(ext_ins, ext_outs):\n" + "\n".join(gen.lines) + "\n"
    in_specs = tuple((t, extents(g, t, b), str(TORCH_DT[g.tensors[t].dtype])) for t, b in ext_in_keys)
    out_specs = tuple((t, extents(g, t, b), str(TORCH_DT[g.tensors[t].dtype])) for t, b in ext_out_keys)
    key = (tuple(t.op for t in tasks), src, in_specs, out_specs, tuple(map(tuple, layouts)))
    return FusedGroupPlan(tuple(t.op for t in tasks), in_specs, out_specs, internal, key, src)


def build_fused_callable(g, tasks, ext_in_keys, ext_out_keys, meta_per_task, layouts=((), ())):
    """the compiled callable fn(ext_ins, ext_outs) of a fused group and its FusedGroupPlan, cached by the plan's key"""
    plan = plan_group(g, tasks, ext_in_keys, ext_out_keys, meta_per_task, layouts)
    hit = _CACHE.get(plan.cache_key)
    if hit is not None:
        return hit[0], hit[1]
    ns = {}
    exec(compile(plan.source, f"<fused_group {'+'.join(plan.ops)}>", "exec"), {"torch": torch}, ns)
    fn = torch.compile(ns["fused_group"], **COMPILE)
    _CACHE[plan.cache_key] = (fn, plan)
    return fn, plan
