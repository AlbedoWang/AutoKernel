"""Structural library matches. Stored expressions remain authoritative for unmatched/generated operations."""
from __future__ import annotations

import weakref
from dataclasses import dataclass, replace

from autokernel.kernel.expr import (Binary, Cast, Concat, Const, Mask, Reduce, Restrict, Tensor, Unary,
                                   add_terms, axes_of, canon, mul_factors, struct_key, walk)
from autokernel.mesh.ir import Illegal
from autokernel.mesh.semantics import _POINTWISE_UNARY, _leaf_axes, expr_of


@dataclass(frozen=True)
class Match:
    kind: str
    inputs: tuple
    spec: dict
    roles: dict


def _key(root):
    return struct_key(canon(root))


def _reads(g, roots):
    """A library argument has one logical view; per-read views remain expressible by generated kernels."""
    reads, rename = {}, {}
    for node in walk(roots):
        if not isinstance(node, Tensor) or node.name not in g.tensors:
            continue
        if node.name in reads and reads[node.name].axes != node.axes:
            return None
        reads[node.name] = node
        storage = tuple(a for axis in g.tensors[node.name].axes for a in g.leaf_axes(axis))
        if len(storage) != len(node.axes):
            return None
        ren = {a: b for a, b in zip(storage, node.axes) if a != b}
        if ren:
            rename[node.name] = ren
    return reads, rename


def _matches(g, op, kind, inputs, spec):
    bound = replace(op, kind=kind, inputs=tuple(inputs), spec=spec)
    try:
        roots, stats = expr_of(g, bound)
    except (Illegal, KeyError, ValueError, IndexError):
        return False
    fn = spec.get("fn", "add")
    pointwise = kind == "elementwise" and fn in ("add", "sub", "mul", "div", "neg", "scale", "copy", "silu", *_POINTWISE_UNARY)
    if pointwise or kind == "einsum":
        if len(bound.outputs) != 1:
            return False
        if pointwise and fn not in ("add", "mul") and len(bound.inputs) != (2 if fn in ("sub", "div") else 1):
            return False
        output, = bound.outputs
        axes = _leaf_axes(g, output, bound)
        if len(set(axes)) != len(axes) or axes_of(roots[output]) != set(axes):
            return False
    return all(actual.keys() == expected.keys() and all(_key(actual[name]) == _key(root)
                                                      for name, root in expected.items())
               for actual, expected in ((roots, op.roots), (stats, op.stats)))


def _scaled(root):
    factors = mul_factors(root)
    scale = 1.0
    rest = []
    for factor in factors:
        if isinstance(factor, Const):
            scale *= factor.value
        else:
            rest.append(factor)
    return (scale, rest[0]) if len(rest) == 1 else (None, None)


def _attention_expression(op, roots):
    """Recognize an attention expression before checking its library operand bindings."""
    from autokernel.kernel.contract import shift_parts
    main = [root for name, root in roots.items() if name not in op.stats]
    if len(main) != 1:
        return None
    root = main[0]
    norm, bias, denominator = "softmax", 0.0, None
    if isinstance(root, Reduce) and root.op == "sum":
        acc, norm = root, "sigmoid"
    else:
        factors = mul_factors(root)
        accs = [x for x in factors if isinstance(x, Reduce) and x.op == "sum"]
        invs = [x for x in factors if isinstance(x, Unary) and x.fn == "inv"]
        if len(factors) != 2 or len(accs) != 1 or len(invs) != 1:
            return None
        acc, denominator = accs[0], invs[0].x
    kaxis = acc.axis
    factors = mul_factors(acc.x)
    values = [x for x in factors if isinstance(x, Tensor) and kaxis in x.axes]
    probs = [x for x in factors if isinstance(x, Unary) and x.fn == ("exp" if norm == "softmax" else "sigmoid")]
    if len(factors) != 2 or len(values) != 1 or len(probs) != 1:
        return None
    value, prob = values[0], probs[0]
    if norm == "softmax":
        if not isinstance(denominator, Reduce) or denominator.op != "sum" or denominator.axis != kaxis or \
                _key(denominator.x) != _key(prob):
            return None
        maxes = [x for x in walk(prob) if isinstance(x, Reduce) and x.op == "max" and x.axis == kaxis]
        if len(maxes) != 1:
            return None
        shifted = shift_parts(prob, {maxes[0].id})
        if shifted is None or _key(shifted[1]) != _key(maxes[0].x):
            return None
        score = shifted[1]
    else:
        terms = add_terms(prob.x)
        constants = [x for x in terms if isinstance(x, Const)]
        other = [x for x in terms if not isinstance(x, Const)]
        if len(other) != 1:
            return None
        score, bias = other[0], sum(x.value for x in constants)
    mask = score if isinstance(score, Mask) else None
    if mask is not None:
        if mask.col_axis != kaxis or mask.row_map != ("block", 0) or mask.col_map[0] != "block":
            return None
        score = mask.x
    scale, score = _scaled(score)
    if score is None:
        return None
    cap = None
    if isinstance(score, Unary) and score.fn == "tanh":
        cap = scale
        inner, score = _scaled(score.x)
        if score is None or not cap:
            return None
        scale *= inner
    parts = []
    for term in add_terms(score):
        if not isinstance(term, Reduce) or term.op != "sum":
            return None
        operands = mul_factors(term.x)
        if len(operands) != 2 or not all(isinstance(x, Tensor) for x in operands):
            return None
        q = [x for x in operands if kaxis not in x.axes and term.axis in x.axes]
        k = [x for x in operands if kaxis in x.axes and term.axis in x.axes]
        if len(q) != 1 or len(k) != 1:
            return None
        parts.append((q[0], k[0], term.axis))
    if not parts:
        return None
    return parts, value, kaxis, norm, bias, scale, cap, mask


def _attention(g, op, roots, rename):
    form = _attention_expression(op, roots)
    if form is None:
        return None
    parts, value, kaxis, norm, bias, scale, cap, mask = form
    # Value/key sharing is a semantic relation, independent of the caller's operand list order.
    parts.sort(key=lambda part: (_key(part[1]) != _key(value), part[2], part[0].name, part[1].name))
    head_parts = {a for axis in g.axes.values() for a in axis.parts}
    queries = set.intersection(*(set(q.axes) - set(k.axes) - head_parts for q, k, _ in parts))
    if mask is not None:
        queries &= {mask.row_axis}
    # a query that iterates no query-position axis is one query position (a decode step); a mask needs a query axis
    if len(queries) > 1 or (not queries and mask is not None):
        return None
    qaxis = next(iter(queries), None)
    q, k, _ = parts[0]
    inputs = [q.name, k.name, value.name]
    score_parts = []
    for qi, ki, _ in parts[1:]:
        score_parts.append((len(inputs), len(inputs) + 1))
        inputs.extend((qi.name, ki.name))
    spec = dict(rename=rename, query_axis=qaxis, key_axis=kaxis, scale=scale, causal=mask is not None,
                norm=norm, sigmoid_bias=bias, score_parts=tuple(score_parts), softcap=cap,
                gqa=bool((set(q.axes) - set(k.axes)) & head_parts))
    if mask is not None and mask.window is not None:
        spec["window_size"] = mask.window
    if mask is not None and mask.col_map[1]:
        if mask.col_map[1] != g.axes[qaxis].size - g.axes[kaxis].size or mask.col_map[1] > 0:
            return None
        spec["key_position_start"] = mask.col_map[1]
    if not _matches(g, op, "attention", inputs, spec):
        return None
    return Match("attention", tuple(inputs), spec,
                 dict(scores=tuple((q.name, k.name, axis) for q, k, axis in parts), value=value.name,
                      key_axis=kaxis, query_axis=qaxis, shared_value=any(_key(k) == _key(value) for _, k, _ in parts),
                      scale=scale, norm=norm, softcap=cap, mask=mask))


def _difference(root):
    terms = add_terms(root)
    negatives = [t for t in terms if isinstance(t, Unary) and t.fn == "neg"]
    if len(terms) == 2 and len(negatives) == 1:
        negative, = negatives
        return (terms[1] if terms[0] is negative else terms[0]), negative.x
    return None, None


def _projection_operand(root, other, axis):
    if isinstance(root, Reduce) and root.op == "sum" and root.axis == axis:
        factors = mul_factors(root.x)
        if len(factors) == 2 and other in factors and all(isinstance(t, Tensor) for t in factors):
            return factors[1] if factors[0] is other else factors[0]
    return None


def _attention_bwd_expression(op, roots):
    """Read the score and saved operands from the three softmax gradient roots."""
    if len(roots) != 3 or len(op.outputs) != 3 or op.stats or roots.keys() != set(op.outputs):
        return None
    dq, _, dv = (roots[o] for o in op.outputs)
    _, dq = _scaled(dq)
    if not isinstance(dq, Reduce) or dq.op != "sum":
        return None
    kaxis, qaxis = dq.axis, None
    while isinstance(dv, Reduce) and dv.op == "sum":
        qaxis, dv = dv.axis, dv.x
    if qaxis is None or qaxis == kaxis:
        return None
    factors = mul_factors(dv)
    grads = [t for t in factors if isinstance(t, Tensor)]
    probs = [t for t in factors if isinstance(t, Unary) and t.fn == "exp"]
    if len(factors) != 2 or len(grads) != 1 or len(probs) != 1:
        return None
    grad, = grads
    prob, = probs
    score, stat = _difference(prob.x)
    if not isinstance(stat, Tensor):
        return None
    mask = score if isinstance(score, Mask) else None
    scale, dot = _scaled(mask.x if mask is not None else score)
    if not isinstance(dot, Reduce) or dot.op != "sum":
        return None
    factors = mul_factors(dot.x)
    if len(factors) != 2 or not all(isinstance(t, Tensor) and dot.axis in t.axes for t in factors):
        return None
    query = [t for t in factors if qaxis in t.axes and kaxis not in t.axes]
    key = [t for t in factors if kaxis in t.axes and qaxis not in t.axes]
    if len(query) != 1 or len(key) != 1:
        return None
    q, = query
    k, = key
    factors = mul_factors(dq.x)
    delta = [t for t in factors if t is not k and t is not prob]
    if len(factors) != 3 or len(delta) != 1 or k not in factors or prob not in factors:
        return None
    projected, correction = _difference(delta[0])
    v = _projection_operand(projected, grad, dot.axis)
    output = _projection_operand(correction, grad, dot.axis)
    if v is None or output is None or set(v.axes) != set(k.axes):
        return None
    if set(output.axes) != set(grad.axes) or set(grad.axes) != set(q.axes) or set(stat.axes) != set(q.axes) - {dot.axis}:
        return None
    return (q, k, v, output, grad, stat), qaxis, kaxis, dot.axis, scale, mask


def _attention_bwd(g, op, roots, rename):
    form = _attention_bwd_expression(op, roots)
    if form is None:
        return None
    operands, qaxis, kaxis, dot_axis, scale, mask = form
    q, k, v = operands[:3]
    inputs = tuple(t.name for t in operands)
    if any(t not in g.tensors for t in inputs):
        return None
    bindings = dict(rename)
    for grad_name, source in zip(op.outputs, inputs):
        if g.tensors[grad_name].axes != g.tensors[source].axes:
            return None
        if source in rename:
            bindings[grad_name] = rename[source]
    # (as the forward's: a query axis no key carries that is a part of a composite axis -- the query-head group)
    gqa = bool((set(q.axes) - set(k.axes)) & {a for axis in g.axes.values() for a in axis.parts})
    spec = dict(rename=bindings, query_axis=qaxis, key_axis=kaxis, scale=scale, causal=mask is not None, gqa=gqa)
    if _matches(g, op, "attention_bwd", inputs, spec):
        return Match("attention_bwd", inputs, spec,
                     dict(scores=((q.name, k.name, dot_axis),), value=v.name, query_axis=qaxis, key_axis=kaxis,
                          scale=scale, mask=mask))
    return None


def _indexed_product(g, factors):
    """A stored value multiplied by an equality test of two integer operands."""
    if len(factors) != 2:
        return None
    values = [f for f in factors if isinstance(f, Tensor)]
    tests = [f for f in factors if isinstance(f, Binary) and f.op == "eq"]
    if len(values) != 1 or len(tests) != 1:
        return None
    value, = values
    test, = tests
    indices = (test.a, test.b)
    if not all(isinstance(t, Tensor) and t.name in g.tensors and g.tensors[t.name].dtype.startswith("int")
               for t in indices) or value.name not in g.tensors:
        return None
    return value, *indices


def _indexed_rowwise(g, root, output_axes):
    if root.op != "sum":
        return None
    indexed = _indexed_product(g, mul_factors(root.x))
    if indexed is None:
        return None
    value, a, b = indexed
    indices = (a, b)
    # the reduced axis' row ids: a declared arange (distinct values, so an index matches one row -- a lookup; tokens
    # along a reduced token axis repeat, and their sum is the gradient _indexed_gradient matches)
    init = (getattr(g, "meta", None) or {}).get("int_init") or {}
    table_ids = [t for t in indices if t.axes == (root.axis,) and g.tensors[t.name].axes == (root.axis,)
                 and init.get(t.name) == "arange"]
    if len(table_ids) != 1:
        return None
    ids, = table_ids
    index = b if a is ids else a
    if root.axis in index.axes:
        return None
    outer = tuple(a for a in g.tensors[value.name].axes if a != root.axis)
    index_axes = g.tensors[index.name].axes
    inputs = (value.name, index.name, ids.name)
    if output_axes == outer == index_axes:
        return "pick", inputs
    if len(outer) == 1 and output_axes == index_axes + outer:
        return "embed", inputs
    return None


def _indexed_gradient(g, op, root, body, factors, rename):
    indexed = _indexed_product(g, factors)
    if indexed is None:
        return None
    value, a, b = indexed
    if any(v.name in rename for v in indexed) or g.tensors[value.name].dtype.startswith("int"):
        return None
    data_axes = g.tensors[value.name].axes
    output_axes = g.tensors[op.outputs[0]].axes
    for ids, index in ((a, b), (b, a)):
        id_axes = g.tensors[ids.name].axes
        index_axes = g.tensors[index.name].axes
        if len(id_axes) != 1 or id_axes[0] not in output_axes or id_axes[0] in data_axes:
            continue
        if root is body:
            if data_axes != index_axes or tuple(axis for axis in output_axes if axis not in id_axes) != index_axes:
                continue
            kind, fn, inputs = "elementwise", "pick_bwd", (ids.name, index.name, value.name)
        else:
            if (data_axes[:len(index_axes)] != index_axes
                    or output_axes != id_axes + data_axes[len(index_axes):]
                    or set(op.out_contract(op.outputs[0])) != set(index.axes)):
                continue
            kind, fn, inputs = "einsum", "embed_dw", (value.name, index.name, ids.name)
        spec = dict(fn=fn, rename=rename)
        if _matches(g, op, kind, inputs, spec):
            return Match(kind, inputs, spec, {})
    return None


def _lse_bwd_inputs(g, factors, output, rename):
    values = [f for f in factors if isinstance(f, Tensor)]
    exps = [f for f in factors if isinstance(f, Unary) and f.fn == "exp"]
    if len(factors) != 2 or len(values) != 1 or len(exps) != 1:
        return None
    data, stats = _difference(exps[0].x)
    if not isinstance(data, Tensor) or not isinstance(stats, Tensor):
        return None
    x, stat, grad = data.name, stats.name, values[0].name
    inputs = (x, stat, grad)
    if any(t not in g.tensors or t in rename for t in inputs):
        return None
    axes, stat_axes = g.tensors[x].axes, g.tensors[stat].axes
    if (g.tensors[output].axes == axes and g.tensors[grad].axes == stat_axes
            and len(stat_axes) < len(axes) and tuple(a for a in axes if a in stat_axes) == stat_axes):
        return inputs
    return None


def _rowwise(g, op, roots, rename):
    """Recognize the forward row leaves and their physical operand ordering."""
    if not op.outputs:
        return None
    output = op.outputs[0]
    root = roots.get(output)
    if root is None:
        return None
    output_axes = g.tensors[output].axes
    if isinstance(root, Reduce) and root.op in ("sum", "max"):
        axis = root.axis
        if isinstance(root.x, Tensor):
            fn, inputs = root.op, (root.x.name,)
        else:
            indexed = _indexed_rowwise(g, root, output_axes)
            if indexed is None:
                return None
            fn, inputs = indexed
    elif output in op.stats:
        maxima = [x for x in walk(root) if isinstance(x, Reduce) and x.op == "max" and isinstance(x.x, Tensor)]
        if len(maxima) != 1:
            return None
        maximum, = maxima
        fn, inputs, axis = "logsumexp", (maximum.x.name,), maximum.axis
    else:
        factors = mul_factors(root)
        stats = [f for f in factors if isinstance(f, Unary) and f.fn == "rsqrt"]
        values = [f for f in factors if isinstance(f, Tensor)]
        if len(stats) != 1 or len(values) not in (1, 2) or len(factors) != len(values) + 1:
            return None
        reductions = [r for r in walk(stats[0]) if isinstance(r, Reduce) and r.op == "sum"]
        if len(reductions) != 1:
            return None
        reduction, = reductions
        square = mul_factors(reduction.x)
        if len(square) != 2 or square[0] is not square[1] or square[0] not in values:
            return None
        fn, axis = "rmsnorm", reduction.axis
        inputs = (square[0].name, *(v.name for v in values if v is not square[0]))
        if len(inputs) != len(values):
            return None
    source = g.tensors.get(inputs[0])
    if (source is None or source.dtype.startswith("int") or axis not in source.axes or g.axes[axis].parts
            or rename.get(inputs[0], {}).get(axis, axis) != axis):
        return None
    row_axes = tuple(a for a in source.axes if a != axis)
    if fn in ("sum", "max", "logsumexp") and output_axes != row_axes:
        return None
    spec = dict(fn=fn, reduce_axis=axis, rename=rename)
    if fn == "rmsnorm":
        if output_axes != source.axes or any(g.tensors[o].axes != row_axes for o in op.outputs[1:]):
            return None
        if len(inputs) == 2:
            gain = g.tensors.get(inputs[1])
            if gain is None or source.axes[-1] != axis or gain.axes != (axis,):
                return None
        if op.stats:
            spec["stats"] = tuple(op.stats)
        if "eps" in op.spec:
            spec["eps"] = op.spec["eps"]
    if _matches(g, op, "rowwise", inputs, spec):
        return Match("rowwise", inputs, spec, {"reduce_axis": axis})
    return None


def _rmsnorm_bwd(g, op, roots, rename):
    if len(op.outputs) != 1 or len(roots) != 1 or op.stats:
        return None
    output, = op.outputs
    if output not in roots:
        return None
    positive, negative = _difference(roots[output])
    if positive is None:
        return None
    direct = mul_factors(positive)
    sums = [r for r in mul_factors(negative) if isinstance(r, Reduce) and r.op == "sum"]
    if len(sums) != 1:
        return None
    dot, = sums
    factors = mul_factors(dot.x)
    if len(factors) not in (2, 3) or not all(isinstance(t, Tensor) and t.name in g.tensors for t in (*direct, *factors)):
        return None
    source = [v for v in factors if v not in direct]
    stats = [v for v in direct if v not in factors]
    if len(source) != 1 or len(stats) != 1:
        return None
    x, = source
    rstd, = stats
    output_axes = g.tensors[output].axes
    axis = dot.axis
    data = g.tensors[x.name]
    if (data.axes != output_axes or data.dtype.startswith("int") or axis not in output_axes or g.axes[axis].parts
            or g.tensors[rstd.name].axes != tuple(a for a in output_axes if a != axis)):
        return None
    spec = dict(fn="rmsnorm_bwd", reduce_axis=axis, rename=rename)
    for dy in factors:
        if dy is x or g.tensors[dy.name].axes != output_axes:
            continue
        gain = tuple(t.name for t in factors if t is not dy and t is not x)
        if gain and (len(gain) != 1 or g.tensors[gain[0]].axes != (axis,)):
            continue
        inputs = (dy.name, x.name, *gain, rstd.name)
        if any(rename.get(t, {}).get(axis, axis) != axis for t in inputs):
            continue
        if _matches(g, op, "rowwise", inputs, spec):
            return Match("rowwise", inputs, spec, {"reduce_axis": axis})
    return None


def _rmsnorm_dgain(g, op, factors, axis, rename):
    if len(factors) != 3 or any(v.name not in g.tensors for v in factors) or g.axes[axis].parts:
        return None
    values = [v for v in factors if axis in v.axes]
    if len(values) != 2:
        return None
    dy, x = values
    rstd, = (v for v in factors if axis not in v.axes)
    data, grad = g.tensors[x.name], g.tensors[dy.name]
    if data.axes != grad.axes or data.dtype != grad.dtype or data.dtype.startswith("int") or axis not in data.axes:
        return None
    if g.tensors[rstd.name].axes != tuple(a for a in data.axes if a != axis):
        return None
    inputs = (dy.name, x.name, rstd.name)
    if any(rename.get(t, {}).get(axis, axis) != axis for t in inputs):
        return None
    spec = dict(fn="rmsnorm_dgain", reduce_axis=axis, rename=rename)
    if _matches(g, op, "einsum", inputs, spec):
        return Match("einsum", inputs, spec, {"reduce_axis": axis})
    return None


def _silu_leaf(g, op, roots, reads, rename):
    """Bind SiLU and gated-SiLU operands in the physical layout used by their library leaf."""
    if rename or op.stats or len(reads) > 3 or len(roots) not in (1, 2) or roots.keys() != set(op.outputs):
        return None
    axes = g.tensors[op.outputs[0]].axes
    if any(g.tensors[t].axes != axes for t in (*reads, *op.outputs)):
        return None
    factors = mul_factors(roots[op.outputs[-1]])
    silu = [v.x.name for v in factors if isinstance(v, Unary) and v.fn == "silu" and isinstance(v.x, Tensor)]
    tensors = [v.name for v in factors if isinstance(v, Tensor)]
    if len(factors) == 2 and len(silu) == len(tensors) == 1:
        gate, = silu
        other, = tensors
        if len(roots) == 1:
            fn, candidates = "silu_mul", ((gate, other),)
        else:
            fn, candidates = "silu_mul_bwd", ((other, gate, t) for t in reads)
    elif len(roots) == 1:
        sigmoid = [v.x.name for v in factors if isinstance(v, Unary) and v.fn == "sigmoid" and isinstance(v.x, Tensor)]
        if len(sigmoid) != 1:
            return None
        fn, candidates = "silu_bwd", ((t, sigmoid[0]) for t in tensors)
    else:
        return None
    spec = dict(fn=fn, rename=rename)
    for inputs in candidates:
        if _matches(g, op, "elementwise", inputs, spec):
            return Match("elementwise", inputs, spec, {})
    return None


def _mul_gradient(g, op, roots, reads, rename):
    if rename or op.stats or len(roots) != 2 or roots.keys() != set(op.outputs):
        return None
    left, right = (mul_factors(roots[name]) for name in op.outputs)
    if len(left) != 2 or len(right) != 2 or not all(isinstance(x, Tensor) for x in (*left, *right)):
        return None
    axes = g.tensors[op.outputs[0]].axes
    if any(g.tensors[t].axes != axes for t in (*reads, *op.outputs)):
        return None
    spec = dict(fn="mul_bwd", rename=rename)
    for i, grad in enumerate(left):
        if grad in right:
            inputs = (grad.name, right[1 - right.index(grad)].name, left[1 - i].name)
            if _matches(g, op, "elementwise", inputs, spec):
                return Match("elementwise", inputs, spec, {})
    return None


_MEMO = weakref.WeakKeyDictionary()           # graph -> {op_key: (roots, stats, match)}


def op_key(op):
    """What an op's classification and library price read: its fields, its expressions by identity (a memo entry keeps
    them alive, so an identity is never reused while the entry exists)."""
    return (op.name, op.kind, op.inputs, op.outputs, op.iter_axes, op.contract_axes, op.linear_in, op.phase,
            repr(op.spec), id(op.roots), id(op.stats))


def classify(g, op):
    """Return an exact library match, or None when only expression code generation can execute the op.  Memoized per
    graph: pricing asks for the same op's match once per (window, tiling, boundary) candidate."""
    memo = _MEMO.get(g)
    if memo is None:
        memo = _MEMO[g] = {}
    key = op_key(op)
    hit = memo.get(key)
    if hit is not None and hit[0] is op.roots and hit[1] is op.stats:
        return hit[2]
    match = _classify(g, op)
    memo[key] = (op.roots, op.stats, match)
    return match


def _classify(g, op):
    if not op.roots:
        return (Match(op.kind, op.inputs, dict(op.spec), {})
                if op.kind in ("grouped_einsum", "gather", "scatter", "local_map")
                or (op.kind == "attention" and op.spec.get("position_mask")) else None)
    names = tuple(op.roots)
    roots = dict(zip(names, canon(list(op.roots.values()))))
    read = _reads(g, roots.values())
    if read is None:
        return None
    reads, rename = read
    output_views = op.spec.get("rename", {})
    rename.update((name, output_views[name]) for name in op.outputs if name in output_views)
    if op.phase == "opt" and len(op.inputs) == 2:
        weight, grad = op.inputs
        spec = dict(fn="adam", rename=rename)
        if weight in g.params and reads.keys() == {grad} and _matches(g, op, "elementwise", op.inputs, spec):
            return Match("elementwise", op.inputs, spec, {})
    match = _attention(g, op, roots, rename)
    if match is not None:
        return match
    match = _attention_bwd(g, op, roots, rename)
    if match is not None:
        return match
    match = _rowwise(g, op, roots, rename)
    if match is not None:
        return match
    match = _rmsnorm_bwd(g, op, roots, rename)
    if match is not None:
        return match
    match = _silu_leaf(g, op, roots, reads, rename)
    if match is not None:
        return match
    match = _mul_gradient(g, op, roots, reads, rename)
    if match is not None:
        return match
    if len(roots) == 1 and not op.stats:
        root = next(iter(roots.values()))
        body = root
        while isinstance(body, Reduce) and body.op == "sum":
            body = body.x
        factors = mul_factors(body)
        match = _indexed_gradient(g, op, root, body, factors, rename)
        if match is not None:
            return match
        if body is root and len(factors) == 2:
            numerators = [f.name for f in factors if isinstance(f, Tensor)]
            denominators = [f.x.name for f in factors if isinstance(f, Unary) and f.fn == "inv"
                            and isinstance(f.x, Tensor)]
            if len(numerators) == len(denominators) == 1:
                inputs = (numerators[0], denominators[0])
                spec = dict(fn="div", rename=rename)
                if _matches(g, op, "elementwise", inputs, spec):
                    return Match("elementwise", inputs, spec, {})
        tensor_factors = all(isinstance(x, Tensor) for x in factors)
        if body is root and tensor_factors:
            inputs = tuple(x.name for x in factors)
            spec = dict(fn="copy" if len(inputs) == 1 else "mul", rename=rename)
            if _matches(g, op, "elementwise", inputs, spec):
                return Match("elementwise", inputs, spec, {})
        elif tensor_factors:
            storage_axes = g.tensors[op.outputs[0]].axes
            if len(storage_axes) == 1 and isinstance(root, Reduce):
                match = _rmsnorm_dgain(g, op, factors, storage_axes[0], rename)
                if match is not None:
                    return match
            output_axes = _leaf_axes(g, op.outputs[0], op)
            if len(factors) == 2 and output_axes:
                first = output_axes[0]
                factors = sorted(factors, key=lambda x: first not in x.axes)
            inputs = tuple(x.name for x in factors)
            spec = dict(rename=rename)
            # the library GEMM multiplies operands of one dtype (an fp32 statistic times a bf16 tensor, e.g. a
            # rewritten rmsnorm backward term, has no library leaf; the fn-tagged contractions above cast for themselves)
            if len({g.tensors[i].dtype for i in inputs if i in g.tensors}) > 1:
                return None
            if _matches(g, op, "einsum", inputs, spec):
                axes = axes_of(root)
                roles = dict(axes=output_axes, contract=op.contract_axes)
                if len(factors) == 2:
                    a, b = (x.axes for x in factors)
                    roles.update(left=tuple(x for x in a if x not in b), right=tuple(x for x in b if x not in a),
                                 batch=tuple(x for x in a if x in b and x in axes))
                    contracted = tuple(x for x in a if x in b and x not in axes)
                    left = roles["left"]
                    roles["natural"] = bool(contracted and left and a == left + contracted and output_axes[:len(left)] == left)
                return Match("einsum", inputs, spec, roles)
        inputs, spec = None, None
        if isinstance(root, Cast) and isinstance(root.x, Tensor):
            inputs, spec = (root.x.name,), dict(fn="copy")
        elif isinstance(root, Concat) and all(isinstance(x, Tensor) for _, x in root.parts):
            inputs, spec = tuple(x.name for _, x in root.parts), dict(fn="concat", axis=root.axis)
        elif isinstance(root, Restrict) and isinstance(root.x, Tensor):
            inputs, spec = (root.x.name,), dict(fn="restrict", axis=root.axis, part=root.part)
        elif isinstance(root, Unary) and root.fn in ("neg", "silu", *_POINTWISE_UNARY) and isinstance(root.x, Tensor):
            inputs, spec = (root.x.name,), dict(fn=root.fn)
        elif isinstance(root, Binary) and root.op == "add" and isinstance(root.a, Tensor) and isinstance(root.b, Tensor):
            inputs, spec = (root.a.name, root.b.name), dict(fn="add")
        elif isinstance(root, Binary) and root.op == "add":
            output = op.outputs[0]
            terms = add_terms(op.roots[output])
            if len(terms) > 2 and all(isinstance(term, Tensor) for term in terms):
                inputs, spec = tuple(term.name for term in terms), dict(fn="add")
            else:
                left, right = _difference(root)
                if isinstance(left, Tensor) and isinstance(right, Tensor):
                    inputs, spec = (left.name, right.name), dict(fn="sub")
        else:
            scale, value = _scaled(root)
            if isinstance(value, Tensor):
                inputs, spec = (value.name,), dict(fn="scale", c=scale)
            elif body is root:
                inputs = _lse_bwd_inputs(g, factors, op.outputs[0], rename)
                if inputs is not None:
                    spec = dict(fn="lse_bwd")
        if spec is not None:
            spec["rename"] = rename
            if _matches(g, op, "elementwise", inputs, spec):
                return Match("elementwise", inputs, spec, {})
    # Construction sugar supplies a candidate pattern for the remaining existing leaves. It is accepted
    # only when regenerating it reproduces every root.
    if op.kind is not None and _matches(g, op, op.kind, op.inputs, {**op.spec, "rename": rename}):
        return Match(op.kind, op.inputs, {**op.spec, "rename": rename}, {})
    return None
