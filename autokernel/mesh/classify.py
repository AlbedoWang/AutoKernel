"""Structural library matches. Stored expressions remain authoritative for unmatched/generated operations."""
from __future__ import annotations

from dataclasses import dataclass, replace

from autokernel.kernel.expr import (Binary, Concat, Const, Mask, Reduce, Restrict, Tensor, Unary,
                                   add_terms, axes_of, canon, mul_factors, struct_key, walk)
from autokernel.mesh.ir import Illegal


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
    from autokernel.mesh.semantics import expr_of
    try:
        roots, stats = expr_of(g, replace(op, kind=kind, inputs=tuple(inputs), spec=spec))
    except (Illegal, KeyError, ValueError, IndexError):
        return False
    return roots.keys() == op.roots.keys() and stats.keys() == op.stats.keys() and all(
        _key(roots[name]) == _key(root) for name, root in op.roots.items())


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


def _attention(g, op, roots, rename):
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
        if mask.col_axis != kaxis or mask.window is not None or mask.row_map != ("block", 0) or mask.col_map != ("block", 0):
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
    # Value/key sharing is a semantic relation, independent of the caller's operand list order.
    parts.sort(key=lambda part: (_key(part[1]) != _key(value), part[2], part[0].name, part[1].name))
    head_parts = {a for axis in g.axes.values() for a in axis.parts}
    queries = set.intersection(*(set(q.axes) - set(k.axes) - head_parts for q, k, _ in parts))
    if mask is not None:
        queries &= {mask.row_axis}
    if len(queries) != 1:
        return None
    qaxis = next(iter(queries))
    q, k, _ = parts[0]
    inputs = [q.name, k.name, value.name]
    score_parts = []
    for qi, ki, _ in parts[1:]:
        score_parts.append((len(inputs), len(inputs) + 1))
        inputs.extend((qi.name, ki.name))
    spec = dict(rename=rename, query_axis=qaxis, key_axis=kaxis, scale=scale, causal=mask is not None,
                norm=norm, sigmoid_bias=bias, score_parts=tuple(score_parts), softcap=cap,
                gqa=bool((set(q.axes) - set(k.axes)) & head_parts))
    if not _matches(g, op, "attention", inputs, spec):
        return None
    return Match("attention", tuple(inputs), spec,
                 dict(scores=tuple((q.name, k.name, axis) for q, k, axis in parts), value=value.name,
                      key_axis=kaxis, query_axis=qaxis, shared_value=any(_key(k) == _key(value) for _, k, _ in parts),
                      scale=scale, norm=norm, softcap=cap, mask=mask))


def classify(g, op):
    """Return an exact library match, or None when only expression code generation can execute the op."""
    if not op.roots:
        return Match(op.kind, op.inputs, dict(op.spec), {}) if op.kind in ("grouped_einsum", "gather", "scatter") else None
    names = tuple(op.roots)
    roots = dict(zip(names, canon(list(op.roots.values()))))
    read = _reads(g, roots.values())
    if read is None:
        return None
    reads, rename = read
    match = _attention(g, op, roots, rename)
    if match is not None:
        return match
    if len(roots) == 1 and not op.stats:
        root = next(iter(roots.values()))
        body = root
        while isinstance(body, Reduce) and body.op == "sum":
            body = body.x
        factors = mul_factors(body)
        if all(isinstance(x, Tensor) for x in factors):
            output_axes = tuple(a for axis in g.tensors[op.outputs[0]].axes for a in g.leaf_axes(axis))
            if len(factors) == 2 and output_axes:
                first = output_axes[0]
                factors = sorted(factors, key=lambda x: first not in x.axes)
            inputs = tuple(x.name for x in factors)
            spec = dict(rename=rename)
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
        if isinstance(root, Concat) and all(isinstance(x, Tensor) for _, x in root.parts):
            inputs, spec = tuple(x.name for _, x in root.parts), dict(fn="concat", axis=root.axis)
        elif isinstance(root, Restrict) and isinstance(root.x, Tensor):
            inputs, spec = (root.x.name,), dict(fn="restrict", axis=root.axis, part=root.part)
        elif isinstance(root, Unary) and root.fn in ("neg", "silu") and isinstance(root.x, Tensor):
            inputs, spec = (root.x.name,), dict(fn=root.fn)
        elif isinstance(root, Binary) and root.op == "add" and isinstance(root.a, Tensor) and isinstance(root.b, Tensor):
            inputs, spec = (root.a.name, root.b.name), dict(fn="add")
        else:
            scale, value = _scaled(root)
            if isinstance(value, Tensor):
                inputs, spec = (value.name,), dict(fn="scale", c=scale)
        if spec is not None:
            spec["rename"] = rename
            if _matches(g, op, "elementwise", inputs, spec):
                return Match("elementwise", inputs, spec, {})
    # Construction sugar supplies a candidate pattern for the remaining existing leaves (backward norms,
    # indexed gradients, optimizer updates). It is accepted only when regenerating it reproduces every root.
    if op.kind is not None and _matches(g, op, op.kind, op.inputs, {**op.spec, "rename": rename}):
        return Match(op.kind, op.inputs, {**op.spec, "rename": rename}, {})
    return None
