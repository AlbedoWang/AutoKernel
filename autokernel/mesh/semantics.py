"""Global expressions constructed by Graph.op; tiling never changes scalar constants."""
from __future__ import annotations

import math

from autokernel.mesh.ir import Illegal, Unsupported
from autokernel.kernel.expr import Cast, FLOAT_DTYPES, Binary, Concat, Const, Mask, Restrict, Tensor, Unary, exp, inv, log, neg, rmax, rsqrt, rsum, sigmoid, tanh

EPS = 1e-6
ADAM = dict(lr=1e-3, betas=(0.9, 0.95), eps=1e-8)
_POINTWISE_UNARY = ("exp", "log", "sqrt", "rsqrt", "sigmoid", "tanh", "relu", "erf", "cos", "sin")

def _leaf_axes(g, t, op=None):
    ren = op.spec.get("rename", {}).get(t, {}) if op is not None else {}
    out = []
    for a in g.tensors[t].axes:
        parts = g.axes[a].parts or (a,)
        out += [ren.get(p, p) for p in parts]
    return tuple(out)


def _read_views(g, op):
    """Logical axes in storage order for each distinct read of an input."""
    from autokernel.kernel.expr import walk

    key = tuple(root.id for root in op.roots.values())
    memo = g.__dict__.setdefault("_read_views_memo", {})
    if key not in memo:
        views = {}
        for node in walk(op.roots.values()):
            if isinstance(node, Tensor):
                views.setdefault(node.name, {})[node.axes] = None
        memo[key] = {name: tuple(axes) for name, axes in views.items()}
    return memo[key]


def _rename_op_tensors(op, names):
    """Rename only tensor references in an op, preserving its axis and operation identities."""
    from dataclasses import replace
    from autokernel.kernel.expr import replace as replace_expr, walk

    def name(t):
        return names.get(t, t)

    reads = {n.id: Tensor(name(n.name), n.axes) for n in walk(op.roots.values())
             if isinstance(n, Tensor) and name(n.name) != n.name}
    roots = dict(zip(map(name, op.roots), replace_expr(list(op.roots.values()), reads)))
    stats = {name(t): roots[name(t)] for t in op.stats}
    spec = dict(op.spec)
    for field in ("rename", "contract_of"):
        if field in spec:
            spec[field] = {name(t): v for t, v in spec[field].items()}
    if "stats" in spec:
        spec["stats"] = tuple(map(name, spec["stats"]))
    if "expr" in spec:              # (fn expr: the stored expression's tensor leaves)
        spec["expr"] = dict(spec["expr"], nodes=[dict(n, name=name(n["name"])) if n["k"] == "T" else n
                                                for n in spec["expr"]["nodes"]])
    return replace(op, inputs=tuple(map(name, op.inputs)), outputs=tuple(map(name, op.outputs)),
                   linear_in=tuple(map(name, op.linear_in)), spec=spec, roots=roots, stats=stats)


def rsum_many(axes, e):
    for a in axes:
        e = rsum(a, e)
    return e


def _tensor_sum_inputs(op):
    """Inputs whose joint sum partials can be reduced after a tensor add/subtract."""
    from autokernel.kernel.expr import walk

    if len(op.roots) != 1:
        return ()
    root, = op.roots.values()
    if not isinstance(root, Binary) or root.op not in ("add", "sub"):
        return ()
    inputs = []
    for node in walk(root):
        if isinstance(node, Tensor):
            inputs.append(node.name)
        elif not isinstance(node, Binary) or node.op not in ("add", "sub"):
            return ()
    return tuple(inputs)


def accepts_sum_partial(g, op, t):
    """An explicit conversion is a reduction boundary, including when loaded from a plan."""
    from autokernel.kernel.expr import walk
    if any(isinstance(node, Cast) for node in walk(op.roots.values())):
        return False
    if g.numerics_version:
        return op.kind == "elementwise" and op.spec.get("fn") in ("copy", "restrict") and all(
            g.tensors[o].dtype == g.tensors[t].dtype for o in op.outputs)
    return True


def linear_inputs(g, op):
    """Inputs that can carry deferred sum partials, jointly for tensor sums and individually otherwise."""
    from autokernel.kernel.expr import Reduce, children, walk
    additive = _tensor_sum_inputs(op)
    if additive:
        return tuple(name for name in op.inputs if name in additive and not g.tensors[name].dtype.startswith("int")
                     and accepts_sum_partial(g, op, name))
    out = []
    for name in op.inputs:
        if g.tensors[name].dtype.startswith("int") or not accepts_sum_partial(g, op, name):
            continue
        degree = {}
        for node in walk(op.roots.values()):
            if isinstance(node, Tensor):
                value = frozenset((1 if node.name == name else 0,))
            elif isinstance(node, Const):
                value = frozenset() if node.value == 0 else frozenset((0,))
            else:
                args = [degree[x.id] for x in children(node)]
                if isinstance(node, Binary) and node.op == "mul" and any(a == frozenset() for a in args):
                    value = frozenset()
                elif any(a is None for a in args):
                    value = None
                elif isinstance(node, Binary) and node.op in ("add", "sub"):
                    value = args[0] | args[1]
                elif isinstance(node, Binary) and node.op == "mul":
                    value = frozenset(a + b for a in args[0] for b in args[1])
                elif isinstance(node, Binary) and node.op == "div" and args[1] <= {0}:
                    value = args[0]
                elif (isinstance(node, Reduce) and node.op == "sum" or isinstance(node, Restrict) or
                      isinstance(node, Unary) and node.fn == "neg"):
                    value = args[0]
                elif isinstance(node, Concat):
                    value = frozenset().union(*args)
                else:
                    value = frozenset((0,)) if all(a <= {0} for a in args) else None
            degree[node.id] = value
        roots = [degree[root.id] for root in op.roots.values()]
        if roots and any(d == {1} for d in roots) and all(d is not None and d <= {1} for d in roots):
            out.append(name)
    return tuple(out)


def _points_of_size_one(g, op, e):
    """e, whose Concat components missing from their values (point components, kernel/expr) have size 1"""
    from autokernel.kernel.expr import axes_of, walk
    for node in walk(e):
        if isinstance(node, Concat) and any(p not in axes_of(x) and g.axes[p].size != 1 for p, x in node.parts):
            raise Illegal(f"{op.name}: a concat component of size > 1 that its value does not carry")
    return e


def expr_of(g, op):
    """Return output roots and statistics in global named axes, including optimizer-state outputs."""
    if op.kind in ("grouped_einsum", "gather", "scatter", "local_map") or op.spec.get("position_mask"):
        return {}, {}              # indexed/ragged leaves and opaque local functions retain their declared contract
    sizes = {a: ax.size for a, ax in g.axes.items() if not ax.parts}
    args = {t: Tensor(t, _leaf_axes(g, t, op)) for t in op.inputs}
    env, st = {}, {}
    if op.kind == "einsum":
        if op.spec.get("fn") == "embed_dw":
            # the embedding's gradient: dEmb[v, e] = sum_t dX[t, e] (tok[t] == vid[v]) (a scatter-add of the rows)
            dx, tok, ids = (args[t] for t in op.inputs)
            env[op.outputs[0]] = rsum_many(list(op.contract_axes), dx * Binary("eq", tok, ids))
            return env, st
        if op.spec.get("fn") == "rmsnorm_dgain":
            dy, x, rstd = (args[t] for t in op.inputs)
            e = rsum_many([a for a in _leaf_axes(g, op.inputs[1], op) if a != op.spec["reduce_axis"]], dy * (x * rstd))
            env[op.outputs[0]] = e
            return env, st
        prod = args[op.inputs[0]]
        for t in op.inputs[1:]:
            prod = prod * args[t]
        e = rsum_many(list(op.contract_axes), prod)
        env[op.outputs[0]] = e
    elif op.kind == "rowwise":
        fn = op.spec["fn"]
        r = op.spec["reduce_axis"]
        x = args[op.inputs[0]]
        if fn in ("max", "sum"):
            # a plain row reduction (primitive): max_r x or sum_r x
            env[op.outputs[0]] = (rmax if fn == "max" else rsum)(r, x)
            return env, st
        if fn == "logsumexp":
            # L = M + log sum_r exp(x - M),  M = max_r x
            M = rmax(r, x)
            env[op.outputs[0]] = M + log(rsum(r, exp(x - M)))
            st[op.outputs[0]] = env[op.outputs[0]]
            return env, st
        if fn in ("pick", "embed"):
            # the label's entry: sum_r x (labels == ids_r)   (ids: the r axis' global ids, sharded like x).
            # embed is the same sum with the table's other axes and the token axes of the ids: X[t, e] =
            # sum_v Emb[v, e] (tok[t] == vid[v]) -- a vocab-sharded table leaves a partial sum (Megatron's
            # vocab-parallel embedding)
            lab, ids = args[op.inputs[1]], args[op.inputs[2]]
            env[op.outputs[0]] = rsum(r, x * Binary("eq", lab, ids))
            return env, st
        if fn == "rmsnorm_bwd":
            # y = x rstd g:  dx = rstd (g dy) - x rstd^3 (1/E) sum_r (g dy x)   (rstd is the forward statistic)
            dy, xx = args[op.inputs[0]], args[op.inputs[1]]
            rest = [args[t] for t in op.inputs[2:]]
            gain = rest[0] if len(rest) == 2 else None
            rstd = rest[-1]
            gd = dy * gain if gain is not None else dy
            c = rsum(r, gd * xx) * Const(1.0 / sizes[r])
            env[op.outputs[0]] = rstd * gd - xx * (rstd * rstd * rstd) * c
            return env, st
        # a row normalization over a product axis (a traced q / k norm across the heads, stored as one dimension):
        # the mean over all its parts
        parts = g.axes[r].parts if r in g.axes and g.axes[r].parts else (r,)

        def rsum_all(e):
            for p in parts:
                e = rsum(p, e)
            return e
        if fn == "rmsnorm":
            E = math.prod(sizes[p] for p in parts)
            rstd = rsqrt(rsum_all(x * x) * Const(1.0 / E) + Const(float(op.spec.get("eps", EPS))))
            y = x * rstd
            if len(op.inputs) > 1:
                y = y * args[op.inputs[1]]
            env[op.outputs[0]] = y
            if len(op.outputs) > 1:
                env[op.outputs[1]] = rstd
                st[op.outputs[1]] = rstd
        elif fn == "layernorm":
            # y = (x - mean) rstd [* gain] [+ bias], mean = sum_r x / E, rstd = 1 / sqrt(sum_r (x - mean)^2 / E + eps);
            # the inputs after x: the gain if spec gain, then the bias if spec bias
            E = math.prod(sizes[p] for p in parts)
            xc = x - rsum_all(x) * Const(1.0 / E)
            y = xc * rsqrt(rsum_all(xc * xc) * Const(1.0 / E) + Const(float(op.spec.get("eps", EPS))))
            rest = [args[t] for t in op.inputs[1:]]
            if op.spec.get("gain"):
                y = y * rest.pop(0)
            if op.spec.get("bias"):
                y = y + rest.pop(0)
            env[op.outputs[0]] = y
        else:
            raise Illegal(f"rowwise {fn} not lowered")
    elif op.kind == "elementwise" and op.spec.get("fn") == "adam":
        # Adam on the fp32 master (runtime/lib.adam_step semantics): the optimizer state is not part of the graph,
        # so it enters as pseudo tensors <w>:master / :m / :v (fp32, the parameter's local shape) and <w>:step (the
        # step count after this step's increment), and leaves as <w>:master_out / :m_out / :v_out, written in
        # place over the same state buffers (element-wise: each element is read before it is written)
        w, dw = op.inputs
        ax = _leaf_axes(g, w)
        stt = {}
        for k_ in ("master", "m", "v"):
            n_ = f"{w}:{k_}"
            stt[k_] = Tensor(n_, ax)
        n_ = f"{w}:step"
        t_ = Tensor(n_, ())
        b1, b2, lr, eps = ADAM["betas"][0], ADAM["betas"][1], ADAM["lr"], ADAM["eps"]
        gr = args[dw]
        m1 = Const(b1) * stt["m"] + Const(1.0 - b1) * gr
        v1 = Const(b2) * stt["v"] + Const(1.0 - b2) * (gr * gr)
        bc1 = Const(1.0) - exp(t_ * Const(math.log(b1)))
        bc2 = Const(1.0) - exp(t_ * Const(math.log(b2)))
        upd = (m1 * inv(bc1)) * inv(Unary("sqrt", v1 * inv(bc2)) + Const(eps))
        master1 = stt["master"] - Const(lr) * upd
        env[op.outputs[0]] = master1
        for k_, e_ in (("master", master1), ("m", m1), ("v", v1)):
            env[f"{w}:{k_}_out"] = e_
    elif op.kind == "elementwise":
        fn = op.spec.get("fn", "add")
        a = [args[t] for t in op.inputs]
        if fn == "concat":
            axis = op.spec["axis"]
            parts = g.axes[axis].sum_of
            if not parts or len(parts) != len(a):
                raise Illegal(f"{op.name}: concat inputs must match the declared direct-sum components")
            e = _points_of_size_one(g, op, Concat(axis, tuple(zip(parts, a))))
        elif fn == "restrict":
            axis, part = op.spec["axis"], op.spec["part"]
            parts = g.axes[axis].sum_of
            if len(a) != 1 or part not in parts:
                raise Illegal(f"{op.name}: restrict requires one input and a declared direct-sum component")
            offset = sum(g.axes[p].size for p in parts[:parts.index(part)])
            e = Restrict(a[0], axis, part, offset)
        elif fn == "add":
            e = a[0]
            for b in a[1:]:
                e = e + b
        elif fn == "sub":
            e = a[0] - a[1]
        elif fn == "lse_bwd":
            # L = logsumexp_v x:  dx = exp(x - L) dL   (inputs x, L, dL)
            e = exp(a[0] - a[1]) * a[2]
        elif fn == "pick_bwd":
            # P = sum_v x (labels == ids_v):  dx = (labels == ids) dP   (inputs ids, labels, dP)
            e = Binary("eq", a[1], a[0]) * a[2]
        elif fn == "neg":
            e = neg(a[0])
        elif fn == "copy":
            # numerics v1: a conversion between floats rounds (a Cast); v2: a storage format, the identity (its rounding
            # points are the graph's inputs, parameters and outputs at their dtypes)
            src, dst = (g.tensors[t].dtype for t in (op.inputs[0], op.outputs[0]))
            e = Cast(a[0], src, dst) if g.numerics_version == 1 and src != dst and src in FLOAT_DTYPES and dst in FLOAT_DTYPES else a[0]
        elif fn == "silu":
            e = Unary("silu", a[0])
        elif fn == "silu_mul":
            e = Unary("silu", a[0]) * a[1]
        elif fn == "scale":
            e = a[0] * Const(op.spec.get("c", 1.0))
        elif fn == "addc":
            e = a[0] + Const(float(op.spec["c"]))
        elif fn == "gelu":
            # tanh: 0.5 x (1 + tanh(sqrt(2 / pi) (x + 0.044715 x^3))); none: 0.5 x (1 + erf(x / sqrt(2)))
            x = a[0]
            if op.spec.get("approximate", "none") == "tanh":
                t = tanh(Const(math.sqrt(2.0 / math.pi)) * (x + Const(0.044715) * (x * x * x)))
            else:
                t = Unary("erf", x * Const(1.0 / math.sqrt(2.0)))
            e = Const(0.5) * x * (Const(1.0) + t)
        elif fn == "expr":
            # a chain of elementwise ops as one (workloads/aten.py canonicalization): its expression over the inputs'
            # leaf axes, as kernel/expr.to_json wrote it
            from autokernel.kernel.expr import from_json, walk
            e = from_json(op.spec["expr"])[0]
            if any(isinstance(n, Tensor) and n.name not in op.inputs for n in walk(e)):
                raise Illegal(f"{op.name}: expression reads a tensor that is not an input")
            e = _points_of_size_one(g, op, e)
        elif fn == "mul":
            e = a[0]
            for b in a[1:]:
                e = e * b
        elif fn == "div":
            e = a[0] / a[1]
        elif fn in _POINTWISE_UNARY:
            e = Unary(fn, a[0])
        elif fn in ("silu_bwd", "scale_bwd", "mul_bwd", "silu_mul_bwd"):
            # gradients: dsilu(x) = sigmoid(x) (1 + x (1 - sigmoid(x)))
            dy = a[0]
            if fn == "scale_bwd":
                env[op.outputs[0]] = dy * Const(op.spec.get("c", 1.0))
            elif fn == "silu_bwd":
                sg = Unary("sigmoid", a[1])
                env[op.outputs[0]] = dy * (sg * (Const(1.0) + a[1] * (Const(1.0) - sg)))
            elif fn == "mul_bwd":
                env[op.outputs[0]] = dy * a[2]
                env[op.outputs[1]] = dy * a[1]
            else:
                sg = Unary("sigmoid", a[1])
                env[op.outputs[0]] = dy * a[2] * (sg * (Const(1.0) + a[1] * (Const(1.0) - sg)))
                env[op.outputs[1]] = dy * Unary("silu", a[1])
            return env, st
        else:
            raise Illegal(f"elementwise {fn} not lowered")
        env[op.outputs[0]] = e
    elif op.kind == "attention":
        # scores s = scale * (q . k  [+ q_j . k_j of every further score part, e.g. MLA's rope part]), soft-capped
        # (c tanh(s / c)), masked; softmax (O, its lse L) or sigmoid (O = sum_k sigmoid(s + b) v, no statistic)
        q, k, v = (args[t] for t in op.inputs[:3])
        kax = op.spec.get("key_axis", "k")
        qax = op.spec.get("query_axis", "s")
        qa, ka = _leaf_axes(g, op.inputs[0], op), _leaf_axes(g, op.inputs[1], op)
        common = [a for a in qa if a in ka and a not in (qax, kax)]
        inner = [a for a in common if g.axes[a].has("inner")]
        d = inner[0] if inner else qa[-1]                  # the head dimension (contracted in q.k)
        scale = float(op.spec.get("scale", 1.0 / math.sqrt(sizes[d])))
        dots = rsum(d, q * k)
        for qi, ki in op.spec.get("score_parts", ()):
            q2, k2 = args[op.inputs[qi]], args[op.inputs[ki]]
            a2 = _leaf_axes(g, op.inputs[qi], op)
            k2a = _leaf_axes(g, op.inputs[ki], op)
            d2 = [a for a in a2 if a in k2a and a not in (qax, kax) and a not in common]
            if len(d2) != 1:
                raise Illegal(f"{op.name}: score part {op.inputs[qi]} . {op.inputs[ki]} must contract one axis of its own")
            dots = dots + rsum(d2[0], q2 * k2)
        s = dots * Const(scale)
        cap = op.spec.get("softcap")
        if cap:
            s = Const(float(cap)) * tanh(s * Const(1.0 / float(cap)))
        if op.spec.get("causal", False):
            s = Mask(s, qax, kax, col_map=("block", op.spec.get("key_position_start", 0)),
                     window=op.spec.get("window_size"))
        if op.spec.get("norm", "softmax") == "sigmoid":
            p = sigmoid(s + Const(float(op.spec.get("sigmoid_bias", 0.0))))
            env[op.outputs[0]] = rsum(kax, p * v)
            return env, st
        M = rmax(kax, s)
        p = exp(s - M)
        l = rsum(kax, p)
        acc = rsum(kax, p * v)
        env[op.outputs[0]] = acc * inv(l)
        if len(op.outputs) > 1:
            lse = M + log(l)
            env[op.outputs[1]] = lse
            st[op.outputs[1]] = lse
    elif op.kind == "attention_bwd":
        # the standard backward: P = exp(s - L) with the forward's lse L, dP = do . v,
        # D = rowsum(do * o), dS = P (dP - D); dq = scale dS k, dk = scale dS^T q, dv = P^T do -- dk / dv summed
        # over the query heads of a KV head's group too (GQA: the query leaves K does not carry)
        q, k, v, o_, do, L = (args[t] for t in op.inputs)
        kax = op.spec.get("key_axis", "k")
        qax = op.spec.get("query_axis", "s")
        qa, ka = _leaf_axes(g, op.inputs[0], op), _leaf_axes(g, op.inputs[1], op)
        common = [a for a in qa if a in ka and a not in (qax, kax)]
        inner = [a for a in common if g.axes[a].has("inner")]
        d = inner[0] if inner else qa[-1]
        scale = float(op.spec.get("scale", 1.0 / math.sqrt(sizes[d])))
        s_ = rsum(d, q * k) * Const(scale)
        if op.spec.get("causal", False):
            s_ = Mask(s_, qax, kax)
        P = exp(s_ - L)
        # the value head dimension: V's axes that the scores do not carry (d itself when V shares the q.k head
        # dimension; MLA's value width v when it differs)
        p_axes = (set(qa) | set(ka)) - {d}
        vd = [a for a in _leaf_axes(g, op.inputs[2], op) if a not in p_axes]
        dP = rsum_many(vd, do * v)
        D = rsum_many(vd, do * o_)
        dS = P * (dP - D)
        extra = [a for a in qa if a not in ka and a != qax]
        dq_t, dk_t, dv_t = op.outputs
        env[dq_t] = rsum(kax, dS * k) * Const(scale)
        env[dk_t] = rsum_many(extra, rsum(qax, dS * q)) * Const(scale)
        env[dv_t] = rsum_many(extra, rsum(qax, P * do))
    else:
        raise Unsupported(f"{op.kind}: no kernel-graph lowering (library leaf only)")
    return env, st
