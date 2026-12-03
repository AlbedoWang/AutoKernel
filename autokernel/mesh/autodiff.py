"""IR-level reverse-mode autodiff.  Appends backward ops to a Graph as ordinary ops
(phase="bwd"); their layouts, reshards and live ranges are derived exactly like forward ops.

Rules selected from stored forward expressions:
  einsum A..->C         dA_i = einsum(dC, A_j (j != i)) with output axes = axes(A_i), contract = the rest
  rowwise rmsnorm       dX = rowwise(dY, X, g, rstd) [fn=rmsnorm_bwd];  dg = einsum(dY, X, rstd) over non-reduce axes
  elementwise           add/sub: alias matching gradients or reduce broadcast axes; silu/silu_mul/mul: use saved inputs
  attention             attention_bwd(Q, K, V, O, dO, L) -> dQ dK dV; contract_of: dQ:(k,), dK/dV:(s,)
  grouped_einsum        dX = grouped_einsum(dY, We);  dWe = grouped_einsum(X, dY) contracting the token axis
Multiple gradient contributions to one tensor are summed by an explicit elementwise add (acc_<t>).
Saved tensors: g.saved[bwd op] = forward tensors it reads.  Parameter gradients get role "grad"; an
optimizer op per parameter (phase "opt") closes the step.
"""
from __future__ import annotations

from dataclasses import replace

from autokernel.mesh.classify import classify
from autokernel.mesh.ir import Graph
from autokernel.mesh.semantics import _leaf_axes


def _grad_name(t):
    return "d" + t


def backward(g: Graph, seeds=None, optimizer="adam") -> Graph:
    """seeds: output tensors whose gradients are graph inputs (default: g.outputs)"""
    seeds = list(seeds or g.outputs)
    contrib: dict[str, list] = {}
    for t in seeds:
        dt = _grad_name(t)
        g.tensor(dt, g.tensors[t].axes, g.tensors[t].dtype, "input")
        contrib[t] = [dt]
    fwd_ops = [o for o in g.ops if o.phase == "fwd"]

    def grad_of(t):
        """the (accumulated) gradient tensor of t, or None if nothing flows into it"""
        c = contrib.get(t)
        if not c:
            return None
        if len(c) == 1:
            return c[0]
        dt = _grad_name(t)
        if dt in g.tensors and dt not in c:
            pass
        name = dt if dt not in g.tensors else dt + "_acc"
        g.tensor(name, g.tensors[t].axes, g.tensors[t].dtype, "grad" if g.tensors[t].role == "param" else "act")
        g.op("acc_" + t, "elementwise", tuple(c), (name,), spec=dict(fn="add"), phase="bwd")
        contrib[t] = [name]
        return name

    def new(t, like, role="act", dtype=None):
        if t in g.tensors:
            return t
        g.tensor(t, g.tensors[like].axes, dtype or g.tensors[like].dtype, role)
        return t

    def add_contrib(t, dt):
        if g.tensors[t].role == "state":
            return
        contrib.setdefault(t, []).append(dt)

    def role_of(t):
        return "grad" if g.tensors[t].role == "param" else "act"

    def grad_tensor(t, op, index):
        base = _grad_name(t)
        name = base if base not in g.tensors else f"{base}_{op.name}"
        if name in g.tensors:
            name = f"{name}_{index}"
        return new(name, t, role_of(t))

    def same_view(op, a, b):
        left, right = g.tensors[a], g.tensors[b]
        return left.axes == right.axes and left.dtype == right.dtype and _leaf_axes(g, a, op) == _leaf_axes(g, b, op)

    def product_grad(op, dY, index, factors=(), *, negate=False, alias=False):
        """Project a product with the output gradient back to one input's logical axes."""
        t = op.inputs[index]
        if g.tensors[t].dtype.startswith("int") or g.tensors[t].role == "state":
            return
        output = op.outputs[0]
        if alias and same_view(op, t, output) and not negate:
            add_contrib(t, dY)
            return
        da = grad_tensor(t, op, index)
        suffix = f"_{index}" if op.inputs.count(t) > 1 else ""
        name = f"d{op.name}_{t}{suffix}"
        if alias and same_view(op, t, output):
            g.op(name, "elementwise", (dY,), (da,), spec=dict(fn="neg"), phase="bwd")
        else:
            axes = set(_leaf_axes(g, output, op))
            for factor in factors:
                axes.update(_leaf_axes(g, factor, op))
            target = set(_leaf_axes(g, t, op))
            if not target <= axes:
                raise NotImplementedError(f"{op.name}: backward needs a broadcast over {sorted(target - axes)}")
            contract = tuple(a for a in op.iter_axes if a in axes - target)
            dst = new(f"{da}_unsigned", t) if negate else da
            rename = op.spec.get("rename", {})
            views = {x: rename[x] for x in factors if x in rename}
            if output in rename:
                views[dY] = rename[output]
            if t in rename:
                views[dst] = rename[t]
            g.op(f"{name}_reduce" if negate else name, "einsum", (dY, *factors), (dst,), contract=contract,
                 spec={"rename": views} if views else None, phase="bwd")
            if negate:
                g.op(name, "elementwise", (dst,), (da,), spec=dict(fn="neg"), phase="bwd")
        add_contrib(t, da)

    for op in reversed(fwd_ops):
        douts = {o: grad_of(o) for o in op.outputs}
        main_out = op.outputs[0]
        dY = douts[main_out]
        if dY is None:
            continue
        match = classify(g, op)
        if match is None:
            raise NotImplementedError(f"{op.name}: no backward rule for its stored expression")
        op = replace(op, inputs=match.inputs, spec=match.spec)
        rule = match.kind
        ren = op.spec.get("rename", {})
        if rule == "einsum":
            for i in range(len(op.inputs)):
                product_grad(op, dY, i, op.inputs[:i] + op.inputs[i + 1:])
        elif rule == "rowwise":
            fn = op.spec["fn"]
            r = op.spec["reduce_axis"]
            x = op.inputs[0]
            stats = tuple(op.spec.get("stats", ()))
            if fn == "rmsnorm":
                gain = op.inputs[1] if len(op.inputs) > 1 else None
                dx = new(_grad_name(x) + ("" if _grad_name(x) not in g.tensors else f"_{op.name}"), x)
                ins = (dY, x) + ((gain,) if gain else ()) + stats
                g.op(f"d{op.name}_{x}", "rowwise", ins, (dx,), spec=dict(fn="rmsnorm_bwd", reduce_axis=r), phase="bwd")
                add_contrib(x, dx)
                if gain:
                    dg = new(_grad_name(gain), gain, "grad")
                    non_r = tuple(a for a in g.tensors[x].axes if a != r)
                    g.op(f"d{op.name}_{gain}", "einsum", (dY, x) + stats, (dg,), contract=non_r,
                         spec=dict(fn="rmsnorm_dgain", reduce_axis=r), phase="bwd")
                    add_contrib(gain, dg)
            elif fn == "logsumexp":
                # L = logsumexp_r x:  dx = exp(x - L) dL
                dx = new(_grad_name(x) + ("" if _grad_name(x) not in g.tensors else f"_{op.name}"), x)
                g.op(f"d{op.name}_{x}", "elementwise", (x, main_out, dY), (dx,), spec=dict(fn="lse_bwd"), phase="bwd")
                add_contrib(x, dx)
            elif fn == "pick":
                # P = sum_r x (labels == ids_r):  dx = (labels == ids) dP
                lab, ids = op.inputs[1], op.inputs[2]
                dx = new(_grad_name(x) + ("" if _grad_name(x) not in g.tensors else f"_{op.name}"), x)
                g.op(f"d{op.name}_{x}", "elementwise", (ids, lab, dY), (dx,), spec=dict(fn="pick_bwd"), phase="bwd")
                add_contrib(x, dx)
            elif fn == "embed":
                # X[t, e] = sum_v Emb[v, e] (tok[t] == vid[v]):  dEmb = sum_t dX[t, e] (tok[t] == vid[v]); the token
                # ids get no gradient
                tok, ids = op.inputs[1], op.inputs[2]
                dw = new(_grad_name(x), x, role_of(x))
                g.op(f"d{op.name}_{x}", "einsum", (dY, tok, ids), (dw,), contract=tuple(g.tensors[tok].axes),
                     spec=dict(fn="embed_dw"), phase="bwd")
                add_contrib(x, dw)
            else:
                raise NotImplementedError(fn)
        elif rule == "elementwise":
            fn = op.spec.get("fn", "add")
            if fn in ("add", "sub", "copy", "neg"):
                for i in range(len(op.inputs)):
                    product_grad(op, dY, i, negate=fn == "neg" or (fn == "sub" and i == 1), alias=True)
            elif fn == "mul" and (len(op.inputs) != 2 or op.inputs[0] == op.inputs[1]
                                  or not all(same_view(op, t, main_out) for t in op.inputs)):
                for i in range(len(op.inputs)):
                    product_grad(op, dY, i, op.inputs[:i] + op.inputs[i + 1:])
            elif fn in ("silu", "scale"):
                a = op.inputs[0]
                da = grad_tensor(a, op, 0)
                inputs = (dY, a) if fn == "silu" else (dY,)
                g.op(f"d{op.name}_{a}", "elementwise", inputs, (da,),
                     spec={**op.spec, "fn": fn + "_bwd"}, phase="bwd")
                add_contrib(a, da)
            elif fn in ("mul", "silu_mul"):
                a, b = op.inputs
                da, db = grad_tensor(a, op, 0), grad_tensor(b, op, 1)
                g.op(f"d{op.name}", "elementwise", (dY, a, b), (da, db), spec=dict(fn=fn + "_bwd"), phase="bwd")
                add_contrib(a, da)
                add_contrib(b, db)
            elif fn == "concat":
                # Y = concat_axis(A_1, ..., A_n) over a direct sum axis = (+) part_i: dA_i = restrict_part_i(dY),
                # summed over the axes of Y that A_i is broadcast along (e.g. a key part shared by all heads)
                axis = op.spec["axis"]
                out_axes = g.tensors[main_out].axes
                for index, (t, part) in enumerate(zip(op.inputs, g.axes[axis].sum_of)):
                    if g.tensors[t].role == "state":
                        continue
                    da = grad_tensor(t, op, index)
                    piece_axes = tuple(part if a == axis else a for a in out_axes)
                    extra = tuple(a for a in piece_axes if a not in g.tensors[t].axes)
                    if not extra:
                        g.op(f"d{op.name}_{t}", "elementwise", (dY,), (da,),
                             spec=dict(fn="restrict", axis=axis, part=part), phase="bwd")
                    else:
                        piece = f"{da}_{part}"
                        g.tensor(piece, piece_axes, g.tensors[t].dtype)
                        g.op(f"d{op.name}_{t}_{part}", "elementwise", (dY,), (piece,),
                             spec=dict(fn="restrict", axis=axis, part=part), phase="bwd")
                        g.op(f"d{op.name}_{t}", "einsum", (piece,), (da,), contract=extra, phase="bwd")
                    add_contrib(t, da)
            else:
                raise NotImplementedError(fn)
        elif rule == "attention" and (op.spec.get("position_mask") or op.spec.get("score_parts") or op.spec.get("softcap")
                                       or op.spec.get("norm", "softmax") != "softmax"):
            raise NotImplementedError(f"{op.name}: backward of an attention variant")
        elif rule == "attention":
            q, k, v = op.inputs
            o, lse = op.outputs
            dq, dk, dv = new(_grad_name(q), q), new(_grad_name(k), k), new(_grad_name(v), v)
            kq = op.spec.get("key_axis", "k")
            sq = op.spec.get("query_axis", "s")
            rn = dict(ren)
            for grad, source in ((dq, q), (dk, k), (dv, v), (dY, o)):
                if source in ren:
                    rn[grad] = ren[source]
            # GQA: dK / dV also sum over the query heads' group axis (the query leaves K does not carry)
            def leaves(t):
                rt = ren.get(t, {})
                return [rt.get(a, a) for ax in g.tensors[t].axes for a in g.leaf_axes(ax)]
            extra = tuple(a for a in leaves(q) if a not in leaves(k) and a != sq)
            spec = dict(causal=op.spec.get("causal", False), rename=rn, gqa=op.spec.get("gqa", False),
                        query_axis=sq, key_axis=kq, contract_of={dq: (kq,), dk: (sq,) + extra, dv: (sq,) + extra})
            if "scale" in op.spec:
                spec["scale"] = op.spec["scale"]
            g.op(f"d{op.name}", "attention_bwd", (q, k, v, o, dY, lse), (dq, dk, dv), contract=(kq, sq) + extra,
                 spec=spec, phase="bwd")
            add_contrib(q, dq)
            add_contrib(k, dk)
            add_contrib(v, dv)
        elif rule == "grouped_einsum":
            flt = [t for t in op.inputs if not g.tensors[t].dtype.startswith("int")]
            idx = tuple(t for t in op.inputs if g.tensors[t].dtype.startswith("int"))       # routing index rides along
            x, we = flt
            tok, ex = op.spec["token_axis"], op.spec["expert_axis"]
            tk = op.spec.get("topk_axis")
            dwe = new(_grad_name(we), we, "grad")
            we_axes = set(g.tensors[we].axes)
            # dX: per (token, slot) pair a GEMM against the pair's expert; if X has no slot axis (the token
            # activation feeds every slot), the pair gradients are then summed over the slots by an einsum
            x_axes = g.tensors[x].axes
            if tk is not None and tk not in x_axes and tk in g.tensors[dY].axes:
                pairs = _grad_name(x) + f"_{op.name}_pairs"
                g.tensor(pairs, tuple(x_axes[:1]) + (tk,) + tuple(x_axes[1:]), g.tensors[x].dtype, "act")
                g.op(f"d{op.name}_{x}_pairs", "grouped_einsum", (dY, we) + idx, (pairs,),
                     contract=tuple(a for a in g.tensors[we].axes if a not in x_axes and a != ex),
                     spec=dict(op.spec), phase="bwd")
                dx = new(_grad_name(x) + ("" if _grad_name(x) not in g.tensors else f"_{op.name}"), x)
                g.op(f"d{op.name}_{x}", "einsum", (pairs,), (dx,), contract=(tk,), phase="bwd")
            else:
                dx = new(_grad_name(x) + ("" if _grad_name(x) not in g.tensors else f"_{op.name}"), x)
                g.op(f"d{op.name}_{x}", "grouped_einsum", (dY, we) + idx, (dx,),
                     contract=tuple(a for a in g.tensors[we].axes if a not in x_axes and a != ex),
                     spec=dict(op.spec), phase="bwd")
            # dWe: contract every axis of (X, dY) that the weight does not have (tokens and slots)
            dw_contract = tuple(a for a in list(x_axes) + list(g.tensors[dY].axes) if a not in we_axes and a not in ("",))
            dw_contract = tuple(dict.fromkeys(dw_contract))
            g.op(f"d{op.name}_{we}", "grouped_einsum", (x, dY) + idx, (dwe,), contract=dw_contract, spec=dict(op.spec), phase="bwd")
            add_contrib(x, dx)
            add_contrib(we, dwe)
        else:
            raise NotImplementedError(rule)
    # materialize accumulated gradients of parameters and inputs
    for t in list(g.params) + list(g.inputs):
        if t in contrib:
            grad_of(t)
    # a differentiable graph input's gradient is a result of the step: what precedes this graph (the previous layer of
    # a stack, the embedding) consumes it -- an output, not dead code the extraction may drop
    for t in list(g.inputs):
        if t in contrib and contrib[t][0] not in g.outputs:
            g.outputs.append(contrib[t][0])
    # saved tensors: forward tensors read by backward ops
    fwd_tensors = {t for o in fwd_ops for t in o.inputs + o.outputs}
    for o in g.ops:
        if o.phase == "bwd":
            g.saved[o.name] = tuple(t for t in o.inputs if t in fwd_tensors)
    # optimizer sink per parameter
    if optimizer:
        for w in list(g.params):
            if g.tensors[w].role == "state":
                continue
            dw = contrib.get(w)
            if not dw:
                continue
            nw = w + "_next"
            g.tensor(nw, g.tensors[w].axes, g.tensors[w].dtype, "param")
            g.op(f"opt_{w}", "elementwise", (w, dw[0]), (nw,), spec=dict(fn=optimizer), phase="opt")
    return g


def param_grad(g: Graph, w: str):
    o = g.op_by_name(f"opt_{w}")
    return o.inputs[1]
