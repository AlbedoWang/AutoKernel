"""IR-level reverse-mode autodiff.  Appends backward ops to a Graph as ordinary ops
(phase="bwd"); their layouts, reshards and live ranges are derived exactly like forward ops.

Rules per kind:
  einsum A..->C         dA_i = einsum(dC, A_j (j != i)) with output axes = axes(A_i), contract = the rest
  rowwise rmsnorm       dX = rowwise(dY, X, g, rstd) [fn=rmsnorm_bwd];  dg = einsum(dY, X, rstd) over non-reduce axes
  elementwise           add/sub: grads alias dY (no op); silu/silu_mul/mul: elementwise bwd with saved inputs
  attention             attention_bwd(Q, K, V, O, dO, L) -> dQ dK dV; contract_of: dQ:(k,), dK/dV:(s,)
  grouped_einsum        dX = grouped_einsum(dY, We);  dWe = grouped_einsum(X, dY) contracting the token axis
Multiple gradient contributions to one tensor are summed by an explicit elementwise add (acc_<t>).
Saved tensors: g.saved[bwd op] = forward tensors it reads.  Parameter gradients get role "grad"; an
optimizer op per parameter (phase "opt") closes the step.
"""
from __future__ import annotations

from autokernel.mesh.ir import Graph, Op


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

    for op in reversed(fwd_ops):
        douts = {o: grad_of(o) for o in op.outputs}
        main_out = op.outputs[0]
        dY = douts[main_out]
        if dY is None:
            continue
        ren = op.spec.get("rename", {})
        if op.kind == "einsum":
            for i, a in enumerate(op.inputs):
                if g.tensors[a].dtype.startswith("int") or g.tensors[a].role == "state":
                    continue
                others = [x for j, x in enumerate(op.inputs) if j != i]
                da = new(_grad_name(a) + ("" if _grad_name(a) not in g.tensors else f"_{op.name}"), a, role_of(a))
                # contract = op axes not in a (through a's rename)
                a_axes = set()
                for ax in g.tensors[a].axes:
                    for b in g.leaf_axes(ax):
                        a_axes.add(ren.get(a, {}).get(b, b))
                contract = tuple(x for x in op.iter_axes if x not in a_axes)
                spec = {}
                if ren:
                    spec["rename"] = {k: v for k, v in ren.items() if k in others + [a, da]}
                    if a in ren:
                        spec["rename"][da] = ren[a]
                g.op(f"d{op.name}_{a}", "einsum", tuple([dY] + others), (da,), contract=contract,
                     spec=spec, phase="bwd")
                add_contrib(a, da)
        elif op.kind == "rowwise":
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
        elif op.kind == "elementwise":
            fn = op.spec.get("fn", "add")
            if fn in ("add", "sub"):
                for i, a in enumerate(op.inputs):
                    if fn == "sub" and i == 1:
                        da = new(_grad_name(a), a, role_of(a))
                        g.op(f"d{op.name}_{a}", "elementwise", (dY,), (da,), spec=dict(fn="neg"), phase="bwd")
                        add_contrib(a, da)
                    else:
                        add_contrib(a, dY)                       # alias: no op
            elif fn in ("silu", "scale"):
                a = op.inputs[0]
                da = new(_grad_name(a), a)
                inputs = (dY, a) if fn == "silu" else (dY,)
                g.op(f"d{op.name}_{a}", "elementwise", inputs, (da,),
                     spec={**op.spec, "fn": fn + "_bwd"}, phase="bwd")
                add_contrib(a, da)
            elif fn in ("mul", "silu_mul"):
                a, b = op.inputs
                da, db = new(_grad_name(a), a), new(_grad_name(b), b)
                g.op(f"d{op.name}", "elementwise", (dY, a, b), (da, db), spec=dict(fn=fn + "_bwd"), phase="bwd")
                add_contrib(a, da)
                add_contrib(b, db)
            else:
                raise NotImplementedError(fn)
        elif op.kind == "attention" and (op.spec.get("score_parts") or op.spec.get("softcap")
                                         or op.spec.get("norm", "softmax") != "softmax"):
            raise NotImplementedError(f"{op.name}: backward of an attention variant (score parts / softcap / sigmoid)")
        elif op.kind == "attention":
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
        elif op.kind == "grouped_einsum":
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
            raise NotImplementedError(op.kind)
    # materialize accumulated gradients of parameters and inputs
    for t in list(g.params) + list(g.inputs):
        if t in contrib:
            grad_of(t)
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
