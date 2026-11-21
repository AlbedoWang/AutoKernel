"""Mesh-graph ops (einsum / rowwise / elementwise / attention) of one cluster -> KernelGraph (expression DAG with
local axis sizes).  The lowering gives the *exact* semantics; decompositions (online softmax, deferred
scale, split) are derived later from the tilings, alternatives come from the rewrite rules.

  einsum                 Reduce(sum, k1, Reduce(sum, k2, ... A * B))
  rowwise rmsnorm        x * rsqrt(sum_e(x*x) * (1/E) + eps) * g ;   stat rstd = rsqrt(...)
  elementwise            add / sub / neg / copy / silu / silu_mul / scale
  attention              O = sum_k exp(s - M) v * inv(sum_k exp(s - M)),  s = scale * sum_d q k,  M = max_k s,
                         stat L = M + log(sum_k exp(s - M));  causal -> Mask on s
Division is lowered as mul(x, inv(y)).  Composite axes are expanded to their leaf axes; per-op renames
(K's s read as k) are applied to the tensor views.
"""
from __future__ import annotations

import hashlib
import math

from autokernel.mesh.ir import Graph, Illegal, Unsupported, layout_of
from autokernel.kernel.expr import Binary, Const, Expr, Mask, Reduce, Tensor, Unary, exp, inv, log, neg, rmax, rsqrt, rsum, sigmoid, subst_axes, tanh
from autokernel.kernel.kir import BoundaryTensor, KernelGraph

EPS = 1e-6
ADAM = dict(lr=1e-3, betas=(0.9, 0.95), eps=1e-8)      # = runtime/lib.adam_step defaults (weight decay 0)


def _leaf_axes(g, t, op=None):
    ren = op.spec.get("rename", {}).get(t, {}) if op is not None else {}
    out = []
    for a in g.tensors[t].axes:
        parts = g.axes[a].parts or (a,)
        out += [ren.get(p, p) for p in parts]
    return tuple(out)


def out_axes(g: Graph, kg, name):
    """storage axis order of a kernel output: a graph tensor's leaf axes, or -- for an optimizer-state pseudo tensor
    <w>:<state>_out written in place -- the axes of its state input"""
    if name in g.tensors:
        return _leaf_axes(g, name)
    return tuple(kg.inputs[name[:-len("_out")]].axes)


def local_sizes(g: Graph, ops, tilings):
    """axis -> local size under the cluster's mesh tilings (an axis sharded by any op's tiling is divided)"""
    from autokernel.mesh.ir import local_size
    sizes = {}
    for a, ax in g.axes.items():
        if ax.parts:
            continue
        n = ax.size
        for name in ops:
            t = tilings.get(name)
            if t is None:
                continue
            n = min(n, local_size(g, g.op_by_name(name), t, a))
        sizes[a] = n
    return sizes


GROUP_ROWS = "r"                  # the ragged row axis of a grouped (expert) contraction


def lower_grouped(g: Graph, op, tiling) -> KernelGraph:
    """grouped_einsum (MoE experts) -> a batched contraction with the local expert axis as the batch axis and the
    ragged row axis `r` (the (token, slot) pairs routed to one expert; its size here is the expected count per
    expert, which only prices the kernel -- the executed kernel reads the per-step group table):
      forward       Y[x, r, n]  = sum_k X[x, r, k] W[x, k, n]
      input grad    dX[x, r, i] = sum_o dY[x, r, o] W[x, i, o]          (weight read K-major)
      weight grad   dW[x, a, b] = sum_r A[x, r, a] B[x, r, b]           (contraction over the ragged axis)
    The operands' boundary tensors are the grouped views of the op's tensors (mode "grouped"); the scatter of the
    pair rows into the expert-sorted buffer and the store back to pair order belong to the kernel task
    (codegen/skeletons/grouped.py); kg.grouped carries what that task needs."""
    from autokernel.mesh.ir import local_size
    L = lambda a: local_size(g, op, tiling, a)          # noqa: E731
    tok, ex, tk = op.spec["token_axis"], op.spec["expert_axis"], op.spec.get("topk_axis")
    S_tok, E = g.axes[tok].size, g.axes[ex].size
    topk = g.axes[tk].size if tk else 1
    E_loc = L(ex)
    rows_unit = S_tok * topk * (E_loc / E) if E_loc < E else L(tok) * topk
    rows_e = max(1, int(math.ceil(rows_unit / E_loc)))
    R = GROUP_ROWS
    if R in g.axes:
        raise Illegal(f"graph axis {R} collides with the grouped row axis")
    idx_t = next(t for t in op.inputs if g.tensors[t].dtype.startswith("int"))
    flt = [t for t in op.inputs if not g.tensors[t].dtype.startswith("int")]
    o = op.outputs[0]
    feat = lambda t: _leaf_axes(g, t)[-1]               # noqa: E731  (the feature axis of a token / pair tensor)
    sizes = {ex: E_loc, R: rows_e}
    lay = lambda t: str(layout_of(g, t, tiling, "in"))  # noqa: E731
    meta = dict(op=op.name, idx=idx_t, out=o, ex=ex, tok=tok, tk=tk, E=E, E_loc=E_loc, rows_unit=rows_unit)
    inputs, dtypes = {}, {t: g.tensors[t].dtype for t in op.inputs + op.outputs}
    if ex in g.tensors[o].axes:
        x_t, dy_t = flt
        a_ax, b_ax = _leaf_axes(g, o)[1:]
        if (a_ax, b_ax) == (feat(x_t), feat(dy_t)):
            A_t, B_t = x_t, dy_t
        elif (a_ax, b_ax) == (feat(dy_t), feat(x_t)):
            A_t, B_t = dy_t, x_t
        else:
            raise Illegal(f"{op.name}: weight gradient axes {a_ax, b_ax} not (X feature, dY feature)")
        for t, a in ((A_t, a_ax), (B_t, b_ax)):
            sizes[a] = L(a)
            inputs[t] = BoundaryTensor(t, (ex, R, a), g.tensors[t].dtype, lay(t), "grouped")
        e = rsum(R, Tensor(A_t, (ex, R, a_ax)) * Tensor(B_t, (ex, R, b_ax)))
        meta.update(case="dw", A=A_t, B=B_t, a_ax=a_ax, b_ax=b_ax, has_tk={t: tk in g.tensors[t].axes for t in (A_t, B_t)})
        order = [ex, R, a_ax, b_ax]
    else:
        we_t = next(t for t in flt if ex in g.tensors[t].axes)
        x_t = next(t for t in flt if t != we_t)
        w1, w2 = _leaf_axes(g, we_t)[1:]
        (k_ax,) = op.contract_axes
        if k_ax not in (w1, w2) or feat(x_t) != k_ax:
            raise Illegal(f"{op.name}: contraction {k_ax} is not the operand's feature axis")
        n_ax = w2 if k_ax == w1 else w1
        sizes[k_ax], sizes[n_ax] = L(k_ax), L(n_ax)
        inputs[x_t] = BoundaryTensor(x_t, (ex, R, k_ax), g.tensors[x_t].dtype, lay(x_t), "grouped")
        inputs[we_t] = BoundaryTensor(we_t, (ex, w1, w2), g.tensors[we_t].dtype, lay(we_t), "mat")
        e = rsum(k_ax, Tensor(x_t, (ex, R, k_ax)) * Tensor(we_t, (ex, w1, w2)))
        meta.update(case="fwd" if k_ax == w1 else "dx", X=x_t, W=we_t, k_ax=k_ax, n_ax=n_ax, b_kmajor=k_ax == w2,
                    has_tk={x_t: tk in g.tensors[x_t].axes, o: True})
        order = [ex, R, k_ax, n_ax]
    key = hashlib.sha1((op.name + "|grouped|" + json_sizes(sizes)).encode()).hexdigest()[:12]
    return KernelGraph(key, {a: sizes[a] for a in order}, order, inputs, {o: e}, {}, dtypes, (op.name,), meta)


def lower(g: Graph, ops, tilings, stats=True, boundary_modes=None) -> KernelGraph:
    """ops: names of consecutive mesh-graph ops (one cluster); tilings: op -> mesh Tiling (for local sizes and the
    boundary layout strings)."""
    boundary_modes = boundary_modes or {}
    opl = [g.op_by_name(n) for n in ops]
    if any(op.kind == "grouped_einsum" for op in opl):
        if len(opl) != 1:
            raise Illegal("a grouped (expert) contraction is its own kernel window")
        if boundary_modes:
            raise Illegal("grouped kernel: all-local boundaries only")
        return lower_grouped(g, opl[0], tilings[opl[0].name])
    produced = {o for op in opl for o in op.outputs}
    consumed_inside = {i for op in opl for i in op.inputs}
    sizes = local_sizes(g, ops, tilings)
    env = {}                       # mesh-graph tensor name -> Expr
    inputs = {}
    dtypes = {}
    st = {}
    extra_out = {}                 # kernel outputs that are not graph tensors (optimizer state written in place)
    for op in opl:
        dtypes.update({t: g.tensors[t].dtype for t in op.inputs + op.outputs})
        for t in op.inputs:
            if t in env:
                continue
            if t in produced:
                raise Illegal(f"{op.name}: input {t} produced later in the cluster")
            axes = _leaf_axes(g, t, op)
            lay = str(layout_of(g, t, tilings[op.name], "in")) if op.name in tilings else ""
            mode = boundary_modes.get(t, "mat")
            if str(mode).startswith("rfold:"):
                env[t] = _peer_fold(g, t, _leaf_axes(g, t), mode.split(":", 1)[1], lay, inputs, sizes, dtypes)
                continue
            inputs[t] = BoundaryTensor(t, axes, g.tensors[t].dtype, lay, mode)
            env[t] = Tensor(t, _leaf_axes(g, t))
        args = {t: subst_axes(env[t], op.spec.get("rename", {}).get(t, {})) for t in op.inputs}
        if op.kind == "einsum":
            if op.spec.get("fn") == "embed_dw":
                # the embedding's gradient: dEmb[v, e] = sum_t dX[t, e] (tok[t] == vid[v]) (a scatter-add of the rows)
                dx, tok, ids = (args[t] for t in op.inputs)
                env[op.outputs[0]] = rsum_many(list(op.contract_axes), dx * Binary("eq", tok, ids))
                continue
            if op.spec.get("fn") == "rmsnorm_dgain":
                dy, x, rstd = (args[t] for t in op.inputs)
                e = rsum_many([a for a in _leaf_axes(g, op.inputs[1], op) if a != op.spec["reduce_axis"]], dy * (x * rstd))
                env[op.outputs[0]] = e
                continue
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
                continue
            if fn == "logsumexp":
                # L = M + log sum_r exp(x - M),  M = max_r x
                M = rmax(r, x)
                env[op.outputs[0]] = M + log(rsum(r, exp(x - M)))
                continue
            if fn in ("pick", "embed"):
                # the label's entry: sum_r x (labels == ids_r)   (ids: the r axis' global ids, sharded like x).
                # embed is the same sum with the table's other axes and the token axes of the ids: X[t, e] =
                # sum_v Emb[v, e] (tok[t] == vid[v]) -- a vocab-sharded table leaves a partial sum (Megatron's
                # vocab-parallel embedding)
                lab, ids = args[op.inputs[1]], args[op.inputs[2]]
                env[op.outputs[0]] = rsum(r, x * Binary("eq", lab, ids))
                continue
            if fn == "rmsnorm_bwd":
                # y = x rstd g:  dx = rstd (g dy) - x rstd^3 (1/E) sum_r (g dy x)   (rstd is the forward statistic)
                dy, xx = args[op.inputs[0]], args[op.inputs[1]]
                rest = [args[t] for t in op.inputs[2:]]
                gain = rest[0] if len(rest) == 2 else None
                rstd = rest[-1]
                gd = dy * gain if gain is not None else dy
                c = rsum(r, gd * xx) * Const(1.0 / sizes[r])
                env[op.outputs[0]] = rstd * gd - xx * (rstd * rstd * rstd) * c
                continue
            if fn == "rmsnorm":
                E = sizes[r]
                rstd = rsqrt(rsum(r, x * x) * Const(1.0 / E) + Const(EPS))
                y = x * rstd
                if len(op.inputs) > 1:
                    y = y * args[op.inputs[1]]
                env[op.outputs[0]] = y
                if len(op.outputs) > 1:
                    env[op.outputs[1]] = rstd
                    st[op.outputs[1]] = rstd
            else:
                raise Illegal(f"rowwise {fn} not lowered")
        elif op.kind == "elementwise" and op.spec.get("fn") == "adam":
            # Adam on the fp32 master (runtime/lib.adam_step semantics): the optimizer state is not part of the graph,
            # so it enters as pseudo tensors <w>:master / :m / :v (fp32, the parameter's local shape) and <w>:step (the
            # step count after this step's increment), and leaves as <w>:master_out / :m_out / :v_out, written in
            # place over the same state buffers (element-wise: each element is read before it is written)
            w, dw = op.inputs
            ax = _leaf_axes(g, w)
            lay = str(layout_of(g, w, tilings[op.name], "in")) if op.name in tilings else ""
            stt = {}
            for k_ in ("master", "m", "v"):
                n_ = f"{w}:{k_}"
                inputs[n_] = BoundaryTensor(n_, ax, "fp32", lay, "state")
                stt[k_] = Tensor(n_, ax)
                dtypes[n_] = "fp32"
            n_ = f"{w}:step"
            inputs[n_] = BoundaryTensor(n_, (), "fp32", "", "state")
            dtypes[n_] = "fp32"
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
                extra_out[f"{w}:{k_}_out"] = e_
                dtypes[f"{w}:{k_}_out"] = "fp32"
        elif op.kind == "elementwise":
            fn = op.spec.get("fn", "add")
            a = [args[t] for t in op.inputs]
            if fn == "add":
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
                e = a[0]
            elif fn == "silu":
                e = Unary("silu", a[0])
            elif fn == "silu_mul":
                e = Unary("silu", a[0]) * a[1]
            elif fn == "scale":
                e = a[0] * Const(op.spec.get("c", 1.0))
            elif fn == "mul":
                e = a[0]
                for b in a[1:]:
                    e = e * b
            elif fn == "div":
                e = a[0] / a[1]
            elif fn in ("exp", "log", "sqrt", "rsqrt", "sigmoid", "tanh"):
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
                continue
            else:
                raise Illegal(f"elementwise {fn} not lowered")
            env[op.outputs[0]] = e
        elif op.kind == "attention":
            # scores s = scale * (q . k  [+ q_j . k_j of every further score part, e.g. MLA's rope part]), soft-capped
            # (c tanh(s / c)), masked; softmax (O, its lse L) or sigmoid (O = sum_k sigmoid(s + b) v, no statistic)
            q, k, v = (args[t] for t in op.inputs[:3])
            kax = op.spec.get("key_axis", "k")
            qax = op.spec.get("query_axis", "s")
            qa, ka = _axes_in_order(g, q, op.inputs[0], op), _axes_in_order(g, k, op.inputs[1], op)
            common = [a for a in qa if a in ka and a not in (qax, kax)]
            inner = [a for a in common if g.axes[a].has("inner")]
            d = inner[0] if inner else qa[-1]                  # the head dimension (contracted in q.k)
            scale = float(op.spec.get("scale", 1.0 / math.sqrt(sizes[d])))
            dots = rsum(d, q * k)
            for qi, ki in op.spec.get("score_parts", ()):
                q2, k2 = args[op.inputs[qi]], args[op.inputs[ki]]
                a2 = _axes_in_order(g, q2, op.inputs[qi], op)
                k2a = _axes_in_order(g, k2, op.inputs[ki], op)
                d2 = [a for a in a2 if a in k2a and a not in (qax, kax) and a not in common]
                if len(d2) != 1:
                    raise Illegal(f"{op.name}: score part {op.inputs[qi]} . {op.inputs[ki]} must contract one axis of its own")
                dots = dots + rsum(d2[0], q2 * k2)
            s = dots * Const(scale)
            cap = op.spec.get("softcap")
            if cap:
                s = Const(float(cap)) * tanh(s * Const(1.0 / float(cap)))
            if op.spec.get("causal", False):
                s = Mask(s, qax, kax)
            if op.spec.get("norm", "softmax") == "sigmoid":
                p = sigmoid(s + Const(float(op.spec.get("sigmoid_bias", 0.0))))
                env[op.outputs[0]] = rsum(kax, p * v)
                continue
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
            qa, ka = _axes_in_order(g, q, op.inputs[0], op), _axes_in_order(g, k, op.inputs[1], op)
            common = [a for a in qa if a in ka and a not in (qax, kax)]
            inner = [a for a in common if g.axes[a].has("inner")]
            d = inner[0] if inner else qa[-1]
            scale = float(op.spec.get("scale", 1.0 / math.sqrt(sizes[d])))
            s_ = rsum(d, q * k) * Const(scale)
            if op.spec.get("causal", False):
                s_ = Mask(s_, qax, kax)
            P = exp(s_ - L)
            dP = rsum(d, do * v)
            D = rsum(d, do * o_)
            dS = P * (dP - D)
            extra = [a for a in qa if a not in ka and a != qax]
            dq_t, dk_t, dv_t = op.outputs
            env[dq_t] = rsum(kax, dS * k) * Const(scale)
            env[dk_t] = rsum_many(extra, rsum(qax, dS * q)) * Const(scale)
            env[dv_t] = rsum_many(extra, rsum(qax, P * do))
        else:
            raise Unsupported(f"{op.kind}: no kernel-graph lowering (library leaf only)")
    # exported = written by the kernel: a graph output, consumed by an op outside the cluster (forward
    # consumers and backward ones alike), or dead (consumed nowhere; statistics only when `stats`)
    in_cluster = set(ops)
    consumed_outside = {i for o2 in g.ops if o2.name not in in_cluster for i in o2.inputs}
    consumed_outside |= {original for alias, original in getattr(g, "recompute_aliases", {}).items()
                         if alias in consumed_outside}
    consumed_anywhere = {i for o2 in g.ops for i in o2.inputs}
    outputs = {}
    stats_out = {}
    for op in opl:
        for o in op.outputs:
            dead = o not in consumed_anywhere
            exported = o in g.outputs or o in consumed_outside or (dead and (o not in st or stats))
            if not exported:
                continue
            (stats_out if o in st else outputs)[o] = env[o]
    # an output left partial over a mesh dim with an lse merge (attention over a sharded k) is merged with its
    # statistic's parts (runtime/xfer coupled merge): the statistic is written too
    from autokernel.mesh.partial import coupled_stat
    for op in opl:
        if op.name not in tilings:
            continue
        for o in op.outputs:
            if o in outputs and any(s.kind == "P" and s.merge == "lse" for _, s in layout_of(g, o, tilings[op.name], "out").per_unit):
                L = coupled_stat(g, o)
                if L is not None and L in st and L not in stats_out:
                    stats_out[L] = env[L]
    outputs.update(extra_out)
    order = _axis_order(g, opl)
    if PEER_AXIS in sizes:                             # a peer-folded input: the peer axis leads the iteration order
        order = [PEER_AXIS] + [a for a in order if a != PEER_AXIS]
    key = hashlib.sha1(("|".join(ops) + json_sizes(sizes)).encode()).hexdigest()[:12]
    return KernelGraph(key, {a: sizes[a] for a in order}, order, inputs, outputs, stats_out, dtypes, tuple(ops))


PEER_AXIS = "_p"                   # the axis over the mesh's ranks of a peer-folded input (one copy per rank)


def _peer_fold(g, t, axes, L, lay, inputs, sizes, dtypes):
    """an input that arrives as an lse-coupled partial over every mesh dim (an attention output split over its keys
    across devices), merged inside the consuming kernel: every rank's copy of t and of its statistic L are read through
    the peer axis _p (codegen: the peer_axis read adapter), and

        t = sum_p exp(L_p - M) t_p / sum_p exp(L_p - M),   M = max_p L_p

    -- the log-sum-exp merge as a reduction over _p, so its contract, cost and code come from the same machinery as any
    reduction"""
    W = g.mesh.world
    sizes[PEER_AXIS] = W
    l_axes = tuple(a for a in _leaf_axes(g, L) if a in axes)
    if set(l_axes) != set(_leaf_axes(g, L)):
        raise Illegal(f"{t}: statistic {L} has axes outside its output's")
    inputs[t] = BoundaryTensor(t, (PEER_AXIS,) + tuple(axes), g.tensors[t].dtype, lay, "peer_axis")
    inputs[L] = BoundaryTensor(L, (PEER_AXIS,) + l_axes, g.tensors[L].dtype, lay, "peer_axis")
    dtypes[L] = g.tensors[L].dtype
    tp, lp = Tensor(t, (PEER_AXIS,) + tuple(axes)), Tensor(L, (PEER_AXIS,) + l_axes)
    M = rmax(PEER_AXIS, lp)
    w = exp(lp - M)
    return rsum(PEER_AXIS, w * tp) * inv(rsum(PEER_AXIS, w))


def _axes_in_order(g, e, t, op):
    """the axes of an operand (a leaf tensor, or an expression when its producer is in the window) in the tensor's
    storage order"""
    if isinstance(e, Tensor):
        return e.axes
    from autokernel.kernel.expr import axes_of
    have = set(axes_of(e))
    return tuple(a for a in _leaf_axes(g, t, op) if a in have)


def json_sizes(sizes):
    return ",".join(f"{a}={n}" for a, n in sorted(sizes.items()))


def rsum_many(axes, e):
    for a in axes:
        e = rsum(a, e)
    return e


def _axis_order(g, ops):
    seen = []
    for op in ops:
        for t in op.inputs + op.outputs:
            for a in _leaf_axes(g, t, op):
                if a not in seen:
                    seen.append(a)
    return seen
