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
from autokernel.kernel.expr import Cast, Tensor, exp, inv, replace, rmax, rsum, walk
from autokernel.mesh.semantics import ADAM, EPS, _leaf_axes, _read_views, rsum_many
from autokernel.kernel.kir import BoundaryTensor, KernelGraph




def out_axes(g: Graph, kg, name):
    """Logical axes in output storage order, or -- for an optimizer-state pseudo tensor
    <w>:<state>_out written in place -- the axes of its state input"""
    if name in g.tensors:
        producer = g.producer(name)
        axes = _leaf_axes(g, name, producer)
        if kg.point_stores and producer is not None and producer.kind == "scatter":
            axis = g.tensors[name].axes[producer.spec["dim"]]
            return tuple(a for a in axes if a != axis)
        return axes
    return tuple(kg.inputs[name[:-len("_out")]].axes)


def local_sizes(g: Graph, ops, tilings):
    """Axis extents under the mesh tilings of members that use them."""
    from autokernel.mesh.ir import local_size
    members = [(g.op_by_name(name), tilings[name]) for name in ops if name in tilings]
    return {a: min((local_size(g, op, tiling, a) for op, tiling in members if a in op.iter_axes), default=ax.size)
            for a, ax in g.axes.items() if not ax.parts}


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
    (runtime/grouped.py); kg.grouped carries what that task needs."""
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


def _graph_index(g):
    """(readers by value source, the graph outputs' sources) of g, built once per graph (re-built if ops or tensors
    were added)"""
    from autokernel.mesh.egraph import value_sources

    key = (len(g.ops), len(g.tensors))
    idx = g.__dict__.get("_lower_index")
    if idx is None or idx[0] != key:
        readers = {}
        for op in g.ops:
            for t in op.inputs:
                for source in value_sources(g, t):
                    readers.setdefault(source, set()).add(op.name)
        outputs = {source for t in g.outputs for source in value_sources(g, t)}
        idx = g.__dict__["_lower_index"] = (key, readers, outputs)
    return idx[1], idx[2]


def _excluded(g, in_cluster):
    """ops outside the cluster that never run with it: an e-graph alternative producing a class the cluster
    produces, and the pure optional producers feeding only such ops"""
    from autokernel.mesh.egraph import value_sources

    ex = g.extraction
    if ex is None:
        return set()
    selected = {c for name in in_cluster for c in ex.outputs.get(name, ())}
    competing = [op for op in g.ops if op.name not in in_cluster and selected.intersection(ex.outputs.get(op.name, ()))]
    excluded = {op.name for op in competing}
    if competing:
        readers, _ = _graph_index(g)
        aliases = getattr(g, "recompute_aliases", {})
        visible = set(g.outputs) | ex.required | set(aliases) | set(aliases.values())
        visible.update(t for saved in g.saved.values() for t in saved)
        visible.update(n.name for n in walk(g.definitions.values()) if isinstance(n, Tensor))
        protected = {source for t in visible for source in value_sources(g, t)}
        # A pure optional producer feeding only excluded ops cannot require a window output.
        while competing:
            for t in competing.pop().inputs:
                for source in value_sources(g, t):
                    parent = g.producer(source)
                    if (parent is not None and parent.name not in in_cluster and parent.name not in excluded
                            and parent.name in ex.outputs
                            and parent.phase != "opt" and not parent.spec.get("inplace")
                            and set(parent.roots) == set(parent.outputs)
                            and all(g.tensors[o].role == "act" and o not in protected
                                    and readers.get(o, set()) <= excluded for o in parent.outputs)):
                        excluded.add(parent.name)
                        competing.append(parent)
    return excluded


def is_point_store(op):
    return (op.kind == "scatter" and op.spec.get("fn") == "index_copy"
            and op.spec.get("point") and op.spec.get("inplace"))


def point_store(g, op, tiling):
    """A scalar index_copy_ on an exclusively owned input, with the indexed axis local in full."""
    if not is_point_store(op) or tiling.mesh_serial:
        raise Unsupported(f"{op.name}: generated store requires an in-place point index_copy")
    state, index, value = op.inputs
    out, = op.outputs
    x, i, v, y = (g.tensors[t] for t in (state, index, value, out))
    dim = op.spec["dim"]
    axis = x.axes[dim]
    row = tuple(a for a in _leaf_axes(g, state) if a != axis)
    src, dst = layout_of(g, state, tiling, "in"), layout_of(g, out, tiling, "out")
    if (state not in g.inputs or state in g.outputs or out not in g.outputs or g.consumers(state) != [op]
            or src.per_unit != dst.per_unit
            or any(s.kind != "R" and (s.kind != "S" or axis in g.leaf_axes(s.axis)) for _, s in src.per_unit)
            or x.axes != y.axes or x.dtype not in ("bf16", "fp16", "fp32") or x.dtype != y.dtype or x.dtype != v.dtype
            or i.dtype != "int64" or i.axes or g.axes[axis].parts or len(set(_leaf_axes(g, state))) != len(row) + 1
            or row != _leaf_axes(g, value)):
        raise Unsupported(f"{op.name}: input, index, payload or alias geometry is unsupported")
    from autokernel.mesh.ir import local_size
    inner = math.prod(local_size(g, op, tiling, a) for d in x.axes[dim + 1:] for a in g.leaf_axes(d))
    return state, index, out, axis, inner


def lower(g: Graph, ops, tilings, stats=True, boundary_modes=None) -> KernelGraph:
    """ops: names of consecutive mesh-graph ops (one cluster); tilings: op -> mesh Tiling (for local sizes and the
    boundary layout strings)."""
    boundary_modes = boundary_modes or {}
    from autokernel.mesh.egraph import _rename_free, _rename_free_many, value_sources, window_sources
    opl = [g.op_by_name(n) for n in ops]
    bindings = window_sources(g, ops)
    points = {}
    indexed = [op for op in opl if op.kind == "scatter"]
    if indexed:
        read_sources = {bindings.get(t, t) for op in opl for t in op.inputs}
        if boundary_modes or any(op.kind in ("einsum", "attention") for op in opl):
            raise Unsupported("point stores require a local non-contraction window")
        if any(o in read_sources for op in indexed for o in op.outputs):
            raise Unsupported("point store outputs cannot feed a member of the same window")
        points = {op.name: point_store(g, op, tilings[op.name]) for op in indexed}
    if any(op.kind == "local_map" for op in opl):
        raise Illegal("a local_map op runs its library function only (no generated kernel)")
    if any(op.kind == "grouped_einsum" for op in opl):
        if len(opl) != 1:
            raise Illegal("a grouped (expert) contraction is its own kernel window")
        if boundary_modes:
            raise Illegal("grouped kernel: all-local boundaries only")
        return lower_grouped(g, opl[0], tilings[opl[0].name])
    produced = {o for op in opl for o in op.outputs}
    consumed_inside = {i for op in opl for i in op.inputs}
    sizes = local_sizes(g, ops, tilings)
    origins = {}
    env = {}                       # mesh-graph tensor name -> Expr
    stored_roots = {}
    env_axes = {}                  # axes of that expression in storage order
    inputs = {}
    dtypes = {}
    st = {}
    extra_out = {}                 # kernel outputs that are not graph tensors (optimizer state written in place)
    for oi, op in enumerate(opl):
        point = points.get(op.name)
        dtypes.update({t: g.tensors[t].dtype for t in op.inputs + op.outputs})
        read_views = _read_views(g, op)
        for t in op.inputs:
            if point is not None and t == point[0]:
                continue  # the output pointer aliases this input; the kernel does not read the old state
            source = bindings.get(t, t)
            if source in env:
                env[t] = env[source]
                env_axes[t] = env_axes[source]
            if t in env:
                continue
            if source in produced:
                raise Illegal(f"{op.name}: input {t} produced later in the cluster")
            views = read_views.get(t, ())
            axes = views[0] if views else _leaf_axes(g, t, op)
            lay = str(layout_of(g, t, tilings[op.name], "in")) if op.name in tilings else ""
            mode = boundary_modes.get(t, "mat")
            dtype = g.tensors[t].dtype
            env_axes[t] = _leaf_axes(g, t)
            if str(mode).startswith("rfold:"):
                env[t] = _peer_fold(g, t, env_axes[t], mode.split(":", 1)[1], lay, inputs, sizes, dtypes)
                continue
            inputs[t] = BoundaryTensor(t, axes, dtype, lay, mode)
            value = Tensor(t, env_axes[t])
            # Round the fused FP32 sum at the declared tensor boundary before arithmetic consumes it.
            if g.numerics_version and dtype in ("bf16", "fp16") and mode in ("lamport", "rread"):
                value = Cast(value, "fp32", dtype)
            env[t] = value
        if point is not None:
            stored_roots[point[2]] = env[op.inputs[2]]
            continue
        if not op.roots:
            raise Unsupported(f"{op.name}: indexed leaf has no dense expression")
        replacements = {}
        for j, node in enumerate(walk(op.roots.values())):
            if not isinstance(node, Tensor):
                continue
            if node.name in g.tensors:
                storage = env_axes[node.name]
                if len(node.axes) != len(storage):
                    raise Illegal(f"{op.name}: read of {node.name} does not match its storage rank")
                replacements[node.id] = _rename_free(env[node.name], dict(zip(storage, node.axes)),
                                                     sizes, origins, f"window{oi}_{j}")
            else:
                weight = node.name.rsplit(":", 1)[0]
                lay = str(layout_of(g, weight, tilings[op.name], "in")) if node.axes and op.name in tilings else ""
                inputs[node.name] = BoundaryTensor(node.name, node.axes, "fp32", lay, "state")
                dtypes[node.name] = "fp32"
        roots = dict(zip(op.roots, replace(list(op.roots.values()), replacements)))
        for name, root in roots.items():
            if name in g.tensors:
                stored_roots[name] = root
                dtype = g.tensors[name].dtype
                env[name] = Cast(root, "fp32", dtype) if (
                    g.numerics_version and dtype in ("bf16", "fp16")
                    and not (isinstance(root, Cast) and root.dst_dtype == dtype)
                ) else root
                env_axes[name] = _leaf_axes(g, name, op)
            else:
                extra_out[name] = root
                dtypes[name] = "fp32"
        st.update((name, roots[name]) for name in op.stats)
    # exported = written by the kernel: a graph output, consumed by an op outside the cluster (forward
    # consumers and backward ones alike), or dead (consumed nowhere; statistics only when `stats`)
    in_cluster = set(ops)
    gone = in_cluster | _excluded(g, in_cluster)
    readers, graph_outputs = _graph_index(g)
    consumed_outside = {o for op in opl for o in op.outputs if readers.get(o, set()) - gone}
    consumed_outside |= {original for alias, original in getattr(g, "recompute_aliases", {}).items()
                         if readers.get(alias, set()) - gone}
    consumed_anywhere = {o for op in opl for o in op.outputs if o in readers}
    outputs = {}
    stats_out = {}
    for op in opl:
        for o in op.outputs:
            dead = o not in consumed_anywhere
            exported = o in graph_outputs or o in consumed_outside or (dead and (o not in st or stats))
            if not exported:
                continue
            (stats_out if o in st else outputs)[o] = stored_roots[o]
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
    # A latent dimension can be the score contraction and the value/output dimension of one attention.
    # Give its bound use a separate kernel axis while keeping every occurrence of the score (including LSE) shared.
    from autokernel.kernel.expr import Concat, axes_of
    roots = [*outputs.values(), *stats_out.values()]
    free = set().union(*(axes_of(root) for root in roots))
    scoped = _rename_free_many(roots, {}, sizes, origins, "fold", avoid=free)
    outputs = dict(zip(outputs, scoped[:len(outputs)]))
    stats_out = dict(zip(stats_out, scoped[len(outputs):]))
    order = _axis_order(g, opl)
    order.extend(a for a in origins if a not in order)
    # Direct-sum components and per-read views can use axes absent from the window's ports (a point component of a
    # concat appears in no expression's axes, only as the component).
    cache = {}
    expression_axes = set()
    for node in walk(scoped):
        expression_axes |= axes_of(node, cache)
        if isinstance(node, Concat):
            expression_axes.update(p for p, _ in node.parts)
    order.extend(a for a in sizes if a in expression_axes and a not in order)
    if PEER_AXIS in sizes:                             # a peer-folded input: the peer axis leads the iteration order
        order = [PEER_AXIS] + [a for a in order if a != PEER_AXIS]
    key = hashlib.sha1(("|".join(ops) + json_sizes(sizes)).encode()).hexdigest()[:12]
    folds = {a: origins[a] for a in order if a.startswith("_fold") and a in origins}
    return KernelGraph(key, {a: sizes[a] for a in order}, order, inputs, outputs, stats_out, dtypes, tuple(ops),
                       origins=folds, numerics_version=g.numerics_version,
                       point_stores={out: (index, axis, inner) for _, index, out, axis, inner in points.values()},
                       world=g.mesh.world)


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



def _axis_order(g, ops):
    seen = []
    for op in ops:
        read_views = _read_views(g, op)
        for t in op.inputs + op.outputs:
            views = read_views.get(t, ())
            axes = views[0] if len(views) == 1 else _leaf_axes(g, t, op)
            for a in axes:
                if a not in seen:
                    seen.append(a)
        for a in op.contract_axes:
            if a not in seen:
                seen.append(a)
    return seen


def merge_folds(kg):
    """The kernel graph with each bound copy of an output axis (_fold_<i>, KernelGraph.origins) named as the axis it
    copies again -- the graph the fixed-structure skeletons were written for -- when no reduction over a copy has its
    origin free in its body (else the copy is needed to keep the two uses apart, and kg is returned unchanged)."""
    from dataclasses import replace as dc_replace

    from autokernel.kernel.expr import (Concat, Mask, Reduce, Restrict, Tensor as Read, axes_of, children, rebuild,
                                        walk)
    folds = {f: o for f, o in getattr(kg, "origins", {}).items() if f in kg.axes}
    if not folds:
        return kg
    roots = [*kg.outputs.values(), *kg.stats.values()]
    nodes = walk(roots)
    cache = {}
    for n in nodes:
        if isinstance(n, Reduce) and n.axis in folds and folds[n.axis] in axes_of(n.x, cache):
            return kg
    memo = {}
    ren = lambda a: folds.get(a, a)    # noqa: E731
    for n in nodes:
        if isinstance(n, Read):
            v = Read(n.name, tuple(map(ren, n.axes)))
        elif isinstance(n, Reduce):
            v = Reduce(n.op, ren(n.axis), memo[n.x.id])
        elif isinstance(n, Mask):
            v = Mask(memo[n.x.id], ren(n.row_axis), ren(n.col_axis), n.row_map, n.col_map, n.window)
        elif isinstance(n, Concat):
            v = Concat(ren(n.axis), tuple((ren(a), memo[x.id]) for a, x in n.parts))
        elif isinstance(n, Restrict):
            v = Restrict(memo[n.x.id], ren(n.axis), ren(n.part), n.offset)
        else:
            v = rebuild(n, [memo[c.id] for c in children(n)])
        memo[n.id] = v
    inputs = {t: dc_replace(bt, axes=tuple(map(ren, bt.axes))) for t, bt in kg.inputs.items()}
    return dc_replace(kg, axes={a: n for a, n in kg.axes.items() if a not in folds},
                      order=[a for a in kg.order if a not in folds], inputs=inputs,
                      outputs={t: memo[e.id] for t, e in kg.outputs.items()},
                      stats={t: memo[e.id] for t, e in kg.stats.items()}, origins={})
