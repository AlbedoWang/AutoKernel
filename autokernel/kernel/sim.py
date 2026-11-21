"""numpy simulator of a KernelPlan: executes the tile loops the generated kernel would run -- grid tiles,
serial chunks folded through the derived contracts (max / sum / coupled rescale / pulled finalize
factors), split parts merged by the merge plan, whole-axis reductions in-block, outputs assembled --
and is compared with the fp64 reference of the kernel graph.  It is the CPU oracle for `derive()`."""
from __future__ import annotations

import numpy as np

from autokernel.kernel.contract import fold_states
from autokernel.kernel.expr import Reduce, Tensor, axes_of, walk
from autokernel.kernel.kir import KernelPlan, _grid_tile, _split_tile
from autokernel.kernel.refeval import align, evaluate, squeeze_to


def _ranges(n, tile):
    return [(i, min(i + tile, n)) for i in range(0, n, tile)]


def _slice_env(env, inputs, ranges):
    """env restricted to the tile ranges {axis: (lo, hi)}"""
    out = {}
    for name, arr in env.items():
        bt = inputs.get(name)
        if bt is None:
            out[name] = arr
            continue
        sl = tuple(slice(*ranges[a]) if a in ranges else slice(None) for a in bt.axes)
        out[name] = arr[sl]
    return out


def _acc_raw(acc, env_c, order, sizes, overrides, pos_offset, dtype, norm_val=None):
    """raw per-chunk value of an accumulator field (chunk max, or chunk sum with the chunk's own normalizer).
    A coupled sum whose chunk normalizer is -inf (every key of the chunk masked) contributes 0."""
    x = evaluate(acc.operand, env_c, order, dtype, overrides=overrides, pos_offset=pos_offset, sizes=sizes)
    d = order.index(acc.node.axis)
    if norm_val is not None:
        x = np.where(np.isneginf(norm_val), 0.0, np.nan_to_num(x, nan=0.0, posinf=np.inf, neginf=-np.inf))
    if acc.node.axis not in axes_of(acc.operand):
        n = env_c["__n__"][acc.node.axis]
        return x * n if acc.kind == "sum" else x
    with np.errstate(invalid="ignore"):
        return x.max(axis=d, keepdims=True) if acc.kind == "max" else x.sum(axis=d, keepdims=True)


def _fold_raw(contract, chunks, env_fn, order, sizes, known, dtype, pre=None):
    """fold a contract's RAW state over chunk ranges.  env_fn(range) -> (env, pos_offset); pre(range) ->
    extra overrides for that chunk (finals of nested inner reductions, which vary along this axis)."""
    state = None
    for rng in chunks:
        env_c, pos = env_fn(rng)
        known_c = dict(known)
        if pre is not None:
            known_c.update(pre(rng))
        raw = {}
        # independent maxes first (normalizers), then independent sums, then coupled sums with the chunk max
        for a in sorted(contract.accs, key=lambda a: 0 if a.kind == "max" else (1 if a.norm is None else 2)):
            ov = dict(known_c)
            nv = None
            if a.norm is not None:
                nv = raw[a.norm.name]
                ov[a.norm.node.id] = nv
            raw[a.name] = _acc_raw(a, env_c, order, sizes, ov, pos, dtype, norm_val=nv)
        state = raw if state is None else fold_states(contract, [state, raw])
    return state


def _finalize(contract, state, env_fn, chunk0, order, sizes, known, dtype):
    """finals {reduce id: array}: the merged raw fields times their pulled (loop-invariant) factors"""
    finals = {a.node.id: state[a.name] for a in contract.accs}
    ov = dict(known)
    ov.update(finals)
    env_c, pos = env_fn(chunk0)
    for a in contract.accs:
        if a.pulled:
            f = np.asarray(1.0, dtype=dtype)
            for p in a.pulled:
                f = f * evaluate(p, env_c, order, dtype, overrides=ov, pos_offset=pos, sizes=sizes)
            finals[a.node.id] = finals[a.node.id] * f
    return finals


def _fold_contract(contract, chunks, env_fn, order, sizes, known, dtype, pre=None):
    state = _fold_raw(contract, chunks, env_fn, order, sizes, known, dtype, pre)
    return _finalize(contract, state, env_fn, chunks[0], order, sizes, known, dtype)


def simulate(plan: KernelPlan, env, dtype=np.float64):
    """env: input name -> ndarray (dims in BoundaryTensor.axes order); returns {root name: ndarray} with
    dims in kg.order restricted to the root's axes.  Split contractions are simulated as the generated
    kernels run them: each part folds its own raw state, the merge plan folds the S part states, then the
    finalize applies the pulled factors."""
    import itertools
    kg = plan.kg
    order = kg.order
    sizes = dict(kg.axes)
    roles = plan.roles
    gpu = plan.gpu
    ser_of = dict(gpu.serial)
    grid_axes = [a for a in order if roles.get(a) == "grid"]
    outs = {}
    cache_axes = {}
    for name, root in kg.roots.items():
        ax = [a for a in order if a in axes_of(root, cache_axes)]
        outs[name] = np.zeros([sizes[a] for a in ax], dtype=dtype)
    tile_ranges = [_ranges(sizes[a], _grid_tile(gpu, a)) for a in grid_axes]
    for combo in itertools.product(*tile_ranges) if grid_axes else [()]:
        tile = {a: r for a, r in zip(grid_axes, combo)}
        known = {}
        for stage in plan.stages:
            a = stage.axis
            env_fn = _env_fn(env, kg, tile, a, order, sizes)
            pre = None
            if stage.inner:
                ia = stage.inner_axis
                ichunks = _ranges(sizes[ia], ser_of.get(ia, sizes[ia]))

                def pre(rng, a=a, ia=ia, ichunks=ichunks, stage=stage):
                    t2 = dict(tile)
                    t2[a] = rng
                    fn2 = _env_fn(env, kg, t2, ia, order, sizes)
                    return _fold_contract(stage.inner_contract, ichunks, fn2, order, sizes, known, dtype)
            if roles.get(a) == "split":
                part = _split_tile(gpu, a)
                ser = ser_of.get(a, part)
                states = []
                for (p0, p1) in _ranges(sizes[a], part):
                    chunks = [(p0 + lo, p0 + hi) for lo, hi in _ranges(p1 - p0, ser)]
                    states.append(_fold_raw(stage.contract, chunks, env_fn, order, sizes, known, dtype, pre))
                merged = fold_states(stage.contract, states)          # the derived merge kernel
                known.update(_finalize(stage.contract, merged, env_fn, (0, ser), order, sizes, known, dtype))
            else:
                chunks = _ranges(sizes[a], ser_of[a])
                known.update(_fold_contract(stage.contract, chunks, env_fn, order, sizes, known, dtype, pre))
        # outputs on the tile: remaining (whole-axis) reductions evaluated directly
        env_t = _slice_env(env, kg.inputs, tile)
        env_t["__n__"] = {ax: (tile[ax][1] - tile[ax][0]) if ax in tile else sizes[ax] for ax in order}
        pos = {ax: tile[ax][0] for ax in tile}
        for name, root in kg.roots.items():
            v = evaluate(root, env_t, order, dtype, overrides=known, pos_offset=pos, sizes=sizes)
            v = squeeze_to(v, axes_of(root, cache_axes), order) if v.ndim == len(order) else v
            ax = [x for x in order if x in axes_of(root, cache_axes)]
            sl = tuple(slice(*tile[x]) if x in tile else slice(None) for x in ax)
            outs[name][sl] = np.broadcast_to(v, outs[name][sl].shape)
    return outs


def _env_fn(env, kg, tile, axis, order, sizes):
    def fn(rng):
        rr = dict(tile)
        rr[axis] = rng
        e = _slice_env(env, kg.inputs, rr)
        e["__n__"] = {ax: (rr[ax][1] - rr[ax][0]) if ax in rr else sizes[ax] for ax in order}
        pos = {ax: rr[ax][0] for ax in rr}
        return e, pos
    return fn


def reference(kg, env, dtype=np.float64):
    """fp64 reference of every root on the full tensors"""
    out = {}
    cache = {}
    for name, root in kg.roots.items():
        v = evaluate(root, env, kg.order, dtype, sizes=dict(kg.axes))
        out[name] = squeeze_to(v, axes_of(root, cache), kg.order) if v.ndim == len(kg.order) else v
    return out
