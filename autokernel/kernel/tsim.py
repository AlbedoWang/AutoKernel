"""numpy interpreter of a tile program (kernel/tir.py): the CTA loop over grid tiles (and split parts), each stage's
serial loop with its fields folded statement by statement, split parts merged by the contract, the epilogue's stores.
The CUDA engine (codegen/general.py) emits the same statements; this is its oracle and lower_plan's test."""
from __future__ import annotations

import itertools

import numpy as np

from autokernel.kernel.contract import fold_states
from autokernel.kernel.refeval import _unary, positions
from autokernel.kernel.tir import TProg, TStage


def _align(arr, axes, out_axes):
    """arr (dims = axes, a subset of out_axes in the same relative order) viewed with one dim per out axis"""
    arr = np.asarray(arr)
    if arr.ndim == 0:
        return arr
    shape, j = [], 0
    for a in out_axes:
        if j < len(axes) and axes[j] == a:
            shape.append(arr.shape[j])
            j += 1
        else:
            shape.append(1)
    assert j == len(axes), (axes, out_axes)
    return arr.reshape(shape)


class _Run:
    def __init__(self, P: TProg, env, dtype):
        self.P, self.env, self.dtype = P, env, dtype
        self.kg = P.kg
        self.order = list(self.kg.order)

    def run(self):
        P, kg = self.P, self.kg
        outs = {}
        for name, root_axes in self._out_axes().items():
            outs[name] = np.zeros([kg.axes[a] for a in root_axes], dtype=self.dtype)
        self.outs = outs
        grid = [(a, t) for a, t in P.grid if not (P.split and a == P.split[0])]
        ranges = [[(i, i + t) for i in range(0, kg.axes[a], t)] for a, t in grid]
        for combo in itertools.product(*ranges) if grid else [()]:
            off = {a: r[0] for (a, _), r in zip(grid, combo)}
            ext = {a: (r[1] - r[0]) for (a, _), r in zip(grid, combo)}
            for a in self.order:
                ext.setdefault(a, P.ext[a])
                off.setdefault(a, 0)
            self.tile(off, ext)
        return outs

    def _out_axes(self):
        out = {}
        for st in self.P.all_stmts():
            if st.op == "STORE":
                out[st.attr["tensor"]] = st.attr["axes"]
        return out

    def tile(self, off, ext):
        P = self.P
        vals = {}
        for i, S in enumerate(P.stages):
            if P.split and S.axis == P.split[0]:
                part = P.ext[S.axis]
                states = []
                for p0 in range(0, self.kg.axes[S.axis], part):
                    o2 = dict(off)
                    o2[S.axis] = p0
                    v2 = dict(vals)
                    self.loop(S, o2, ext, {}, v2, finalize=False)
                    # fold_states broadcasts numpy-style: give every field one dim per kernel axis
                    states.append({f.name: _align(v2[f.name], f.axes, tuple(self.order)) for f in S.fields})
                merged = fold_states(S.contract, states)
                for f in S.fields:
                    vals[f.name] = merged[f.name].reshape(states[0][f.name].shape).reshape(
                        [self._extent(a, ext, {}) for a in f.axes])
                self.exec(S.post, off, ext, {}, vals)
            else:
                self.loop(S, off, ext, {}, vals)
        self.exec(P.epi, off, ext, {}, vals)

    def loop(self, S: TStage, off, ext, chunk, vals, finalize=True):
        """run stage S's serial loop over its axis from off[S.axis]; chunk: the enclosing loops' current chunks"""
        shp = lambda axes: [chunk.get(a, (None, ext[a]))[1] if a in chunk else ext[a] for a in axes]   # noqa: E731
        for f in S.fields:
            vals[f.name] = np.full([self._extent(a, ext, chunk) for a in f.axes], f.init, dtype=self.dtype)
        if S.pre:                                    # carried state: the fields start from the loaded values
            self.exec(S.pre, off, ext, chunk, vals)
        base = off[S.axis] if S.axis in off else 0
        if S.axis in chunk:
            base = chunk[S.axis][0]
        for q0 in range(0, S.extent, S.tile):
            ch = dict(chunk)
            ch[S.axis] = (base + q0, S.tile)
            self.exec(S.body, off, ext, ch, vals)
        if finalize:
            self.exec(S.post, off, ext, chunk, vals)

    def _extent(self, a, ext, chunk):
        return chunk[a][1] if a in chunk else ext[a]

    def _offset(self, a, off, chunk):
        return chunk[a][0] if a in chunk else off[a]

    def exec(self, stmts, off, ext, chunk, vals):
        dt = self.dtype
        for st in stmts:
            op, o = st.op, st.out
            if op == "LOAD":
                bt = self.kg.inputs[st.attr["tensor"]]
                arr = np.asarray(self.env[st.attr["tensor"]], dtype=dt)
                # attr["axes"] names the kernel axis of each storage dimension, in storage order (a read can rename a
                # bound axis, e.g. lower_ops' _fold_<i>); a restricted read adds the part's offset on its axis
                axes = tuple(st.attr.get("axes", bt.axes))
                if len(axes) != arr.ndim:
                    raise ValueError(f"LOAD {st.attr['tensor']}: axes {axes} do not match its rank {arr.ndim}")
                part, shift = st.attr.get("part"), st.attr.get("offset", 0)
                sl = []
                for a in axes:
                    start = self._offset(a, off, chunk) + (shift if a == part else 0)
                    sl.append(slice(start, start + self._extent(a, ext, chunk)))
                x = arr[tuple(sl)]
                perm = [axes.index(a) for a in o.axes]
                vals[o.name] = np.transpose(x, perm)
            elif op == "CONST":
                vals[o.name] = np.asarray(st.attr["value"], dtype=dt)
            elif op == "EW":
                fn = st.attr["fn"]
                xs = [_align(vals[a.name], a.axes, o.axes) for a in st.args]
                with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
                    if fn == "mask":
                        x = np.broadcast_to(xs[0], [self._extent(a, ext, chunk) for a in o.axes])
                        r, c = st.attr["row"], st.attr["col"]
                        ir, ic = o.axes.index(r), o.axes.index(c)
                        rp = positions(st.attr["row_map"], x.shape[ir], self._offset(r, off, chunk))
                        cp = positions(st.attr["col_map"], x.shape[ic], self._offset(c, off, chunk))
                        vs = [1] * x.ndim
                        vs[ir] = -1
                        rp = rp.reshape(vs)
                        vs = [1] * x.ndim
                        vs[ic] = -1
                        cp = cp.reshape(vs)
                        ok = rp >= cp
                        if st.attr.get("window") is not None:
                            ok = ok & (rp - cp < st.attr["window"])
                        v = np.where(ok, x, -np.inf)
                    elif fn == "add":
                        v = xs[0] + xs[1]
                    elif fn == "sub":
                        v = xs[0] - xs[1]
                    elif fn == "mul":
                        v = xs[0] * xs[1]
                    elif fn == "div":
                        v = xs[0] / xs[1]
                    elif fn == "eq":
                        v = (xs[0] == xs[1]).astype(dt)
                    elif fn.startswith("cast_"):
                        from autokernel.kernel.refeval import round_float
                        v = round_float(xs[0], fn.removeprefix("cast_"))
                    else:
                        v = _unary(fn, xs[0])
                vals[o.name] = np.asarray(v, dtype=dt)
            elif op == "RED":
                (x,) = st.args
                d = x.axes.index(st.attr["along"])
                with np.errstate(invalid="ignore"):
                    vals[o.name] = vals[x.name].sum(axis=d) if st.attr["op"] == "sum" else vals[x.name].max(axis=d)
            elif op == "MMA":
                A, B = st.args
                sym = {}
                L = lambda axs: "".join(sym.setdefault(a, chr(97 + len(sym))) for a in axs)   # noqa: E731
                eq = f"{L(A.axes)},{L(B.axes)}->{L(o.axes)}"
                with np.errstate(invalid="ignore"):
                    vals[o.name] = np.einsum(eq, vals[A.name], vals[B.name])
            elif op == "FOLD":
                (v,) = st.args
                f = st.attr["field"]
                x = _align(vals[v.name], v.axes, o.axes)
                if st.attr["kind"] == "max":
                    old = vals[f]
                    new = np.maximum(old, x)
                    g = np.exp if st.attr.get("g", "exp") == "exp" else np.exp2
                    with np.errstate(invalid="ignore", over="ignore"):
                        sc = np.where(np.isneginf(old), 0.0, g(np.where(np.isneginf(old), -np.inf, old - new)))
                    for c in st.attr["coupled"]:
                        vals[c] = vals[c] * _align(sc, o.axes, self._field_axes(c, vals, sc, o))
                    vals[f] = new
                else:
                    nrm = st.attr.get("norm")
                    if nrm:
                        nv = vals[nrm]
                        x = np.broadcast_to(x, vals[f].shape)
                        nva = _align(nv, self._axes_of_field(nrm), o.axes)
                        x = np.where(np.isneginf(nva), 0.0, np.nan_to_num(x, nan=0.0, posinf=np.inf, neginf=-np.inf))
                    vals[f] = vals[f] + x
            elif op == "LOOP":
                self.loop(st.attr["stage"], off, ext, chunk, vals)
            elif op in ("WAIT", "SIGNAL"):
                pass                                 # events order peers; one tile program sees its data complete
            elif op == "STORE":
                (v,) = st.args
                name = st.attr["tensor"]
                axes = st.attr["axes"]
                x = np.broadcast_to(_align(vals[v.name], v.axes, axes), [self._extent(a, ext, chunk) for a in axes])
                sl = tuple(slice(self._offset(a, off, chunk), self._offset(a, off, chunk) + self._extent(a, ext, chunk))
                           for a in axes)
                self.outs[name][sl] = x
            else:
                raise KeyError(op)

    def _field_axes(self, name, vals, sc, o):
        return self._axes_of_field(name)

    def _axes_of_field(self, name):
        if not hasattr(self, "_faxes"):
            self._faxes = {}

            def rec(stages):
                for S in stages:
                    for f in S.fields:
                        self._faxes[f.name] = f.axes
                    for st in S.body:
                        if st.op == "LOOP":
                            rec([st.attr["stage"]])
            rec(self.P.stages)
        return self._faxes[name]


def simulate(P: TProg, env, dtype=np.float64):
    """{output name: ndarray (dims: the output's axes in kernel-graph order)}"""
    return _Run(P, env, dtype).run()
