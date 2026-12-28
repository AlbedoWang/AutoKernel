"""numpy fp64 simulator of a tiled Graph on an N-D mesh.

Every rank holds, per tensor, a Tile: the values of the region `owned(layout, rank)` (regions.py), or -- for a
partial whose merge is not a plain sum (attention over keys) -- the raw contract state.  Ops are evaluated from
their lowered expression (kernel/lower_ops.py + kernel/refeval.py) on the rank's local data with the global mask
positions of its regions, so the fp64 reference and the tiles share one evaluator; attention_bwd (not lowered)
has a named-axis numpy implementation.  Transfers are applied from their derived moves (transfer.py) with a
coverage check; partial sources are merged by their derived contract.  Serial (ring / streamed) ops run their
steps: visiting blocks are fetched by the derived step transfers, rule-2 states are folded across steps, rule-3
partials are delivered to the owner, carried with the block, or kept for a collective.  After every op every
produced tensor is compared with the reference.
"""
from __future__ import annotations

import math

import numpy as np

from autokernel.kernel.contract import fold_states
from autokernel.kernel.expr import Reduce, axes_of
from autokernel.kernel.refeval import evaluate, squeeze_to
from autokernel.mesh.ir import Graph, Layout, Tiling, replicated
from autokernel.mesh.partial import op_kernel_graph, partial_contract, root_of
from autokernel.mesh.regions import full, index, intersect, local_positions, owned, ranges_of, with_axis
from autokernel.mesh.schedule import Assignment, effective_tiling, order
from autokernel.mesh.steps import StepReal, derive_steps, out_layout, step_layout, step_source, step_x_ranges
from autokernel.mesh.transfer import check_coverage, derive_transfer


class Tile:
    __slots__ = ("arr", "region", "layout", "state")

    def __init__(self, arr, region, layout, state=None):
        self.arr, self.region, self.layout, self.state = arr, region, layout, state


# ----------------------------------------------------------------------------------------------- region <-> arrays
def take(arr, region, sub):
    """values of `sub` from an array holding `region`"""
    pos = [local_positions(ranges_of(region, ax), r) for ax, r in sub]
    return arr[np.ix_(*pos)]


def put(arr, region, sub, val, add=False):
    pos = np.ix_(*[local_positions(ranges_of(region, ax), r) for ax, r in sub])
    if add:
        arr[pos] += val
    else:
        arr[pos] = val


def shape_of(region):
    return tuple(sum(hi - lo for lo, hi in r) for _, r in region)


# ----------------------------------------------------------------------------------------------- op evaluation
def _leaf(g, t, op):
    ren = op.spec.get("rename", {}).get(t, {})
    out = []
    for a in g.tensors[t].axes:
        out += [ren.get(p, p) for p in (g.axes[a].parts or (a,))]
    return out


def _split(g, t, arr):
    shp = []
    for k, a in enumerate(g.tensors[t].axes):
        parts = g.axes[a].parts
        if parts:
            rest = [g.axes[p].size for p in parts[1:]]
            shp += [arr.shape[k] // math.prod(rest)] + rest
        else:
            shp.append(arr.shape[k])
    return arr.reshape(shp)


def _merge(g, t, arr):
    shp, i = [], 0
    for a in g.tensors[t].axes:
        n = len(g.axes[a].parts) or 1
        shp.append(math.prod(arr.shape[i:i + n]))
        i += n
    return arr.reshape(shp)


class OpEnv:
    """an op's local data on one rank: kernel-graph env, mask positions and local sizes"""

    def __init__(self, g, op, kg, ins):
        self.g, self.op, self.kg = g, op, kg
        self.env, self.pos, self.sizes = {}, {}, {}
        for t, (arr, region) in ins.items():
            leaf = _leaf(g, t, op)
            a = _split(g, t, arr)
            for ax, n in zip(leaf, a.shape):
                self.sizes[ax] = n
            ren = op.spec.get("rename", {}).get(t, {})
            for ax, rg in region:
                if not g.axes[ax].parts:
                    k = ren.get(ax, ax)
                    p = index(rg)
                    if k in self.pos:
                        assert np.array_equal(self.pos[k], p), (op.name, t, k)
                    self.pos[k] = p
            self.env[t] = a

    def eval(self, e, overrides=None):
        pos = self.pos
        if self.op.spec.get("causal") and (start := self.op.spec.get("key_position_start", 0)):
            key = self.op.spec["key_axis"]
            pos = {**pos, key: pos[key] + start}
        return evaluate(e, self.env, self.kg.order, np.float64, overrides=overrides or {}, sizes=self.sizes,
                        pos_index=pos)

    def to_storage(self, t, v, root):
        v = squeeze_to(v, axes_of(root), self.kg.order) if v.ndim == len(self.kg.order) else v
        present = [a for a in self.kg.order if a in axes_of(root)]
        leaf = _leaf(self.g, t, self.op)
        v = np.transpose(v, [present.index(a) for a in leaf]) if v.ndim else v
        return _merge(self.g, t, np.asarray(v))

    def raw_state(self, contract):
        """raw fields of a contract on this local data (chunk max; chunk sums with the chunk's own normalizer)"""
        raw = {}
        for a in sorted(contract.accs, key=lambda a: 0 if a.kind == "max" else (1 if a.norm is None else 2)):
            ov, nv = {}, None
            if a.norm is not None:
                nv = raw[a.norm.name]
                ov[a.norm.node.id] = nv
            x = self.eval(a.operand, ov)
            if nv is not None:
                x = np.where(np.isneginf(nv), 0.0, np.nan_to_num(x, nan=0.0, posinf=np.inf, neginf=-np.inf))
            d = self.kg.order.index(a.node.axis)
            if a.node.axis not in axes_of(a.operand):
                x = x * self.sizes.get(a.node.axis, 1) if a.kind == "sum" else x
            else:
                with np.errstate(invalid="ignore"):
                    x = x.max(axis=d, keepdims=True) if a.kind == "max" else x.sum(axis=d, keepdims=True)
            raw[a.name] = x
        return raw


def finalize(contract, state, ev: OpEnv, t, root):
    for a in contract.accs:
        assert not a.pulled, "mesh-level merges with pulled factors are not simulated"
    v = ev.eval(root, {a.node.id: state[a.name] for a in contract.accs})
    return ev.to_storage(t, v, root)


def identity_state(contract, like):
    return {a.name: np.full_like(like[a.name], -np.inf if a.kind == "max" else 0.0) for a in contract.accs}


def fold(contract, a, b):
    if a is None:
        return b
    if b is None:
        return a
    return fold_states(contract, [a, b])


def _put_state(contract, dst, dst_ranges, src, sub_ranges, kg_axis, kg_order, op_fold=True):
    """fold (or place) a chunk state into a larger state along one kernel-graph axis"""
    d = kg_order.index(kg_axis)
    pos = local_positions(dst_ranges, sub_ranges)
    sl = tuple(pos if i == d else slice(None) for i in range(len(kg_order)))
    old = {k: v[sl] for k, v in dst.items()}
    new = fold_states(contract, [old, src]) if op_fold else src
    for k in dst:
        dst[k][sl] = new[k]


# attention backward (not lowered): named-axis numpy
def _ein(out_axes, *pairs):
    sym = {}

    def L(a):
        if a not in sym:
            sym[a] = chr(ord("a") + len(sym))
        return sym[a]
    spec = ",".join("".join(L(a) for a in ax) for _, ax in pairs) + "->" + "".join(L(a) for a in out_axes)
    return np.einsum(spec, *[x for x, _ in pairs])


def attention_bwd(g, op, ins, pos):
    q, k, v, o, do, lse = (ins[t] for t in op.inputs)
    qa, ka, va, oa, doa, la = (_leaf(g, t, op) for t in op.inputs)
    qax, kax = op.spec.get("query_axis", "s"), op.spec.get("key_axis", "k")
    inner = [a for a in qa if a in ka and g.axes[a].has("inner")]
    d = inner[0] if inner else qa[-1]
    scale = float(op.spec.get("scale", 1.0 / math.sqrt(g.axes[d].size)))
    sa = [a for a in qa if a != d] + [kax]
    sc = _ein(sa, (q, qa), (k, ka)) * scale
    if op.spec.get("causal"):
        rp, cp = pos[qax], pos[kax]
        shape = [1] * len(sa)
        shape[sa.index(qax)] = len(rp)
        m1 = rp.reshape(shape)
        shape = [1] * len(sa)
        shape[sa.index(kax)] = len(cp)
        sc = np.where(m1 >= cp.reshape(shape), sc, -np.inf)
    Lb = _ein(sa[:-1], (lse, la))[..., None]
    p = np.where(np.isfinite(Lb), np.exp(sc - np.where(np.isfinite(Lb), Lb, 0.0)), 0.0)
    dv = _ein(va, (p, sa), (do, doa))
    dp = _ein(sa, (do, doa), (v, va))
    delta = _ein(sa[:-1], (o, oa), (do, doa))[..., None]
    ds = p * (dp - delta) * scale
    dq = _ein(qa, (ds, sa), (k, ka))
    dk = _ein(ka, (ds, sa), (q, qa))
    return {op.outputs[0]: dq, op.outputs[1]: dk, op.outputs[2]: dv}


def eval_values(g, op, ins, regions):
    """the op's outputs as values on local data.  ins: tensor -> (arr, region)"""
    if op.phase == "opt" or op.spec.get("fn") in ("adam", "sgd"):
        return {op.outputs[0]: ins[op.inputs[0]][0] - 1e-3 * ins[op.inputs[1]][0]}
    kg = op_kernel_graph(g, op)
    if kg is None:
        if op.kind != "attention_bwd":
            raise NotImplementedError(op.kind)
        ev = OpEnv(g, op, _bwd_kg_stub(g, op), ins)
        out = attention_bwd(g, op, {t: _split(g, t, ins[t][0]) for t in op.inputs}, ev.pos)
        return {t: _merge(g, t, a) for t, a in out.items()}
    ev = OpEnv(g, op, kg, ins)
    return {t: ev.to_storage(t, ev.eval(root_of(kg, t)), root_of(kg, t)) for t in op.outputs}


class _bwd_kg_stub:
    """OpEnv only needs an axis order for the positions of a non-lowered op"""

    def __init__(self, g, op):
        self.order = list(op.iter_axes)


# ----------------------------------------------------------------------------------------------- reference
def reference(g: Graph, values: dict):
    vals = dict(values)
    for n in order(g):
        op = g.op_by_name(n)
        ins = {t: (vals[t], full(g, t)) for t in op.inputs}
        vals.update(eval_values(g, op, ins, None))
    return vals


# ----------------------------------------------------------------------------------------------- simulator
class Sim:
    def __init__(self, g: Graph, asg: Assignment, values: dict, atol=1e-8, verbose=False):
        self.g, self.asg, self.values, self.atol, self.verbose = g, asg, values, atol, verbose
        self.W = g.mesh.world
        self.ref = reference(g, values)
        self.cur, self.cache = {}, {}
        self.transfers = []                     # (tensor, Transfer)
        self.steps_run = []                     # (op, StepPlan)

    # ---- tiles
    def to_tiles(self, t, arr, lay):
        out = []
        for r in range(self.W):
            reg = owned(self.g, lay, r)
            a = take(arr, full(self.g, t), reg)
            pdims = [u for u, s in lay.per_unit if s.kind == "P"]
            if pdims:
                a = a / self.g.mesh.gsize(pdims)
            out.append(Tile(a, reg, lay))
        return out

    def initial(self, t):
        g, asg = self.g, self.asg
        lay = asg.resident.get(t) if t in g.params else asg.input_layouts.get(t)
        return self.to_tiles(t, self.values[t], lay or replicated(g, t))

    def value_of(self, t, tiles, r):
        """the (merged) values rank r holds: a partial is merged over its partial dims first"""
        return self.merged(t, tiles)[r]

    def merged(self, t, tiles):
        """per rank: the source values after merging the partial dims (identical across a partial group)"""
        lay = tiles[0].layout
        P = tuple(u for u, s in lay.per_unit if s.kind == "P")
        if not P:
            return [tl.arr for tl in tiles]
        out = [None] * self.W
        for grp in self.g.mesh.groups(P):
            if tiles[grp[0]].state is not None:
                contract, ev, root = tiles[grp[0]].state[1:]
                st = None
                for r in grp:
                    st = fold(contract, st, tiles[r].state[0])
                v = finalize(contract, st, ev, t, root)
            else:
                v = sum(tiles[r].arr for r in grp)
            for r in grp:
                out[r] = v
        return out

    def get(self, t, lay):
        key = (t, str(lay))
        if key in self.cache:
            return self.cache[key]
        if t not in self.cur:
            self.cur[t] = self.initial(t)
            self.cache[(t, str(self.cur[t][0].layout))] = self.cur[t]
        tiles = self.cur[t]
        out = self.apply(t, tiles, lay)
        self.cache[key] = out
        return out

    def apply(self, t, tiles, lay):
        g = self.g
        src = tiles[0].layout
        if str(src) == str(lay):
            return tiles
        try:
            tr = derive_transfer(g, t, src, lay)
        except Exception:
            # no direct transfer (a shard into a partial): through the replicated layout
            return self.apply(t, self.apply(t, tiles, replicated(g, t)), lay)
        check_coverage(g, tr)
        self.transfers.append((t, tr))
        vals = self.merged(t, tiles) if tr.merge_dims else [tl.arr for tl in tiles]
        if tr.merge_dims:
            # a partial source on dims outside the transfer stays partial: unmerged values for those
            keep_p = [u for u, s in src.per_unit if s.kind == "P" and u not in tr.merge_dims]
            assert not keep_p, "partial dims split across a transfer"
        out = []
        names = g.mesh.names
        for r in range(self.W):
            need = owned(g, lay, r)
            arr = np.zeros(shape_of(need))
            filled = set()
            own = intersect(need, tiles[r].region)
            if own is not None:
                put(arr, need, own, take(vals[r], tiles[r].region, own))
                filled.add(own)
            for m in tr.moves:
                if m.dst != r or m.region in filled:
                    continue
                put(arr, need, m.region, take(vals[m.src], tiles[m.src].region, m.region))
                filled.add(m.region)
            for u in tr.embed:                                  # a free view: one unit holds the value, the rest zeros
                if g.mesh.coords(r)[names.index(u)] != 0:
                    arr = np.zeros_like(arr)
            pdims_dst = [u for u, s in lay.per_unit if s.kind == "P" and u not in tr.embed]
            if pdims_dst and not tr.embed:
                pass                                            # P -> P identity dims keep the partial values
            out.append(Tile(arr, need, lay))
        return out

    # ---- checks
    def check(self, t, tiles, where):
        g = self.g
        vals = self.merged(t, tiles)
        ref = self.ref[t]
        worst = 0.0
        for r in range(self.W):
            exp = take(ref, full(g, t), tiles[r].region)
            got = vals[r]
            fin = np.isfinite(exp)
            assert np.array_equal(fin, np.isfinite(got)), (where, t, r, "non-finite pattern differs")
            den = max(np.abs(exp[fin]).max() if fin.any() else 0.0, 1e-12)
            err = np.abs(got[fin] - exp[fin]).max() / den if fin.any() else 0.0
            worst = max(worst, err)
        if self.verbose:
            print(f"{where:18s} {t:14s} {str(tiles[0].layout):34s} rel {worst:.2e}")
        assert worst < self.atol, (where, t, str(tiles[0].layout), worst)
        return worst

    # ---- ops
    def run(self):
        g = self.g
        for n in order(g):
            op = g.op_by_name(n)
            tl = effective_tiling(g, self.asg, op)
            if tl.mesh_serial:
                outs = self.run_serial(op, tl)
            else:
                outs = self.run_plain(op, tl)
            for o, tiles in outs.items():
                self.cur[o] = tiles
                self.cache[(o, str(tiles[0].layout))] = tiles
                self.check(o, tiles, n)
        return self

    def run_plain(self, op, tl):
        g = self.g
        ins = {t: self.get(t, self._in_layout(op, tl, t)) for t in op.inputs}
        outs_lay = {o: self._out_layout(op, tl, o) for o in op.outputs}
        kg = op_kernel_graph(g, op)
        res = {o: [] for o in op.outputs}
        for r in range(self.W):
            loc = {t: (ins[t][r].arr, ins[t][r].region) for t in op.inputs}
            stateful = {o: lay for o, lay in outs_lay.items()
                        if any(s.kind == "P" and s.merge != "sum" for _, s in lay.per_unit)}
            vals = eval_values(g, op, loc, None) if len(stateful) < len(op.outputs) else {}
            for o, lay in outs_lay.items():
                reg = owned(g, lay, r)
                if o in stateful:
                    ev = OpEnv(g, op, kg, loc)
                    over = {s.over for _, s in lay.per_unit if s.kind == "P"}
                    (a,) = over
                    c = partial_contract(g, op, o, a)
                    res[o].append(Tile(None, reg, lay, (ev.raw_state(c), c, ev, root_of(kg, o))))
                else:
                    assert vals[o].shape == shape_of(reg), (op.name, o, vals[o].shape, shape_of(reg))
                    res[o].append(Tile(vals[o], reg, lay))
        return res

    def _in_layout(self, op, tl, t):
        from autokernel.mesh.ir import layout_of
        return layout_of(self.g, t, tl, "in")

    def _out_layout(self, op, tl, o):
        real = self.asg.step_real.get(op.name, StepReal()) if hasattr(self.asg, "step_real") else StepReal()
        return out_layout(self.g, tl, o, real)

    # ---- serial ops
    def run_serial(self, op, tl):
        g = self.g
        sp = derive_steps(g, op, tl)
        self.steps_run.append((op.name, sp))
        real = self.asg.step_real.get(op.name, StepReal())
        x = sp.axis
        kg = op_kernel_graph(g, op)
        first = {t: self.get(t, sp.ins_first[t]) for t in op.inputs}
        arrived = {t: [dict() for _ in range(self.W)] for t in sp.arrive}       # rank -> step -> Tile
        base_lay = {o: self._out_layout(op, tl.base(), o) for o in op.outputs}
        fin_lay = {o: self._out_layout(op, tl, o) for o in op.outputs}
        # per-output accumulators
        acc = {o: [None] * self.W for o, rr in sp.out_rule.items() if rr == "accumulate"}
        # a chunk no step writes (fully masked) keeps its merge identity: 0, or -inf for an attention's lse
        store = {o: [np.full(shape_of(owned(g, fin_lay[o], r)), -np.inf if (op.kind == "attention" and o == op.outputs[1]) else 0.0)
                     for r in range(self.W)]
                 for o, rr in sp.out_rule.items() if rr == "store"}
        part_buf = {o: [None] * self.W for o, rr in sp.out_rule.items() if rr == "partial"}
        travel = {}
        last_env = [None] * self.W
        for s in range(sp.T):
            # fetch the visiting blocks of this step (derived step transfers)
            for t in sp.arrive:
                lay_s = step_layout(g, tl, t, s)
                src_lay = step_source(sp, tl, g, t, s, real.route)
                tr = derive_transfer(g, t, src_lay, lay_s)
                self.transfers.append((t, tr))
                for r in range(self.W):
                    xr = step_x_ranges(g, sp, r, s)
                    need = with_axis(owned(g, lay_s, r), self._tax(op, t, x), xr)
                    if s < sp.chunks:                                    # own block
                        tile = first[t][r]
                        arrived[t][r][s] = Tile(take(tile.arr, tile.region, need), need, lay_s)
                        continue
                    pieces = [m for m in tr.moves if m.dst == r and intersect(m.region, need) is not None]
                    assert len(pieces) == 1, (op.name, t, r, s, len(pieces))
                    q = pieces[0].src
                    piece = intersect(pieces[0].region, need)
                    assert piece == need, (op.name, t, r, s)
                    if real.route == "owner" or s < 2 * sp.chunks:
                        srct = first[t][q]
                    else:
                        srct = arrived[t][q][s - sp.chunks]
                    arrived[t][r][s] = Tile(take(srct.arr, srct.region, need), need, lay_s)
            for r in range(self.W):
                xr = step_x_ranges(g, sp, r, s)
                i = g.mesh.index_in(r, sp.along)
                b, j = sp.block_at(i, s)
                # local chunk data
                loc = {}
                for t in op.inputs:
                    if t in sp.arrive:
                        tile = arrived[t][r][s]
                        loc[t] = (tile.arr, tile.region)
                        continue
                    tile = first[t][r]
                    tax = self._tax(op, t, x, required=False)
                    if tax is None:
                        loc[t] = (tile.arr, tile.region)
                    else:
                        reg = with_axis(tile.region, tax, xr)
                        loc[t] = (take(tile.arr, tile.region, reg), reg)
                if (r, s) in sp.skip:
                    if real.merge_site == "carry":            # a fully masked step still hands the traveling state on
                        for o, rule in sp.out_rule.items():
                            if rule == "partial":
                                key = (o, g.mesh.group(r, sp.along), b, j)
                                prev = travel.get(key)
                                travel[key] = (r, prev[1] if prev else None, xr, prev[3] if prev else None)
                    continue
                ev = OpEnv(g, op, kg, loc) if kg is not None else None
                vals = None
                for o, rule in sp.out_rule.items():
                    c = sp.contract.get(o)
                    if rule == "accumulate":
                        if c is not None:
                            acc[o][r] = fold(c, acc[o][r], ev.raw_state(c))
                            last_env[r] = ev
                        else:
                            vals = vals or eval_values(g, op, loc, None)
                            acc[o][r] = vals[o] if acc[o][r] is None else acc[o][r] + vals[o]
                    elif rule == "store":
                        vals = vals or eval_values(g, op, loc, None)
                        reg_o = with_axis(owned(g, fin_lay[o], r), self._tax(op, o, x), xr)
                        put(store[o][r], owned(g, fin_lay[o], r), reg_o, vals[o])
                    else:
                        if c is not None:
                            piece = ev.raw_state(c)
                        else:
                            vals = vals or eval_values(g, op, loc, None)
                            piece = vals[o]
                        self._deliver(op, sp, real, o, r, s, b, j, xr, piece, c, ev, part_buf, travel, base_lay, fin_lay)
        # finalize
        res = {}
        for o, rule in sp.out_rule.items():
            lay = fin_lay[o]
            c = sp.contract.get(o)
            tiles = []
            for r in range(self.W):
                reg = owned(g, lay, r)
                if rule == "accumulate":
                    if c is not None:
                        v = finalize(c, acc[o][r], last_env[r] or self._env_at(op, kg, first, r), o, root_of(kg, o))
                    else:
                        v = acc[o][r]
                    tiles.append(Tile(v, reg, lay))
                elif rule == "store":
                    tiles.append(Tile(store[o][r], reg, lay))
                else:
                    tiles.append(self._partial_tile(op, sp, real, o, r, c, kg, first, part_buf, travel, lay, reg))
            res[o] = tiles
        return res

    def _env_at(self, op, kg, first, r):
        return OpEnv(self.g, op, kg, {t: (first[t][r].arr, first[t][r].region) for t in op.inputs})

    def _tax(self, op, t, x, required=True):
        ta = self.g.tensor_axis_containing(t, x, op)[0]
        if ta is None and required:
            raise KeyError((op.name, t, x))
        return ta

    def _deliver(self, op, sp, real, o, r, s, b, j, xr, piece, c, ev, part_buf, travel, base_lay, fin_lay):
        """a rule-3 partial of output chunk (b, j) computed by rank r at step s"""
        g = self.g
        site = real.merge_site
        tax = self._tax(op, o, sp.axis)
        if site == "collective":
            holder = r
        elif site == "owner_acc":
            holder = g.mesh.group(r, sp.along)[b]
        else:
            key = (o, g.mesh.group(r, sp.along), b, j)
            prev = travel.get(key)
            if prev is not None:
                # the traveling state comes from the unit that held this chunk last (the group neighbour i + 1)
                assert prev[0] == g.mesh.group(r, sp.along)[(g.mesh.index_in(r, sp.along) + 1) % sp.f], "carry hop"
            if prev is None or prev[1] is None:
                st = piece
            else:
                st = fold(c, prev[1], piece) if c is not None else prev[1] + piece
            travel[key] = (r, st, xr, ev)
            return
        lay = base_lay[o] if site == "collective" else fin_lay[o]
        reg_full = owned(g, lay, holder)
        x_full = ranges_of(reg_full, tax)
        buf = part_buf[o][holder]
        if c is None:
            if buf is None:
                buf = part_buf[o][holder] = np.zeros(shape_of(reg_full))
            put(buf, reg_full, with_axis(reg_full, tax, xr), piece, add=True)
            return
        if buf is None:
            d = ev.kg.order.index(sp.axis)
            init = {}
            for k, v in piece.items():
                shp = list(v.shape)
                shp[d] = sum(hi - lo for lo, hi in x_full)
                init[k] = np.full(shp, -np.inf if k in _max_names(c) else 0.0)     # the identity state
            part_buf[o][holder] = (init, ev)
        _put_state(c, part_buf[o][holder][0], x_full, piece, xr, sp.axis, ev.kg.order)

    def _partial_tile(self, op, sp, real, o, r, c, kg, first, part_buf, travel, lay, reg):
        g = self.g
        site = real.merge_site
        tax = self._tax(op, o, sp.axis)
        if site == "carry":
            mine = [(k, v) for k, v in travel.items() if k[0] == o and v[0] == r]
            if c is None:
                arr = np.zeros(shape_of(reg))
                for k, (_, st, xr, _) in mine:
                    put(arr, reg, with_axis(reg, tax, xr), st)
                return Tile(arr, reg, lay)
            # finalize every carried chunk at its last holder
            arr = np.zeros(shape_of(reg))
            for k, (_, st, xr, ev) in mine:
                v = finalize(c, st, ev, o, root_of(kg, o))
                put(arr, reg, with_axis(reg, tax, xr), v)
            covered = sum(sum(hi - lo for lo, hi in v[2]) for _, v in mine)
            assert covered == sum(hi - lo for lo, hi in ranges_of(reg, tax)), (o, r, "carry coverage")
            return Tile(arr, reg, lay)
        buf = part_buf[o][r]
        if c is None:
            return Tile(buf if buf is not None else np.zeros(shape_of(reg)), reg, lay)
        st, ev = buf
        if site == "collective":
            return Tile(None, reg, lay, (st, c, _full_x_env(g, op, kg, ev, sp, reg, tax), root_of(kg, o)))
        envx = _full_x_env(g, op, kg, ev, sp, reg, tax)
        return Tile(finalize(c, st, envx, o, root_of(kg, o)), reg, lay)


def _max_names(c):
    return {a.name for a in c.accs if a.kind == "max"}


def _full_x_env(g, op, kg, ev, sp, reg, tax):
    """an OpEnv whose positions along x cover the whole region (finalize evaluates only the overridden reduces)"""
    e = OpEnv.__new__(OpEnv)
    e.g, e.op, e.kg = g, op, kg
    e.env, e.sizes = dict(ev.env), dict(ev.sizes)
    e.pos = dict(ev.pos)
    xr = ranges_of(reg, tax)
    e.pos[sp.axis] = index(xr)
    e.sizes[sp.axis] = len(e.pos[sp.axis])
    return e


def simulate(g: Graph, asg: Assignment, values: dict, atol=1e-8, verbose=False):
    s = Sim(g, asg, values, atol, verbose).run()
    return s
