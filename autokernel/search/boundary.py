"""Fusion windows and boundary specs of the outer search.

kappa = (window c, joint mesh tiling tau, boundary spec beta):
  window   a connected set of ops, contiguous in the canonical order (so every external input is produced
           before the window and every export is available after it), one phase, lowerable to a kernel
           graph, optionally bounded by `max_dots` expression-derived MMA contractions
  tau      one mesh Tiling per member such that every internal edge is the identity (the producer emits
           exactly the layout the consumer requires) and members reading the same external tensor agree
  beta     the hooks on boundary edges whose layout changes: an input gathered while the kernel runs
           (staged_wait, chunks c), an input read as the peers' partials (partials), an output pushed to
           its row owners (push_owner).  Hooks exist only where the corresponding mesh reshard exists.
Pruning (sound under the analytic model): a kappa whose lower bound max(bytes / HBM peak, flops / TC peak)
+ launch is not below the unfused library price of its members plus the communication its hooks absorb can
never be selected (memory caps aside), so it is never priced.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field

from autokernel.mesh import candidates as C
from autokernel.mesh.egraph import value_sources, window_sources
from autokernel.kernel.api import HookSpec
from autokernel.mesh.ir import Illegal, Tiling, bytes_local, layout_of
from autokernel.mesh.ir import S as S_
from autokernel.kernel.lower_ops import local_sizes, lower
from autokernel.search.caps import caps, chunks_fit, edge_layout, gemm_natural, legal, limit_window, source_matches
from autokernel.price.leaf import op_time
from autokernel.price.transfer import transfer_time
from autokernel.mesh.transfer import derive_transfer
from autokernel.mesh.schedule import order

SOLO = {"grouped_einsum"}               # kinds that form a window of their own (lower_ops.lower_grouped)
STREAM_CHUNKS = (1, 2, 4)


@dataclass(frozen=True)
class Window:
    ops: tuple                         # member op names, canonical order (contiguous)
    phase: str
    inputs: tuple                      # external tensors read
    internal: tuple                    # produced and consumed inside
    produced: tuple                    # every tensor a member produces
    exported: tuple                    # written by the kernel (graph outputs, consumed outside, live stats)
    n_dots: int

    @property
    def size(self):
        return len(self.ops)


@dataclass
class Kappa:
    window: Window
    tilings: dict                      # op -> mesh Tiling
    ins: dict                          # boundary input tensor -> Layout as consumed (a partial for `partials`)
    outs: dict                         # exported tensor -> Layout as produced (row-sharded for a push)
    modes: dict = field(default_factory=dict)     # tensor -> Cand mode string (stream:c | rread | push)
    hooks: tuple = ()                  # HookSpec
    chunks: int = 1
    absorbed: float = 0.0              # library time of the transfers the hooks absorb (pruning reference)

    def describe(self):
        t = ",".join(f"{o}:{self.tilings[o].describe()}" for o in self.window.ops)
        h = ",".join(f"{k}:{v}" for k, v in sorted(self.modes.items()))
        return f"[{t}]" + (f" {h}" if h else "")


def _dot_nodes(g, op, cache):
    from autokernel.mesh.partial import op_kernel_graph
    from autokernel.kernel.kir import _dots
    kg = op_kernel_graph(g, op)
    return _dots(kg, cache) if kg is not None else ()


def _n_dots(g, op):
    return 1 if op.kind in SOLO else len(_dot_nodes(g, op, {}))


def _connected(g, ops):
    """members linked by a produced->consumed edge or a shared non-parameter input"""
    try:
        bindings = window_sources(g, [op.name for op in ops])
    except Illegal:
        return False
    if len(ops) == 1:
        return True
    parent = list(range(len(ops)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i, a in enumerate(ops):
        for j in range(i + 1, len(ops)):
            b = ops[j]
            link = set(a.outputs) & {bindings.get(t, t) for t in b.inputs} or \
                set(b.outputs) & {bindings.get(t, t) for t in a.inputs}
            # siblings: ops reading one non-parameter value (Q / K / V of one normed input; up / gate) -- also between
            # extraction nodes, which read classes (windows.convex_windows keeps a window to one extraction)
            if g.extraction is None or {a.name, b.name} <= g.extraction.declared:
                link = link or {t for t in set(a.inputs) & set(b.inputs) if g.tensors[t].role != "param" and t not in g.params}
            if link:
                parent[find(i)] = find(j)
    return len({find(i) for i in range(len(ops))}) == 1


def _window(g, members, exported, dots):
    names = tuple(op.name for op in members)
    bindings = window_sources(g, names)
    produced = tuple(t for op in members for t in op.outputs)
    consumed = {bindings.get(t, t) for op in members for t in op.inputs}
    internal = tuple(t for t in produced if t in consumed)
    inputs = tuple(dict.fromkeys(t for op in members for t in op.inputs if bindings.get(t, t) not in produced))
    return Window(names, members[0].phase, inputs, internal, produced, exported, dots)


def _exported(g, names):
    """None if the window does not lower to a kernel graph; else the tensors its kernel writes (memoized on
    the graph object: the exports depend on the whole graph, e.g. backward consumers of forward tensors)"""
    memo = g.__dict__.setdefault("_exported_memo", {})
    if names in memo:
        return memo[names]
    try:
        kg = lower(g, list(names), {n: Tiling("mesh", n, ()) for n in names}, stats=False)
        out = tuple(list(kg.outputs) + list(kg.stats))
    except (Illegal, KeyError, NotImplementedError):
        out = None
    memo[names] = out
    return out


def windows(g, seq=None, max_ops=8, max_dots=None, sizes=None):
    """every legal fusion window (size 1 included: a generated kernel for one op)"""
    seq = seq or order(g)
    ops = [g.op_by_name(n) for n in seq]
    out = []
    for i in range(len(seq)):
        o0 = ops[i]
        if o0.phase == "opt" or not (o0.roots or o0.kind in SOLO):
            continue
        members, dots = [], 0
        for j in range(i, min(len(seq), i + max_ops)):
            o = ops[j]
            if o.phase != o0.phase or not (o.roots or o.kind in SOLO) or (j > i and (o.kind in SOLO or o0.kind in SOLO)):
                break
            members.append(o)
            dots += _n_dots(g, o)
            if max_dots is not None and dots > max_dots:
                break
            if sizes is not None and len(members) not in sizes:
                continue
            if not _connected(g, members):
                continue
            names = tuple(m.name for m in members)
            exp = _exported(g, names)
            if exp is None:
                continue
            out.append(_window(g, members, exp, dots))
    return out


def joint_tilings(g, w: Window, tiling_filter=None, limit=256):
    """member tilings with identity internal edges and one layout per external input"""
    members = [g.op_by_name(n) for n in w.ops]
    bindings = window_sources(g, w.ops)
    opts = []
    for op in members:
        tl = C.tilings(g, op)
        if tiling_filter:
            tl = [t for t in tl if tiling_filter(op, t)]
        opts.append(tl)
    res = []

    def loc_sizes(op, t):
        """axis -> local extent of op's iteration axes under its mesh tiling"""
        from autokernel.mesh.ir import local_size
        return {a: local_size(g, op, t, a) for a in op.iter_axes if not g.axes[a].parts}

    def rec(k, chosen, lay_out, lay_in, loc):
        if len(res) >= limit:
            return
        if k == len(members):
            res.append(dict(chosen))
            return
        op = members[k]
        for t in opts[k]:
            try:
                ins = {i: layout_of(g, i, t, "in") for i in op.inputs}
                outs = {o: layout_of(g, o, t, "out") for o in op.outputs}
            except Illegal:
                continue
            # one kernel, one extent per axis (kernel/lower_ops.local_sizes): members that iterate the same axis must split
            # it alike -- also siblings without an internal edge (MLA {norm, qn, qr}: qn replicated over s, qr split
            # over s computed Qn on 2 of its 16 s positions)
            ls = loc_sizes(op, t)
            if any(loc.get(a, n) != n for a, n in ls.items()):
                continue
            ok = True
            for i, lay in ins.items():
                ref = lay_out.get(bindings.get(i, i), lay_in.get(i))
                if ref is not None and str(ref) != str(lay):
                    ok = False
                    break
            if not ok:
                continue
            chosen[op.name] = t
            li = dict(lay_in)
            for i, lay in ins.items():
                if bindings.get(i, i) not in lay_out:
                    li[i] = lay
            lo = dict(lay_out)
            lo.update(outs)
            rec(k + 1, chosen, lo, li, dict(loc, **ls))
            del chosen[op.name]
    rec(0, {}, {}, {}, {})
    return res


class Sources:
    """layouts a tensor can arrive in: the producer's possible output layouts (incl. a pushed row shard), a
    resident layout of a parameter, or the fixed layout of a graph input"""

    def __init__(self, g, fixed_inputs, tiling_filter=None):
        self.g, self.fixed, self.tf = g, fixed_inputs, tiling_filter
        self.memo = {}

    def __call__(self, t):
        if t in self.memo:
            return self.memo[t]
        g = self.g
        out = {}
        if g.extraction is not None and t in g.extraction.sources and value_sources(g, t) != (t,):
            for source in value_sources(g, t):
                for lay in (self(source) if source != t else self._own(t)):
                    out[(source, str(lay))] = lay
            self.memo[t] = list(out.values())
            return self.memo[t]
        self.memo[t] = self._own(t)
        return self.memo[t]

    def _own(self, t):
        g = self.g
        out = {}
        if t in g.params:
            for lay in C.resident_layouts(g, t):
                out[str(lay)] = lay
        elif g.producer(t) is None:
            lay = self.fixed.get(t)
            if lay is not None:
                out[str(lay)] = lay
        else:
            p = g.producer(t)
            for tp in C.tilings(g, p):
                if self.tf and not self.tf(p, tp):
                    continue
                try:
                    lay = layout_of(g, t, tp, "out")
                except Illegal:
                    continue
                out[str(lay)] = lay
                st = [(u, s) for u, s in lay.per_unit if s.kind != "R"]
                if len(st) == len(g.mesh.dims) and all(s.kind == "P" and s.merge == "sum" for _, s in st):
                    lead = g.tensors[t].axes[0]
                    if not g.axes[lead].parts:
                        l2 = lay
                        for u, _ in st:
                            l2 = l2.with_state(u, S_(lead))          # a pushed row shard (over all dims: one group)
                        out[str(l2)] = l2
        self.memo[t] = list(out.values())
        return self.memo[t]


def _all_r(lay):
    return all(s.kind == "R" for _, s in lay.per_unit)


def boundary_specs(g, m, w: Window, tilings, sources: Sources, chunks=STREAM_CHUNKS, caps_off=()):
    """every beta of (w, tau): no hook, one input hook, a push of one output, or an input hook + a push"""
    members = [g.op_by_name(n) for n in w.ops]
    ins, outs = {}, {}
    for op in members:
        t = tilings[op.name]
        for i in op.inputs:
            if i in w.inputs and i not in ins:              # w.inputs resolves classes bound inside the window
                ins[i] = layout_of(g, i, t, "in")
        for o in op.outputs:
            if o in w.exported:
                outs[o] = layout_of(g, o, t, "out")
    # the statistic of an output left lse-partial over a mesh dim is written with it (runtime/xfer coupled merge)
    from autokernel.mesh.partial import coupled_stat
    for op in members:
        for o in op.outputs:
            if o in outs and any(s.kind == "P" and s.merge == "lse" for _, s in outs[o].per_unit):
                L = coupled_stat(g, o)
                if L is not None and L in op.outputs and L not in outs:
                    outs[L] = layout_of(g, L, tilings[op.name], "out")
    base = Kappa(w, tilings, ins, outs)
    # hooks: the generated-kernel capability rows (search/caps.py) whose pattern the boundary edge has over every mesh
    # dim and whose implementation limit admits the window
    from autokernel.search.caps import has_multicast
    rows = [k for k in caps(impl="gen") if legal(k) and k.mode not in caps_off
            and (k.real.mover != "mc" or has_multicast(m))]          # rows of movers this machine has
    only = os.environ.get("AK_PARTIALS_MODE")            # calibration runs: force one all-reduce realization
    in_hooks = []
    for i, lay in ins.items():
        if i in g.params or g.tensors[i].role == "param":
            continue                     # the space: a parameter reaches a kernel through its residency and transfers
        srcs = None
        for cap in [k for k in rows if k.side == "in"]:
            if (cap.pattern == "all_reduce" and only not in (None, "", cap.mode)) or limit_window(g, cap, w, i, m):
                continue
            if edge_layout(g, cap, i, lay) is None:
                continue
            srcs = sources(i) if srcs is None else srcs
            match = [s_ for s_ in srcs if source_matches(g, cap, i, s_)]
            if not match:
                continue
            if cap.pattern == "all_gather":
                absorbed = min(_xfer_time(g, m, s_, lay) for s_ in match)
                for c in (chunks if cap.chunked else (1,)):
                    if not all(chunks_fit(g, i, s_, c) for s_ in match):
                        continue
                    args = ("input",) if cap.hook == "ptr_select" and g.producer(i) is None else ()
                    in_hooks.append(({i: cap.mode_str(c)}, {}, (HookSpec(cap.hook, i, args),), c, absorbed))
            elif cap.mode == "rfold":
                # the statistic travels with the output: an extra boundary input in its partial layout (an identity
                # need on the producer's output), named in the mode so that the kernel lowering pairs the two
                from autokernel.mesh.partial import coupled_stat
                try:
                    L = coupled_stat(g, i)
                except NotImplementedError:
                    continue                                 # no produced lse statistic to fold with
                if L is None:
                    continue
                lsrc = [s_ for s_ in sources(L) if source_matches(g, cap, L, s_)]
                if not lsrc:
                    continue
                in_hooks.append(({i: f"rfold:{L}"}, {L: lsrc[0]}, (HookSpec(cap.hook, i),), 1, _xfer_time(g, m, match[0], lay)))
            else:
                # the input keeps its required (replicated) layout; the mode makes the all-reduce from the partial
                # source a fused read (mesh_problem: need "R|<mode>", transfer P -> R)
                args = ("input",) if (cap.hook == "partials" and g.producer(i) is None) else ()
                in_hooks.append(({i: cap.mode_str(1)}, {}, (HookSpec(cap.hook, i, args),), 1, _xfer_time(g, m, match[0], lay)))
    out_hooks = []
    for o, lay in outs.items():
        if o in w.internal:
            continue
        for cap in [k for k in rows if k.side == "out"]:
            if limit_window(g, cap, w, o, m):
                continue
            lay2 = edge_layout(g, cap, o, lay)
            if lay2 is None:
                continue
            out_hooks.append(({o: cap.mode_str(1)}, {o: lay2}, (HookSpec(cap.hook, o),), _xfer_time(g, m, lay, lay2)))
    specs = [base]
    for md, lay_in, hk, c, ab in in_hooks:
        specs.append(Kappa(w, tilings, {**ins, **lay_in}, dict(outs), dict(md), hk, c, ab))
    for md, lay_out, hk, ab in out_hooks:
        specs.append(Kappa(w, tilings, dict(ins), {**outs, **lay_out}, dict(md), hk, 1, ab))
        for md_i, lay_in, hk_i, c, ab_i in in_hooks:
            specs.append(Kappa(w, tilings, {**ins, **lay_in}, {**outs, **lay_out}, {**md_i, **md}, hk_i + hk, c, ab + ab_i))
    return specs


def _xfer_time(g, m, src, dst):
    try:
        rs = derive_transfer(g, src.tensor, src, dst)
    except Illegal:
        return 0.0
    return 0.0 if rs.identity else transfer_time(g, rs, m)


# ----------------------------------------------------------------------------------------------- bounds
def lower_bound(g, m, k: Kappa):
    """max(boundary bytes / HBM peak, MMA flops / tensor-core peak) + one launch: no kernel of this window
    (any rewrite, tiling or schedule) is faster under the machine model"""
    from autokernel.kernel.expr import Mask, axes_of, walk
    sizes = local_sizes(g, k.window.ops, k.tilings)
    nbytes = sum(bytes_local(g, lay) for lay in k.ins.values()) + sum(bytes_local(g, lay) for lay in k.outs.values())
    flops = 0.0
    for n in k.window.ops:
        op = g.op_by_name(n)
        if op.kind in SOLO:                           # D6's local packed rows are defined by the routed layout
            from autokernel.kernel.lower_ops import lower_grouped
            flops += 2.0 * math.prod(lower_grouped(g, op, k.tilings[n]).axes.values())
            continue
        if any(isinstance(node, Mask) for node in walk(op.roots.values())):
            # A local region can contain fully masked tiles. The dense contraction domain is not a lower bound.
            continue
        cache = {}
        for factors, reduction in _dot_nodes(g, op, cache):
            domain = {reduction.axis}
            for factor in factors:
                domain.update(axes_of(factor, cache))
            flops += 2.0 * math.prod(sizes[a] for a in domain)
    from autokernel.kernel.kstats import arch
    hbm = max(m.memories["hbm"].peak, (arch("sm90").get("hbm_stream") or {}).get("peak", 0.0))   # the fastest curve any kernel is priced on
    tc = m.gpu.compute["tc"]
    return max(nbytes / hbm, flops / tc) + m.launch("graph")


def unfused_price(g, m, tab, k: Kappa, cal=1.0):
    """the members as library kernels, plus the transfers the hooks absorb"""
    from autokernel.mesh.ir import Unsupported
    try:
        return sum(op_time(g, g.op_by_name(n), k.tilings[n], m, tab) for n in k.window.ops) * cal + k.absorbed
    except Unsupported:
        return math.inf                        # there is no executable unfused library arm to prune against
