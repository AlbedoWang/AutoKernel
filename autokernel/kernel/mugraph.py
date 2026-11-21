"""Import of Mirage µGraphs: a µGraph from Mirage's search checkpoints (JSON, the format of
mirage's `superoptimize(previous_checkpoint=...)` / benchmark/saved_mugraphs) -> per kernel operator either a library
op or a graph-defined kernel as (KernelGraph, gpu tiling): the block graph's operators become an expression over named
axes, its grid dims and for-loop become the gpu Tiling (grid map / serial loop / split).

Semantics follow mirage's formal verifier (src/search/verification/formal_verifier.cc) and the fingerprint kernels:
  tb_input       partition the dtensor dim input_map[g] over grid dim g (-1: replicate); forloop_dim over the loop
  tb_output      grid dim mapped to an output dim -> concatenation there; unmapped -> sum over the blocks
  accum nored    sum over the loop iterations            red_ld_sum  ... and over the last dim
  red_ld_mean    ... mean over the last dim               red_ld_rms  sqrt(mean of squares over the last dim)
  redtox_ld_sum  the last dim summed down to the output's size (groups of in/out consecutive slices)
  rms_norm       x / sqrt(mean(x^2)) over the last dim (no epsilon)
  matmul         batched over the leading dims, contracting in0[-1] with in1[-2]
Axes: dims joined by a matmul contraction, a batch dim, an elementwise operand or a dtensor's dim are one axis (union-find).
A grid dim that partitions an axis the block's expression contracts but that is concatenated into an output dim makes
that output dim composite: (split index s, the dim) -- the per-split partial results of a split-K kernel, which a later
kernel sums with redtox; inputs carrying the contracted axis see it as (s, inner) (a contiguous reshape).  An axis of
global size 1 is no axis (broadcast)."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

import numpy as np

from autokernel.kernel.expr import Const, Tensor, Unary, axes_of, exp, inv, rsqrt, rsum, silu, sqrt
from autokernel.kernel.kir import BoundaryTensor, KernelGraph, cta_tiling, gpu_tiling

LIB_OPS = {"kn_matmul_op", "kn_div_op", "kn_mul_op", "kn_add_op", "kn_exp_op", "kn_silu_op", "kn_rms_norm_op",
           "kn_reduction_0_op", "kn_reduction_1_op", "kn_reduction_2_op", "kn_sqrt_op", "kn_square_op"}
ELEM2 = {"tb_add_op": "add", "tb_mul_op": "mul", "tb_div_op": "div", "kn_add_op": "add", "kn_mul_op": "mul",
         "kn_div_op": "div"}
UNARY = {"tb_exp_op": "exp", "tb_silu_op": "silu", "tb_sqrt_op": "sqrt", "tb_square_op": "square", "tb_rms_norm_op": "rms_norm",
         "kn_exp_op": "exp", "kn_silu_op": "silu", "kn_sqrt_op": "sqrt", "kn_square_op": "square", "kn_rms_norm_op": "rms_norm"}
ACCUM = {"tb_accum_nored_op": "nored", "tb_forloop_accum_nored_op": "nored",
         "tb_accum_red_ld_sum_op": "sum", "tb_forloop_accum_red_ld_sum_op": "sum",
         "tb_accum_red_ld_mean_op": "mean", "tb_forloop_accum_red_ld_mean_op": "mean",
         "tb_accum_red_ld_rms_op": "rms", "tb_forloop_accum_red_ld_rms_op": "rms",
         "tb_accum_redtox_ld_sum_op": "redtox", "tb_forloop_accum_redtox_ld_sum_op": "redtox"}


class ImportError_(ValueError):
    pass


def load(path):
    """the µGraphs of a Mirage checkpoint file: [[kernel operator dict]]"""
    return json.load(open(path))


def _dims(t):
    return [int(x) for x in t["dim"][: t["num_dims"]]]


class _UF:
    """union-find over dim parts; a class can be split into consecutive sub-parts (outer first): a reshape of every
    tensor axis in that class"""

    def __init__(self):
        self.p, self.size, self.sub = {}, {}, {}
        self.n = 0

    def add(self, k, size):
        if k not in self.p:
            self.p[k] = k
            self.size[k] = size
        return k

    def find(self, k):
        while self.p[k] != k:
            self.p[k] = self.p[self.p[k]]
            k = self.p[k]
        return k

    def split(self, k, sizes):
        """split k's class into parts of the given sizes (outer first); returns the part nodes"""
        r = self.find(k)
        if r in self.sub:
            raise ImportError_("splitting a class twice")
        if math.prod(sizes) != self.size[r]:
            raise ImportError_(f"split {sizes} of a part of size {self.size[r]}")
        kids = []
        for sz in sizes:
            self.n += 1
            kids.append(self.add(("sub", self.n), sz))
        self.sub[r] = kids
        return kids

    def leaves(self, k):
        r = self.find(k)
        if r in self.sub:
            return [x for c in self.sub[r] for x in self.leaves(c)]
        return [r]

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.size[ra] != self.size[rb]:
            raise ImportError_(f"joined dims of different sizes {self.size[ra]} vs {self.size[rb]}")
        sa, sb = self.sub.pop(ra, None), self.sub.pop(rb, None)
        self.p[rb] = ra
        if sa is not None and sb is not None:
            self.sub[ra] = sa
            self.join_lists(sa, sb)
        elif sa is not None or sb is not None:
            self.sub[ra] = sa if sa is not None else sb

    def join_lists(self, d1, d2):
        """join two dims given as part lists of equal total size: the common refinement, parts joined pairwise"""
        x = [l for k in d1 for l in self.leaves(k)]
        y = [l for k in d2 for l in self.leaves(k)]
        if math.prod(self.size[self.find(k)] for k in x) != math.prod(self.size[self.find(k)] for k in y):
            raise ImportError_("joined dims of different sizes")
        x, y = [k for k in x if self.size[self.find(k)] > 1], [k for k in y if self.size[self.find(k)] > 1]
        while x and y:
            a, b = x.pop(0), y.pop(0)
            sa, sb = self.size[self.find(a)], self.size[self.find(b)]
            if sa == sb:
                self.union(a, b)
            elif sa > sb and sa % sb == 0:
                hi, lo = self.split(a, [sb, sa // sb])
                self.union(hi, b)
                x.insert(0, lo)
            elif sb > sa and sb % sa == 0:
                hi, lo = self.split(b, [sa, sb // sa])
                self.union(a, hi)
                y.insert(0, lo)
            else:
                raise ImportError_(f"parts {sa} and {sb} have no common refinement")
        if x or y:
            raise ImportError_("joined dims with leftover parts")


@dataclass
class Kern:
    kind: str                       # custom | lib
    name: str
    ins: dict                       # dtensor guid -> boundary tensor name
    outs: dict                      # dtensor guid -> output name
    kg: KernelGraph = None          # custom: the kernel graph (lib: its expression too, for the composite check)
    grid: tuple = ()                # custom: ((axis, tile), ...) of the gpu tiling (a split axis included)
    serial: tuple = ()
    split: tuple = None             # (axis, parts): a grid dim summed over at the output (split-K)
    op: dict = None
    dims: dict = field(default_factory=dict)       # dtensor guid -> [[axis, ...] per dtensor dim]

    def tiling(self):
        return gpu_tiling(self.kg.key, grid=self.grid, serial=self.serial), cta_tiling(self.kg.key, consumer_wgs=1)


@dataclass
class MuImport:
    inputs: list                    # [(dtensor guid, dims)] in µGraph order
    outputs: list                   # [dtensor guid]
    kernels: list                   # [Kern]
    layout: dict                    # dtensor guid -> [[(axis, size), ...] per dim] (composite dims: 2 parts)

    def describe(self):
        out = []
        for k in self.kernels:
            if k.kind == "lib":
                out.append(f"lib {k.op['op_type']}")
            else:
                out.append(f"custom grid {list(k.grid)} serial {list(k.serial)}" + (f" split {k.split}" if k.split else ""))
        return "; ".join(out)


def import_mugraph(mu, name="mu"):
    """one µGraph -> MuImport"""
    layout = {}                     # dtensor guid -> [[(axis name, size)] per dim]: a dtensor's dims as named parts
    inputs, outputs, kernels = [], [], []
    n_ax = [0]

    def fresh(prefix="a"):
        n_ax[0] += 1
        return f"{prefix}{n_ax[0]}"
    for op in mu:
        t = op["op_type"]
        if t == "kn_input_op":
            o = op["output_tensors"][0]
            layout[o["guid"]] = [[(fresh(), d)] for d in _dims(o)]
            inputs.append((o["guid"], _dims(o)))
        elif t == "kn_output_op":
            outputs.append(op["input_tensors"][0]["guid"])
        elif t == "kn_customized_op":
            kernels.append(_custom(op, layout, f"{name}_k{len(kernels)}", fresh))
        elif t in LIB_OPS:
            kernels.append(_lib(op, layout, f"{name}_k{len(kernels)}", fresh))
        else:
            raise ImportError_(f"kernel operator {t}")
    return MuImport(inputs, outputs, kernels, layout)


# ----------------------------------------------------------------------------------------------- shared helpers
def _bname(guid):
    return f"T{guid}"


def _expr_unary(fn, x, last_axis, n_last):
    if fn == "exp":
        return exp(x)
    if fn == "silu":
        return silu(x)
    if fn == "sqrt":
        return sqrt(x)
    if fn == "square":
        return x * x
    if fn == "rms_norm":
        return x * rsqrt(rsum(last_axis, x * x) * Const(1.0 / n_last))
    raise ImportError_(fn)


def _expr_binary(fn, a, b):
    if fn == "add":
        return a + b
    if fn == "mul":
        return a * b
    if fn == "div":
        return a * inv(b)
    raise ImportError_(fn)


def _kg(name, axes_sizes, ins, outs):
    """ins: name -> axes; outs: name -> Expr; order: inputs' axes in first appearance"""
    order = []
    for ax in ins.values():
        for a in ax:
            if a not in order:
                order.append(a)
    for e in outs.values():
        for a in sorted(axes_of(e)):
            if a not in order:
                order.append(a)
    used = set(order)
    return KernelGraph(name, {a: axes_sizes[a] for a in used}, order,
                       {n: BoundaryTensor(n, tuple(ax)) for n, ax in ins.items()}, dict(outs))


def _lib(op, layout, name, fresh):
    """a pre-defined kernel operator (cuBLAS / elementwise library kernel in our system)"""
    t = op["op_type"]
    ins = [x["guid"] for x in op["input_tensors"]]
    o = op["output_tensors"][0]
    uf = _UF()
    sizes = {}
    nodes = {}
    for g in ins:
        nodes[g] = []
        for i, parts in enumerate(layout[g]):
            if len(parts) == 1:
                a, s = parts[0]
            else:                                   # a composite dim: one axis for this operator (a reshape)
                a, s = fresh(), math.prod(sz for _, sz in parts)
            nodes[g].append(uf.add(a, s))
            sizes[a] = s
    od = _dims(o)
    out_nodes = []
    for i, d in enumerate(od):
        out_nodes.append(uf.add(("o", i), d))
    if t == "kn_matmul_op":
        A, B = ins
        na, nb = nodes[A], nodes[B]
        uf.union(na[-1], nb[-2])
        for j in range(len(od) - 2):
            uf.union(na[j], nb[j])
            uf.union(na[j], out_nodes[j])
        uf.union(na[-2], out_nodes[-2])
        uf.union(nb[-1], out_nodes[-1])
    elif t in ELEM2:
        A, B = ins
        for j in range(1, len(od) + 1):
            for g in (A, B):
                if j <= len(nodes[g]) and uf.size[nodes[g][-j]] == od[-j] and od[-j] > 1:
                    uf.union(out_nodes[-j], nodes[g][-j])
    elif t in UNARY:
        for j in range(len(od)):
            uf.union(out_nodes[j], nodes[ins[0]][j])
    elif t.startswith("kn_reduction_"):
        dim = int(t.split("_")[2])
        for j in range(len(od)):
            if j != dim:
                uf.union(out_nodes[j], nodes[ins[0]][j])
    else:
        raise ImportError_(t)
    nm = {}

    def ax(k):
        r = uf.find(k)
        if r not in nm:
            nm[r] = r if isinstance(r, str) else fresh()
        return nm[r]
    ex = {g: Tensor(_bname(g), tuple(ax(k) for k in nodes[g] if uf.size[uf.find(k)] > 1)) for g in ins}
    if t == "kn_matmul_op":
        A, B = ins
        e = rsum(ax(nodes[A][-1]), ex[A] * ex[B])
    elif t in ELEM2:
        e = _expr_binary(ELEM2[t], ex[ins[0]], ex[ins[1]])
    elif t in UNARY:
        last = nodes[ins[0]][-1]
        e = _expr_unary(UNARY[t], ex[ins[0]], ax(last), uf.size[uf.find(last)])
    else:
        dim = int(t.split("_")[2])
        e = rsum(ax(nodes[ins[0]][dim]), ex[ins[0]])
    out_axes = [ax(k) for k in out_nodes]
    layout[o["guid"]] = [[(a, d)] for a, d in zip(out_axes, od)]
    axes_sizes = {}
    for g in ins:
        for k in nodes[g]:
            axes_sizes[ax(k)] = uf.size[uf.find(k)]
    for a, d in zip(out_axes, od):
        axes_sizes[a] = d
    kin = {_bname(g): [a for a in ex[g].axes] for g in ins}
    kg = _kg(name, axes_sizes, kin, {_bname(o["guid"]): e})
    return Kern("lib", name, {g: _bname(g) for g in ins}, {o["guid"]: _bname(o["guid"])}, kg=kg, op=op,
                dims={o["guid"]: [[a] for a in out_axes]})


# ----------------------------------------------------------------------------------------------- graph-defined kernels
def _split_front(parts, n, idx_node, uf, fresh):
    """partition a dim (its parts [(node, size)]) into n contiguous chunks: the chunk index is the outer factor n.
    Returns the remaining parts; the index is joined with idx_node"""
    if not parts:
        raise ImportError_("partition of an empty dim")
    (k0, s0), rest = parts[0], list(parts[1:])
    if s0 == n:
        uf.union(idx_node, k0)
        return rest
    if s0 % n == 0:
        # the outer part splits into (index, s0 / n): a reshape of that part (recorded for the boundary tensor)
        inner = uf.add(fresh("p"), s0 // n)
        return [(inner, s0 // n)] + rest, (k0, idx_node, inner)
    raise ImportError_(f"partition {n} of a part of size {s0}")


def _custom(op, layout, name, fresh):
    bg = op["bgraph"]
    G = [(gd, int(bg["grid_dim"][gd])) for gd in ("x", "y", "z")]
    F = int(bg["forloop_range"])
    ops = bg["operators"]
    uf = _UF()
    idx = {gd: uf.add(fresh("g" + gd), gn) for gd, gn in G if gn > 1}
    if F > 1:
        idx["f"] = uf.add(fresh("gf"), F)
    role = {}                       # index node -> ("grid", gd) | ("loop",)
    for gd, k in idx.items():
        role[k] = ("loop",) if gd == "f" else ("grid", gd)
    bdims = {}                      # block tensor guid -> [[inner node, ...] per dim]
    tin = {}                        # block tensor guid -> (dtensor guid, [[node, ...] per dtensor dim: all parts])
    splits = {}                     # layout part name -> (index node, inner node): a part partitioned unevenly
    # ---- pass 1: dims and their joins
    for b in ops:
        t = b["op_type"]
        if t == "tb_input_op":
            dt = b["dtensor"]
            g = dt["guid"]
            if g not in layout:
                raise ImportError_(f"input dtensor {g} not produced before")
            imap = b["input_map"]
            fl = int(b.get("forloop_dim", -1))
            inner, full = [], []
            for i, parts in enumerate(layout[g]):
                ps = [(uf.add(a, sz), sz) for a, sz in parts]
                allp = []
                parting = [(idx[gd], gn) for gd, gn in G if gn > 1 and int(imap[gd]) == i]
                if F > 1 and fl == i:
                    parting.append((idx["f"], F))
                for node, n in parting:                       # grid x, y, z, then the loop: each splits the front
                    r = _split_front(ps, n, node, uf, fresh)
                    if isinstance(r, tuple):
                        ps, (k0, ki, kn) = r
                        splits[k0] = (ki, kn)
                    else:
                        ps = r
                    allp.append(node)
                full.append(allp + [k for k, _ in ps])
                inner.append([k for k, _ in ps])
            bdims[b["output_tensors"][0]["guid"]] = inner
            tin[b["output_tensors"][0]["guid"]] = (g, full)
        elif t == "tb_output_op":
            pass
        else:
            ins = [x["guid"] for x in b["input_tensors"]]
            outs = [x["guid"] for x in b["output_tensors"]]
            bdims[outs[0]] = _join_op(uf, t, [bdims[i] for i in ins], b, fresh)
    # ---- names
    nm = {}

    def ax(k):
        r = uf.find(k)
        if r not in nm:
            nm[r] = r if isinstance(r, str) else fresh()
        return nm[r]

    def size(k):
        return uf.size[uf.find(k)]

    def leaves(nodes):
        return [l for k in nodes for l in uf.leaves(k)]

    def tensor_axes(nodes):
        return tuple(ax(k) for k in leaves(nodes) if size(k) > 1)
    # ---- pass 2: expressions over all axes (block indices included)
    ex = {}
    outs, out_lay = {}, {}
    fnode = idx.get("f")

    def accum(x, n_extra=1):
        """the for-loop accumulation: sum over the loop index (x times F when x does not vary with it)"""
        if fnode is None or size(fnode) <= 1:
            return x
        f = ax(fnode)
        return rsum(f, x) if f in axes_of(x) else x * Const(float(F))
    for b in ops:
        t = b["op_type"]
        if t == "tb_input_op":
            bt = b["output_tensors"][0]["guid"]
            g, full = tin[bt]
            ex[bt] = Tensor(_bname(g), tensor_axes([k for d in full for k in d]))
        elif t == "tb_output_op":
            src = b["input_tensors"][0]["guid"]
            e = ex[src]
            omap = b["output_map"]
            dims = [list(d) for d in bdims[src]]
            pre = [[] for _ in dims]
            for gd, gn in G:
                if gn <= 1:
                    continue
                j = int(omap[gd])
                a = ax(idx[gd])
                if j >= 0:
                    pre[j].append(idx[gd])
                elif a in axes_of(e):
                    e = rsum(a, e)                         # the blocks' results summed (split over this index)
                else:
                    e = e * Const(float(gn))
            dt = b["dtensor"]
            g = dt["guid"]
            ddims = _dims(dt)
            lay = []
            for i in range(len(dims)):
                parts = [(ax(k), size(k)) for k in leaves(pre[i] + dims[i])]
                if math.prod(sz for _, sz in parts) != ddims[i]:
                    raise ImportError_(f"output dim {i}: parts {parts} vs {ddims[i]}")
                lay.append(parts)
            layout[g] = lay
            outs[_bname(g)] = e
            out_lay[g] = lay
        elif ACCUM.get(t) == "redtox":
            i0 = b["input_tensors"][0]["guid"]
            o = b["output_tensors"][0]["guid"]
            v = ex[i0]
            for k in leaves(b["_redtox_drop"]):
                if size(k) > 1:
                    v = rsum(ax(k), v)
            ex[o] = accum(v)
        else:
            ins = [x["guid"] for x in b["input_tensors"]]
            o = b["output_tensors"][0]["guid"]
            ex[o] = _expr_op(t, [ex[i] for i in ins], [[leaves(d) for d in bdims[i]] for i in ins], bdims[o], ax, size, accum, F)
    # ---- boundary tensors: every part of every dim, a part partitioned unevenly as (index, inner)
    axes_sizes = {}
    for k in list(uf.p):
        if size(k) > 1 and uf.find(k) not in uf.sub:
            axes_sizes[ax(k)] = size(k)
    kin = {}
    for bt, (g, full) in tin.items():
        axes = []
        for d in full:
            for k in leaves(d):
                if size(k) > 1:
                    axes.append(ax(k))
        kin[_bname(g)] = axes
    roles = {}
    for k, r in role.items():
        roles[ax(k)] = r
    olays = [[[a for a, sz in parts if sz > 1] for parts in lay] for lay in out_lay.values()]
    kg, grid, serial, split, merges = _normalize(name, axes_sizes, kin, outs, roles, F, olays)
    for g, lay in out_lay.items():
        layout[g] = [_merge_parts(parts, merges) for parts in lay]
    return Kern("custom", name, {g: _bname(g) for g, _ in tin.values()}, {g: _bname(g) for g in out_lay}, kg=kg,
                grid=tuple(grid), serial=tuple(serial), split=split, op=op, dims={})


def _merge_parts(parts, merges):
    """a dim's parts [(axis, size)] after the normalization's merges (adjacent (a, b) -> (a+b))"""
    parts = [(a, sz) for a, sz in parts if sz > 1] or [(parts[0][0], 1)] if parts else []
    for a, b, ab in merges:
        for i in range(len(parts) - 1):
            if parts[i][0] == a and parts[i + 1][0] == b:
                parts = parts[:i] + [(ab, parts[i][1] * parts[i + 1][1])] + parts[i + 2:]
                break
    return parts


def _join_op(uf, t, ins, b, fresh):
    """pass 1 of one block operator: join dims (lists of inner part nodes), return the output's dims"""
    od = _dims(b["output_tensors"][0])

    def tot(d):
        return math.prod(uf.size[uf.find(x)] for x in d)

    def join(d1, d2):
        uf.join_lists(d1, d2)
    if t == "tb_matmul_op":
        A, B = ins
        join(A[-1], B[-2])
        for j in range(len(A) - 2):
            join(A[j], B[j])
        return [list(x) for x in A[:-2]] + [list(A[-2]), list(B[-1])]
    if t in ELEM2:
        A, B = ins
        out = []
        for j in range(1, len(od) + 1):
            cand = [X[-j] for X in (A, B) if j <= len(X)]
            big = [c for c in cand if tot(c) > 1]
            if len(big) == 2:
                join(big[0], big[1])
            out.insert(0, list(big[0]) if big else list(cand[0]))
        return out
    if t in UNARY:
        return [list(x) for x in ins[0]]
    if t in ACCUM:
        kind = ACCUM[t]
        X = ins[0]
        if kind == "nored":
            return [list(x) for x in X]
        if kind in ("sum", "mean", "rms"):
            k = uf.add(("one", id(b)), 1)
            return [list(x) for x in X[:-1]] + [[k]]
        if kind == "redtox":
            # out[j] = sum_i in[i * out + j]: the last dim's outer factor r (= in / out) is summed
            last = [l for k in X[-1] for l in uf.leaves(k) if uf.size[uf.find(l)] > 1]
            r = tot(last) // od[-1]
            drop = []
            while last and math.prod(uf.size[uf.find(x)] for x in drop) < r:
                k = last.pop(0)
                have = math.prod(uf.size[uf.find(x)] for x in drop)
                sk = uf.size[uf.find(k)]
                if have * sk > r:
                    need = r // have
                    if r % have or sk % need:
                        raise ImportError_("redtox does not split at a part boundary")
                    hi, lo = uf.split(k, [need, sk // need])
                    drop.append(hi)
                    last.insert(0, lo)
                else:
                    drop.append(k)
            if math.prod(uf.size[uf.find(x)] for x in drop) != r or tot(last) != od[-1]:
                raise ImportError_("redtox does not split at a part boundary")
            b["_redtox_drop"] = drop
            return [list(x) for x in X[:-1]] + [last]
    raise ImportError_(f"block operator {t}")


def _expr_op(t, xs, ins, out, ax, size, accum, F):
    if t == "tb_matmul_op":
        A, B = ins
        e = xs[0] * xs[1]
        for k in A[-1]:
            if size(k) > 1:
                e = rsum(ax(k), e)
        return e
    if t in ELEM2:
        return _expr_binary(ELEM2[t], xs[0], xs[1])
    if t in UNARY:
        last = [k for k in ins[0][-1] if size(k) > 1]
        x = xs[0]
        if UNARY[t] == "rms_norm":
            sq = x * x
            n = 1
            for k in last:
                sq = rsum(ax(k), sq)
                n *= size(k)
            return x * rsqrt(sq * Const(1.0 / n))
        return _expr_unary(UNARY[t], x, None, None)
    kind = ACCUM[t]
    x = xs[0]
    if kind == "nored":
        return accum(x)
    last = [k for k in ins[0][-1] if size(k) > 1]
    if kind == "redtox":
        raise ImportError_("redtox needs its drop list")
    n = math.prod(size(k) for k in last) * (F if F > 1 else 1)
    v = x * x if kind == "rms" else x
    for k in last:
        v = rsum(ax(k), v)
    v = accum(v)
    if kind == "sum":
        return v
    if kind == "mean":
        return v * Const(1.0 / n)
    return sqrt(v * Const(1.0 / n))


# ----------------------------------------------------------------------------------------------- normalization
def _normalize(name, sizes, kin, outs, roles, F, olays=()):
    """merge axis pairs (outer a, inner b) that are adjacent in every tensor holding either and are reduced together
    (or never): block index + inner part -> one tiled axis.  Roles: a grid index -> grid tile |b|; the loop index ->
    serial tile |b|; grid index + (loop index + inner) -> grid tile |b| with the serial tile of b (a split when the
    axis is reduced).  Returns (KernelGraph, grid, serial, split)."""
    from autokernel.kernel.expr import Reduce, rebuild, walk
    sizes = dict(sizes)
    desc = {}                                       # axis -> (grid tile | None, serial tile | None)
    for a in sizes:
        r = roles.get(a)
        if r is None:
            desc[a] = (None, None)
        elif r[0] == "grid":
            desc[a] = (1, None)
        else:
            desc[a] = (None, 1)
    tens = dict(kin)
    outs = dict(outs)

    def out_axes(e):
        return [a for a in sorted(axes_of(e))]

    def seqs():
        """axis sequences of every tensor (inputs; outputs keep their own order from the layouts: by axes_of)"""
        out = [list(v) for v in tens.values()]
        for e in outs.values():
            for n in walk([e]):
                if isinstance(n, Tensor):
                    out.append(list(n.axes))
        return out

    def reduce_pairs(a, b):
        """every Reduce over a directly encloses a Reduce over b or vice versa; False if one is reduced alone"""
        ra, rb, paired = 0, 0, 0
        for e in outs.values():
            for n in walk([e]):
                if isinstance(n, Reduce):
                    if n.axis == a:
                        ra += 1
                        if isinstance(n.x, Reduce) and n.x.axis == b and n.x.op == n.op:
                            paired += 1
                    elif n.axis == b:
                        rb += 1
                        if isinstance(n.x, Reduce) and n.x.axis == a and n.x.op == n.op:
                            paired += 1
        return ra == rb == paired

    def mergeable(a, b):
        ga, sa = desc[a]
        gb, sb = desc[b]
        if gb is not None:
            return None                                  # the inner one is a grid index: keep
        if ga is not None and sa is None:
            return (sizes[b], sb)                       # grid index + (whole | serial)
        if ga is None and sa is not None and sb is None:
            return (None, sizes[b])                     # loop index + whole
        if ga is None and sa is None and sb is None:
            return (None, None)                         # two whole parts
        return None

    merges = []
    olays = [list(map(list, lay)) for lay in olays]
    changed = True
    while changed:
        changed = False
        ss = seqs()
        pairs = []
        for sq in ss:
            for x, y in zip(sq, sq[1:]):
                if (x, y) not in pairs:
                    pairs.append((x, y))
        # innermost first: pairs whose b is not followed by a mergeable axis are tried first
        for a, b in pairs:
            ok = all((a in sq) == (b in sq) and (a not in sq or sq.index(b) == sq.index(a) + 1) for sq in ss)
            # an output's dims stay dims: a merged pair lies inside one dim of every output layout holding it
            ok = ok and all((a in d) == (b in d) for lay in olays for d in lay)
            ok = ok and all(not (a in d) or d.index(b) == d.index(a) + 1 for lay in olays for d in lay)
            if not ok or not reduce_pairs(a, b):
                continue
            d = mergeable(a, b)
            if d is None:
                continue
            ab = a + b
            sizes[ab] = sizes[a] * sizes[b]
            desc[ab] = d
            merges.append((a, b, ab))
            olays = [[(d_[:d_.index(a)] + [ab] + d_[d_.index(a) + 2:]) if a in d_ else d_ for d_ in lay] for lay in olays]
            for n_, ax_ in list(tens.items()):
                i = ax_.index(a) if a in ax_ else -1
                if i >= 0:
                    tens[n_] = ax_[:i] + [ab] + ax_[i + 2:]
            outs = {n_: _merge_expr(e, a, b, ab) for n_, e in outs.items()}
            changed = True
            break
    used = set()
    for v in tens.values():
        used |= set(v)
    for e in outs.values():
        used |= set(axes_of(e))
        for n in walk([e]):
            if isinstance(n, Reduce):
                used.add(n.axis)
    order = []
    for v in tens.values():
        for a in v:
            if a not in order:
                order.append(a)
    for a in sorted(used):
        if a not in order:
            order.append(a)
    kg = KernelGraph(name, {a: sizes[a] for a in order}, order, {n_: BoundaryTensor(n_, tuple(v)) for n_, v in tens.items()}, outs)
    grid, serial, split = [], [], None
    reduced = {n.axis for e in outs.values() for n in walk([e]) if isinstance(n, Reduce)}
    for a in order:
        g, s_ = desc.get(a, (None, None))
        if g is not None:
            grid.append((a, g))
            if a in reduced:
                split = (a, sizes[a] // g)
        if s_ is not None:
            serial.append((a, s_))
    return kg, grid, serial, split, merges


def _merge_expr(e, a, b, ab):
    from autokernel.kernel.expr import Reduce, rebuild, walk
    memo = {}
    for n in walk([e]):
        kids = [memo[c.id] for c in _children(n)]
        if isinstance(n, Tensor):
            ax_ = list(n.axes)
            if a in ax_:
                i = ax_.index(a)
                ax_ = ax_[:i] + [ab] + ax_[i + 2:]
            memo[n.id] = Tensor(n.name, tuple(ax_))
        elif isinstance(n, Reduce) and n.axis in (a, b) and isinstance(n.x, Reduce) and n.x.axis in (a, b):
            memo[n.id] = Reduce(n.op, ab, memo[n.x.x.id])
        elif isinstance(n, Reduce) and n.axis in (a, b):
            memo[n.id] = kids[0]                         # the inner Reduce of a merged pair (rebuilt by its parent)
        elif kids:
            memo[n.id] = rebuild(n, kids)
        else:
            memo[n.id] = n
    return memo[e.id]


def _children(n):
    from autokernel.kernel.expr import children
    return children(n)


# ----------------------------------------------------------------------------------------------- numeric checks
def run_numpy(imp: MuImport, inputs: dict, dtype=np.float64):
    """execute the imported kernels in order on numpy inputs (dtensor guid -> array of the µGraph's dims); returns
    every dtensor (guid -> array of its µGraph dims).  A kernel's boundary tensor lists its axes in the dtensor's dim
    order (a composite dim as its parts, size-1 dims dropped): a reshape, no transpose."""
    vals = {g: np.asarray(x, dtype=dtype) for g, x in inputs.items()}
    for k in imp.kernels:
        env = {}
        for g, n in k.ins.items():
            bt = k.kg.inputs[n]
            env[n] = vals[g].reshape([k.kg.axes[a] for a in bt.axes])
        for g, n in k.outs.items():
            names = [a for ps in imp.layout[g] for a, sz in ps if sz > 1]
            arr, arr_axes = evaluate_einsum(k.kg.outputs[n], env, k.kg.axes, dtype)
            y = _transpose_to(arr, arr_axes, names)
            vals[g] = y.reshape([math.prod(sz for _, sz in ps) for ps in imp.layout[g]])
    return vals


def _transpose_to(x, have, want):
    have, want = list(have), list(want)
    if sorted(have) != sorted(want):
        raise ImportError_(f"axes {have} vs {want}")
    return np.transpose(x, [have.index(a) for a in want]) if have else x


def evaluate_einsum(e, env, sizes, dtype=np.float64):
    """(array, axes) of expression e; a sum of a product is one einsum (no broadcast product is materialized)"""
    from autokernel.kernel.expr import Binary, Reduce
    memo = {}
    letters = {}

    def L(a):
        if a not in letters:
            letters[a] = chr(ord("a") + len(letters)) if len(letters) < 26 else chr(ord("A") + len(letters) - 26)
        return letters[a]

    def align(v, axes, to):
        arr = v
        for a in to:
            if a not in axes:
                arr = arr[..., None]
                axes = axes + (a,)
        return np.transpose(arr, [axes.index(a) for a in to])

    def rec(x):
        if x.id in memo:
            return memo[x.id]
        if isinstance(x, Tensor):
            r = (np.asarray(env[x.name], dtype=dtype), tuple(x.axes))
        elif isinstance(x, Const):
            r = (np.asarray(x.value, dtype=dtype), ())
        elif isinstance(x, Binary):
            (a, aa), (b, ba) = rec(x.a), rec(x.b)
            u = aa + tuple(t for t in ba if t not in aa)
            a2, b2 = align(a, aa, u) if aa else a, align(b, ba, u) if ba else b
            with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
                v = {"add": np.add, "sub": np.subtract, "mul": np.multiply, "div": np.divide}[x.op](a2, b2)
            r = (v, u)
        elif isinstance(x, Unary):
            a, aa = rec(x.x)
            from autokernel.kernel.refeval import _unary
            with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
                r = (_unary(x.fn, a), aa)
        elif isinstance(x, Reduce):
            if x.op == "sum" and isinstance(x.x, Binary) and x.x.op == "mul":
                (a, aa), (b, ba) = rec(x.x.a), rec(x.x.b)
                u = aa + tuple(t for t in ba if t not in aa)
                if x.axis not in u:
                    v, ax_ = rec(x.x)
                    r = (v * sizes[x.axis], ax_)
                else:
                    out = tuple(t for t in u if t != x.axis)
                    spec = "".join(L(t) for t in aa) + "," + "".join(L(t) for t in ba) + "->" + "".join(L(t) for t in out)
                    r = (np.einsum(spec, a, b, optimize=True), out)
            else:
                a, aa = rec(x.x)
                if x.axis not in aa:
                    r = (a * sizes[x.axis] if x.op == "sum" else a, aa)
                else:
                    d = aa.index(x.axis)
                    v = a.sum(axis=d) if x.op == "sum" else a.max(axis=d)
                    r = (v, aa[:d] + aa[d + 1:])
        else:
            raise TypeError(x)
        memo[x.id] = r
        return r
    return rec(e)


# ----------------------------------------------------------------------------------------------- python µGraphs
class _Rec:
    """a stand-in for the `mirage` module: records a µGraph built with mirage's Python API (new_kernel_graph,
    new_threadblock_graph, customized, ...) as the checkpoint JSON operator list import_mugraph reads"""

    float16 = bfloat16 = float32 = "f16"

    def __init__(self):
        self.guid = 10_000_000

    def _t(self, dims):
        self.guid += 1
        return dict(guid=self.guid, dim=list(dims) + [0] * (4 - len(dims)), num_dims=len(dims))

    def new_kernel_graph(self):
        return _RecKG(self)

    def new_threadblock_graph(self, grid_dim, block_dim, forloop_range, reduction_dimx):
        return _RecTB(self, grid_dim, forloop_range, reduction_dimx)


class _RecKG:
    def __init__(self, rec):
        self.rec, self.ops, self.outs = rec, [], []

    def new_input(self, dims, dtype=None, strides=None):
        t = self.rec._t(dims)
        self.ops.append(dict(op_type="kn_input_op", input_tensors=[], output_tensors=[t]))
        return t

    def _kn(self, kind, ins, dims):
        t = self.rec._t(dims)
        self.ops.append(dict(op_type=kind, input_tensors=list(ins), output_tensors=[t]))
        return t

    def matmul(self, a, b):
        da, db = a["dim"][:a["num_dims"]], b["dim"][:b["num_dims"]]
        return self._kn("kn_matmul_op", [a, b], da[:-1] + [db[-1]])

    def exp(self, a):
        return self._kn("kn_exp_op", [a], a["dim"][:a["num_dims"]])

    def silu(self, a):
        return self._kn("kn_silu_op", [a], a["dim"][:a["num_dims"]])

    def rms_norm(self, a, normalized_shape=None):
        return self._kn("kn_rms_norm_op", [a], a["dim"][:a["num_dims"]])

    def _bin(self, kind, a, b):
        da, db = a["dim"][:a["num_dims"]], b["dim"][:b["num_dims"]]
        return self._kn(kind, [a, b], [max(x, y) for x, y in zip(da, db)])

    def add(self, a, b):
        return self._bin("kn_add_op", a, b)

    def mul(self, a, b):
        return self._bin("kn_mul_op", a, b)

    def div(self, a, b):
        return self._bin("kn_div_op", a, b)

    def reduction(self, a, dim):
        d = a["dim"][:a["num_dims"]]
        d = d[:dim] + [1] + d[dim + 1:]
        return self._kn(f"kn_reduction_{dim}_op", [a], d)

    def customized(self, ins, tb):
        outs = []
        for o in tb.outputs:
            o["dtensor"] = self.rec._t(o["_ddims"])
            outs.append(o["dtensor"])
        ops = tb.ops
        self.ops.append(dict(op_type="kn_customized_op", input_tensors=list(ins), output_tensors=outs,
                             bgraph=dict(grid_dim=dict(x=tb.grid[0], y=tb.grid[1], z=tb.grid[2]), forloop_range=tb.F,
                                         reduction_dimx=tb.rdx, operators=ops)))
        return outs

    def mark_output(self, t):
        self.ops.append(dict(op_type="kn_output_op", input_tensors=[t], output_tensors=[]))


class _RecTB:
    def __init__(self, rec, grid, F, rdx):
        self.rec, self.grid, self.F, self.rdx = rec, tuple(grid) + (1,) * (3 - len(grid)), int(F), int(rdx)
        self.ops, self.outputs = [], []

    def _op(self, kind, ins, dims, **kw):
        t = self.rec._t(dims)
        self.ops.append(dict(op_type=kind, input_tensors=list(ins), output_tensors=[t], **kw))
        return t

    def new_input(self, dtensor, input_map, forloop_dim):
        d = list(dtensor["dim"][:dtensor["num_dims"]])
        for g, i in zip(self.grid, input_map):
            if i >= 0:
                d[i] //= g
        if forloop_dim >= 0:
            d[forloop_dim] //= self.F
        return self._op("tb_input_op", [], d, dtensor=dtensor, input_map=dict(zip("xyz", input_map)), forloop_dim=forloop_dim)

    def matmul(self, a, b):
        da, db = a["dim"][:a["num_dims"]], b["dim"][:b["num_dims"]]
        return self._op("tb_matmul_op", [a, b], da[:-1] + [db[-1]])

    def _un(self, kind, a):
        return self._op(kind, [a], a["dim"][:a["num_dims"]])

    def exp(self, a):
        return self._un("tb_exp_op", a)

    def silu(self, a):
        return self._un("tb_silu_op", a)

    def rms_norm(self, a):
        return self._un("tb_rms_norm_op", a)

    def _bin(self, kind, a, b):
        da, db = a["dim"][:a["num_dims"]], b["dim"][:b["num_dims"]]
        return self._op(kind, [a, b], [max(x, y) for x, y in zip(da, db)])

    def add(self, a, b):
        return self._bin("tb_add_op", a, b)

    def mul(self, a, b):
        return self._bin("tb_mul_op", a, b)

    def div(self, a, b):
        return self._bin("tb_div_op", a, b)

    def forloop_accum(self, a, kind=None):
        d = list(a["dim"][:a["num_dims"]])
        if kind is None:
            return self._op("tb_accum_nored_op", [a], d)
        if kind in ("sum", "rms", "mean"):
            return self._op(f"tb_accum_red_ld_{kind}_op", [a], d[:-1] + [1])
        if kind == "sum_todimx":
            return self._op("tb_accum_redtox_ld_sum_op", [a], d[:-1] + [self.rdx])
        raise ImportError_(f"forloop_accum {kind}")

    def new_output(self, stensor, output_map):
        d = list(stensor["dim"][:stensor["num_dims"]])
        for g, i in zip(self.grid, output_map):
            if i >= 0:
                d[i] *= g
        op = dict(op_type="tb_output_op", input_tensors=[stensor], output_tensors=[], output_map=dict(zip("xyz", output_map)),
                  _ddims=d)
        self.ops.append(op)
        self.outputs.append(op)


def record_python(path):
    """the µGraph a mirage Python program builds in its __main__ block (from `graph = mi.new_kernel_graph()` to its
    `graph.mark_output(...)`), recorded without mirage or a GPU"""
    import textwrap
    src = open(path).read().splitlines()
    a = next(i for i, ln in enumerate(src) if "mi.new_kernel_graph()" in ln)
    b = next((i for i in range(a, len(src)) if "mark_output" in src[i]), None)
    if b is None:                                      # no mark_output: up to the inputs / code generation
        b = next(i for i in range(a, len(src)) if "input_tensors" in src[i] or "generate_cuda_program" in src[i]) - 1
    code = textwrap.dedent("\n".join(src[a:b + 1]))
    rec = _Rec()
    env = {"mi": rec}
    exec(compile(code, path, "exec"), env)              # noqa: S102 -- a µGraph-building snippet of a mirage demo
    g = env["graph"]
    if not any(op["op_type"] == "kn_output_op" for op in g.ops):
        g.mark_output(g.ops[-1]["output_tensors"][0])  # the last operator's (first) output
    return g.ops


# ----------------------------------------------------------------------------------------------- variants
def as_variant(imp: MuImport, roots: dict, inputs: list, store=None, allow_unstable=False):
    """an imported single-kernel µGraph as a variant of a window's roots: the kernel's axes mapped onto
    the window's through the inputs (inputs: the window's input Tensor names in the µGraph's input order; each input's
    boundary axes, size-1 dims dropped, zip with the window tensor's axes), its output renamed to the window's root,
    then verified like a rule rewrite (refeval.equivalent: fp64 on normal and stress inputs, fp32 stability).
    Returns (Variant, gpu tiling over the window's axes) or None (multi-kernel / library parts / no axis map / not
    equivalent).  Unstable forms (e.g. attention without the max shift) enter the store only with allow_unstable."""
    from autokernel.kernel.expr import Reduce, Tensor as T, rebuild, walk
    from autokernel.kernel.refeval import equivalent, input_tensors, small_sizes
    from autokernel.kernel.rewrite import Variant, roots_key
    ks = [k for k in imp.kernels if k.kind == "custom"]
    if len(ks) != 1 or len(imp.kernels) != 1 or len(roots) != 1:
        return None
    k = ks[0]
    win_in = input_tensors(roots)
    amap = {}
    for (g, _), name in zip(imp.inputs, inputs):
        bt = k.kg.inputs.get(k.ins.get(g))
        if bt is None or name not in win_in or len(bt.axes) != len(win_in[name]):
            return None
        for a, b in zip(bt.axes, win_in[name]):
            if amap.setdefault(a, b) != b:
                return None
    (out_name, expr), = k.kg.outputs.items()
    tname = {k.ins[g]: name for (g, _), name in zip(imp.inputs, inputs)}
    memo = {}
    for n in walk([expr]):
        kids = [memo[c.id] for c in _children(n)]
        if isinstance(n, T):
            if n.name not in tname or any(a not in amap for a in n.axes):
                return None
            memo[n.id] = T(tname[n.name], tuple(amap[a] for a in n.axes))
        elif isinstance(n, Reduce):
            if n.axis not in amap:
                return None
            memo[n.id] = Reduce(n.op, amap[n.axis], kids[0])
        else:
            memo[n.id] = rebuild(n, kids) if kids else n
    (rname, root), = roots.items()
    new = {rname: memo[expr.id]}
    from autokernel.kernel.expr import axes_of
    if set(axes_of(new[rname])) != set(axes_of(root)):
        return None
    axes = sorted(set(a for ax in win_in.values() for a in ax) | set(axes_of(root)))
    sizes = small_sizes(axes)
    ok64, ok32, worst = equivalent(roots, new, win_in, sizes, axes)
    if not ok64:
        return None
    v = Variant(new, roots_key(new), ("mirage",), ok32, ok64, ok32, worst)
    if store is not None and (ok32 or allow_unstable):
        store.put(roots, [v])
    tiling = (tuple((amap.get(a, a), t) for a, t in k.grid), tuple((amap.get(a, a), t) for a, t in k.serial))
    return v, tiling
