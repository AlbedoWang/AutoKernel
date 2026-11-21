"""Execution of block-level transfers on one- and two-dimensional meshes.

Process groups: one per non-empty subset of mesh dims (WORLD for all dims), created once per mesh on every rank in the
same order.  Regions (mesh/regions.py) are moved with take / put over contiguous runs (copies only: capturable).  A
transfer runs as a library collective over its subgroup when its pattern is one (all-gather, reduce-scatter,
sum/max all-reduce), otherwise as one all_to_all_single over the subgroup with the derived moves as split pieces.
Partial sources merge at the receiver using their sum, max or coupled log-sum-exp contract.
"""
from __future__ import annotations

import itertools

import torch
import torch.distributed as dist

from autokernel.mesh.ir import Graph, Layout
from autokernel.mesh.partial import coupled_stat, stat_dims
from autokernel.mesh.regions import full, intersect, owned, ranges_of

_PG = {}


def groups(mesh, rank):
    """{dims tuple: ProcessGroup} for every non-empty subset of mesh dims"""
    key = mesh.dims
    if key not in _PG:
        out = {}
        names = mesh.names
        for k in range(1, len(names) + 1):
            for D in itertools.combinations(names, k):
                if len(D) == len(names):
                    out[D] = dist.group.WORLD
                    continue
                for grp in mesh.groups(D):                 # every rank creates every group, in the same order
                    pg = dist.new_group(list(grp))
                    if rank in grp:
                        out[D] = pg
        _PG[key] = out
    return _PG[key]


# ----------------------------------------------------------------------------------------------- region copies
def _runs(tile_ranges, sub_ranges):
    """[(offset in the tile, length, offset in the sub-region)] of a sub-region's intervals inside a tile's"""
    out, sub_off = [], 0
    for lo, hi in sub_ranges:
        t_off = 0
        for a, b in tile_ranges:
            if a <= lo and hi <= b:
                out.append((t_off + lo - a, hi - lo, sub_off))
                break
            t_off += b - a
        else:
            raise ValueError(f"{(lo, hi)} not inside {tile_ranges}")
        sub_off += hi - lo
    return out


class RegionCopy:
    """copies between a tensor holding region `tile` (dims = the tensor's axes) and a dense tensor of `sub`"""

    def __init__(self, tile, sub):
        self.shape = tuple(sum(hi - lo for lo, hi in r) for _, r in sub)
        self.runs = [_runs(ranges_of(tile, ax), r) for ax, r in sub]
        self.identity = all(len(rs) == 1 and rs[0][0] == 0 and rs[0][2] == 0 for rs in self.runs) and \
            tuple(sum(hi - lo for lo, hi in r) for _, r in tile) == self.shape

    def take(self, x, out=None):
        """Read `sub` from x into out, or return a view when the runs allow and no destination is given."""
        if self.identity and out is None:
            return x
        if out is None and all(len(rs) == 1 for rs in self.runs):
            v = x
            for d, rs in enumerate(self.runs):
                v = v.narrow(d, rs[0][0], rs[0][1])
            return v
        if out is None:
            out = torch.empty(self.shape, dtype=x.dtype, device=x.device)
        for combo in itertools.product(*self.runs):
            o, v = out, x
            for d, (t_off, ln, s_off) in enumerate(combo):
                o, v = o.narrow(d, s_off, ln), v.narrow(d, t_off, ln)
            o.copy_(v)
        return out

    def put(self, x, val, add=False):
        """write (add: accumulate; add="lse": log-sum-exp fold) the dense `val` of `sub` into x (which holds `tile`)"""
        for combo in itertools.product(*self.runs):
            d_, v = x, val
            for d, (t_off, ln, s_off) in enumerate(combo):
                d_, v = d_.narrow(d, t_off, ln), v.narrow(d, s_off, ln)
            if add == "lse":
                lse_fold_(d_, v)
            elif add == "max":
                torch.maximum(d_, v, out=d_)
            elif add:
                d_.add_(v)
            else:
                d_.copy_(v)


def lse_fold_(dst, v):
    """dst <- log(exp(dst) + exp(v)) in place, stable (max shift; -inf on both sides stays -inf)"""
    a, b = dst.float(), v.float()
    m = torch.maximum(a, b)
    mf = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
    r = mf + torch.log(torch.exp(a - mf) + torch.exp(b - mf))
    dst.copy_(torch.where(torch.isneginf(m), m, r).to(dst.dtype))


def lse_couple_(o_acc, l_acc, o, l, pos):
    """(o_acc, l_acc) <- the merge of the normalized partial (o_acc, l_acc) with (o, l) in place: weights
    exp(l_* - logsumexp); l_* hold t's dims `pos` (-inf: an empty part, weight 0)"""
    a, b = l_acc.float(), l.float()
    m = torch.maximum(a, b)
    mf = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
    ea, eb = torch.exp(a - mf), torch.exp(b - mf)
    s = ea + eb
    live = s > 0
    ss = torch.where(live, s, torch.ones_like(s))
    bs = [o_acc.shape[d] if d in pos else 1 for d in range(o_acc.dim())]
    wa, wb = (ea / ss).reshape(bs), (eb / ss).reshape(bs)
    o_acc.copy_((o_acc.float() * wa + torch.nan_to_num(o.float()) * wb).to(o_acc.dtype))
    l_acc.copy_(torch.where(live, mf + torch.log(ss), torch.full_like(ss, -float("inf"))).to(l_acc.dtype))


def couple_put(runs, pos, o_acc, l_acc, o_val, l_val):
    """lse_couple_ of the dense pieces (o_val, l_val) of a sub-region into the accumulators holding the tile; `runs`
    are t's region runs (RegionCopy.runs), L's dims take the runs at `pos`"""
    for combo in itertools.product(*runs):
        do, vo, dl, vl = o_acc, o_val, l_acc, l_val
        for d, (t_off, ln, s_off) in enumerate(combo):
            do, vo = do.narrow(d, t_off, ln), vo.narrow(d, s_off, ln)
            if d in pos:
                j = pos.index(d)
                dl, vl = dl.narrow(j, t_off, ln), vl.narrow(j, s_off, ln)
        lse_couple_(do, dl, vo, vl, pos)


def take_region(g, t, x, tile, sub):
    return RegionCopy(tile, sub).take(x)


# ----------------------------------------------------------------------------------------------- transfers
LIB = ("all_gather", "reduce_scatter", "all_reduce")


class XferExec:
    """one rank's execution of a Transfer (mesh/transfer.py) between its source and destination tiles"""

    def __init__(self, g: Graph, tr, rank: int):
        self.g, self.tr, self.rank = g, tr, rank
        mesh = g.mesh
        self.src_reg, self.dst_reg = owned(g, tr.src, rank), owned(g, tr.dst, rank)
        self.G = tr.group
        self.grp = mesh.group(rank, self.G) if self.G else (rank,)
        self.pg = groups(mesh, rank)[self.G] if self.G else None
        self.embed_off = any(mesh.coord(rank, u) != 0 for u in tr.embed)
        self.merge = bool(tr.merge_dims)
        if tr.merge and tr.merge not in ("sum", "lse", "max"):
            raise NotImplementedError(f"{tr.tensor}: unsupported transfer merge {tr.merge}")
        # an lse partial is merged at the receiver: never a library sum collective.  The statistic itself folds alone
        # (log-sum-exp); an attention output's parts are rescaled by their statistic's parts (coupled: the
        # statistic's pieces travel with the output's, run(lsrc=the statistic's partial source))
        self.lse = self.merge and tr.merge == "lse"
        self.couple = coupled_stat(g, tr.tensor) if self.lse else None
        self.lib = tr.pattern in LIB and not self.lse and all(st.kind != "S" or st.dist.kind == "block"
                                                              for lay in (tr.src, tr.dst) for _, st in lay.per_unit)
        own = intersect(self.dst_reg, self.src_reg)
        self.own = (RegionCopy(self.src_reg, own), RegionCopy(self.dst_reg, own)) if own is not None else None
        if self.lib and tr.pattern == "all_gather":
            self.parts = [RegionCopy(self.dst_reg, owned(g, tr.src, q)) for q in self.grp]
        elif self.lib and tr.pattern == "reduce_scatter":
            self.parts = [RegionCopy(self.src_reg, owned(g, tr.dst, q)) for q in self.grp]
        elif not self.lib:
            self.send = [[RegionCopy(self.src_reg, m.region) for m in tr.moves if m.src == rank and m.dst == q] for q in self.grp]
            self.recv = [[(RegionCopy(self.dst_reg, m.region), m.region) for m in tr.moves if m.dst == rank and m.src == q]
                         for q in self.grp]
            self.send_n = [sum(_numel(rc.shape) for rc in ps) for ps in self.send]
            self.recv_n = [sum(_numel(rc.shape) for rc, _ in ps) for ps in self.recv]
        if self.couple:
            L = self.couple
            self.pos = stat_dims(g, tr.tensor, L)
            keep = set(g.tensors[L].axes)
            leaves = keep | {lf for ax in keep for lf in g.leaf_axes(ax)}       # a shard names a composite's leaf
            # Disjoint source slices of a value axis (e.g. attention's d) carry the same statistic but must
            # accumulate it independently: merging one slice must not change another slice's normalization.
            self.broadcast_stat = any(st.kind == "S" and st.axis not in leaves for _, st in tr.src.per_unit)

            def rs(reg):
                return tuple((ax, r) for ax, r in reg if ax in keep)
            self.lsend = [[RegionCopy(rs(self.src_reg), rs(m.region)) for m in tr.moves if m.src == rank and m.dst == q]
                          for q in self.grp]
            self.lrecv = [[RegionCopy(rs(self.dst_reg), rs(m.region)) for m in tr.moves if m.dst == rank and m.src == q]
                          for q in self.grp]
            self.lsend_n = [sum(_numel(rc.shape) for rc in ps) for ps in self.lsend]
            self.lrecv_n = [sum(_numel(rc.shape) for rc in ps) for ps in self.lrecv]
            self.lown = RegionCopy(rs(self.src_reg), rs(own)) if own is not None else None

    def run(self, src, dst, lsrc=None):
        tr = self.tr
        if self.embed_off:
            dst.zero_()
            return
        if self.couple and self.G:
            if lsrc is None:
                raise RuntimeError(f"{tr.tensor}: coupled lse merge without {self.couple}'s partial source")
            return self._run_coupled(src, dst, lsrc)
        if tr.pattern in ("identity", "slice", "embed") or not self.G:
            dst.copy_(self.own[0].take(src).reshape(dst.shape))
            return
        if self.lib and tr.pattern == "all_reduce":
            dst.copy_(src)
            dist.all_reduce(dst, op=dist.ReduceOp.MAX if tr.merge == "max" else dist.ReduceOp.SUM, group=self.pg)
            return
        if self.lib and tr.pattern == "all_gather":
            tmp = torch.empty((len(self.grp),) + tuple(src.shape), dtype=src.dtype, device=src.device)
            dist.all_gather_into_tensor(tmp, src.contiguous(), group=self.pg)
            for j, rc in enumerate(self.parts):
                rc.put(dst, tmp[j])
            return
        if self.lib and tr.pattern == "reduce_scatter":
            chunks = torch.stack([rc.take(src).contiguous() for rc in self.parts]).contiguous()
            dist.reduce_scatter_tensor(dst, chunks, op=dist.ReduceOp.MAX if tr.merge == "max" else dist.ReduceOp.SUM, group=self.pg)
            return
        # generic: pieces over the subgroup
        sbuf = torch.cat([rc.take(src).reshape(-1) for ps in self.send for rc in ps]) if sum(self.send_n) else \
            torch.empty(0, dtype=src.dtype, device=src.device)
        rbuf = torch.empty(sum(self.recv_n), dtype=src.dtype, device=src.device)
        dist.all_to_all_single(rbuf, sbuf.contiguous(), self.recv_n, self.send_n, group=self.pg)
        mode = tr.merge if self.merge else False
        if self.merge:
            if tr.merge in ("lse", "max"):
                dst.fill_(-float("inf") if dst.is_floating_point() else torch.iinfo(dst.dtype).min)
            else:
                dst.zero_()
            if self.own is not None:
                self.own[1].put(dst, self.own[0].take(src), add=mode)
        elif self.own is not None:
            self.own[1].put(dst, self.own[0].take(src))
        off = 0
        for ps in self.recv:
            for rc, _ in ps:
                n = _numel(rc.shape)
                rc.put(dst, rbuf[off:off + n].view(rc.shape), add=mode)
                off += n


    def _run_coupled(self, src, dst, lsrc):
        """the output's and its statistic's pieces exchanged over the subgroup (two all_to_all_single), merged in fp32
        with lse weights (own part first, then every received part)"""
        def a2a(x, send, send_n, recv_n):
            sb = torch.cat([rc.take(x).reshape(-1) for ps in send for rc in ps]) if sum(send_n) else \
                torch.empty(0, dtype=x.dtype, device=x.device)
            rb = torch.empty(sum(recv_n), dtype=x.dtype, device=x.device)
            dist.all_to_all_single(rb, sb.contiguous(), recv_n, send_n, group=self.pg)
            return rb
        ro = a2a(src, self.send, self.send_n, self.recv_n)
        rl = a2a(lsrc, self.lsend, self.lsend_n, self.lrecv_n)
        oacc = torch.zeros(dst.shape, dtype=torch.float32, device=dst.device)
        pos = tuple(range(dst.dim())) if self.broadcast_stat else self.pos
        lacc = torch.full(tuple(dst.shape[d] for d in pos), -float("inf"), dtype=torch.float32, device=dst.device)

        def put(runs, ov, lv):
            if self.broadcast_stat:
                shape = [ov.shape[d] if d in self.pos else 1 for d in range(ov.dim())]
                lv = lv.reshape(shape).expand(ov.shape)
            couple_put(runs, pos, oacc, lacc, ov, lv)
        if self.own is not None:
            put(self.own[1].runs, self.own[0].take(src), self.lown.take(lsrc))
        off = offl = 0
        for ps, pls in zip(self.recv, self.lrecv):
            for (rc, _), rcl in zip(ps, pls):
                n, nl = _numel(rc.shape), _numel(rcl.shape)
                put(rc.runs, ro[off:off + n].view(rc.shape), rl[offl:offl + nl].view(rcl.shape))
                off, offl = off + n, offl + nl
        dst.copy_(oacc.to(dst.dtype))


def _numel(shape):
    n = 1
    for s in shape:
        n *= s
    return n


def local_tile_nd(g: Graph, t: str, fullt: torch.Tensor, lay: Layout, rank: int):
    """rank's tile of a global tensor under an N-D layout (a partial input split evenly over its partial dims)"""
    x = fullt
    P = [u for u, st in lay.per_unit if st.kind == "P"]
    if P:
        x = x / g.mesh.gsize(P)
    return RegionCopy(full(g, t), owned(g, lay, rank)).take(x).contiguous()
