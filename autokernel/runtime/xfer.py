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
from autokernel.mesh.regions import full, owned
from autokernel.runtime.merge import _align, _scratch, lse_couple_, lse_fold_

_PG = {}


def prefetch_l2(it, source):
    import ctypes
    import os

    launch = it.gen.get("l2_prefetch")
    if launch is None:
        from autokernel.codegen.build import compile_so
        from autokernel.codegen.locations import SKEL

        launch = ctypes.CDLL(compile_so(os.path.join(SKEL, "ak_l2_prefetch.cu"))).ak_l2_prefetch
        launch.argtypes = [ctypes.c_uint64] * 3
        launch.restype = ctypes.c_int
        it.gen["l2_prefetch"] = launch
    if not source.is_contiguous():
        raise ValueError("L2 prefetch requires a contiguous local buffer")
    rc = launch(source.data_ptr(), source.numel() * source.element_size(), torch.cuda.current_stream().cuda_stream)
    if rc:
        raise RuntimeError(f"ak_l2_prefetch returned {rc}")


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
class RegionCopy:
    """copies between a tensor holding region `tile` (dims = the tensor's axes) and a dense tensor of `sub`"""

    def __init__(self, tile=None, sub=None, *, spec=None):
        from autokernel.mesh.regions import region_copy
        desc = region_copy(tile, sub) if spec is None else spec
        self.shape, self.runs, self.identity = tuple(desc["shape"]), desc["runs"], desc["identity"]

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

    def view_into(self, x):
        """the part of x (holding `tile`) that `sub` occupies when it is one contiguous block of sub's shape -- a
        destination its producer can write in place instead of a dense value put() would copy; else None"""
        if any(len(rs) != 1 for rs in self.runs):
            return None
        v = x
        for d, ((t_off, ln, s_off),) in enumerate(self.runs):
            if s_off != 0 or ln != self.shape[d]:
                return None
            v = v.narrow(d, t_off, ln)
        return v if v.is_contiguous() else None

    def put(self, x, val, add=False, workspace=None, contract=None):
        """write (add: accumulate; add="lse": log-sum-exp fold) the dense `val` of `sub` into x (which holds `tile`)"""
        for combo in itertools.product(*self.runs):
            d_, v = x, val
            for d, (t_off, ln, s_off) in enumerate(combo):
                d_, v = d_.narrow(d, t_off, ln), v.narrow(d, s_off, ln)
            if add == "lse":
                lse_fold_(d_, v, workspace, contract)
            elif add == "max":
                torch.maximum(d_, v, out=d_)
            elif add:
                d_.add_(v)
            else:
                d_.copy_(v)


def couple_put(runs, pos, o_acc, l_acc, o_val, l_val, workspace=None, contract=None):
    """Merge corresponding value/statistic pieces using the saved region runs."""
    for combo in itertools.product(*runs):
        do, vo, dl, vl = o_acc, o_val, l_acc, l_val
        for d, (t_off, ln, s_off) in enumerate(combo):
            do, vo = do.narrow(d, t_off, ln), vo.narrow(d, s_off, ln)
            if d in pos:
                j = pos.index(d)
                dl, vl = dl.narrow(j, t_off, ln), vl.narrow(j, s_off, ln)
        lse_couple_(do, dl, vo, vl, pos, workspace, contract)


def take_region(g, t, x, tile, sub):
    return RegionCopy(tile, sub).take(x)


# ----------------------------------------------------------------------------------------------- transfers
class _LamportExchange:
    """Bind a one-shot Lamport kernel (all-gather lam_ag, all-to-all lam_a2a, lse merge lam_merge) and its persistent
    exchange workspace."""

    def __init__(self, it, task, desc, impl):
        import ctypes
        import os

        a = task.args
        src = it._input(a["src"], a.get("src_view", {}))
        dst = it.buf[a["dst"]]
        if tuple(src.shape) != desc["source_shape"] or not src.is_contiguous() or not dst.is_contiguous():
            raise ValueError(f"{task.id}: Lamport exchange requires its constructed contiguous arena views")
        lib = it.gen.get("lam_ag")
        if lib is None:
            from autokernel.codegen.build import compile_so
            from autokernel.codegen.locations import SKEL
            lib = ctypes.CDLL(compile_so(os.path.join(SKEL, "ak_lamport_ag.cu")))
            U_, I_, LL = ctypes.c_ulonglong, ctypes.c_int, ctypes.c_longlong
            lib.ak_lamport_ag.argtypes = [U_, U_, U_, U_, U_, U_, LL, LL, I_, I_, I_, U_]
            lib.ak_lamport_a2a.argtypes = [U_, U_, U_, U_, U_, U_, LL, LL, LL, LL, LL, LL, LL, I_, I_, I_, U_]
            lib.ak_lamport_merge.argtypes = [U_, U_, U_, U_, U_, U_, U_, U_, U_, LL, LL, LL, LL, LL, U_, I_, I_, I_, U_]
            for name in ("ak_lamport_ag", "ak_lamport_a2a", "ak_lamport_merge"):
                getattr(lib, name).restype = I_
            lib.ak_set_device(it.rank)
            it.gen["lam_ag"] = lib
        ws = a["workspace"]
        lb, plb, meta = it.buf[ws["slots"]], it.buf[ws["peers"]], it.buf[ws["meta"]]
        lb.view(torch.int16).fill_(-32768)
        for j in range(it.world):
            plb[j] = lb.data_ptr() if j == it.rank else it.peer_buf[ws["slots"]][j].data_ptr()
        workspace = [lb.data_ptr()]
        if impl == "lam_merge":
            stat = it.buf[a["lse_src"]]
            if tuple(stat.shape) != desc["stat_shape"] or stat.dtype != torch.float32 or not stat.is_contiguous():
                raise ValueError(f"{task.id}: Lamport merge requires its constructed contiguous fp32 statistic")
            llb, pllb = it.buf[ws["lslots"]], it.buf[ws["lpeers"]]
            llb.view(torch.int32).fill_(-2 ** 31)          # the fp32 sentinel -0.0
            for j in range(it.world):
                pllb[j] = llb.data_ptr() if j == it.rank else it.peer_buf[ws["lslots"]][j].data_ptr()
            workspace.append(llb.data_ptr())
            workspace += [plb.data_ptr(), pllb.data_ptr()]
            self.rows = (ctypes.c_longlong * 10)(*desc["rows"])
            self.geometry = (desc["n"], desc["v"], *desc["src"], ctypes.addressof(self.rows))
        else:
            workspace.append(plb.data_ptr())
            self.geometry = ((desc["outer"], desc["inner"]) if impl == "lam_ag" else (desc["n"], *desc["src"], *desc["dst"]))
        meta.zero_()
        meta[0], meta[1] = it.rank, it.world
        torch.cuda.synchronize()
        dist.barrier()
        self.name = {"lam_ag": "ak_lamport_ag", "lam_a2a": "ak_lamport_a2a", "lam_merge": "ak_lamport_merge"}[impl]
        self.launch, self.merge = getattr(lib, self.name), impl == "lam_merge"
        self.workspace = (*workspace, it.symm.err.data_ptr(), meta.data_ptr())
        self.shape = (it.world, desc["grid"], desc["unroll"])

    def run(self, src, dst, lsrc=None):
        ptrs = (src.data_ptr(), lsrc.data_ptr(), dst.data_ptr()) if self.merge else (src.data_ptr(), dst.data_ptr())
        rc = self.launch(*ptrs, *self.workspace, *self.geometry, *self.shape, torch.cuda.current_stream().cuda_stream)
        if rc != 0:
            raise RuntimeError(f"{self.name} returned {rc}")


class XferExec:
    """Bind a rank's constructed collective/copy program and its arena workspaces."""

    def __init__(self, g: Graph, tr, rank: int, *, spec=None, workspace=None, contract=None):
        from autokernel.mesh.transfer import _rank_block_all_to_all, execution_spec
        spec = execution_spec(g, tr, rank) if spec is None else spec
        self.g, self.tr, self.rank, self.workspace = g, tr, rank, workspace
        self.contract = contract
        self.G, self.grp = tuple(spec["group"]), tuple(spec["ranks"])
        self.pg = groups(g.mesh, rank)[self.G] if self.G else None
        self.embed_off, self.merge, self.lse = spec["embed_off"], spec["merge"], spec["lse"]
        self.couple, self.lib = spec["couple"], spec["lib"]
        self.rank_blocks = _rank_block_all_to_all(g, tr) if self.lib else None
        self.own = tuple(RegionCopy(spec=rc) for rc in spec["own"]) if spec["own"] else None
        self.parts = tuple(RegionCopy(spec=rc) for rc in spec.get("parts", ()))
        for name in ("send", "recv", "lsend", "lrecv"):
            setattr(self, name, tuple(tuple(RegionCopy(spec=rc) for rc in ps) for ps in spec.get(name, ())))
            setattr(self, name + "_n", list(spec.get(name + "_n", ())))
        if self.rank_blocks is not None and not self.rank_blocks[2] and workspace is not None:
            # Non-contiguous sources use the region-wise path with disjoint parts of the same arena buffer.
            storage = workspace["exchange"].view(-1)
            send_n, recv_n = sum(self.send_n), sum(self.recv_n)
            self.workspace = dict(workspace, send=storage.narrow(0, 0, send_n),
                                  recv=storage.narrow(0, send_n, recv_n))
        if self.couple:
            self.pos, self.broadcast_stat = tuple(spec["pos"]), spec["broadcast_stat"]
            self.acc_shape, self.stat_shape = tuple(spec["acc_shape"]), tuple(spec["stat_shape"])
            self.lown = RegionCopy(spec=spec["lown"]) if spec["lown"] else None

    def _take(self, name, rc, src):
        out = _scratch(self.workspace, name, rc.shape, src) if any(len(rs) > 1 for rs in rc.runs) else None
        return rc.take(src, out=out)

    def _exchange(self, src, send, send_n, recv_n, prefix=""):
        packed = _scratch(self.workspace, prefix + "send", (sum(send_n),), src)
        received = _scratch(self.workspace, prefix + "recv", (sum(recv_n),), src)
        off = 0
        for ps in send:
            for rc in ps:
                n = _numel(rc.shape)
                rc.take(src, out=packed[off:off + n].view(rc.shape))
                off += n
        dist.all_to_all_single(received, packed, recv_n, send_n, group=self.pg)
        return received

    def _exchange_rank_blocks(self, src, dst):
        send_dim, recv_dim, direct_recv = self.rank_blocks
        world = len(self.grp)
        if not direct_recv:
            if not src.is_contiguous():
                return False
            blocks = dst.unflatten(recv_dim, (world, dst.shape[recv_dim] // world)).movedim(recv_dim, 0)
            wire = _scratch(self.workspace, "exchange", blocks.shape, src)
            # Match the split-size protocol even if another rank packs a strided input.
            sizes = [src.numel() // world] * world
            dist.all_to_all_single(wire.view(-1), src.view(-1), sizes, sizes, group=self.pg)
            blocks.copy_(wire)
            return True
        # Present all destinations, including the local rank, as one strided view.
        blocks = src.unflatten(send_dim, (world, src.shape[send_dim] // world)).movedim(send_dim, 0)
        packed = _scratch(self.workspace, "send", blocks.shape, src)
        packed.copy_(blocks)
        # Standalone callers can pass an arbitrary destination view. Compiled
        # transfers bind a dense arena buffer here.
        wire = dst if dst.is_contiguous() else torch.empty_like(dst, memory_format=torch.contiguous_format)
        dist.all_to_all_single(wire.view(-1), packed.view(-1), group=self.pg)
        if wire is not dst:
            dst.copy_(wire)
        return True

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
            self.own[0].take(src, out=dst)
            return
        if self.rank_blocks is not None and self._exchange_rank_blocks(src, dst):
            return
        if self.lib and tr.pattern == "all_reduce":
            dst.copy_(src)
            dist.all_reduce(dst, op=dist.ReduceOp.MAX if tr.merge == "max" else dist.ReduceOp.SUM, group=self.pg)
            return
        if self.lib and tr.pattern == "all_gather":
            if not src.is_contiguous():
                src = _scratch(self.workspace, "source", src.shape, src).copy_(src)
            blocks = _rank_blocks(self.parts, dst, src.shape)
            if blocks is not None:
                # the rank parts are dst's consecutive leading blocks: gather in place (no re-pack, as lib_time prices it)
                dist.all_gather_into_tensor(blocks, src, group=self.pg)
                return
            tmp = _scratch(self.workspace, "exchange", (len(self.grp), *src.shape), src)
            dist.all_gather_into_tensor(tmp, src, group=self.pg)
            for j, rc in enumerate(self.parts):
                rc.put(dst, tmp[j])
            return
        if self.lib and tr.pattern == "reduce_scatter":
            op = dist.ReduceOp.MAX if tr.merge == "max" else dist.ReduceOp.SUM
            blocks = _rank_blocks(self.parts, src, dst.shape)
            if blocks is not None:
                # the rank parts are src's consecutive leading blocks: scatter from it directly (no re-pack)
                dist.reduce_scatter_tensor(dst, blocks, op=op, group=self.pg)
                return
            chunks = _scratch(self.workspace, "exchange", (len(self.grp), *dst.shape), src)
            for j, rc in enumerate(self.parts):
                rc.take(src, out=chunks[j])
            dist.reduce_scatter_tensor(dst, chunks, op=op, group=self.pg)
            return
        rbuf = self._exchange(src, self.send, self.send_n, self.recv_n)
        mode = tr.merge if self.merge else False
        if self.merge:
            if tr.merge in ("lse", "max"):
                dst.fill_(-float("inf") if dst.is_floating_point() else torch.iinfo(dst.dtype).min)
            else:
                dst.zero_()
            if self.own is not None:
                self.own[1].put(dst, self._take("own", self.own[0], src), add=mode, workspace=self.workspace,
                                contract=self.contract)
        elif self.own is not None:
            self.own[1].put(dst, self._take("own", self.own[0], src))
        off = 0
        for ps in self.recv:
            for rc in ps:
                n = _numel(rc.shape)
                rc.put(dst, rbuf[off:off + n].view(rc.shape), add=mode, workspace=self.workspace, contract=self.contract)
                off += n


    def _run_coupled(self, src, dst, lsrc):
        """the output's and its statistic's pieces exchanged over the subgroup (two all_to_all_single), merged in fp32
        with lse weights (own part first, then every received part)"""
        ro = self._exchange(src, self.send, self.send_n, self.recv_n)
        rl = self._exchange(lsrc, self.lsend, self.lsend_n, self.lrecv_n, "l")
        oacc = _scratch(self.workspace, "oacc", self.acc_shape, dst, torch.float32).zero_()
        lacc = _scratch(self.workspace, "lacc", self.stat_shape, dst, torch.float32).fill_(-float("inf"))
        pos = tuple(range(dst.dim())) if self.broadcast_stat else self.pos

        def put(runs, ov, lv):
            if self.broadcast_stat:
                lv = _align(lv, self.pos, tuple(range(ov.dim()))).expand(ov.shape)
            couple_put(runs, pos, oacc, lacc, ov, lv, self.workspace, self.contract)
        if self.own is not None:
            put(self.own[1].runs, self._take("own", self.own[0], src), self._take("lown", self.lown, lsrc))
        off = offl = 0
        for ps, pls in zip(self.recv, self.lrecv):
            for rc, rcl in zip(ps, pls):
                n, nl = _numel(rc.shape), _numel(rcl.shape)
                put(rc.runs, ro[off:off + n].view(rc.shape), rl[offl:offl + nl].view(rcl.shape))
                off, offl = off + n, offl + nl
        dst.copy_(oacc)


def _numel(shape):
    n = 1
    for s in shape:
        n *= s
    return n


def _rank_blocks(parts, x, shape):
    """x viewed as (len(parts), *shape) when part j is the j-th consecutive contiguous block of x -- the rank-block
    layout a library all-gather writes / reduce-scatter reads -- else None"""
    n = _numel(shape)
    if not x.is_contiguous() or len(parts) * n != x.numel():
        return None
    for j, rc in enumerate(parts):
        v = rc.view_into(x)
        if v is None or v.numel() != n or v.data_ptr() != x.data_ptr() + j * n * x.element_size():
            return None
    return x.view(len(parts), *shape)


def local_tile_nd(g: Graph, t: str, fullt: torch.Tensor, lay: Layout, rank: int):
    """rank's tile of a global tensor under an N-D layout (a partial input split evenly over its partial dims)"""
    x = fullt
    P = [u for u, st in lay.per_unit if st.kind == "P"]
    if P:
        x = x / g.mesh.gsize(P)
    return RegionCopy(full(g, t), owned(g, lay, rank)).take(x).contiguous()
