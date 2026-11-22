"""Plan interpreter: executes a lowered Plan (runtime/plan.py) on one rank.

Task kinds: library leaves (`op`, PyTorch / cuBLAS / cuDNN via runtime/lib.py) on the compute stream; NCCL collectives
(`coll`) blocking or on a comm stream with events; the fused realizations' copy-engine chunks, flag waits / resets,
peer pushes, template GEMMs and barriers; block-level transfers on 2-D meshes (`xfer`, runtime/xfer.py) and mesh-level
serial ops (`serial`, runtime/serial_exec.py); generated kernels (`kernel`: the skeletons -- GEMM, dual GEMM,
elementwise, attention, decode, skinny, grouped --, Mirage µGraph kernels and the general engine, each compiled once
per spec), transfer and work programs (`steps`), and persistent programs (a `kernel` task carrying a `program`).
Buffers live in one static arena per space (local, symmetric, flags) from the plan's live ranges; the whole step can be
captured as one CUDA graph.  No scheduling intelligence: issue order is by issue segment, inside a segment a
topological order of the task dependencies."""
from __future__ import annotations

import math
import os as _os

import torch
import torch.distributed as dist

from autokernel.runtime import lib as lib
from autokernel.runtime.alloc import allocate
from autokernel.runtime.dispatch import _saved_library_op
from autokernel.runtime.expression import DefinedValues, TORCH_DT
from autokernel.runtime.sync import Symm, wait_value, write_flag, write_value
from autokernel.runtime.plan import Plan
from autokernel.mesh.ir import Graph
from autokernel.mesh.shapes import routing_meta
from autokernel.search.export import layout_from_json  # noqa: F401


def owner_ranges(n, f, r, dist_kind):
    """(start, length) ranges of global axis positions (size n) unit r of f holds under a Dist, in the order
    they are stored locally"""
    if dist_kind == "block":
        c = n // f
        return [(r * c, c)]
    if dist_kind == "zigzag":
        c = n // (2 * f)
        return [(r * c, c), ((2 * f - 1 - r) * c, c)]
    raise NotImplementedError(dist_kind)


def _owner_indices(g, axis, dist_kind, u, r):
    n = g.axes[axis].size
    f = g.mesh.size(u)
    return torch.cat([torch.arange(s, s + l) for s, l in owner_ranges(n, f, r, dist_kind)])


def take_ranges(x, dim, ranges):
    """x's slices along `dim` at the global ranges, concatenated in order (a view when there is one range)"""
    if len(ranges) == 1:
        s, l = ranges[0]
        return x.narrow(dim, s, l)
    return torch.cat([x.narrow(dim, s, l) for s, l in ranges], dim=dim)


def put_ranges(dst, dim, ranges, src):
    """scatter src (local order) into dst's global ranges along dim"""
    o = 0
    for s, l in ranges:
        dst.narrow(dim, s, l).copy_(src.narrow(dim, o, l))
        o += l


def local_tile(g: Graph, t: str, full: torch.Tensor, lay, rank: int):
    """rank's tile of a global tensor under a Layout.  Partial(sum): the ranks' tiles must sum to the global
    tensor, so a partial *input* is split evenly (full / world)."""
    from autokernel.runtime.xfer import local_tile_nd
    return local_tile_nd(g, t, full, lay, rank)


def _issue_order(tasks):
    import heapq
    by_seg = {}
    for t in tasks:
        by_seg.setdefault(t.issue_seg, []).append(t)
    seg_of = {t.id: t.issue_seg for t in tasks}
    prio = lambda t: (0 if t.stream == "comm" else (1 if t.kind in ("coll", "xfer") or
                    (t.kind == "steps" and t.args.get("frag", {}).get("kind") == "xfer"
                     and t.args["frag"]["body"]["impl"] != "edge") else 2), t.id)  # noqa: E731
    out = []
    for seg in sorted(by_seg):
        ts = by_seg[seg]
        ids = {t.id: t for t in ts}
        indeg = {t.id: 0 for t in ts}
        succ = {t.id: [] for t in ts}
        for t in ts:
            for d in list(t.deps) + list(getattr(t, "after", [])):
                if d in ids:
                    indeg[t.id] += 1
                    succ[d].append(t.id)
                elif d in seg_of and seg_of[d] > seg:
                    raise RuntimeError(f"task {t.id} (issue seg {seg}) depends on {d} issued later (seg {seg_of[d]})")
        heap = [(prio(t), t.id) for t in ts if indeg[t.id] == 0]
        heapq.heapify(heap)
        n = 0
        while heap:
            _, tid = heapq.heappop(heap)
            out.append(ids[tid])
            n += 1
            for s2 in succ[tid]:
                indeg[s2] -= 1
                if indeg[s2] == 0:
                    heapq.heappush(heap, (prio(ids[s2]), s2))
        if n != len(ts):
            raise RuntimeError(f"dependency cycle among tasks of issue segment {seg}")
    return out


def plan_uses_multicast(plan):
    """some kernel task reads or writes a buffer by NVLink multicast"""
    return any(t.kind == "kernel" and (t.args.get("mc") or t.args.get("mcst")) for t in plan.tasks)


class Interpreter:
    def __init__(self, g: Graph, plan: Plan, rank: int, world: int, values: dict, asg, device="cuda"):
        """values: global (unsharded) tensors for parameters and inputs, identical on every rank"""
        from autokernel.mesh.recompute import for_assignment
        g = for_assignment(g, asg)
        self.g, self.plan, self.rank, self.world, self.asg = g, plan, rank, world, asg
        from autokernel.mesh.frag import frag_from_json
        self.op_frags = {t.id: frag_from_json(t.args["frag"]) for t in plan.tasks
                         if "frag" in t.args and t.args["frag"]["kind"] == "op"}
        self.op_frags.update({f"{t.id}#{i}": frag_from_json(a["frag"]) for t in plan.tasks
                             for i, a in enumerate(t.args.get("program", ())) if isinstance(a, dict) and "frag" in a})
        from autokernel.mesh.frag import _serial_work
        for name, frag in self.op_frags.items():
            if frag.steps is not None and frag.steps.source == "serial" and not dict(frag.body.args).get("members"):
                self.op_frags[name] = _serial_work(g, frag)
        for task in plan.tasks:
            if "edge" in task.args:
                f = frag_from_json(task.args["edge"])
                env = dict(f.env)
                if env["mesh"] != g.mesh.dims or env["dtype"] != g.tensors[f.ins[0].tensor].dtype \
                        or ("step_exec" in env and env["step_exec"] != (_os.environ.get("AK_STEP_EXEC") == "1")):
                    raise ValueError(f"{f.key}: edge execution environment differs from its constructed fragment")
        for f in self.op_frags.values():
            env = dict(f.env)
            if f.body.impl in ("gen", "program"):
                if env["mesh"] != g.mesh.dims or env["wait_reserve"] != int(_os.environ.get("AK_WAIT_RESERVE", "0")) \
                        or env["sms"] != torch.cuda.get_device_properties(device).multi_processor_count:
                    raise ValueError(f"{f.key}: generated execution environment differs from its constructed fragment")
                continue
            if f.body.impl in ("tgemm", "tgemm_push"):
                if env["mesh"] != g.mesh.dims or env["sms"] != torch.cuda.get_device_properties(device).multi_processor_count:
                    raise ValueError(f"{f.key}: template execution environment differs from its constructed fragment")
                continue
            if env["mesh"] != g.mesh.dims:
                raise ValueError(f"{f.key}: library fragment was constructed for a different mesh")
        self.device = torch.device(device)
        self.sm = torch.cuda.Stream()             # compute stream (non-default: CUDA graphs capture on it)
        # AK_ONE_STREAM=1 (debugging): every task on the compute stream -- a result that changes is a cross-stream race
        self.comm = self.sm if _os.environ.get("AK_ONE_STREAM") else torch.cuda.Stream()
        nseg = len(plan.segments)
        self.offsets, self.arena_bytes, self.peak_live = allocate(plan.buffers, nseg)
        self.symm = None
        self.arena, self.peer_arena, self.flag_words = {}, {}, None
        if "local" in self.arena_bytes:
            self.arena["local"] = torch.empty(self.arena_bytes["local"], dtype=torch.uint8, device=self.device)
        if "CTX:context:err" in self.offsets:
            context = {}
            for name in ("err", "one", "check"):
                space, off = self.offsets[f"CTX:context:{name}"]
                context[name] = self.arena[space][off:off + 4].view(torch.int32)
            self.symm = Symm(buffers=context)
        self.mc_arena = 0                           # NVLink multicast address of the symmetric arena (0: none)
        if any(sp in ("symm", "flags") for sp in self.arena_bytes):
            from autokernel.runtime.nccl_env import check_nccl
            check_nccl()
        for sp, n in self.arena_bytes.items():
            if sp == "local":
                continue
            elif sp == "symm":
                self.symm = self.symm or Symm()
                if plan_uses_multicast(plan):
                    loc, peers, self.mc_arena = self.symm.tensor((n,), torch.uint8, multicast=True)
                    if not self.mc_arena:
                        raise RuntimeError("the plan reads / writes by NVLink multicast but this machine has none")
                else:
                    loc, peers = self.symm.tensor((n,), torch.uint8)
                self.arena[sp], self.peer_arena = loc, peers
            elif sp == "flags":
                self.symm = self.symm or Symm()
                words = (n + 3) // 4
                mine, peers = self.symm.flags(words)
                self.arena[sp] = mine.view(torch.uint8)[: words * 4]
                self.peer_arena_flags = {j: v.view(torch.uint8)[: words * 4] for j, v in peers.items()}
        self.buf, self.peer_buf, self.peer_flags, self.push_meta = {}, {}, {}, {}
        aliases = [b for b in plan.buffers if b.alias]
        for b in plan.buffers:
            if b.alias:
                continue
            sp, off = self.offsets[b.id]
            n = math.prod(b.shape)
            dt = TORCH_DT[b.dtype]
            nbytes = n * torch.tensor([], dtype=dt).element_size()
            self.buf[b.id] = self.arena[sp][off: off + nbytes].view(dt).view(b.shape)
            if sp == "symm":
                self.peer_buf[b.id] = {j: pa[off: off + nbytes].view(dt).view(b.shape) for j, pa in self.peer_arena.items()}
            if sp == "flags":
                self.peer_flags[b.id] = {j: pa[off: off + nbytes].view(dt).view(b.shape) for j, pa in self.peer_arena_flags.items()}
        for b in aliases:                      # a view of the parent's own (rank) block or of its first rows
            parent, kind, rows = b.alias
            pb = self.buf[parent]
            sl = slice(self.rank * rows, (self.rank + 1) * rows) if kind == "rank_block" else slice(0, rows)
            self.buf[b.id] = pb[sl].view(b.shape)
            if parent in self.peer_buf:
                self.peer_buf[b.id] = {
                    j: (v[j * rows:(j + 1) * rows] if kind == "rank_block" else v[sl]).view(b.shape)
                    for j, v in self.peer_buf[parent].items()
                }
        self._host_trace = bool(_os.environ.get("AK_TRACE"))
        self.gemms = {}
        self.ptabs = {}
        self.zero_cache = {}
        self.values = DefinedValues(g, values, self.device) if g.definitions else values
        self.nd = len(g.mesh.dims) > 1
        from autokernel.runtime.xfer import groups
        self.pgs = groups(g.mesh, rank)
        self.xfers = {}
        self.rcopies = {}
        self.init_buffers()
        if self.symm is not None:
            self.symm.one.fill_(1)
        self._build_serials()
        # the global values drawn while filling the buffers sit in the caching allocator; symmetric memory (cuMemCreate)
        # allocated later cannot use them (a 70B decode plan's arena leaves ~15 GB)
        torch.cuda.empty_cache()
        if self.symm is not None:
            self.symm.err.zero_()                 # a timed-out spin in an earlier plan must not disable waits here
        # issue order: by segment; inside a segment a topological order of the task dependencies (same-stream
        # order is the only ordering between tasks on one stream, so a dependency must be issued first), ties
        # broken by: comm-stream work first, then blocking collectives (an op's inputs), then the op, then id.
        self.issue = _issue_order(plan.tasks)
        self.by_id = {t.id: t for t in plan.tasks}
        self.events = {}
        self.graph = None
        self.gen = {}                              # compiled generated kernels, by spec

    # ---- init
    def layout_of_buffer(self, b):
        return b.layout

    def init_buffers(self):
        g = self.g
        for b in self.plan.buffers:
            if b.init.startswith(("param:", "input:")):
                t = b.init.split(":", 1)[1]
                lay = self.asg.resident[t] if t in g.params else self.asg.input_layouts[t]
                full = self.values[t].to(self.device)
                tile = local_tile(g, t, full, lay, self.rank).to(TORCH_DT[b.dtype])
                self.buf[b.id].copy_(tile)
            elif b.init == "zeros":
                self.buf[b.id].zero_()
        # fp32 master copies start from the parameter; one Adam step counter per parameter
        self.adam_steps = {}
        for task in self.plan.tasks:
            members = task.args.get("program")
            for args in members if isinstance(members, list) else [task.args]:
                bid = args.get("workspace", {}).get("workspace:step")
                if bid is not None:
                    w = args.get("adam_step") or g.op_by_name(args["op"]).inputs[0]
                    self.adam_steps[w] = self.buf[bid]
        for b in self.plan.buffers:
            if b.id.startswith("S:") and b.id.endswith(":master"):
                w = b.id[2:-7]
                if f"P:{w}" in self.buf:
                    self.buf[b.id].copy_(self.buf[f"P:{w}"])
                    if w not in self.adam_steps:
                        self.adam_steps[w] = torch.zeros((), dtype=torch.float32, device=self.device)

    def zeros_like_buf(self, bid):
        b = self.buf[bid]
        key = (tuple(b.shape), b.dtype)
        if key not in self.zero_cache:
            self.zero_cache[key] = torch.zeros_like(b)
        return self.zero_cache[key]

    # ---- one step
    def _input(self, bid, view):
        if "frag" in view:
            from autokernel.mesh.frag import frag_from_json
            from autokernel.runtime.xfer import RegionCopy
            key = view["frag"]["digest"]
            state = self.rcopies.get(key)
            if state is None:
                f = frag_from_json(view["frag"])
                env = dict(f.env)
                if env["mesh"] != self.g.mesh.dims or env["dtype"] != self.g.tensors[f.outs[0].tensor].dtype:
                    raise ValueError(f"{f.key}: view environment differs from its constructed fragment")
                desc = dict(f.body.args)["views"][self.rank]
                state = self.rcopies[key] = (RegionCopy(spec=desc["region"]) if desc["region"] else None, desc["zero"])
            rc, zero = state
            if zero:
                return self.buf[view["workspace"]["view:zero"]]
            x = self._input(bid, view["source"])
            out = self.buf[view["workspace"]["view:materialized"]] if rc and any(len(rs) > 1 for rs in rc.runs) else None
            return rc.take(x, out=out) if rc else x
        x = self.buf[bid]
        if "region" in view or "embed_dims" in view:
            return self._input_nd(bid, x, view)
        if view.get("embed") and self.rank != 0:
            return self.zeros_like_buf(bid)
        for sl in view.get("slice", []):
            dim, dist = sl[0], (sl[2] if len(sl) > 2 else "block")
            if dist == "block":
                n = x.shape[dim] // self.world
                x = x.narrow(dim, self.rank * n, n)
                continue
            # zigzag (or another multi-range Dist): my ranges copied into a persistent buffer (graph capture safe)
            ranges = owner_ranges(x.shape[dim], self.world, self.rank, dist)
            key = (bid, dim, dist, tuple(x.shape))
            sc = self.__dict__.setdefault("_slice_mat", {})
            shp = list(x.shape)
            shp[dim] = sum(l for _, l in ranges)
            m = sc.get(key)
            if m is None:
                m = sc[key] = torch.empty(shp, dtype=x.dtype, device=x.device)
            o = 0
            for s0, l in ranges:
                m.narrow(dim, o, l).copy_(x.narrow(dim, s0, l))
                o += l
            x = m
        return x

    def _input_nd(self, bid, x, view):
        """A region of the holder and / or an embed (zeros off coordinate 0 of the embed dims)."""
        from autokernel.runtime.xfer import RegionCopy
        from autokernel.mesh.regions import owned
        from autokernel.search.export import layout_from_json
        y = x
        if view.get("region"):
            key = (bid, str(view["region"]))
            rc = self.rcopies.get(key)
            if rc is None:
                t = self.plan.buffer(bid).tensor
                src, dst = (layout_from_json(t, v) for v in view["region"])
                rc = self.rcopies[key] = RegionCopy(owned(self.g, src, self.rank), owned(self.g, dst, self.rank))
            # A disjoint view needs a stable materialization: generated kernels cache its pointer across steps.
            out = None
            if any(len(runs) > 1 for runs in rc.runs):
                cache = self.__dict__.setdefault("_slice_mat", {})
                if key not in cache:
                    cache[key] = torch.empty(rc.shape, dtype=x.dtype, device=x.device)
                out = cache[key]
            y = rc.take(x, out=out)
        if view.get("embed_dims"):
            c = self.g.mesh.coords(self.rank)
            if any(c[self.g.mesh.names.index(u)] != 0 for u in view["embed_dims"]):
                key = ("zeros", tuple(y.shape), y.dtype)
                if key not in self.zero_cache:
                    self.zero_cache[key] = torch.zeros(y.shape, dtype=y.dtype, device=y.device)
                return self.zero_cache[key]
        return y

    def run_xfer(self, t):
        from autokernel.runtime.xfer import RegionCopy, XferExec
        from autokernel.search.export import transfer_from_json
        a = t.args
        ex = self.xfers.get(t.id)
        if ex is None:
            spec, workspace, contract = None, None, None
            if "frag" in a:
                from autokernel.mesh.frag import frag_from_json
                frag = frag_from_json(a["frag"])
                facts = dict(frag.env)
                if facts["mesh"] != self.g.mesh.dims or facts["dtype"] != self.g.tensors[a["tensor"]].dtype:
                    raise RuntimeError(f"{t.id}: fragment mesh or dtype differs from execution")
                call = dict(frag.body.args)
                tr = call["transfer"]
                if "views" in call:
                    view = call["views"][self.rank]
                    ex = self.xfers[t.id] = (RegionCopy(spec=view["region"]) if view["region"] else None, view["zero"])
                elif "execution" in call:
                    from autokernel.mesh.frag import _contract_from_json
                    spec = call["execution"][self.rank]
                    workspace = {name: self.buf[bid] for name, bid in a["workspace"].items()}
                    contract = _contract_from_json(call.get("merge_contract"))
            else:                                  # legacy lowered plans saved only the block moves
                tr = transfer_from_json(a["transfer"])
            if ex is None:
                ex = self.xfers[t.id] = XferExec(self.g, tr, self.rank, spec=spec, workspace=workspace, contract=contract)
        src, dst = self._input(a["src"], a.get("src_view", {})), self.buf[a["dst"]]
        if isinstance(ex, tuple):
            region, zero = ex
            if zero:
                dst.zero_()
            elif region is None:
                dst.copy_(src)
            else:
                region.take(src, out=dst)
        else:
            ex.run(src, dst, self.buf[a["lse_src"]] if a.get("lse_src") else None)

    def _make_serial(self, t, scratch=None):
        from autokernel.runtime.serial_exec import SerialExec
        from autokernel.mesh.steps import StepReal
        from autokernel.search.export import tiling_from_json
        a = t.args
        frag = self.op_frags.get(t.id)
        if frag is not None:
            desc = dict(frag.body.args)
            tiling, real = desc["tiling"], desc["step_real"]
            ce, ce_push = desc["ce"], desc["ce_push"]
        else:
            sr = a["step_real"]
            tiling, real = tiling_from_json(a["tiling"]), StepReal(sr["route"], sr["merge_site"])
            ce, ce_push = bool(a.get("ce")), bool(a.get("ce_push"))
        if (ce or ce_push) and self.symm is None:
            from autokernel.runtime.sync import Symm
            self.symm = Symm()
        peers = {tn: self.peer_buf[bid] for tn, bid in a["ins"].items() if bid in self.peer_buf} if ce else None
        return SerialExec(self.g, a["op"], tiling, real,
                          self.rank, getattr(self, "pgs", {}), self.device,
                          {tn: self.buf[bid].dtype for tn, bid in a["ins"].items()},
                          {o: self.buf[bid].dtype for o, bid in a["outs"].items()},
                          mover="ce" if (ce or ce_push) else "nccl", peers=peers,
                          barrier=self._barrier(a.get("workspace", {})) if (ce or ce_push) else None,
                          symm=self.symm if ce_push else None, scratch=scratch, frag=frag)

    def _build_serials(self):
        """Bind every serial op to the shared workspaces reserved in the plan's arenas."""
        ser = [t for t in self.plan.tasks if t.kind == "serial" or
               (t.kind == "steps" and t.id in self.op_frags and self.op_frags[t.id].steps is not None
                and self.op_frags[t.id].steps.source == "serial")]
        if not ser:
            return
        from autokernel.runtime.serial_exec import Scratch
        if any(t.args.get("ce") or t.args.get("ce_push") for t in ser) and self.symm is None:
            from autokernel.runtime.sync import Symm
            self.symm = Symm()
        sc = self.serial_scratch = Scratch(self.device, self.symm)
        cache = self.__dict__.setdefault("serials", {})
        for t in ser:
            cache[t.id] = self._make_serial(t, sc)
        from autokernel.mesh.ledger import serial_scratch
        declared = [serial_scratch(ex.frag) for ex in cache.values()]
        actual = dict(local=sc.need, symm=sc.sym_need, flags=4 * sc.flag_need)
        if any(size > max(b[space] for b in declared) for space, size in actual.items()):
            raise ValueError(f"serial workspace exceeds its fragment declarations: {actual}")
        bindings = {}
        for t in ser:
            for space in actual:
                bid = t.args.get("workspace", {}).get(f"serial:{space}")
                if bid is not None and bindings.setdefault(space, bid) != bid:
                    raise ValueError(f"{t.id}: serial {space} workspace has more than one owner")
        arena = None
        if bindings:
            arena = {}
            peers = {"symm": self.peer_buf, "flags": self.peer_flags}
            for space, size in actual.items():
                if not size:
                    continue
                bid = bindings.get(space)
                if bid is None or self.offsets[bid][0] != space or self.buf[bid].numel() * self.buf[bid].element_size() < size:
                    raise ValueError(f"serial {space} workspace does not cover its required {size} bytes")
                arena[space] = self.buf[bid], peers.get(space, {}).get(bid, {})
        sc.materialize(arena)
        for ex in cache.values():
            ex._alloc()
        if arena is None:
            self.arena_bytes["serial"] = sc.nbytes

    def run_serial(self, t):
        """a mesh-level serial op (runtime/serial_exec.py): built at init (_build_serials)"""
        a = t.args
        ins = {tn: self._input(bid, a.get("views", {}).get(tn, {})) for tn, bid in a["ins"].items()}
        outs = {o: self.buf[bid] for o, bid in a["outs"].items()}
        cache = self.__dict__.setdefault("serials", {})
        ex = cache.get(t.id)
        if ex is None:
            ex = cache[t.id] = self._make_serial(t)
        ex.run(ins, outs)

    def _barrier(self, workspace, prefix="barrier"):
        buffers = None
        flags = workspace.get(f"{prefix}:flags")
        if flags is not None:
            buffers = (self.buf[flags], self.peer_flags[flags], self.buf[workspace[f"{prefix}:peers"]],
                       self.buf[workspace[f"{prefix}:counter"]])
        return self.symm.new_barrier(buffers)

    def _run_task_base(self, t):
        a = t.args
        if t.kind == "xfer":
            return self.run_xfer(t)
        if t.kind == "serial":
            return self.run_serial(t)
        if t.kind in ("steps", "lam_ag"):           # legacy Lamport tasks use the same exchange executor
            ex = self.__dict__.setdefault("_step_execs", {}).get(t.id)
            if ex is None:
                from autokernel.runtime.step_exec import StepExec
                ex = self._step_execs[t.id] = StepExec(self, t)
            return ex.run()
        if t.kind == "op":
            leaf = self.op_frags.get(t.id)
            op = _saved_library_op(self.g, self.g.op_by_name(a["op"]), leaf)
            ins = {tn: self._input(bid, a.get("views", {}).get(tn, {})) for tn, bid in a["ins"].items()}
            outb = {o: self.buf[bid] for o, bid in a["outs"].items()}
            if "states" in a:
                outb["__states__"] = {k: self.buf[bid] for k, bid in a["states"].items()}
                outb["__states__"]["step"] = self.adam_steps[op.inputs[0]]
            meta = dict(lays=a["lays"], rank=self.rank, world=self.world) if "lays" in a else None
            if meta is not None and "lays_json" in a:
                meta["lays_json"] = a["lays_json"]
            if leaf is not None:
                meta = dict(meta or {}, impl=leaf.body.impl, lib_only=dict(leaf.env)["lib_only"])
                call = dict(leaf.body.args)
                routing = routing_meta(self.g)
                if routing is not None and any(axis == routing[0] and d.kind == "routed" for _, axis, d in call["tiling"].map):
                    # Packed pairs have one storage dimension. Library operand views retain the unit slot axis.
                    for values, ports in ((ins, leaf.ins), (outb, leaf.outs)):
                        for p in ports:
                            if any(st.kind == "S" and st.dist.kind == "routed" for _, st in p.layout.per_unit):
                                values[p.tensor] = values[p.tensor].unsqueeze(1)
                if "cp_ranges" in call:
                    meta["cp_ranges"] = call["cp_ranges"][self.rank]
                elif "regions" in call:
                    from autokernel.mesh.frag import _contract_from_json

                    workspace = {name: self.buf[bid] for name, bid in a.get("workspace", {}).items()}
                    meta.update(regions=dict(call["regions"][self.rank]), workspace=workspace,
                                merge_contract=_contract_from_json(call.get("merge_contract")))
                    outb.update((o, workspace[f"work:{j}"]) for j, o in enumerate(op.outputs) if f"work:{j}" in workspace)
            outs = lib._run_bound_op(self.g, op, ins, outb, meta=meta)
            for o, bid in a["outs"].items():
                dst = self.buf[bid]
                src = outs[o]
                if src.data_ptr() == dst.data_ptr() or "states" in a:
                    continue                                  # written in place
                dst.copy_(src.reshape(dst.shape))
        elif t.kind == "barrier":
            # one barrier object (own flag words and call counter) per barrier task: barriers issued on different
            # streams (a fused stream's comm-stream barrier, the step-end barrier) may run in a different order on
            # different ranks inside a captured graph, and one shared counter would pair the calls up wrongly
            bars = self.__dict__.setdefault("_task_barriers", {})
            if t.id not in bars:
                bars[t.id] = self._barrier(a.get("workspace", {}), a.get("prefix", "barrier"))
            bars[t.id]()
        elif t.kind == "ce_chunk":
            peer = self.sched_peer(a["peer_slot"])
            r0 = peer * a["block_rows"] + a["row0"]
            src = self.peer_buf[a["G"]][peer][r0: r0 + a["rows"]]           # the peer's own block, in its G
            dst = self.buf[a["G"]][r0: r0 + a["rows"]]
            dst.copy_(src)
            if a.get("flag", True):                                          # template consumers spin on flags
                chunks = a["block_rows"] // a["rows"]                        # flags are indexed by the sorted slot
                write_flag(self.buf[a["flags"]], self.peer_index(peer) * chunks + a["row0"] // a["rows"], 1)
        elif t.kind == "flag_reset":
            self.buf[a["flags"]].zero_()
            if "prog" in a:
                self.buf[a["prog"]].zero_()
        elif t.kind == "signal_peers":
            # my partial is complete (stream order): set my slot in every peer's flag region
            for j in range(self.world):
                if j == self.rank:
                    continue
                slot = self.rank - (1 if self.rank > j else 0)
                write_value(self.peer_flags[a["flags"]][j], slot, 1)
        elif t.kind == "tgemm_push":
            self.run_tgemm(t)
        elif t.kind == "push_block":
            peer = self.sched_peer(a["peer_slot"])
            br = a["block_rows"]
            if a.get("prog") is not None:
                wait_value(self.buf[a["prog"]], peer, a["tiles_per_block"])  # the peer's row-block is complete
            # (library variant: the block's GEMM completion is an event dependency instead)
            my_slot_at_peer = self.peer_index(self.rank, of=peer)
            r0, rows = a.get("row0", 0), a.get("rows", br)
            dst = self.peer_buf[a["recv"]][peer][my_slot_at_peer * br + r0: my_slot_at_peer * br + r0 + rows]
            dst.copy_(self.buf[a["src"]][peer * br + r0: peer * br + r0 + rows])
            write_value(self.peer_flags[a["flags"]][peer], my_slot_at_peer * a.get("chunks", 1) + a.get("ci", 0), 1)
        elif t.kind == "wait_flags":
            for i in a.get("indices", range(a.get("n", 0))):
                wait_value(self.buf[a["flags"]], i, 1)
        elif t.kind == "rs_add":
            from autokernel.runtime.merge import sum_row_partials
            br = a["block_rows"]
            src, recv, out = self.buf[a["src"]], self.buf[a["recv"]], self.buf[a["out"]]
            own = src[self.rank * br:(self.rank + 1) * br]
            sum_row_partials(own, recv, out)
        elif t.kind == "materialize":
            own, stg, dst = self.buf[a["own"]], self.buf[a["stg"]], self.buf[a["dst"]]
            br = a["block_rows"]
            peers = sorted(j for j in range(self.world) if j != self.rank)
            dst[self.rank * br:(self.rank + 1) * br].copy_(own.reshape(br, -1).view(dst[0:br].shape))
            for slot, j in enumerate(peers):
                dst[j * br:(j + 1) * br].copy_(stg[slot * br:(slot + 1) * br].view(dst[0:br].shape))
        elif t.kind == "op_chunk":
            leaf = self.op_frags.get(t.id)
            op = _saved_library_op(self.g, self.g.op_by_name(a["op"]), leaf)
            meta = dict(impl=leaf.body.impl, lib_only=dict(leaf.env)["lib_only"]) if leaf is not None else None
            rc = a["row_chunk"]
            blk = self.rank if rc["who"] == "own" else self.sched_peer(rc["slot"])
            r0 = blk * rc["block_rows"] + rc["ci"] * rc["rows"]
            r1 = r0 + rc["rows"]
            ins = {}
            for tn, bid in a["ins"].items():
                x = self._input(bid, a.get("views", {}).get(tn, {}))
                ins[tn] = x[r0:r1] if tn == op.inputs[0] else x
            if "acc" in a:
                # own block of a pushed reduce-scatter: accumulate this chunk onto the received block (slot 0 of
                # the receive buffer), then add the other peers' slots (none for two units)
                br = a["acc"]["block_rows"]
                recv = self.buf[a["acc"]["recv"]]
                q0 = rc["ci"] * rc["rows"]
                outb = {o: recv[q0:q0 + rc["rows"]] for o in a["outs"]}
                lib._run_bound_op(self.g, op, ins, outb, meta=meta, acc=True)
                if self.world > 2:                    # one pass over all W-1 received slots (not W-2 add passes)
                    for o in a["outs"]:
                        v = recv.view(self.world - 1, br, *recv.shape[1:])[:, q0:q0 + rc["rows"]]
                        outb[o].copy_(v.sum(0).reshape(outb[o].shape))
                return
            outb = {o: self.buf[bid][r0:r1] for o, bid in a["outs"].items()}
            outs = lib._run_bound_op(self.g, op, ins, outb, meta=meta)
            for o, bid in a["outs"].items():
                dst = outb[o]
                src = outs[o]
                if src.data_ptr() != dst.data_ptr():
                    dst.copy_(src.reshape(dst.shape))
        elif t.kind == "tgemm":
            self.run_tgemm(t)
        elif t.kind == "trowwise":
            from autokernel.runtime.triton import rowwise as RW
            rd = a["trowwise"]
            own = self.buf[rd["own"]]
            frag = self.op_frags.get(t.id)
            workspace = a.get("workspace", {})
            if frag is not None and frag.body.impl == "trowwise":
                desc = dict(frag.body.args)
                N, eps, gain = desc["N"], desc["eps"], desc["gain"]
                y = self.buf[a["outs"][desc["value"]]]
                rstd = self.buf[a["outs"][desc["stat"]] if desc["stat"] is not None else workspace["workspace:rstd"]]
                extras = tuple(self._input(a["ins"][n], a["views"].get(n, {})) for n in desc["residuals"])
            else:
                op = self.g.op_by_name(a["op"])
                N, eps = own.shape[-1], op.spec.get("eps", 1e-6)
                gain = op.inputs[1] if len(op.inputs) > 1 else None
                y = self.buf[a["outs"][op.outputs[0]]]
                rstd = self.buf[a["outs"][op.outputs[1]]] if len(op.outputs) > 1 else torch.empty(own.numel() // N, device=own.device)
                extras = tuple(self.buf[b] for b in rd.get("extra", ()))
            gain = self._input(a["ins"][gain], a.get("views", {}).get(gain, {})) if gain is not None else None
            x2 = tuple(self.peer_buf[rd["own"]][j].reshape(-1, N) for j in range(self.world) if j != self.rank)
            x3 = tuple(x.reshape(-1, N) for x in extras)
            ptab = None
            if rd.get("sync") == "kernel":
                ptab = self.ptab(rd["flags"], workspace.get("workspace:flag_peers"))
            RW.rmsnorm_fwd(own.reshape(-1, N), gain, y.reshape(-1, N), rstd.reshape(-1), x2=x2, x3=x3, eps=eps,
                           flags=self.buf[rd["flags"]], err=self.symm.err, ptab=ptab, rank=self.rank, world=self.world)
        elif t.kind == "coll":
            src, dst = self.buf[a["src"]], self.buf[a["dst"]]
            W = self.world
            p = a["prim"]
            dk, dk2 = a.get("dist", "block"), a.get("dist2", "block")
            if p == "all_gather":
                d = a["dim"]
                if d == 0 and dk == "block":
                    dist.all_gather_into_tensor(dst, src.contiguous())
                else:
                    # library gather stacks rank blocks; place each rank's rows at its global positions
                    tmp = torch.empty((W,) + tuple(src.shape), dtype=src.dtype, device=src.device)
                    dist.all_gather_into_tensor(tmp, src.contiguous())
                    n = dst.shape[d]
                    for j in range(W):
                        put_ranges(dst, d, owner_ranges(n, W, j, dk), tmp[j])
            elif p == "reduce_scatter":
                d = a["dim"]
                if d == 0 and dk == "block":
                    dist.reduce_scatter_tensor(dst, src.contiguous())
                else:
                    n = src.shape[d]
                    chunks = torch.stack([take_ranges(src, d, owner_ranges(n, W, j, dk)) for j in range(W)]).contiguous()
                    dist.reduce_scatter_tensor(dst, chunks)                           # (W, ..., local, ...)
            elif p == "all_reduce":
                dst.copy_(src)
                dist.all_reduce(dst)
            elif p == "local_merge":
                # P(lse | max): every rank's partial gathered, merged elementwise (log-sum-exp | max), then this
                # rank's part of the destination layout kept (all of it when replicated)
                tmp = torch.empty((W,) + tuple(src.shape), dtype=src.dtype, device=src.device)
                dist.all_gather_into_tensor(tmp, src.contiguous())
                if a.get("lse_src"):
                    # an attention output: its parts rescaled by its statistic's parts (mesh/partial.coupled_stat)
                    ls = self.buf[a["lse_src"]]
                    tl = torch.empty((W,) + tuple(ls.shape), dtype=ls.dtype, device=ls.device)
                    dist.all_gather_into_tensor(tl, ls.contiguous())
                    tl = tl.float()
                    lm = torch.logsumexp(tl, dim=0)
                    w = torch.where(torch.isneginf(lm), torch.zeros_like(tl), torch.exp(tl - lm))
                    bs = [W] + [src.shape[d] if d in a["lse_pos"] else 1 for d in range(src.dim())]
                    mg = (torch.nan_to_num(tmp.float()) * w.reshape(bs)).sum(0)
                elif a["merge"] == "lse":
                    mg = torch.logsumexp(tmp.float(), dim=0)
                else:
                    mg = tmp.amax(dim=0)
                d = a.get("dim")
                if d is not None:
                    mg = take_ranges(mg, d, owner_ranges(mg.shape[d], W, self.rank, dk))
                dst.copy_(mg.reshape(dst.shape).to(dst.dtype))
            elif p == "all_to_all":
                ds, dd = a["dim_src"], a["dim_dst"]
                nd = src.shape[dd]                        # destination axis: full in the source, sharded in dst
                ns = dst.shape[ds]                        # source axis: sharded in the source, full in dst
                # send to rank j my rows of j's slice of the destination axis
                parts = torch.stack([take_ranges(src, dd, owner_ranges(nd, W, j, dk2)) for j in range(W)]).contiguous()
                recv = torch.empty_like(parts)
                dist.all_to_all_single(recv, parts)
                # received from rank j: j's rows of the source axis (under its Dist) of my destination slice
                for j in range(W):
                    put_ranges(dst, ds, owner_ranges(ns, W, j, dk), recv[j])
            elif p in ("dispatch", "combine"):
                self.run_route(t)
            elif p == "permute":
                # Dist change along one axis (block <-> zigzag): exchange the chunks whose owner changes
                d = a["dim"]
                n = dst.shape[d] * W
                c = n // (2 * W)                          # chunk unit common to block and zigzag
                held = [s // c + i for s, l in owner_ranges(n, W, self.rank, dk) for i in range(l // c)]
                want = [s // c + i for s, l in owner_ranges(n, W, self.rank, dk2) for i in range(l // c)]
                send, send_sizes = [], []
                for j in range(W):
                    wj = [s // c + i for s, l in owner_ranges(n, W, j, dk2) for i in range(l // c)]
                    mine = [ch for ch in held if ch in wj and j != self.rank]
                    send_sizes.append(len(mine) * c)
                    for ch in mine:
                        send.append(src.narrow(d, held.index(ch) * c, c))
                recv_sizes = []
                for j in range(W):
                    hj = [s // c + i for s, l in owner_ranges(n, W, j, dk) for i in range(l // c)]
                    recv_sizes.append(sum(c for ch in want if ch in hj and j != self.rank))
                sbuf = torch.cat(send, dim=d).contiguous() if send else src.narrow(d, 0, 0).contiguous()
                rshape = list(src.shape)
                rshape[d] = sum(recv_sizes)
                rbuf = torch.empty(rshape, dtype=src.dtype, device=src.device)
                if d != 0:
                    sbuf = sbuf.movedim(d, 0).contiguous()
                    rbuf0 = rbuf.movedim(d, 0).contiguous()
                else:
                    rbuf0 = rbuf
                dist.all_to_all_single(rbuf0, sbuf, output_split_sizes=recv_sizes, input_split_sizes=send_sizes)
                if d != 0:
                    rbuf = rbuf0.movedim(0, d)
                # assemble my destination order: kept chunks from src, received chunks in (rank, chunk) order
                off = 0
                got = {}
                for j in range(W):
                    hj = [s // c + i for s, l in owner_ranges(n, W, j, dk) for i in range(l // c)]
                    for ch in want:
                        if ch in hj and j != self.rank:
                            got[ch] = rbuf.narrow(d, off, c)
                            off += c
                for i, ch in enumerate(want):
                    blk = src.narrow(d, held.index(ch) * c, c) if ch in held else got[ch]
                    dst.narrow(d, i * c, c).copy_(blk)
            else:
                raise NotImplementedError(p)
        else:
            raise NotImplementedError(t.kind)

    def sched_peer(self, slot):
        """the peer of schedule slot `slot` (0..W-2) for chunked pulls / pushes and their row-chunk GEMMs: rotated
        per rank, (rank + 1 + slot) mod W, so at every step each rank is read by / pushed into by exactly one peer.
        (Sorted order made all ranks pull from / push into rank 0 first: incast, ~70 GB/s per copy at W=8.)
        Flag and receive-slot addressing stays by the sorted slot (peer_index)."""
        return (self.rank + 1 + slot) % self.world

    def peer_index(self, peer, of=None):
        """sorted slot of `peer` among the peers of rank `of` (default: this rank)"""
        of = self.rank if of is None else of
        return peer - (1 if peer > of else 0)

    def route_tables(self, idx, experts, cap_pair, workspace=None):
        """per-step routing of the local (token, slot) pairs: perm (pairs sorted by destination unit, then
        expert) and the row of every pair in the fixed-capacity send buffer [W, cap_pair]"""
        W = self.world
        # per stream: a table computed on one stream and read by a task of the other stream that does not depend on
        # it is a race (an all-to-all on the comm stream and a combine on the compute stream)
        key = (torch.cuda.current_stream().cuda_stream, idx.data_ptr(), idx.numel(), experts, cap_pair)
        if workspace is None and key in self._route_cache:
            return self._route_cache[key]

        def storage(name, size):
            return workspace[f"route:{name}"] if workspace is not None else torch.empty(size, dtype=torch.long, device=idx.device)

        n = idx.numel()
        eid, sorted_ids, perm, slot = (storage(name, n) for name in ("eid", "sorted", "perm", "slot"))
        cnt, start = (storage(name, W) for name in ("count", "start"))
        eid.copy_(idx.reshape(-1))
        # Expert IDs and their destination ranks have the same sort order.
        torch.sort(eid, stable=True, out=(sorted_ids, perm))
        sorted_ids.div_(experts // W, rounding_mode="floor")
        cnt.zero_().scatter_add_(0, sorted_ids, storage("ones", n).fill_(1))
        if not torch.cuda.is_current_stream_capturing():
            largest = int(cnt.max().item())
            if largest > cap_pair:
                raise RuntimeError(f"routing overflow: {largest} pairs to one unit > capacity {cap_pair}")
        torch.cumsum(cnt, 0, out=start)
        start.sub_(cnt)
        torch.index_select(start, 0, sorted_ids, out=eid)
        torch.arange(n, dtype=torch.long, device=idx.device, out=slot)
        slot.sub_(eid).add_(sorted_ids.mul_(cap_pair))
        if workspace is None:
            self._route_cache[key] = (perm, slot)
        return perm, slot

    def run_route(self, t, routing=None, src=None, idx=None, workspace=None):
        """dispatch: S(tokens) -> S(tokens, routed): pairs packed per destination unit into a fixed-capacity
        send buffer (padding rows zero), one all-to-all, received rows = [W, cap_pair] (pads zero).
        combine: the inverse (all-to-all back, pairs scattered to their (token, slot) positions)."""
        a = t.args
        W = self.world
        src = self.buf[a["src"]] if src is None else src
        idx = self.buf[a["idx"]] if idx is None else idx
        dst = self.buf[a["dst"]]
        spec = a if routing is None else routing
        cap_rows = spec["cap_rows"]
        perm, slot = self.route_tables(idx, spec["experts"], cap_rows // W, workspace)
        assert spec["tok_axis"] == 0 and spec["tk_axis"] in (None, 1), "routed tensors are (tokens[, slots], features...)"
        topk = idx.shape[-1]
        n = perm.numel()
        if spec["prim"] == "dispatch":
            tokens = spec["tk_axis"] is None
            source = src.reshape(src.shape[0] if tokens else n, -1)
            feat = source.shape[1]
            rows = perm
            if tokens:
                rows = (perm // topk if workspace is None else
                        torch.div(perm, topk, rounding_mode="floor", out=workspace["route:eid"]))
            if workspace is None:
                send = torch.zeros(cap_rows, feat, dtype=src.dtype, device=src.device)
                pairs = source.index_select(0, rows)
            else:
                send = workspace["route:exchange"].zero_()
                pairs = torch.index_select(source, 0, rows, out=workspace["route:pairs"])
            send.index_copy_(0, slot, pairs)
            dist.all_to_all_single(dst.reshape(cap_rows, feat), send)
        else:
            out = dst.reshape(n, -1)
            feat = out.shape[1]
            back = torch.empty(cap_rows, feat, dtype=src.dtype, device=src.device) if workspace is None else workspace["route:exchange"]
            dist.all_to_all_single(back, src.reshape(cap_rows, feat).contiguous())
            pairs = (back.index_select(0, slot) if workspace is None else
                     torch.index_select(back, 0, slot, out=workspace["route:pairs"]))
            out.index_copy_(0, perm, pairs)

    def run_tgemm(self, t):
        """The constructed template consumes staged rows or publishes completed output row blocks."""
        from autokernel.runtime.triton.gemm_tma import GemmTMA
        a = t.args
        leaf = self.op_frags[t.id]
        desc = dict(leaf.body.args)
        (a_t, a_shape), (b_t, b_shape) = desc["inputs"]
        output, = leaf.outs
        push = t.kind == "tgemm_push"
        tg = a[t.kind]
        views = a.get("views", {})
        G = self._input(a["ins"][a_t], views.get(a_t, {})) if push else self.buf[tg["G"]]
        B = self._input(a["ins"][b_t], views.get(b_t, {}))
        C = self.buf[a["outs"][output.tensor]]
        M, N, K = (desc[k] for k in ("M", "N", "K"))
        for name, value, shape in ((a_t, G, a_shape), (b_t, B, b_shape)):
            if tuple(value.shape) != shape:
                raise ValueError(f"{leaf.key[0]}: template input {name} differs from its constructed shape")
        A2 = G.reshape(M, K)
        B = B.reshape(N, K).t() if desc["b_transpose"] else B.reshape(K, N)
        C2 = C.reshape(M, N)
        cfg = desc["cfg"]
        key = (M, N, K, desc["nsm"], push) + cfg
        gm = self.gemms.get(key)
        if gm is None:
            bm, bn, bk, warps, stages = cfg
            gm = GemmTMA(M, N, K, bm, bn, bk, warps, stages, 8, False, a_mode=0 if push else 2, nsm=desc["nsm"])
            self.gemms[key] = gm
        block_rows = tg["block_rows"]
        t_per_block, ch_t = desc["t_per_block"], desc["ch_t"]
        if push:
            rot = ((self.rank + 1) % self.world) * t_per_block
            gm(A2, B, C2, t_per_block=t_per_block, rot=rot, rank=self.rank, prog=self.buf[tg["prog"]])
        else:
            gm(A2, B, C2, flags=self.buf[tg["flags"]], epoch=self.symm.one, err=self.symm.err, block_rows=block_rows,
               t_per_block=t_per_block, ch_t=ch_t, rot=self.rank * t_per_block, rank=self.rank)

    def step(self, trace=None, on_task=None, timing=None):
        """issue the whole step on the two streams with events for cross-stream dependencies.
        trace: a list that receives (task, event-after-task) pairs (debugging: locate a device-side hang);
        on_task(task): called after each task is issued (debugging: synchronize and check right away);
        timing: a dict that receives task id -> (start event, end event) on the task's stream, recorded after its
        dependency waits (eager runs: tools/measure_tasks.py)"""
        done_on = {}
        self._route_cache = {}
        lib.reset_step_cache()
        cur = torch.cuda.current_stream()
        if cur != self.sm:
            self.sm.wait_stream(cur)
        self.comm.wait_stream(self.sm)
        boundary = {}                 # issue_seg -> event on sm after every sm task of earlier segments
        for t in self.issue:
            stream = self.comm if t.stream == "comm" else self.sm
            if t.stream == "comm":
                # the allocator frees / reuses memory by segment: a comm task issued at segment i may only touch
                # its buffers once the compute stream has finished every task of segments < i
                ev = boundary.get(t.issue_seg)
                if ev is None:
                    ev = torch.cuda.Event()
                    ev.record(self.sm)
                    boundary[t.issue_seg] = ev
                stream.wait_event(ev)
            with torch.cuda.stream(stream):
                for d in t.deps:
                    ds = done_on.get(d)
                    if ds is not None and ds is not stream:
                        ev = self.events.get(d)
                        if ev is None:
                            ev = torch.cuda.Event()
                            ev.record(ds)
                            self.events[d] = ev
                        stream.wait_event(ev)
                if self._host_trace:
                    print(f"[r{self.rank}] issue {t.kind} {t.id}", flush=True)
                if timing is not None:
                    # keep the stream busy while the host issues the task (a GPU spin before the start event): the
                    # task's kernels are queued by the time the stream reaches the start event, so start -> end is the
                    # task's GPU time, not the eager interpreter's launch overhead (which a CUDA-graph replay never pays)
                    torch.cuda._sleep(int(float(_os.environ.get("AK_TIMING_SLEEP_US", 3000)) * 1980))
                    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    e0.record(stream)
                self.run_task(t)
                if timing is not None:
                    e1.record(stream)
                    timing[t.id] = (e0, e1)
                if self._host_trace:
                    print(f"[r{self.rank}] issued {t.id}", flush=True)
                done_on[t.id] = stream
                if trace is not None:
                    ev_t = torch.cuda.Event()
                    ev_t.record(stream)
                    trace.append((t, ev_t))
                if on_task is not None:
                    on_task(t)
                if t.stream == "comm":
                    ev = torch.cuda.Event()
                    ev.record(stream)
                    self.events[t.id] = ev
        self.sm.wait_stream(self.comm)
        if cur != self.sm:
            cur.wait_stream(self.sm)
        self.events = {}

    def capture(self, warmup=2):
        for _ in range(warmup):
            self.step()
        torch.cuda.synchronize()
        dist.barrier()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=self.sm):
            self.step()
        torch.cuda.synchronize()
        return self.graph

    def replay(self):
        self.graph.replay()

    # ---- checks
    def mc_ptr(self, bid, block_rows=0):
        """NVLink multicast address of a buffer in the symmetric arena"""
        sp_, off = self.offsets[bid]
        if sp_ != "symm" or not self.mc_arena:
            raise RuntimeError(f"{bid}: multicast access to a buffer outside the multicast-mapped symmetric arena")
        x = self.buf[bid]
        row_bytes = x.numel() // x.shape[0] * x.element_size() if block_rows else 0
        return self.mc_arena + off + self.rank * block_rows * row_bytes

    def ptab(self, fl, workspace=None):
        """int64 table of every rank's address of flag buffer `fl` (own entry unused) for in-kernel barriers"""
        key = (fl, workspace) if workspace is not None else fl
        t = self.ptabs.get(key)
        if t is None:
            t = self.buf[workspace] if workspace is not None else torch.zeros(self.world, dtype=torch.int64, device=self.device)
            for j, v in self.peer_flags[fl].items():
                t[j] = v.data_ptr()
            self.ptabs[key] = t
        return t

    def all_parts(self, bid):
        """every rank's copy of a buffer (for checking replicated outputs on all ranks)"""
        x = self.buf[bid]
        parts = [torch.empty_like(x) for _ in range(self.world)]
        dist.all_gather(parts, x.contiguous())
        return parts

    def _merge_checked_partial(self, bid, t, layout, seg=None):
        """Reconstruct a checked tile from its native partials in FP32."""
        from autokernel.mesh.partial import _statistic_layout, stat_dims

        g = self.g
        dims = tuple(u for u in g.mesh.names if layout.state(u).kind == "P")
        merges = {layout.state(u).merge for u in dims}
        if len(merges) != 1 or not merges <= {"sum", "max", "lse"}:
            raise ValueError(f"{t}: unsupported checked partial merges {merges}")
        merge, = merges
        group = self.pgs[dims]
        value = self.buf[bid].to(dtype=torch.float32, copy=True, memory_format=torch.contiguous_format)
        if merge in ("sum", "max"):
            dist.all_reduce(value, op=dist.ReduceOp.MAX if merge == "max" else dist.ReduceOp.SUM, group=group)
            return value

        source = self.plan.buffer(bid).tensor or t
        if g.producer(source) is None:
            # Extracted terminal aliases can be materialized under the public output name.
            origin = bid
            for task in reversed(self.issue):
                args = task.args
                if args.get("dst") != origin or (args.get("frag") or {}).get("kind") != "xfer":
                    continue
                origin = args["src"]
                source = self.plan.buffer(origin).tensor or source
                if g.producer(source) is not None:
                    break
        stat_layout = _statistic_layout(g, source, layout)
        local = value
        if stat_layout is not None:
            at_end = seg is None
            seg = len(self.plan.segments) - 1 if at_end else seg
            companion = f"{bid}:member:{stat_layout.tensor}"
            stat_bid = companion if at_end and companion in self.buf else f"B:{stat_layout.tensor}"
            stat = self.plan.buffer(stat_bid) if stat_bid in self.buf else None
            if at_end and (stat is None or not stat.live[0] <= seg <= stat.live[1] or stat.layout != str(stat_layout)):
                # A selected transfer can provide the statistic in the checked output's layout.
                stat = next((b for b in self.plan.buffers if b.tensor == stat_layout.tensor
                             and b.layout == str(stat_layout) and b.live[0] <= seg <= b.live[1]), stat)
            if stat is None or not stat.live[0] <= seg <= stat.live[1]:
                raise ValueError(f"{t}: checked LSE partial requires its live statistic {stat_layout.tensor}")
            if stat.layout != str(stat_layout):
                raise ValueError(f"{t}: checked LSE statistic {stat_layout.tensor} has a different layout")
            local = self.buf[stat.id].float()
        maximum = local.contiguous().clone()
        dist.all_reduce(maximum, op=dist.ReduceOp.MAX, group=group)
        empty = torch.isneginf(local)
        weight = (local - maximum).exp_().masked_fill_(empty, 0)
        weight.masked_fill_(torch.isposinf(local) & torch.isposinf(maximum), 1)
        total = weight.contiguous().clone()
        dist.all_reduce(total, group=group)
        if stat_layout is None:
            return maximum.add_(total.log_())

        pos = stat_dims(g, source, stat_layout.tensor)
        shape = tuple(n if d in pos else 1 for d, n in enumerate(value.shape))
        value.masked_fill_(empty.reshape(shape), 0).mul_(weight.reshape(shape))
        dist.all_reduce(value, group=group)
        return value.div_(total.masked_fill_(total == 0, 1).reshape(shape))

    @staticmethod
    def _check_norms(part, ref):
        diff = part - ref
        if not torch.isfinite(diff).all():
            same_inf = torch.isinf(ref) & (part == ref)
            diff.masked_fill_(same_inf, 0)
            if not torch.isfinite(diff).all():
                return math.inf, 0.0
            ref = ref.masked_fill(same_inf, 0)
        return float(diff.norm() ** 2), float(ref.norm() ** 2)

    def rel_error(self, bid, t, ref=None):
        """relative Frobenius error of the global tensor t (held by buffer bid across the ranks) vs ref (rank 0's
        reference; None elsewhere), streamed one rank's part at a time: rank 0 never assembles the global tensor
        (a 15 GB output next to the reference does not fit).  Every rank calls this; rank 0 gets the value."""
        g = self.g
        lay = layout_from_str(g, t, self.plan.buffer(bid).layout)
        if self.nd or any(st.dist and st.dist.rot for _, st in lay.per_unit):
            return self.rel_error_nd(bid, t, ref)
        st = self.plan.buffer(bid).layout.split(":", 1)[1]
        num = den = 0.0
        if st.startswith("P("):
            acc = self._merge_checked_partial(bid, t, lay)
            if ref is not None:
                r = ref.float().reshape(acc.shape)
                num, den = self._check_norms(acc, r)
            return (num / (den + 1e-24)) ** 0.5
        x = self.buf[bid].contiguous()
        k = dk = None
        if st != "R":
            inner = st[2:-1]
            axis = inner.split(",")[0]
            dk = inner.split(",")[1].split("(")[0] if "," in inner else "block"
            k = next(i for i, a in enumerate(g.tensors[t].axes) if a == axis or (g.axes[a].parts and g.axes[a].parts[0] == axis))
        part = torch.empty_like(x)
        worst = 0.0
        for j in range(self.world):
            part.copy_(x) if j == self.rank else None
            dist.broadcast(part, src=j)
            if ref is None:
                continue
            r = ref.reshape(tuple(g.axes[a].size for a in g.tensors[t].axes))
            if st == "R":                       # replicated: every rank's copy must match
                rj = r.float().reshape(part.shape)
                err, scale = self._check_norms(part.float(), rj)
                worst = max(worst, math.sqrt(err) / (math.sqrt(scale) + 1e-12))
                continue
            if dk == "block":
                n = part.shape[k] if part.dim() == r.dim() else r.shape[k] // self.world
                rj = r.narrow(k, j * n, n)
            else:
                rj = r.index_select(k, _owner_indices(g, g.tensors[t].axes[k], dk, "u", j).to(r.device))
            rj = rj.float()
            pj = part.float().reshape(rj.shape)
            err, scale = self._check_norms(pj, rj)
            num += err
            den += scale
        if st == "R":
            return worst
        return (num / (den + 1e-24)) ** 0.5

    def rel_error_nd(self, bid, t, ref=None):
        """2-D: partial dims merged over their subgroup, then every rank's part compared with its region of ref"""
        from autokernel.runtime.xfer import RegionCopy
        from autokernel.mesh.ir import Layout, State
        from autokernel.mesh.regions import full, owned
        g = self.g
        lay = layout_from_str(g, t, self.plan.buffer(bid).layout)
        Pd = tuple(u for u in g.mesh.names if lay.state(u).kind == "P")
        if Pd:
            x = self._merge_checked_partial(bid, t, lay)
            lay = Layout(t, "mesh", tuple((u, State("R") if st.kind == "P" else st) for u, st in lay.per_unit))
        else:
            x = self.buf[bid].contiguous()
        part = torch.empty_like(x)
        num = den = 0.0
        for j in range(self.world):
            if j == self.rank:
                part.copy_(x)
            dist.broadcast(part, src=j)
            if ref is None:
                continue
            r = ref.reshape(tuple(g.axes[a].size for a in g.tensors[t].axes))
            rj = RegionCopy(full(g, t), owned(g, lay, j)).take(r).float()
            pj = part.float().reshape(rj.shape)
            err, scale = self._check_norms(pj, rj)
            num += err
            den += scale
        return (num / (den + 1e-24)) ** 0.5

    def gather_full(self, bid, t):
        """the global tensor assembled from every rank's buffer (for checks)"""
        g = self.g
        b = self.plan.buffer(bid)
        x = self.buf[bid]
        lay_s = b.layout
        parts = [torch.empty_like(x) for _ in range(self.world)]
        dist.all_gather(parts, x.contiguous())
        # layout string: "u:S(a)" / "u:R" / "u:P(sum)"
        st = lay_s.split(":", 1)[1]
        if st == "R":
            return parts[0]
        if st.startswith("P("):
            return sum(p.float() for p in parts)
        inner = st[2:-1]
        axis = inner.split(",")[0]
        dk = inner.split(",")[1].split("(")[0] if "," in inner else "block"
        k = next(i for i, a in enumerate(g.tensors[t].axes) if a == axis or (g.axes[a].parts and g.axes[a].parts[0] == axis))
        if dk == "block":
            return torch.cat(parts, dim=k)
        # zigzag: reorder chunks
        full = torch.empty(tuple(g.axes[a].size for a in g.tensors[t].axes), dtype=x.dtype, device=x.device)
        for r, p in enumerate(parts):
            idx = _owner_indices(g, g.tensors[t].axes[k], dk, "u", r).to(x.device)
            full.index_copy_(k, idx, p)
        return full

    # ---- generated kernels (`kernel` tasks) and persistent programs
    def _sms(self, task):
        """the persistent grid of a kernel: every SM, or, when it spins in-kernel on data other streams deliver (staged
        chunks, peer partials), every SM but a reserve (: nprog <= sms - reserve) -- the copies / collectives
        it waits for may need SMs themselves (a same-device copy_ over mapped peer memory, NCCL, barrier kernels)"""
        import os
        frag = self.op_frags.get(task.id)
        if frag is not None:
            env = dict(frag.env)
            sms, reserve, waits = env["sms"], env["wait_reserve"], frag.waits
        else:
            from autokernel.codegen.adapters import in_kernel_waits

            spec = task.args.get("spec", {})
            waits = in_kernel_waits(spec.get("kind", "gemm"), spec)
            sms = torch.cuda.get_device_properties(self.device).multi_processor_count
            reserve = int(os.environ.get("AK_WAIT_RESERVE", "0")) if waits else 0
        return max(1, sms - reserve) if waits else sms

    def _staged_tpb(self, st, M, BM):
        """M tiles per owner block of a staged (gathered) A operand.  The staging buffer's block_rows count rows of its
        leading axis; the kernel tiles the flattened [M, K] view (a (b, s, e) activation: block_rows batch rows are
        block_rows * s GEMM rows)"""
        if "t_per_block" in st:
            return st["t_per_block"]
        G = self.buf[st["G"]]
        if M % G.shape[0]:
            raise RuntimeError(f"staged A: M {M} not a multiple of the staging buffer's leading dim {G.shape[0]}")
        rows = st["block_rows"] * (M // G.shape[0])
        if rows % BM:
            raise RuntimeError(f"staged A: {rows} rows per owner block not a multiple of the M tile {BM}")
        return rows // BM

    def run_task(self, t):
        if t.kind == "kernel":
            return self.run_kernel(t)
        return self._run_task_base(t)

    def _kernel(self, sp):
        from autokernel.codegen.skeletons.gemm import GemmKernel, _cache_key
        hk = int(sp.get("hooks", 0) or 0)
        key = _cache_key(sp)
        k = self.gen.get(key)
        if k is None:
            k = GemmKernel(sp["BM"], sp["BN"], sp["BK"], sp["STAGES"], hk, sp["expr"], [tuple(f) for f in sp["fields"]], "w",
                           sp["b_kmajor"])
            k.set_device(self.rank)
            self.gen[key] = k
        return k

    def _ew(self, sp):
        import ctypes
        import os

        from autokernel.codegen.build import compile_so
        from autokernel.codegen.skeletons.ew import GEN, _cache_key
        key = _cache_key(sp)
        k = self.gen.get(key)
        if k is None:
            os.makedirs(GEN, exist_ok=True)
            path = os.path.join(GEN, f"{sp['fn']}_{key[1][:12]}.cu")
            if not os.path.exists(path):
                open(path, "w").write(sp["src"])
            L = ctypes.CDLL(compile_so(path))
            fl = getattr(L, f"{sp['fn']}_launch")
            fl.argtypes = [ctypes.c_ulonglong, ctypes.c_int, ctypes.c_ulonglong]
            fl.restype = ctypes.c_int
            getattr(L, f"{sp['fn']}_set_device")(self.rank)
            k = dict(L=L, launch=fl, tabs={})
            self.gen[key] = k
        return k

    def _kin(self, t, n):
        """A constructed input must already be contiguous; old plans retain their per-task copy path."""
        a = t.args
        if n in a.get("states", {}):
            return self.buf[a["states"][n]]
        aw = a.get("adam_step")
        if aw is not None and n == f"{aw}:step":
            return self.adam_steps[aw]
        x = self._input(a["ins"][n], a.get("views", {}).get(n, {}))
        if x.is_contiguous():
            return x
        if "frag" in a and "input_storage" in a["frag"]["body"]["args"]:
            raise ValueError(f"{t.id}: {n} requires a selected contiguous materialization")
        mat = self.__dict__.setdefault("_mat", {})
        m = mat.get((t.id, n))
        if m is None or m.shape != x.shape:
            m = mat[(t.id, n)] = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        m.copy_(x)
        return m

    def _check_input_storage(self, t):
        from autokernel.mesh.shapes import accepts_storage
        frag = self.op_frags.get(t.id)
        if frag is None:
            return
        for name, contract in dict(frag.body.args).get("input_storage", ()):
            x = self._input(t.args["ins"][name], t.args.get("views", {}).get(name, {}))
            if not accepts_storage(tuple(x.shape), x.stride(), contract):
                raise ValueError(f"{t.id}: {name} storage differs from its constructed contract {contract}")

    def _lamport_slots(self, t, sp):
        """per kernel task: the 3-slot symmetric Lamport buffer [slot][source rank][elements] armed with the -0.0
        sentinel, the table of every rank's buffer, and [rank, world, -, -, call counter per CTA]. Initialized on the
        first eager call; every rank arms its buffer before any rank can push into it (barrier)."""
        import math

        import torch.distributed as dist
        st = self.__dict__.setdefault("_lam", {}).get(t.id)
        if st is None:
            from autokernel.runtime.sync import Symm
            self.symm = self.symm or Symm()
            n = math.prod(sp["shapes"][sp["lamport"][0]])
            workspace = t.args.get("workspace")
            if workspace is not None:
                bid = workspace["lamport:slots"]
                lb, peers = self.buf[bid], self.peer_buf[bid]
                plb, meta = (self.buf[workspace[f"lamport:{name}"]] for name in ("peers", "meta"))
                if lb.numel() != 3 * self.world * n or meta.numel() != 4 + 132 * 8:
                    raise ValueError(f"{t.id}: Lamport input differs from its declared workspace")
                plb.copy_(torch.tensor([lb.data_ptr() if j == self.rank else peers[j].data_ptr() for j in range(self.world)],
                                       dtype=torch.int64))
            else:                                   # saved plans without constructed workspaces
                lb, peers = self.symm.tensor((3 * self.world * n,), torch.bfloat16)
                plb = torch.tensor([lb.data_ptr() if j == self.rank else peers[j].data_ptr() for j in range(self.world)],
                                   dtype=torch.int64, device=self.device)
                meta = torch.zeros(4 + 132 * 8, dtype=torch.int32, device=self.device)
            lb.view(torch.int16).fill_(-32768)
            meta[0], meta[1] = self.rank, self.world
            torch.cuda.synchronize()
            dist.barrier()
            st = self._lam[t.id] = (lb, plb, meta)
        lb, plb, meta = st
        return [lb.data_ptr(), plb.data_ptr(), self.symm.err.data_ptr(), meta.data_ptr()]

    def _general(self, sp):
        """the general engine's kernel of a spec record (codegen/general.py general_spec), compiled once"""
        from autokernel.codegen.general import compile_spec
        key = ("general", sp["fn"])
        k = self.gen.get(key)
        if k is None:
            k = self.gen[key] = compile_spec(sp)
        return k

    def _lamport_general(self, t, i, n, grid):
        """per (task, input): my symmetric 3-slot buffer [3][W][n] armed with the -0.0 sentinel, the table of every
        rank's buffer, and counters (4 header words + one per logical unit); initialized on the first eager call,
        behind a barrier so that nobody pushes into a buffer not yet armed."""
        import torch.distributed as dist
        key = (t.id, i)
        st = self.__dict__.setdefault("_glam", {}).get(key)
        if st is None:
            from autokernel.runtime.sync import Symm
            self.symm = self.symm or Symm()
            workspace = t.args.get("workspace", {})
            bid = workspace.get(f"lamport:{i}:slots")
            if bid is not None:
                lb, peers = self.buf[bid], self.peer_buf[bid]
                plb, meta = (self.buf[workspace[f"lamport:{i}:{name}"]] for name in ("peers", "meta"))
                if lb.numel() != 3 * self.world * n or meta.numel() != 4 + grid:
                    raise ValueError(f"{t.id}: Lamport input differs from its declared workspace")
                plb.copy_(torch.tensor([lb.data_ptr() if j == self.rank else peers[j].data_ptr() for j in range(self.world)],
                                       dtype=torch.int64))
            else:                                   # saved plans without constructed workspaces
                lb, peers = self.symm.tensor((3 * self.world * n,), torch.bfloat16)
                plb = torch.tensor([lb.data_ptr() if j == self.rank else peers[j].data_ptr() for j in range(self.world)],
                                   dtype=torch.int64, device=self.device)
                meta = torch.zeros(4 + grid, dtype=torch.int32, device=self.device)
            lb.view(torch.int16).fill_(-32768)
            torch.cuda.synchronize()
            dist.barrier()
            st = self._glam[key] = (lb, plb, meta)
        return st

    def run_general(self, t):
        """a general-engine kernel task: inputs / outputs in the record's binding order; a split kernel's workspace and
        arrival counters per task (zeroed once; the last part resets its counter)"""
        import ctypes
        a = t.args
        sp = a["spec"]
        k = self._general(sp)
        tab = k["tabs"].get(t.id)
        if tab is None:
            separate_merge = sp.get("merge_site") == "kernel"
            workspace = a.get("workspace", {})
            if "workspace:ws" in workspace:
                ws = self.buf[workspace["workspace:ws"]]
                cnt = None if separate_merge else self.buf[workspace["workspace:cnt"]]
            else:                                   # saved plans without constructed workspaces
                ws = torch.zeros(max(1, sp["ws_floats"]), dtype=torch.float32, device=self.device)
                cnt = None if separate_merge else torch.zeros(max(1, sp["cnt"]), dtype=torch.int32, device=self.device)
            ins = [self._kin(t, n) for n in sp["inputs"]]
            outs = [self.buf[a["states"][n] if n in a.get("states", {}) else a["outs"][n]] for n in sp["outputs"]]
            from autokernel.codegen.general import adapter_words, progress_contract
            ptrs = [self.mc_ptr(a["ins"][n], a["mc"][n]["block_rows"]) if n in a.get("mc", {}) else x.data_ptr()
                    for n, x in zip(sp["inputs"], ins)]
            ptrs += [self.mc_ptr(a["outs"][n], a["mcst"][n]["block_rows"]) if n in a.get("mcst", {}) else x.data_ptr()
                     for n, x in zip(sp["outputs"], outs)]
            ptrs += [ws.data_ptr(), 0 if cnt is None else cnt.data_ptr()]
            src = {}
            staged_rows = set()
            for n, mode in (sp.get("src_modes") or {}).items():
                if mode == "staged":                 # the fused stream: CE copies flag (sorted peer slot, chunk) = 1
                    flag = workspace.get(f"staged:{sp['inputs'].index(n)}:flags")
                    if flag is not None:
                        sd = a["input_edges"][n]["body"]["args"]
                    else:                             # lowered plans with the original single-operand binding
                        sd = a.get("staged")
                        if sd is None or sd["t"] != n:
                            raise ValueError(f"{t.id}: staged input {n} has no bound flags")
                        flag = sd["flags"]
                    staged_rows.add(sd["block_rows"])
                    src[n] = dict(flags=self.buf[flag].data_ptr(), epoch=self.symm.one.data_ptr(), blk=sd["block_rows"],
                                  chunks=sd["chunks"], self=self.rank, n=self.world, sorted_slots=1)
                elif mode == "lamport":              # the one-shot Lamport exchange inside the kernel (3-slot buffers)
                    i = sp["inputs"].index(n)
                    lb, plb, meta = self._lamport_general(t, i, ins[i].numel(), sp["grid"])
                    src[n] = dict(flags=lb.data_ptr(), peer=plb.data_ptr(), epoch=meta.data_ptr(), blk=ins[i].numel(),
                                  self=self.rank, n=self.world)
                elif mode in ("peer", "peer_sum", "peer_axis"):
                    bid = a["ins"][n]
                    tabs = self.__dict__.setdefault("_gptab", {})
                    table = workspace.get(f"peer:{sp['inputs'].index(n)}")
                    key = table or bid
                    if key not in tabs:
                        ptrs_ = [self.buf[bid].data_ptr() if j == self.rank else self.peer_buf[bid][j].data_ptr()
                                 for j in range(self.world)]
                        if table is not None:
                            tabs[key] = self.buf[table]
                            tabs[key].copy_(torch.tensor(ptrs_, dtype=torch.int64, device="cpu"))
                        else:
                            tabs[key] = torch.tensor(ptrs_, dtype=torch.int64, device=self.device)
                    src[n] = dict(peer=tabs[key].data_ptr(), n=self.world, self=self.rank)
                    if mode == "peer":
                        src[n]["blk"] = a["peer_rows"][n]
            dst = {}
            for n, mode in (sp.get("dst_modes") or {}).items():
                if mode == "progress":
                    rows = progress_contract(sp, n).shape[0] // self.world
                    dst[n] = dict(prog=self.buf[a["progress"][n]].data_ptr(), blk=rows, self=self.rank, n=self.world)
            # Older emitted kernels use one absolute offset. Zero is aligned to all their axes.
            rot = self.rank * next(iter(staged_rows)) if sp.get("rotate") and len(staged_rows) == 1 else 0
            ptrs += adapter_words(sp["inputs"], sp["outputs"], src=src, dst=dst, rot=rot,
                                  err=self.symm.err.data_ptr() if self.symm is not None else 0)
            base = sp["mask_bases"][self.rank] if "mask_bases" in sp else [0] * sp.get("nbase", 2)
            tab = k["tabs"][t.id] = ((ctypes.c_ulonglong * len(ptrs))(*ptrs), (ctypes.c_longlong * len(base))(*base),
                                    len(base), ws, cnt, ins)
        else:
            for n, x in zip(sp["inputs"], tab[5]):
                y = self._kin(t, n)
                if y.data_ptr() != x.data_ptr():
                    raise RuntimeError(f"{t.id}: input {n} moved between steps")
        if {"peer_sum", "peer_axis", "mc_reduce"} & set((sp.get("src_modes") or {}).values()):
            bars = self.__dict__.setdefault("_task_barriers", {})          # its own barrier object (interp.run_task)
            if t.id not in bars:
                bars[t.id] = self._barrier(a.get("workspace", {}))
            bars[t.id]()                             # every rank's partial is complete before anyone reads it
        args = [tab[0], tab[1], tab[2]]
        if "persistent" in sp:
            args.append(min(sp["grid"], self._sms(t)) if sp["persistent"] else sp["grid"])
        rc = k["launch"](*args, torch.cuda.current_stream().cuda_stream)
        if rc != 0:
            raise RuntimeError(f"{t.id}: general kernel launch returned {rc}")

    def run_program(self, t):
        """a persistent program task (lower.Lowering.program_task): the members' general-engine kernels as one
        persistent kernel (codegen/program.py). Constructed tasks bind the saved event graph, schedule and arena tables;
        legacy tasks derive their graph from member geometry. The queue scheduler needs no co-residency of the grid."""
        from types import SimpleNamespace

        from autokernel.codegen.program import ProgramKernel
        from autokernel.search.program import SpecBody, build_program, program_from_json
        st = self.__dict__.setdefault("_progs", {}).get(t.id)
        mts = [SimpleNamespace(id=f"{t.id}#{i}", args=ma) for i, ma in enumerate(t.args["program"])]
        if st is None:
            bodies = [SpecBody(m.args["ops"][0], m.args["spec"], tuple(m.args["spec"]["inputs"]), tuple(m.args["spec"]["outputs"]))
                      for m in mts]
            call = dict(self.op_frags[t.id].body.args) if t.id in self.op_frags else None
            if call is not None:
                prog = program_from_json(call["program"], bodies)
            else:
                edges = []
                for j, mb in enumerate(mts):
                    for i in range(j):
                        for n in mts[i].args["outs"]:
                            if n in mb.args["ins"] and mb.args["ins"][n] == mts[i].args["outs"][n]:
                                edges.append((i, j, n))
                nprog = self._sms(t)
                prog, _ = build_program(bodies, edges, nprog, sched="queue")
            pk = ProgramKernel(prog)
            per, keep = [], []
            for m in mts:
                ins = {n: self._kin(m, n) for n in m.args["spec"]["inputs"]}
                outs = {n: self.buf[m.args["outs"][n]] for n in m.args["spec"]["outputs"]}
                per.append((ins, outs, {}, {}))
                keep.append([x.data_ptr() for x in ins.values()])
            if self.symm is None:
                from autokernel.runtime.sync import Symm
                self.symm = Symm()
            workspaces = [(self.buf[m.args["workspace"]["workspace:ws"]], self.buf[m.args["workspace"]["workspace:cnt"]])
                          if "workspace" in m.args else None for m in mts]
            storage = {name: self.buf[bid] for name, bid in t.args.get("workspace", {}).items()} if call is not None else None
            pk.bind(per, self.device, self.symm.err.data_ptr(), workspaces=workspaces, storage=storage,
                    tables=call["tables"] if call is not None else None, rank=self.rank)
            st = self._progs[t.id] = (pk, keep)
        else:
            pk, keep = st
            for m, ptrs in zip(mts, keep):
                if [self._kin(m, n).data_ptr() for n in m.args["spec"]["inputs"]] != ptrs:
                    raise RuntimeError(f"{t.id}: a member input moved between steps")
        pk(stream=torch.cuda.current_stream().cuda_stream, err=self.symm.err.data_ptr(), sched="queue",
           delay_ns=getattr(self, "prog_delay_ns", 0))

    def run_kernel(self, t):
        a = t.args
        if "program" in a:
            return self.run_program(t)
        if "frag" in a:
            self._check_input_storage(t)
        sp = a["spec"]
        aw = a.get("adam_step")
        if aw is not None:                               # this step's count, before the Adam kernel reads it
            self.adam_steps[aw].add_(1)
        if sp.get("kind") == "general":
            return self.run_general(t)
        if sp.get("kind") == "ew":
            k = self._ew(sp)
            bufs = {**a["ins"], **a["outs"]}
            rr = a.get("rread", {})
            mc_in, mc_out = a.get("mc", {}), a.get("mcst", {})
            states = a.get("states", {})
            ptrs, xs = [], {}
            for n in sp["names"]:
                if n in states or (aw is not None and n == f"{aw}:step"):
                    x = self.buf[states[n]] if n in states else self.adam_steps[aw]
                    x = x.view(tuple(sp["shapes"][n]))       # leaf-axis shape (composite parameter axes split)
                    xs[n] = x
                    ptrs.append(x.data_ptr())
                    continue
                if n in mc_in or n in mc_out:               # the multicast address of this rank's rows
                    blk = (mc_in.get(n) or mc_out.get(n))["block_rows"]
                    x = self.buf[bufs[n]]
                    ptrs.append(self.mc_ptr(bufs[n], blk))
                    if n in mc_in:
                        xs[n] = x[self.rank * blk:(self.rank + 1) * blk] if blk else x       # strides of the local rows
                        xs[n] = xs[n].view(tuple(sp["shapes"][n]))
                    continue
                if n in rr:                                 # every rank's partial, in rank order
                    workspace = a.get("workspace", {}).get(f"peer:{sp['names'].index(n)}")
                    key = ("rr", workspace or bufs[n])
                    tabt = self.ptabs.get(key)
                    if tabt is None:
                        own = self.buf[bufs[n]]
                        ptrs_ = [own.data_ptr() if j == self.rank else self.peer_buf[bufs[n]][j].data_ptr()
                                 for j in range(self.world)]
                        if workspace is not None:
                            tabt = self.buf[workspace]
                            tabt.copy_(torch.tensor(ptrs_, dtype=torch.int64, device="cpu"))
                        else:
                            tabt = torch.tensor(ptrs_, dtype=torch.int64, device=self.device)
                        self.ptabs[key] = tabt
                    ptrs.append(tabt.data_ptr())
                else:
                    x = self._input(a["ins"][n], a.get("views", {}).get(n, {})) if n in a["ins"] else self.buf[bufs[n]]
                    if x.dim() and x.stride(-1) != 1:          # read strided views in place unless the inner axis is
                        x = self._kin(t, n)                    # strided too (then a per-task contiguous copy)
                    shp = tuple(sp["shapes"][n])
                    if tuple(x.shape) != shp:
                        # buffers store composite axes as one dim (Wo [hd, e]); the kernel indexes leaf axes (h, d, e):
                        # view in place (the strides passed below are the leaf axes'), else a contiguous copy
                        try:
                            x = x.view(shp)
                        except RuntimeError:
                            x = (self._kin(t, n) if n in a["ins"] else x.contiguous()).reshape(shp)
                    xs[n] = x
                    ptrs.append(x.data_ptr())
            ws = 0
            if sp.get("mode") == "col":
                if "workspace:ws" in a.get("workspace", {}):
                    ws = self.buf[a["workspace"]["workspace:ws"]].data_ptr()
                else:
                    if "ws" not in k:
                        k["ws"] = torch.empty(sp["col"]["ws_floats"], dtype=torch.float32, device=self.device)
                    ws = k["ws"].data_ptr()
            ptrs.append(ws)
            if rr or mc_in:
                fl = next(iter(rr.values())) if rr else next(iter(mc_in.values()))["flags"]
                if "workspace:meta" in a.get("workspace", {}):
                    bid = a["workspace"]["workspace:meta"]
                    meta = self.buf[bid]
                    ready = k.setdefault("meta_ready", set())
                    if bid not in ready:
                        meta[0], meta[1] = self.rank, self.world
                        ready.add(bid)
                else:
                    if "meta" not in k:
                        k["meta"] = torch.tensor([self.rank, self.world], dtype=torch.int32, device=self.device)
                    meta = k["meta"]
                ptrs += [self.buf[fl].data_ptr(), self.ptab(fl, a.get("workspace", {}).get("workspace:flag_peers")).data_ptr(),
                         self.symm.err.data_ptr(), meta.data_ptr()]
            elif sp.get("lamport"):
                ptrs += self._lamport_slots(t, sp)
            else:
                ptrs += [0, 0, 0, 0]
            from autokernel.codegen.skeletons.ew import stride_tail
            ptrs += stride_tail(sp["names"], sp["io"], set(rr), xs)
            ptrs = tuple(ptrs)
            if "workspace:args" in a.get("workspace", {}):
                tab = self.buf[a["workspace"]["workspace:args"]]
                key = ("task", t.id)
                if k["tabs"].get(key) != ptrs:
                    tab.copy_(torch.tensor(ptrs, dtype=torch.int64, device="cpu"))
                    k["tabs"][key] = ptrs
            else:
                tab = k["tabs"].get(ptrs)
                if tab is None:
                    tab = torch.tensor(list(ptrs), dtype=torch.int64, device=self.device)
                    k["tabs"][ptrs] = tab
            rc = k["launch"](tab.data_ptr(), int(sp["grid_hint"]), torch.cuda.current_stream().cuda_stream)
            if rc != 0:
                raise RuntimeError(f"{sp['fn']} launch returned {rc}")
            return
        if sp.get("kind") == "dual":
            from autokernel.codegen.skeletons.gemm import DualGemmKernel
            hk = int(sp.get("hooks", 0) or 0)
            key = ("dual", sp["BM"], sp["BN"], sp["BK"], sp["STAGES"], tuple(sp["exprs"]), tuple(tuple(f) for f in sp["fields"]), hk)
            k = self.gen.get(key)
            if k is None:
                k = DualGemmKernel(sp["BM"], sp["BN"], sp["BK"], sp["STAGES"], sp["exprs"], [tuple(f) for f in sp["fields"]], hooks=hk)
                k.set_device(self.rank)
                self.gen[key] = k
            b = {n: self._kin(t, n) for n in a["ins"]}
            b.update({n: self.buf[bid] for n, bid in a["outs"].items()})
            M, N, K = sp["M"], sp["N"], sp["K"]
            st = a.get("staged")
            hook_kw = {}
            if st:                                   # all-gather of the shared A operand absorbed by staged waits
                b[sp["A"]] = self.buf[st["G"]]
                tpb = self._staged_tpb(st, M, sp["BM"])
                hook_kw = dict(flags=self.buf[st["flags"]].data_ptr(), epoch=self.symm.one.data_ptr(), err=self.symm.err.data_ptr(),
                               rank=self.rank, world=self.world, t_per_block=tpb,
                               ch_t=st["ch_t"] if "ch_t" in st else max(1, tpb // st["chunks"]), rot=self.rank * tpb)
            epi = [(b[name].reshape(M, N), N) if kind == "rc" else (b[name].reshape(-1), 0) for name, _, kind in sp["fields"]]
            k(b[sp["A"]].reshape(M, K), b[sp["B1"]].reshape(K, N), b[sp["B2"]].reshape(K, N), [b[o].reshape(M, N) for o in sp["outs"]],
              M, N, K, epi=epi, gm=int(sp.get("gm", 8) or 8), stream=torch.cuda.current_stream().cuda_stream,
              sms=self._sms(t), **hook_kw)
            return
        if sp.get("kind") == "skinny":
            from autokernel.codegen.skeletons.skinny import SkinnyKernel
            key = ("skinny", tuple(sorted((k2, str(v2)) for k2, v2 in sp.items())))
            k = self.gen.get(key)
            if k is None:
                k = SkinnyKernel(sp)
                k.set_device(self.rank)
                self.gen[key] = k

            def inp(n):                                     # strided views go in as (pointer, leading dim)
                return self._input(a["ins"][n], a.get("views", {}).get(n, {}))
            k(inp(sp["A"]), [inp(n) for n in sp["Bs"]], [self._kin(t, n) for n in sp["kfields"]], [inp(n) for n in sp.get("afields", [])],
              [self._kin(t, f[0]) for f in sp["fields"]], [self.buf[a["outs"][o["name"]]] for o in sp["outs"]],
              stream=torch.cuda.current_stream().cuda_stream, ws_key=t.id,
              ws=self.buf[a["workspace"]["workspace:ws"]] if "workspace" in a else None)
            return
        if sp.get("kind") == "decode":
            from autokernel.codegen.skeletons.decode import DecodeKernel
            key = ("decode", tuple(sorted((k2, str(v2)) for k2, v2 in sp.items())))
            k = self.gen.get(key)
            if k is None:
                k = DecodeKernel(sp)
                k.set_device(self.rank)
                self.gen[key] = k
            b = {n: self._kin(t, n) for n in a["ins"]}
            b.update({n: self.buf[bid] for n, bid in a["outs"].items()})
            k(b[sp["Q"]], b[sp["K"]], b[sp["V"]], b[sp["O"]], b[sp["L"]] if sp.get("L") else None,
              stream=torch.cuda.current_stream().cuda_stream, ws_key=t.id,
              ws=self.buf[a["workspace"]["workspace:ws"]] if "workspace" in a else None)
            return
        if sp.get("kind") == "attn":
            from autokernel.codegen.skeletons.attn import AttnKernel
            key = ("attn", tuple(sorted((k2, str(v2)) for k2, v2 in sp.items())))
            k = self.gen.get(key)
            if k is None:
                k = AttnKernel(sp)
                k.set_device(self.rank)
                self.gen[key] = k
            b = {n: self._kin(t, n) for n in a["ins"]}
            b.update({n: self.buf[bid] for n, bid in a["outs"].items()})
            k(b[sp["Q"]], b[sp["K"]], b[sp["V"]], b[sp["O"]], b[sp["L"]] if sp.get("L") else None,
              stream=torch.cuda.current_stream().cuda_stream, sms=self._sms(t))
            return
        if sp.get("kind") == "mirage":                  # a Mirage µGraph kernel (MirageProvider, ablation (e))
            from autokernel.search import mirage as MG
            k = self.gen.get(("mirage", t.id))
            b = {n: self._kin(t, n) for n in a["ins"]}     # every call: a strided view's per-task copy is refreshed
            if k is None:                                    # (same buffer, so the kernel's bound pointers stay valid)
                BM = MG.bl_mirage()
                ms = MG.mspec(sp)
                BM.compile_specs([ms])
                out = self.buf[a["outs"][sp["out"]]]
                M, N = sp["geo"]["M"], sp["geo"]["N"]
                kern = BM.MKernel(ms, MG.operands(sp, b))
                d = kern.info["output_directives"][0]
                direct = list(d["shape"]) == [M, N] and list(d["strides"]) == [N, 1]
                if direct:                               # Mirage writes straight into the plan's buffer
                    kern = BM.MKernel(ms, MG.operands(sp, b), outs=[out.view(M, N)])
                k = self.gen[("mirage", t.id)] = (kern, direct, out)
            kern, direct, out = k
            o = kern()[0]
            if not direct:
                out.view(o.shape).copy_(o)
            return
        if sp.get("kind") == "grouped":
            from autokernel.codegen.skeletons import grouped as SG
            source = sp.get("src")
            if source is not None:
                key = ("grouped", source)
            else:
                key = ("grouped", tuple(sorted((k2, str(v2)) for k2, v2 in sp.items()
                                               if k2 in SG.CFG_KEYS + ("expr", "fields"))))
            k = self.gen.get(key)
            if k is None:
                k = SG.GroupedKernel(sp)
                k.set_device(self.rank)
                self.gen[key] = k
            b = {n: self._kin(t, n) for n in a["ins"]}
            b.update({n: self.buf[bid] for n, bid in a["outs"].items()})
            wsd = self.__dict__.setdefault("_gws", {})

            def ws(name, shape):                     # per-task sorted-row workspace (static shape: graph capture safe)
                if sp.get("indexed") and "frag" in a:
                    w = self.buf[a["workspace"][f"grouped:rows:{name}"]]
                    if tuple(w.shape) != tuple(shape):
                        raise ValueError(f"{t.id}: packed rows for {name} differ from the selected allocation")
                    return w
                w = wsd.get((t.id, name))
                if w is None or tuple(w.shape) != tuple(shape):
                    w = wsd[(t.id, name)] = torch.empty(shape, dtype=torch.bfloat16, device=self.device)
                return w
            SG.run(sp, k, b, ws, torch.cuda.current_stream().cuda_stream)
            return
        if sp.get("kind", "gemm") != "gemm":
            raise NotImplementedError(sp.get("kind"))
        buf = {n: self._kin(t, n) for n in a["ins"]}
        buf.update({n: self.buf[b] for n, b in a["outs"].items()})
        M, N, K = sp["M"], sp["N"], sp["K"]
        st = a.get("staged")
        hook_kw = {}
        if st:                                       # all-gather absorbed: A is the gathered (staging) buffer
            buf[sp["A"]] = self.buf[st["G"]]
            tpb = self._staged_tpb(st, M, sp["BM"])
            hook_kw = dict(flags=self.buf[st["flags"]].data_ptr(), epoch=self.symm.one.data_ptr(), err=self.symm.err.data_ptr(),
                           rank=self.rank, world=self.world, t_per_block=tpb,
                           ch_t=st["ch_t"] if "ch_t" in st else max(1, tpb // st["chunks"]), rot=self.rank * tpb)
        A = buf[sp["A"]].reshape(M, K)
        B = buf[sp["B"]].reshape(N, K) if sp["b_kmajor"] else buf[sp["B"]].reshape(K, N)
        out = buf[sp["out"]].reshape(M, N)
        epi = []
        for name, ctype, kind in sp["fields"]:
            x = buf[name]
            if kind == "rc":
                epi.append((x.reshape(M, N), N))
            else:
                epi.append((x.reshape(-1), 0))
        k = self._kernel(sp)
        k(A, B, out, M, N, K, epi=epi, gm=int(sp.get("gm", 8) or 8), stream=torch.cuda.current_stream().cuda_stream,
          sms=self._sms(t), split=int(sp.get("split", 1) or 1),
          ws=self.buf[a["workspace"]["workspace:ws"]] if "workspace:ws" in a.get("workspace", {}) else None, **hook_kw)


def layout_from_str(g, t, s):
    """the Layout of a buffer's layout string (str(Layout): 'a:S(s,zigzag+3)/b:P(sum)')"""
    from autokernel.mesh.ir import Dist, Layout, State
    per = []
    for part in s.split("/"):
        u, st = part.split(":", 1)
        if st == "R":
            per.append((u, State("R")))
        elif st.startswith("P("):
            per.append((u, State("P", merge=st[2:-1])))
        else:
            inner = st[2:-1].split(",")
            axis = inner[0]
            kind, rot = "block", 0
            if len(inner) > 1:
                d = inner[1]
                if "+" in d:
                    d, r = d.split("+")
                    rot = int(r)
                kind = d
            if len(inner) == 1 and "+" in axis:
                axis, r = axis.split("+")
                rot = int(r)
            per.append((u, State("S", axis, Dist(kind, "", rot))))
    return Layout(t, "mesh", tuple(sorted(per)))
