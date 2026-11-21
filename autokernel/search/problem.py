"""The outer problem: the placement problem of search/mesh_problem.py (tilings, resident layouts,
transfers / async windows, keep / ext / recompute, memory) plus one candidate per priced kappa =
(fusion window, joint mesh tiling, boundary spec).  A window candidate covers all its member ops (cover rows),
consumes its boundary inputs in the required layouts (needs), produces only the tensors its kernel writes
(internal tensors are never materialized: no memory, no transfer source), and absorbs the transfers of its
hooks (fused needs: staged gather, partial read; a pushed output is produced row-sharded).

Generated kernels replace the hand-written Triton templates (fused_stream / fused_push / fused_rread);
those stay available only as an ablation (`templates=True`)."""
from __future__ import annotations

import math
import time
from collections import Counter
from dataclasses import dataclass, field

from autokernel.mesh.ir import alloc_bytes, bytes_local
from autokernel.mesh.schedule import order
from autokernel.search import mesh_problem as P4
from autokernel.search.mesh_problem import Cand, load_calib

from autokernel.search.boundary import Sources, boundary_specs, joint_tilings, lower_bound, unfused_price, windows
from autokernel.search.providers import GenProvider, LibProvider
from autokernel.search.windows import window_anchor

LIB_REALIZATIONS = ("lib", "async", "stream_lib", "push_lib")          # library leaves + chunked-library overlap
TEMPLATE_REALIZATIONS = ("fused_stream", "fused_push", "fused_rread")   # hand-written Triton templates (ablation only)


@dataclass
class SearchStats:
    windows: int = 0
    by_size: Counter = field(default_factory=Counter)
    pairs: int = 0                     # (window, joint tiling)
    kappas: int = 0                    # (window, tiling, boundary spec)
    pruned_lb: int = 0
    priced: int = 0
    no_plan: int = 0
    added: int = 0
    secs_enum: float = 0.0
    secs_price: float = 0.0
    secs_build: float = 0.0
    inner_keys: int = 0
    inner_hits: int = 0

    def describe(self):
        return (f"windows {self.windows} {dict(sorted(self.by_size.items()))}  (c,tau) {self.pairs}  kappa {self.kappas}  "
                f"LB-pruned {self.pruned_lb}  priced {self.priced}  no-plan {self.no_plan}  added {self.added}  "
                f"inner keys {self.inner_keys} (hits {self.inner_hits})  enum {self.secs_enum:.1f}s  "
                f"price {self.secs_price:.1f}s  build {self.secs_build:.1f}s")


def build(g, m, tab, gen: GenProvider = None, max_ops=8, max_dots=2, sizes=None, templates=False, rho=0.0,
          realizations=None, tiling_filter=None, input_layouts=None, mem_cap=float("inf"), d_max=3,
          output_layouts=None, allow_recompute=False, calib=None, verbose=False, hooks=True, mirage=None, space=None,
          resident_filter=None, periodic=False):
    """gen=None: library provider only (exactly mesh_problem.build with the same realizations).  hooks=False: generated
    kernels only with all-local boundaries (ablation: communication by NCCL / copy engines only).
    mirage: a search.mirage.MirageProvider -- Mirage's µGraph kernels as further window candidates (an ablation)"""
    t_start = time.time()
    st = SearchStats()
    calib = load_calib(m) if calib is None else calib
    cal_lib = calib.get("lib", 1.0)
    reals = tuple(realizations) if realizations is not None else (LIB_REALIZATIONS + (TEMPLATE_REALIZATIONS if templates else ()))
    seq = order(g)

    def extra(g_, cands, by_op, pos, fixed_inputs):
        LibProvider.tag(cands)
        if gen is None and mirage is None:
            return
        if gen is not None:
            # the optimizer: a generated Adam kernel next to the library one for every resident layout of the parameter
            # (the same tiling and boundary layouts; the MILP ties the layout's candidates to the residency choice)
            from autokernel.search.boundary import Kappa, Window
            for i0 in range(len(cands)):
                c0 = cands[i0]
                op = g_.op_by_name(c0.op)
                if op.phase != "opt" or op.spec.get("fn") != "adam":
                    continue
                w = Window((op.name,), "opt", tuple(op.inputs), (), tuple(op.outputs), tuple(op.outputs), 0)
                k = Kappa(w, {op.name: c0.tiling}, dict(c0.ins), dict(c0.outs))
                e = gen.price(g, k)
                if e is None:
                    continue
                c = Cand(op.name, c0.tiling, c0.seg, e.price, dict(c0.ins), dict(c0.outs), dict(c0.out_bytes), {}, e.link_load, {})
                c.provider, c.kernel, c.window, c.kappa, c.lb, c.unfused = "gen", e, (op.name,), k, 0.0, c0.time
                idx = len(cands)
                cands.append(c)
                by_op[op.name].append(idx)
                st.added += 1
        t0 = time.time()
        src = Sources(g, fixed_inputs, tiling_filter)
        if space is not None and getattr(space, "windows", "consecutive") == "convex":
            from autokernel.search.windows import convex_windows
            ws = convex_windows(g, seq, max_ops=getattr(space, "max_window_ops", None), max_dots=max_dots)
        else:
            ws = windows(g, seq, max_ops=max_ops, max_dots=max_dots, sizes=sizes)
        st.windows = len(ws)
        st.by_size = Counter(w.size for w in ws)
        for w in ws:
            seg = pos[window_anchor(g, w.ops, seq)]
            for tl in joint_tilings(g, w, tiling_filter):
                st.pairs += 1
                for k in boundary_specs(g, m, w, tl, src, caps_off=getattr(space, "caps_off", ())):
                    if not hooks and k.hooks:
                        continue
                    st.kappas += 1
                    if mirage is not None:
                        em = mirage.price(g, k)
                        if em is not None:
                            c = Cand(w.ops[0], tl[w.ops[0]], seg, em.price, dict(k.ins), dict(k.outs),
                                     {o: alloc_bytes(g, lay) for o, lay in k.outs.items()}, dict(k.modes), 0.0,
                                     {o: tl[o] for o in w.ops[1:]})
                            c.provider, c.kernel, c.window, c.kappa, c.lb, c.unfused = "mirage", em, w.ops, k, 0.0, 0.0
                            idx = len(cands)
                            cands.append(c)
                            for o in w.ops:
                                by_op[o].append(idx)
                            st.added += 1
                    if gen is None:
                        continue
                    lb = lower_bound(g, m, k)
                    ref = unfused_price(g, m, tab, k, cal_lib)
                    if mem_cap == float("inf") and lb >= (1 + rho) * ref:
                        st.pruned_lb += 1
                        continue
                    t1 = time.time()
                    e = gen.price(g, k)
                    st.secs_price += time.time() - t1
                    st.priced += 1
                    if e is None:
                        st.no_plan += 1
                        continue
                    c = Cand(w.ops[0], tl[w.ops[0]], seg, e.price, dict(k.ins), dict(k.outs),
                             {o: alloc_bytes(g, lay) for o, lay in k.outs.items()}, dict(k.modes), e.link_load,
                             {o: tl[o] for o in w.ops[1:]})
                    c.provider, c.kernel, c.window, c.kappa, c.lb, c.unfused = "gen", e, w.ops, k, lb, ref
                    idx = len(cands)
                    cands.append(c)
                    for o in w.ops:
                        by_op[o].append(idx)
                    st.added += 1
        st.secs_enum = time.time() - t0 - st.secs_price
        st.inner_keys, st.inner_hits = (gen.misses, gen.hits) if gen is not None else (0, 0)
        if verbose:
            print(st.describe())
    p = P4.build(g, m, tab, mem_cap=mem_cap, d_max=d_max, realizations=reals, input_layouts=input_layouts,
                 allow_recompute=allow_recompute, tiling_filter=tiling_filter, calib=calib, output_layouts=output_layouts,
                 extra_candidates=extra, extra_xfer=lamport_ag_xfers if (gen is not None and hooks) else None, space=space,
                 resident_filter=resident_filter, periodic=periodic)
    st.secs_build = time.time() - t_start
    p.search_stats = st
    p.gamma_at = _class_gamma(g, m, p)
    p.extra_rows = _slot_rows
    return p


LAMPORT_AG_MAX_SHARD = 8 << 20          # bytes per rank (the kernel's launch shape: <= 528 CTAs x 256 threads x 4 vectors)


def lamport_ag_xfers(g, t, rs, src, dst, m):
    """the one-shot Lamport all-gather as a further realization of a plain transfer (mesh_problem.build extra_xfer):
    a single block all-gather of a bf16 tensor over the whole (1-D) mesh, the gathered layout [outer, W, inner] with
    inner in 16-byte vectors, shard <= LAMPORT_AG_MAX_SHARD"""
    from autokernel.price.steps import exchange_time
    from autokernel.runtime.shapes import axis_dim, local_shape
    from autokernel.mesh.ir import bytes_local
    from autokernel.mesh.schedule import Realization
    if rs.pattern != "all_gather" or len(g.mesh.dims) != 1:
        return []
    ax = next(st.axis for u in rs.group for st in [rs.src.state(u)] if st.kind == "S")
    if any(rs.src.state(u).dist.kind != "block" for u in rs.group):
        return []
    if g.tensors[t].dtype != "bf16":
        return []
    try:
        shp = local_shape(g, t, src)
        d = axis_dim(g, t, ax)
    except (KeyError, AttributeError):
        return []
    inner = math.prod(shp[d:])
    sb = bytes_local(g, src)
    if inner % 8 or sb > LAMPORT_AG_MAX_SHARD or sb != 2 * math.prod(shp):
        return []
    return [(Realization("lamport_ag"), exchange_time(sb, g.mesh.world, m))]


# kernel boundary hooks with in-kernel waits: the kernel holds every SM (one co-resident wave) while spinning on a peer
WAIT_HOOKS = {"lamport", "partials", "staged_wait"}
INTERFERER = {"async": "nccl_ag", "copy_ce": "ce_pull", "copy_sm": "sm_pull_132"}


def _victim(g, op):
    """contention class of an op's kernel (machine table rows): tensor-core GEMM (large / small) or bandwidth-bound"""
    if op.kind in ("einsum", "grouped_einsum", "attention", "attention_bwd"):
        axes = {a for t in list(op.inputs) + list(op.outputs) for a in g.tensors[t].axes}
        if op.kind.startswith("attention") and min(g.axes[a].size for a in g.tensors[op.inputs[0]].axes) <= 16:
            return "hbm_528"                              # decode attention streams the KV cache
        size = 1
        for a in axes:
            size *= max(1, g.axes[a].size) if not g.axes[a].parts else 1
        return "gemm_4096" if size >= 2048 ** 3 else "gemm_1024"
    return "hbm_528"


def _class_gamma(g, m, p):
    """gamma(segment, transfer): the slowdown of the segment's kernel class under the transfer's interferer kind
    (machine contention table); the global gamma where the table has no entry"""
    cache = {}

    def gamma_at(s, xf):
        key = (s, xf.real.kind)
        if key not in cache:
            k = f"{_victim(g, g.op_by_name(p.seq[s]))}|{INTERFERER.get(xf.real.kind, 'nccl_ag')}"
            cache[key] = m.contention[k] if k in getattr(m, "contention", {}) else p.gamma
        return cache[key]
    return gamma_at


def _slot_rows(p, model, x, y):
    """SM-slot rows: a generated kernel that spins in-kernel on a peer occupies every SM; a NCCL
    collective issued asynchronously into its segment needs SMs too and the two can wait on each other across
    ranks -- never both: x_kappa + y_r <= 1"""
    S_ = len(p.seq)
    spans = []
    for i, xf in enumerate(p.xfers):
        if xf.real.kind != "async":
            continue
        if xf.real.deferred:
            lo, hi = xf.p_seg + 1, min(S_ - 1, xf.p_seg + xf.real.depth)
        else:
            lo, hi = xf.c_first - xf.real.depth, xf.c_first - 1
        spans.append((i, lo, hi))
    n = 0
    for ci, c in enumerate(p.cands):
        k = getattr(c, "kappa", None)
        if getattr(c, "provider", "lib") != "gen" or k is None or not ({h.kind for h in k.hooks} & WAIT_HOOKS):
            continue
        for i, lo, hi in spans:
            if lo <= c.seg <= hi:
                model.addConstr(x[ci] + y[i] <= 1, name=f"slot[{ci},{i}]")
                n += 1
    p.slot_rows = n


def describe(p, sol, kernels=True):
    """the chosen covering: one line per candidate (window or op), its provider and price, the kernel plan"""
    lines = []
    seen = set()
    for op in p.seq:
        ci = sol["pick"][op]
        if ci in seen:
            continue
        seen.add(ci)
        c = p.cands[ci]
        prov = getattr(c, "provider", "lib")
        win = getattr(c, "window", (c.op,))
        md = ",".join(f"{t}:{v}" for t, v in c.modes.items())
        head = f"{'+'.join(win):40s} {prov:3s} {c.tiling.describe():14s} {c.time * 1e6:9.1f} us" + (f"  link {c.link * 1e6:.1f}" if c.link else "") + \
            (f"  [{md}]" if md else "")
        if prov == "gen":
            head += f"  (unfused lib {c.unfused * 1e6:.1f}, LB {c.lb * 1e6:.1f})"
        lines.append(head)
        if kernels and prov == "gen" and c.kernel is not None:
            lines.append(f"    {c.kernel.variant}  {c.kernel.plan.describe()}")
    for k, i in sol["real"].items():
        if i is None:
            continue
        xf = p.xfers[i]
        if xf.real.kind not in ("ident",):
            lines.append(f"  xfer {xf.tensor:12s} {xf.phase:3s} {str(xf.src):>12s} -> {str(xf.dst):<12s} {xf.rs_desc:16s} "
                         f"{xf.real.kind}{xf.real.depth if xf.real.kind == 'async' else ''} {xf.time * 1e6:7.1f} us")
    return "\n".join(lines)


def chosen_windows(p, sol):
    out = []
    for ci in sorted(set(sol["pick"].values())):
        c = p.cands[ci]
        out.append((getattr(c, "window", (c.op,)), getattr(c, "provider", "lib"), c))
    return out
