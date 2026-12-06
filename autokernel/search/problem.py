"""The outer problem: the placement problem of search/mesh_problem.py (tilings, resident layouts,
transfers / async windows, keep / ext / recompute, memory) plus one candidate per priced kappa =
(fusion window, joint mesh tiling, boundary spec).  A window candidate covers all its member ops (cover rows),
consumes its boundary inputs in the required layouts (needs), produces only the tensors its kernel writes
(internal tensors are never materialized: no memory, no transfer source), and absorbs the transfers of its
hooks (fused needs: staged gather, partial read; a pushed output is produced row-sharded)."""
from __future__ import annotations

import math
import time
from collections import Counter
from dataclasses import dataclass, field

from autokernel.mesh.ir import alloc_bytes, bytes_local
from autokernel.mesh.schedule import order
from autokernel.search import mesh_problem as P4
from autokernel.search.mesh_problem import Cand

from autokernel.search.boundary import Sources, boundary_specs, joint_tilings, lower_bound, unfused_price
from autokernel.search.providers import GenProvider, LibProvider
from autokernel.search.windows import window_anchor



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
    eclasses: int = 0
    enodes: int = 0

    def describe(self):
        return (f"egraph {self.eclasses} classes / {self.enodes} nodes  "
                f"windows {self.windows} {dict(sorted(self.by_size.items()))}  (c,tau) {self.pairs}  kappa {self.kappas}  "
                f"LB-pruned {self.pruned_lb}  priced {self.priced}  no-plan {self.no_plan}  added {self.added}  "
                f"inner keys {self.inner_keys} (hits {self.inner_hits})  enum {self.secs_enum:.1f}s  "
                f"price {self.secs_price:.1f}s  build {self.secs_build:.1f}s")


@dataclass
class Structure:
    g: object                          # the extracted graph, its output aliases bound
    seq: list
    fixed: dict                        # input tensor -> Layout
    clusters: object                   # RepeatedGraph, None without a repeated structure
    sources: Sources
    windows: list
    groups: list                       # [(window, names of its class's first window -> its own)] per window class
    fold: object                       # search/cluster.Fold, None without a run of repeated blocks
    notes: list                        # why repeated blocks are not a run
    secs: float


def structure(g, input_layouts=None, output_layouts=None, fused=()):
    """What build prices, before any price: the graph over the e-graph's rewrites, its repeated structure, and the
    windows in their classes of occurrences -- one per op, plus the fused windows (op names) earlier proposal rounds
    formed (search/fusion.search)."""
    from autokernel.mesh.extract import _bind_output_aliases, expand as extract
    from autokernel.mesh.ir import replicated
    from autokernel.search import cluster
    from autokernel.search.boundary import _exported, _n_dots, _window
    from autokernel.search.repeated import RepeatedGraph
    from autokernel.search.space import D_MAX, MAX_WINDOW_DOTS
    from autokernel.search.windows import single_op_windows
    t0 = time.time()
    g = _bind_output_aliases(extract(g), output_layouts)
    seq = order(g)
    fixed = {t: (input_layouts or {}).get(t, replicated(g, t)) for t in g.inputs}
    clusters = RepeatedGraph(g, seq, fixed, output_layouts or {}, None, None)
    if not clusters.region_maps:
        clusters = None
    src = Sources(g, fixed, domain=clusters.tilings if clusters is not None else None)
    # fusion is decided per edge (search/fusion.py): a window per op, plus the windows proposal rounds formed
    ws = single_op_windows(g, seq, max_dots=MAX_WINDOW_DOTS)
    for names in fused:
        ops = [g.op_by_name(n) for n in names]
        ws.append(_window(g, ops, _exported(g, tuple(names)), sum(_n_dots(g, op) for op in ops)))
    groups = list(clusters.windows(ws, src)) if clusters is not None else [[(w, {})] for w in ws]
    folded, notes = None, []
    if clusters is not None:
        unused = P4._unused_statistics(g, output_layouts)
        folded = cluster.find(clusters, seq, groups, lambda n: P4.library_class_key(clusters, unused, n), D_MAX, notes)
    return Structure(g, seq, fixed, clusters, src, ws, groups, folded, notes, time.time() - t0)


def build(g, m, tab, input_layouts=None, output_layouts=None, mem_cap=float("inf"), verbose=False, fused=()):
    """The problem of graph g on machine m over the whole space (search/space.py): the graph-level rewrites of the
    e-graph, every contraction-free convex fusion window priced by the general kernel generator with its kernel-level
    rewrite variants, the per-op library candidates and transfer realizations, and subgraph clustering of the repeated
    structure.  mem_cap: per-GPU bytes; without a cap a generated window whose lower bound is not below its members'
    library price is pruned (sound only without a cap)."""
    t_start = time.time()
    from autokernel.mesh.ir import Illegal, Unsupported
    if len(g.mesh.dims) != 1:
        raise Unsupported("the search covers one-dimensional meshes: subgraph clustering (search/repeated.py) covers "
                          "no other")
    gen = GenProvider(m)
    parts = structure(g, input_layouts, output_layouts, fused)
    g, seq, clusters, fold = parts.g, parts.seq, parts.clusters, parts.fold
    if verbose:
        for run in (fold.runs if fold is not None else ()):
            print(f"cluster: {run.count} blocks of {run.period} segments from segment {run.start} in parts "
                  f"{[(start, length, step) for start, length, step in run.parts]}, reach {run.reach}, owners "
                  f"{sorted(run.owners)}, representative {run.rep} priced for {run.stands_for}; "
                  f"{sum(map(fold.owned, range(len(seq))))} of {len(seq)} segments owned, "
                  f"{len(fold.carriers)} carrier ops")
        for note in parts.notes:
            print("cluster:", note)
    st = SearchStats()
    st.eclasses, st.enodes = getattr(g, "_extraction_counts", (0, 0))

    def extra(g_, cands, by_op, pos, fixed_inputs):
        LibProvider.tag(cands)
        t0 = time.time()
        domain = clusters.tilings if clusters is not None else None
        src, ws = parts.sources, parts.windows
        st.windows = len(ws)
        st.by_size = Counter(w.size for w in ws)
        # enumeration in order; the generated kernels' pricing (the build's cost) is deferred to one batch that
        # AK_PRICE_WORKERS processes share, and the candidates are appended in the enumeration order either way
        raw = []                                        # ("cand", Cand) | ("gen", w, tl, seg, k)
        for group in parts.groups:
            if fold is not None and not all(fold.built(pos[o]) for o in group[0][0].ops):
                # a class whose first window lies in a block the representative stands for: another of its windows
                # in a built block leads it (its own twin in the representative's block stands for it), else none
                lead = next((occ for occ, _ in group if all(fold.built(pos[o]) for o in occ.ops)), None)
                if lead is None:
                    continue
                group = [(lead, {})] + [(occ, clusters.binding(lead.ops, occ.ops)) for occ, _ in group
                                        if occ is not lead]
            w = group[0][0]
            seg = pos[window_anchor(g, w.ops, seq)]
            for tl in joint_tilings(g, w, domain=domain):
                st.pairs += 1
                for k in boundary_specs(g, m, w, tl, src):
                    st.kappas += 1
                    raw.append(("gen", w, tl, seg, k, group))
        # every kappa's lower bound and unfused price (the prune), in the enumeration order: AK_PRICE_WORKERS processes
        # share them on a large window set (each a function of the graph and the kappa)
        bounds = iter(bounds_all(g, m, tab, [r[4] for r in raw if r[0] == "gen"]))
        jobs = []                                       # ("cand", Cand) | ("gen", w, tl, seg, k, lb, ref)
        for r in raw:
            if r[0] == "cand":
                jobs.append(r)
                continue
            lb, ref = next(bounds)
            # (a window of one op is kept: it is the unit fusion edges join, search/fusion.py)
            if mem_cap == float("inf") and lb >= ref and len(r[1].ops) > 1:
                st.pruned_lb += 1
                continue
            jobs.append(r + (lb, ref))
        pending = [j for j in jobs if j[0] == "gen"]
        t1 = time.time()
        priced = price_all(gen, g, [j[4] for j in pending]) if pending else []
        st.secs_price += time.time() - t1
        priced = iter(priced)
        for job in jobs:
            if job[0] == "cand":
                c = job[1]
            else:
                _, w, tl, seg, k, group, lb, ref = job
                e = next(priced)
                st.priced += 1
                if e is None:
                    st.no_plan += 1
                    continue
                c = Cand(w.ops[0], tl[w.ops[0]], seg, e.price, dict(k.ins), dict(k.outs),
                         {o: alloc_bytes(g, lay) for o, lay in k.outs.items()}, dict(k.modes), e.link_load,
                         {o: tl[o] for o in w.ops[1:]})
                c.provider, c.kernel, c.window, c.kappa, c.lb, c.unfused = "gen", e, w.ops, k, lb, ref
                c.frag = getattr(e, "frag", None)
                c.edges = getattr(e, "edges", ())
                if c.frag is not None:
                    for out, _ in dict(c.frag.body.args).get("output_aliases", ()):
                        c.out_bytes[out] = 0
                for edge in c.edges:
                    if edge.steps.source == "scatter":
                        c.out_bytes[edge.outs[0].tensor] = sum(b.bytes for b in edge.buffers if b.space == "local")
            if fold is not None and not all(fold.built(pos[o]) for o in c.window):
                raise Illegal(f"fold: the first window of a class, {c.window}, lies in a block that is not built")
            idx = len(cands)
            cands.append(c)
            for o in c.window:
                by_op.setdefault(o, []).append(idx)    # (a node with generated kernels only)
            st.added += 1
            if job[0] == "gen" and len(group) > 1:
                from autokernel.search.repeated import CandidateOccurrence

                c.repeat_key = idx
                for occurrence, names in group[1:]:
                    if fold is not None and not all(fold.built(pos[o]) for o in occurrence.ops):
                        continue                       # (a block its run's representative stands for)
                    placed = pos[window_anchor(g, occurrence.ops, seq)]
                    concrete = CandidateOccurrence(c, names, placed)
                    idx = len(cands)
                    cands.append(concrete)
                    for o in concrete.window:
                        by_op.setdefault(o, []).append(idx)
                    st.added += 1
        st.secs_enum = time.time() - t0 - st.secs_price + parts.secs
        st.inner_keys, st.inner_hits = gen.misses, gen.hits
        if verbose:
            print(st.describe())
    p = P4.build(g, m, tab, mem_cap=mem_cap, input_layouts=input_layouts, output_layouts=output_layouts,
                 extra_candidates=extra, extra_xfer=lamport_ag_xfers, repeated=clusters, fold=fold)
    from autokernel.search import fusion
    p.fusion = fusion.plan(g, p, gen, m)
    if verbose:
        print("fusion:", p.fusion.stats)
    st.secs_build = time.time() - t_start
    p.search_stats = st
    p.gamma_at = _class_gamma(g, m, p)
    return p


_POOL = None                                     # (provider, graph, kappas) the forked pricing workers read


def _pool_init(counter):
    # every worker draws expression ids from its own random range (a fork would continue the parent's): walk()
    # identifies nodes by id, and the priced entries of different workers -- and of other processes, through the
    # cross-process price cache (kernel/api.plan_kernels) -- meet in one problem
    import random
    from autokernel.kernel.expr import Expr
    with counter.get_lock():
        counter.value += 1
    Expr._ids = random.SystemRandom().getrandbits(64) << 40


_BOUNDS = None                                   # (graph, machine, tables, kappas) the forked workers read


class _forked_heap:
    """around a fork-context pool: the parent's objects frozen out of the cyclic collector (gc.freeze), so a worker's
    collections never write their headers -- each write would copy the page, and every worker would end up with its
    own copy of the parent's heap (tens of GB on a large window set: 64 workers x 3 parts ran a 2 TB host out of
    memory); unfrozen afterwards"""

    def __enter__(self):
        import gc
        gc.freeze()

    def __exit__(self, *exc):
        import gc
        gc.unfreeze()


def _pool_bounds(chunk):
    g, m, tab, kappas = _BOUNDS
    return [(lower_bound(g, m, kappas[i]), unfused_price(g, m, tab, kappas[i])) for i in chunk]


def bounds_all(g, m, tab, kappas, workers=None):
    """[(lower_bound, unfused_price)] of every kappa, in order: forked workers ($AK_PRICE_WORKERS) on chunks of a large
    list, else in this process (the same values: both functions read only the graph, the machine and the kappa)"""
    import os
    workers = int(os.environ.get("AK_PRICE_WORKERS", "1")) if workers is None else workers
    if workers <= 1 or len(kappas) < 4096:
        return [(lower_bound(g, m, k), unfused_price(g, m, tab, k)) for k in kappas]
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    global _BOUNDS
    _BOUNDS = (g, m, tab, kappas)
    size = max(256, len(kappas) // (8 * workers))
    chunks = [range(i, min(len(kappas), i + size)) for i in range(0, len(kappas), size)]
    try:
        with _forked_heap(), ProcessPoolExecutor(min(workers, len(chunks)), mp_context=mp.get_context("fork")) as ex:
            out = [b for part in ex.map(_pool_bounds, chunks) for b in part]
    finally:
        _BOUNDS = None
    return out


def _pool_price(group):
    gen, g, kappas = _POOL
    out = [gen.price(g, kappas[i]) for i in group]
    if hasattr(gen, "group_key"):
        # a group is every kappa of one plan-set key (price_all): that key's plan set and the memos derived from its
        # plans (keyed by those plans) are reached by no other group, so the worker drops them -- its memory stays
        # one group's instead of growing with every group it has priced (9.5 GB/min on the Wan layer)
        for memo in (gen.cache, gen.variant_memo, gen.spec_memo):
            memo.clear()
    return out


def _pool_key(i):
    gen, g, kappas = _POOL
    return repr(gen.group_key(g, kappas[i]))


def price_all(gen, g, kappas, workers=None):
    """gen.price(g, k) for every kappa, in order.  workers (default $AK_PRICE_WORKERS, 1): forked processes sharing a
    queue, the larger windows first; the result is the same list the serial loop returns (pricing reads no state the
    calls change -- the provider's caches only save work).  A provider with group_key: the kappas of one key
    (isomorphic windows: other blocks of a repeated structure) are priced in turn by one worker, so its caches serve
    all but the first"""
    import os
    workers = int(os.environ.get("AK_PRICE_WORKERS", "1")) if workers is None else workers
    if workers <= 1 or len(kappas) < 2:
        return [gen.price(g, k) for k in kappas]
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    global _POOL
    _POOL = (gen, g, kappas)
    ctx = mp.get_context("fork")
    counter = ctx.Value("q", 0)
    first = sorted(range(len(kappas)), key=lambda i: (-len(kappas[i].window.ops), -len(kappas[i].modes or {}), i))
    try:
        with _forked_heap(), ProcessPoolExecutor(min(workers, len(kappas)), mp_context=ctx, initializer=_pool_init,
                                                 initargs=(counter,)) as ex:
            if hasattr(gen, "group_key"):
                keys = list(ex.map(_pool_key, range(len(kappas)), chunksize=64))
                groups = {}
                for i in first:
                    groups.setdefault(keys[i], []).append(i)
                order = list(groups.values())
            else:
                order = [[i] for i in first]
            done = {}
            for group, res in zip(order, ex.map(_pool_price, order, chunksize=1)):
                done.update(zip(group, res))
    finally:
        _POOL = None
    return [done[i] for i in range(len(kappas))]


from autokernel.mesh.frag import LAMPORT_AG_MAX_SHARD as LAMPORT_AG_MAX_SHARD  # existing import path retained


def lamport_ag_xfers(g, t, rs, src, dst, m):
    """The one-shot Lamport exchanges (an all-gather, an all-to-all, an lse merge) are offered only when their
    execution fragment can be constructed."""
    from autokernel.mesh.frag import LAMPORT_IMPLS, xfer_frag
    from autokernel.mesh.ir import Illegal
    from autokernel.mesh.schedule import Realization
    from autokernel.price.steps import exchange_time
    W, out = g.mesh.world, []
    for kind in LAMPORT_IMPLS:
        real = Realization(kind)
        try:
            frag = xfer_frag(g, t, src, dst, real, -1, (0,), ("fwd",))
        except Illegal:
            continue
        args = dict(frag.body.args)
        if kind == "lamport_ag":
            out.append((real, exchange_time(2 * args["outer"] * args["inner"], W, m, frag=frag)))
            continue
        piece = 2 * args["n"]
        # local traffic: the source pieces read (one per rank), the output written (every piece / the merged one), the
        # polled slots and their sentinel re-arms
        local = (W + (W if kind == "lamport_a2a" else 1) + 2 * (W - 1)) * piece
        out.append((real, exchange_time(piece, W, m, frag=frag, local_bytes=local)))
    return out


INTERFERER = {"async": "nccl_ag", "copy_ce": "ce_pull", "copy_sm": "sm_pull_132"}


def _class_gamma(g, m, p):
    """gamma(segment, transfer): the slowdown of the segment's kernel class under the transfer's interferer kind
    (machine contention table); the global gamma where the table has no entry"""
    from autokernel.price.leaf import _victim

    cache = {}

    def gamma_at(s, xf):
        key = (s, xf.real.kind)
        if key not in cache:
            k = f"{_victim(g, g.op_by_name(p.seq[s]))}|{INTERFERER.get(xf.real.kind, 'nccl_ag')}"
            cache[key] = m.contention[k] if k in getattr(m, "contention", {}) else p.gamma
        return cache[key]
    return gamma_at


def describe(p, sol, kernels=True):
    """the chosen covering: one line per candidate (window or op), its provider and price, the kernel plan"""
    lines = []
    seen = set()
    for op in p.seq:
        if op not in sol["pick"]:
            continue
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
