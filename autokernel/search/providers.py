"""Kernel providers of the outer search: one protocol, price(kappa) -> PlanEntry | None.

  LibProvider   the library leaves (cuBLAS / cuDNN / NCCL tables and measurements, chunked-library
                overlap slib / plib); these are the per-op candidates built by search/mesh_problem.build --
                the provider only tags them
  GenProvider   the kernel search (rewrite variants x derived kernel plans, analytic price + hook cost)
                for any window and boundary spec; results cached by the names-free kernel-graph key, so
                isomorphic windows (other layers, dgrad / wgrad of equal shapes) are searched once
"""
from __future__ import annotations

import time

from autokernel.codegen.modes import WRITE, adapter_of, hooked
from autokernel.kernel.api import SearchBudget, plan_kernels, request_from_ops


class LibProvider:
    name = "lib"

    @staticmethod
    def tag(cands):
        for c in cands:
            if not hasattr(c, "provider"):
                c.provider = "lib"
                c.kernel = None
                c.window = (c.op,) + tuple(c.cover_tilings)


class GenProvider:
    name = "gen"

    def __init__(self, m, variant_store=None, arch_name="sm90"):
        """Generated kernels of the whole kernel space: every enumerated plan (kernel/enum_kernel.py, no first-round
        truncation) of every kernel-level rewrite variant (SearchBudget's bounds), emitted by the general generator
        (codegen/general.py) or, for a grouped window, its skeleton.  Hooked entries always carry a constructed kernel
        and edge contract."""
        self.executable = any_skeleton_executable
        self.general = True
        self.only_general = False
        self.m = m
        self.budget = SearchBudget()
        self.quick = False
        self.vstore = variant_store
        self.arch = arch_name
        self.cache = {}
        self.calls = 0
        self.secs = 0.0
        self.none = 0
        # a cached plan set is shared by the isomorphic windows that reach it (kernel/api._renamed_set: the same plan
        # objects, with a rename); its plans' smaller-tile variants and their general-engine specs are functions of
        # the plan (and, for a spec, of the boundary modes, port storage and mask positions in the plan's names), so
        # they are derived once per process: id(plan) -> (plan, variants); spec_memo: see general_codegen_spec
        self.variant_memo = {}
        self.spec_memo = {}

    def group_key(self, g, k):
        """the names-free key plan_kernels caches kappa k's plan set under (None: no plan set); price_all prices kappas
        of one key in one process, so all but the first reuse its plan set and the derived specs"""
        from autokernel.kernel.api import price_key
        from autokernel.mesh.ir import Illegal
        try:
            req = request_from_ops(g, list(k.window.ops), k.tilings, hooks=k.hooks, modes=k.modes, chunks=k.chunks,
                                   budget=self.budget)
            return price_key(req, g, k.tilings, quick=self.quick, warp=True)
        except Illegal:
            return None

    def _variants(self, plan):
        hit = self.variant_memo.get(id(plan))
        if hit is None or hit[0] is not plan:
            vs = list(grouped_variants(plan) if getattr(plan.kg, "grouped", None) else retiled(plan))
            hit = self.variant_memo[id(plan)] = (plan, vs)
        return hit[1]

    defer_frags = True       # a kappa without hooked boundaries: its candidates' fragments built only for the chosen ones

    def _kappa_path(self, g, k):
        """the shared price cache's file of kappa k's result ($AK_PRICE_CACHE/kappa/): the parts of one model's solve
        (tools/solve_model) price the same kappas of the same graph; the key is the graph (Graph.key and its step
        inputs), the kappa (window, tilings, boundary layouts, modes, hooks, chunks), this provider's configuration and
        the price cache context (code, data, price store, machine: kernel/api._price_cache_context)"""
        import hashlib
        import os
        d = os.environ.get("AK_PRICE_CACHE")
        if not d:
            return None
        from autokernel.kernel.api import _price_cache_context
        gk = self.__dict__.setdefault("_graph_keys", {}).get(id(g))
        if gk is None or gk[0] is not g:
            gk = self._graph_keys[id(g)] = (g, g.key(), tuple(sorted(getattr(g, "step_inputs", ()) or ())))
        ident = repr((gk[1], gk[2], tuple(k.window.ops), sorted((o, t.describe()) for o, t in k.tilings.items()),
                      sorted((t, str(lay)) for t, lay in k.ins.items()), sorted((t, str(lay)) for t, lay in k.outs.items()),
                      sorted((t, str(v)) for t, v in (k.modes or {}).items()),
                      tuple((h.kind, h.tensor, tuple(h.args)) for h in (k.hooks or ())), k.chunks,
                      getattr(self.executable, "__name__", None), self.general, self.only_general, self.quick,
                      repr(self.budget), self.arch, self.defer_frags,
                      _price_cache_context(self.m, self.arch, __name__)))
        h = hashlib.sha1(ident.encode()).hexdigest()
        return os.path.join(d, "kappa", h[:2], h + ".pkl")

    def price(self, g, k):
        from autokernel.kernel.api import _price_cache_read, _price_cache_write
        path = self._kappa_path(g, k)
        if path is not None:
            hit = _price_cache_read(path)
            if hit is not None:
                self.calls += 1
                if hit[0] is None:
                    self.none += 1
                return hit[0]
        e = self._price(g, k)
        if path is not None:
            _price_cache_write(path, (e,))
        return e

    def _price(self, g, k):
        from autokernel.mesh.ir import Illegal

        t0 = time.time()
        self.calls += 1
        try:
            req = request_from_ops(g, list(k.window.ops), k.tilings, hooks=k.hooks, modes=k.modes, chunks=k.chunks,
                                  budget=self.budget)
            ps = plan_kernels(req, g, self.m, None, variant_store=self.vstore, arch_name=self.arch,
                              tilings=k.tilings, quick=self.quick, cache=self.cache, stats=False, warp=True)
        except Illegal:
            e = None
        else:
            if self.executable is None and not self.general and not k.hooks:
                e = ps.best("gen")
            else:
                e = self._best_executable(g, k, ps)
        self.secs += time.time() - t0
        if e is None:
            self.none += 1
        return e

    ALTS = 2          # unmeasured alternatives measured alongside the chosen kernel (LCB exploration)
    BETA = 1.0

    def _best_executable(self, g, k, ps):
        """the cheapest emittable plan of kappa by its model price (our own kernels are never priced by measured
        times); also lists the alternatives whose optimistic price (the model's 8% spread) beats the chosen one's"""
        import copy
        import math

        from autokernel.mesh.ir import Illegal
        opts, seen, cands = [], set(), []
        # no hooked boundary: no edge programs (a kernel contract exists only for a peer / stream input, an edge for a
        # push output), so a candidate's price does not depend on its fragment -- built for the chosen ones only
        defer = self.defer_frags and not any(v for v in (k.modes or {}).values())
        for x in ps.entries:
            if x.provider != "gen":
                continue
            # every window but a grouped one is the general engine's (the other skeletons are retired; the FMHA
            # skeleton is one more implementation of its plans): its smaller tiles are candidates too
            for plan in self._variants(x.plan):
                entry = copy.copy(x)
                entry.plan = plan
                for kind, spec in codegen_specs(g, k, entry, general=self.general, only_general=self.only_general,
                                                memo=self.spec_memo):
                    skey = spec_key(kind, spec)
                    if skey in seen:
                        continue
                    if defer:
                        try:
                            entry = self._price_variant(x, plan, kind, spec, ())
                        except Illegal:
                            continue
                        seen.add(skey)
                        entry.frag = None
                        entry.deferred = (plan, kind, spec, getattr(x, "rename", None) or {})
                        cands.append((entry, kind, spec, skey))
                        continue
                    from autokernel.mesh.frag import KernelContract, LibCall, edge_program, op_frag
                    from autokernel.mesh.ir import Illegal, layout_of
                    from autokernel.mesh.schedule import Realization
                    from autokernel.codegen.general import progress_contract
                    from autokernel.search.caps import edge_layout, mode_cap
                    from autokernel.search.export import _codegen_record, rename_tensors
                    ren = getattr(entry, "rename", None) or {}
                    kg, emitted = rename_tensors((plan.kg, spec), ren) if ren else (plan.kg, spec)
                    record = _codegen_record(kg, k.window.ops, kind, emitted)
                    edges = []
                    try:
                        frag = op_frag(g, k.window.ops, k.tilings, k.modes,
                                       LibCall("gen", (("ins", tuple(k.ins.items())), ("outs", tuple(k.outs.items())),
                                                       ("spec", record), ("sms", self.m.gpu.sms),
                                                       ("wait_reserve", 0))))
                        for t, c in frag.body.contract:
                            mode, _, n = k.modes[t].partition(":")
                            chunks = int(n or 1)
                            cap = mode_cap(mode)
                            src = edge_layout(g, cap, t, k.ins[t])
                            if src is None:
                                raise Illegal(f"{t}: {mode} has no owner-row source")
                            edges.append(edge_program(g, t, src, k.ins[t], Realization(cap.realization, chunks=chunks),
                                                      chunks, KernelContract(**dict(c))))
                        for out, mode in k.modes.items():
                            if mode == "push":
                                src = layout_of(g, out, k.tilings[g.producer(out).name], "out")
                                edges.append(edge_program(g, out, src, k.outs[out], Realization("fused_producer:push"), 1,
                                                          progress_contract(emitted, out)))
                    except Illegal:
                        continue
                    try:
                        entry = self._price_variant(x, plan, kind, spec, tuple(edges))
                    except Illegal:
                        continue
                    seen.add(skey)
                    entry.frag = frag
                    cands.append((entry, kind, spec, skey))
        for x, kind, spec, skey in cands:
            # our own kernels are priced by the model alone: no measured time or family ratio replaces it (only
            # library leaves have measured rows)
            price, link = x.price, x.link_load
            opts.append((price, price * math.exp(-self.BETA * 0.08), link, x, kind, spec, skey, False))
        opts.sort(key=lambda o: o[0])

        def legal(o):
            """a deferred candidate's fragment, built now (it is the chosen one or an alternative); False if the
            constructor rejects it (the eager path never priced such a candidate)"""
            x = o[3]
            if getattr(x, "deferred", None) is None:
                return True
            plan, kind, spec, ren = x.deferred
            try:
                x.frag = self._fragment(g, k, plan, kind, spec, ren)
            except Illegal:
                x.deferred = False
                return False
            x.deferred = None
            return True
        if defer:
            opts = [o for o in opts if getattr(o[3], "deferred", None) is not False]
            first = next((i for i, o in enumerate(opts) if legal(o)), None)
            opts = opts[first:] if first is not None else []
        if not opts:
            if any(x.provider == "gen" and getattr(x, "plan", None) is not None for x in ps.entries):
                # plans exist but none has code (the general-generator coverage check counts these)
                self.no_code = getattr(self, "no_code", 0) + 1
                self.no_code_examples = getattr(self, "no_code_examples", [])
                if len(self.no_code_examples) < 20:
                    self.no_code_examples.append((tuple(k.window.ops), {t: v for t, v in (k.modes or {}).items() if v}))
            return None
        price, _, link, x, kind, spec, skey, measured = opts[0]
        e = copy.copy(x)
        e.price, e.link_load = price, link
        e.codegen = (kind, spec)
        e.measure_key = skey
        e.measured = measured
        alts = []
        for o in sorted((o for o in opts[1:] if not o[7] and o[1] < price), key=lambda o: o[1]):
            if len(alts) == self.ALTS:
                break
            if legal(o):
                alts.append(o)
        e.alts = [(o[4], o[5], o[6], o[3].analytic, o[3].family_key) for o in alts]
        return e

    def _fragment(self, g, k, plan, kind, spec, ren):
        """the kernel fragment of a candidate of a kappa without hooked boundaries (no edge programs); raises Illegal"""
        from autokernel.mesh.frag import LibCall, op_frag
        from autokernel.search.export import _codegen_record, rename_tensors
        kg, emitted = rename_tensors((plan.kg, spec), ren) if ren else (plan.kg, spec)
        record = _codegen_record(kg, k.window.ops, kind, emitted)
        return op_frag(g, k.window.ops, k.tilings, k.modes,
                       LibCall("gen", (("ins", tuple(k.ins.items())), ("outs", tuple(k.outs.items())), ("spec", record),
                                       ("sms", self.m.gpu.sms), ("wait_reserve", 0))))

    def _price_variant(self, entry, plan, kind, spec, edges=()):
        """Price the exact emitted tiling. Smaller tiles and grouped CTA choices are independent candidates."""
        import copy
        from autokernel.kernel.api import _elems, _h, family_key
        from autokernel.kernel.cost import kernel_time
        from autokernel.kernel.feasible import check
        from autokernel.price.steps import hook_time
        e = copy.copy(entry)
        e.plan = plan
        selected = kind == "general" or (kind == "grouped" and "selection" in spec)
        if selected:
            e.analytic, e.detail = kernel_time(plan, self.m, self.arch, spec=spec)
            e.smem_bytes, e.ws_bytes = spec["smem"], 4 * spec.get("ws_floats", 0)
            e.family_key = kind + ":" + "+".join(sorted(set(spec["selection"]["tiles"]))) + ":" + \
                family_key(plan, plan.hooks, e.detail["regime"], _elems(plan.kg))
        elif plan is not entry.plan:
            feas = check(plan, self.arch, smem_sm=self.m.gpu.smem_sm)
            e.analytic, e.detail = kernel_time(plan, self.m, self.arch, feas)
            e.smem_bytes, e.ws_bytes = feas.smem, plan.ws_bytes
            e.family_key = family_key(plan, plan.hooks, e.detail["regime"], _elems(plan.kg))
        if selected or plan is not entry.plan:
            e.cache_key = _h(dict(parent=entry.cache_key, plan=plan.key(), kind=kind, selection=spec.get("selection")))
        kinds, W, chunks, args = e.hook_ctx
        if edges:
            args = dict(args, edges=edges)
        run = _multicast_run(kind, spec)
        if run:
            args = dict(args, mc_run=run)
            if "mc_reduce" in spec.get("src_modes", {}).values():
                gpu = self.m.gpu
                resident = gpu.sms * e.detail["occ"]
                if spec["persistent"]:
                    resident = min(resident, gpu.sms)
                args["mc_reduce_inflight"] = 16 * spec["threads"] * min(spec["grid"], resident)
        modes = spec.get("src_modes", {})
        if kind == "general" and "lamport" in modes.values():
            stats = spec["stats"]
            loads = [row for row in stats["meta"]["tiles"]
                     if row["op"] == "LOAD" and "operand" in row
                     and modes.get(stats["operands"][row["operand"]]["name"]) == "lamport"]
            if (len(loads) == 1 and loads[0]["tile"] == "T4" and loads[0]["iters"] == 1
                    and loads[0]["units"] * loads[0]["loaded"] == args.get("partial_bytes")):
                row = loads[0]
                gpu = self.m.gpu
                resident = gpu.sms if spec["persistent"] else gpu.sms * e.detail["occ"]
                ctas = min(row["units"], spec["grid"], resident)
                args = dict(args, lamport_geometry=(ctas, row["workers"]))
        e.hook_ctx = (kinds, W, chunks, args)
        e.edges = edges
        e.price, e.link_load = hook_time(kinds, e.analytic, self.m, W=W, chunks=chunks, **args)
        return e

    @property
    def hits(self):
        return self.cache.get("__hits__", 0)

    @property
    def misses(self):
        return self.cache.get("__misses__", 0)


def _multicast_run(kind, spec):
    """the shortest contiguous run (bytes) of a general kernel's multicast reduce-loads / stores: its CTA tile along the
    tensor's storage axes, innermost first, while the tile spans whole axes (0: no multicast access)"""
    if kind != "general":
        return 0
    geom = spec.get("geom") or {}
    sizes, ext = geom.get("sizes", {}), geom.get("ext", {})
    tensors = [(n, geom.get("in_axes", {}).get(n)) for n, md in (spec.get("src_modes") or {}).items() if md == "mc_reduce"]
    tensors += [(n, geom.get("out_axes", {}).get(n)) for n, md in (spec.get("dst_modes") or {}).items() if md == "mc_store"]
    runs = []
    for _, axes in tensors:
        if not axes:
            continue
        run = 1
        for a in reversed(axes):
            run *= ext.get(a, sizes.get(a, 1))
            if ext.get(a, sizes.get(a, 1)) != sizes.get(a, 1):
                break
        runs.append(2 * run)                      # (bf16: the multicast movers are 16-byte bf16 vectors)
    return min(runs) if runs else 0


def plan_modes(k, e):
    """the window's boundary modes keyed by the plan entry's tensor names (an entry from the names-free cache was
    planned for an isomorphic window: e.rename maps its names to this window's)"""
    inv = {new_: old for old, new_ in (getattr(e, "rename", None) or {}).items()}
    modes = {}
    for t, v in (getattr(k, "modes", None) or {}).items():
        if v and v.startswith("rfold:"):
            stat = v.removeprefix("rfold:")
            v = "rfold:" + inv.get(stat, stat)
        modes[inv.get(t, t)] = v
    return modes


def _plan_storage(g, e, names):
    """Current port storage keyed by the cached plan's tensor names."""
    from autokernel.kernel.lower_ops import _leaf_axes, out_axes

    rename = getattr(e, "rename", None) or {}
    kg = e.plan.kg
    inputs = kg.inputs
    outputs = kg.roots
    storage = {}
    for n in names:
        current = rename.get(n, n)
        if current in g.tensors:
            storage[n] = out_axes(g, kg, current) if n in outputs else _leaf_axes(g, current)
        elif n.endswith("_out") and n.removesuffix("_out") in inputs:
            storage[n] = inputs[n.removesuffix("_out")].axes
    return storage


def _dots_of(plan):
    from autokernel.kernel.kir import _dots
    return _dots(plan.kg, {})


def grouped_variants(plan):
    """the plan, then the same plan with its row tile split over two cooperating consumer warpgroups (a cta-level
    choice inside the kernel: the grid, loops and contracts are unchanged; the grouped skeleton needs it)"""
    from autokernel.kernel.kir import cta_tiling, derive
    yield plan
    for t in plan.gpu.map:
        if t.unit != "p" and plan.roles.get(t.axis) == "grid" and t.tile % 128 == 0:
            try:
                yield derive(plan.kg, plan.gpu, cta_tiling(plan.kg.key, axis=t.axis, tile=t.tile // 2, consumer_wgs=2), hooks=plan.hooks)
            except Exception:  # noqa: BLE001
                pass


def grouped_codegen(p):
    """The exact plan and its grouped spec, or None. CTA alternatives are enumerated before pricing."""
    from autokernel.codegen.general import general_spec
    try:
        return p, general_spec(p)
    except (KeyError, ValueError):
        return None


def grouped_skeleton_executable(g, k, e):
    """the general engine's packed-row (indexed T1) program emits this grouped plan (all-local boundaries; launched by
    runtime/grouped.py)"""
    p = e.plan
    if p is None or hooked(k.modes) or not getattr(p.kg, "grouped", None):
        return False
    return grouped_codegen(p) is not None


def any_skeleton_executable(g, k, e):
    if getattr(getattr(e, "plan", None), "kg", None) is not None and getattr(e.plan.kg, "grouped", None):
        return grouped_skeleton_executable(g, k, e)
    return False             # every non-grouped window is the general engine's (the skeletons are retired)


def codegen_specs(g, k, e, general=False, only_general=False, memo=None):
    """every (kind, spec) that can execute plan entry e of window kappa k: the specialized generator that accepts it
    and, with `general`, the general engine (any legal plan; hooked boundaries through its src / dst mode adapters,
    codegen/general.py); only_general: the general engine alone; memo: general_codegen_spec's"""
    out = []
    plan = getattr(e, "plan", None)
    warp = getattr(plan, "engine", "wgmma") == "warp"      # WGMMA-infeasible: the general engine only
    indexed = plan is not None and plan.kg.grouped is not None
    cs = codegen_spec(g, k, e) if not warp and (not only_general or indexed) else None
    if cs is not None:
        out.append(cs)
    if plan is not None and not indexed:
        # the general engine implements every non-grouped plan (the elementwise, skinny, decode, GEMM and dual
        # skeletons are retired, PLAN_redesign 5.2); `general` is kept for callers
        gs = general_codegen_spec(g, k, e, memo)
        if gs is not None:
            out.append(gs)
    return out


def _window_mask_positions(g, k, e):
    """Global mask positions under the selected window input layouts."""
    from autokernel.kernel.expr import Mask
    from autokernel.mesh.ir import Illegal
    from autokernel.mesh.regions import owned, shard_dims
    from autokernel.mesh.serial import _mask_axis_reads, _project_mask_axes

    kg = e.plan.kg
    masks = [node for node in kg.nodes() if isinstance(node, Mask)]
    rename = getattr(e, "rename", None)
    reads = {read for mask in masks for read in _mask_axis_reads(g, mask, rename)}
    if any(t not in k.ins for t, _, _ in reads):
        raise Illegal("a window mask operand has no input layout")
    sharded = {axis for t, axis, storage in reads if g.mesh.gsize(shard_dims(g, k.ins[t], storage)) > 1}
    if not sharded:
        return ()
    if any(axis in sharded and mapping != ("block", 0) for mask in masks
           for axis, mapping in ((mask.row_axis, mask.row_map), (mask.col_axis, mask.col_map))):
        raise Illegal("a sharded window mask already carries a position map")
    by_tensor = {}
    for t, axis, storage in sorted(reads):
        if axis in sharded:
            by_tensor.setdefault(t, []).append((axis, storage))
    ranks = []
    for rank in range(g.mesh.world):
        positions = {}
        for t, axes in by_tensor.items():
            _project_mask_axes(g, kg.axes, positions, owned(g, k.ins[t], rank), axes)
        ranks.append(positions)
    return tuple(ranks)


def general_codegen_spec(g, k, e, memo=None):
    """memo: {key: (plan, result)}; the result is a function of the plan, its source / destination mode adapters, its
    ports' storage and the mask positions (all in the plan's names), which form the key with id(plan)"""
    p = getattr(e, "plan", None)
    if p is None or getattr(p.kg, "grouped", None):
        return None
    src_modes, dst_modes = {}, {}
    for t, v in hooked(plan_modes(k, e)).items():
        a = adapter_of(v)                              # (read | write, adapter): codegen/modes.py
        if a is None:
            return None
        side, ad = a
        if side == WRITE:                              # push: per-block progress, CE copies to the owner
            if t not in (list(p.kg.outputs) + list(p.kg.stats)):
                return None
            dst_modes[t] = ad
        elif ad == "peer_axis":                        # rfold: the output and its statistic, both read through the peer axis
            for x in (t, v.split(":", 1)[1]):
                if x not in p.kg.inputs:
                    return None
                src_modes[x] = ad
        else:
            if t not in p.kg.inputs:
                return None
            src_modes[t] = ad
    from autokernel.codegen.general import EngineError, program_spec
    from autokernel.kernel.lower_plan import lower_plan
    from autokernel.mesh.ir import Illegal
    from autokernel.mesh.serial import _position_words
    storage = _plan_storage(g, e, p.kg.roots)
    key = None
    try:
        positions = _window_mask_positions(g, k, e)
        if memo is not None:
            key = (id(p), repr((sorted(src_modes.items()), sorted(dst_modes.items()),
                                sorted((n, tuple(a)) for n, a in storage.items()), positions)))
            hit = memo.get(key)
            if hit is not None and hit[0] is p:
                return hit[1]
        program = lower_plan(p)
        if positions:
            counts = {a: max(len(rank[a]) for rank in positions) for a in positions[0]}
            for statement in program.all_stmts():
                if statement.op == "EW" and statement.attr["fn"] == "mask":
                    for role in ("row", "col"):
                        axis = statement.attr[role]
                        if axis in counts:
                            statement.attr[f"{role}_map"] = ("regions", counts[axis])
        spec = program_spec(program, storage, src_modes=src_modes, dst_modes=dst_modes)
        if positions:
            if {a for a, _, _ in spec.get("position_regions", ())} != positions[0].keys():
                raise Illegal("generated mask is missing its bound position inputs")
            spec["mask_bases"] = tuple(row[0] for row in _position_words(spec, tuple((p,) for p in positions)))
        out = "general", spec
    except (EngineError, Illegal, ValueError, KeyError, NotImplementedError):
        out = None
    if key is not None:
        memo[key] = (p, out)
    return out


def retiled(plan, floor=16, tries=16, grid_floor=1):
    """the plan, then the same structure with halved tiles (the largest grid tile first, then the serial tiles): grid
    axes are independent and a serial tile only changes the loop count, so roles, stages and contracts are kept"""
    from autokernel.kernel.kir import KTiling, TileMap, cta_tiling, derive
    yield plan
    gpu = plan.gpu
    site = plan.merge.site if plan.merge is not None else "last_arriver"
    # A CTA organization without CTA-level tiles (a kernel without contractions: the warpgroup count only sets the
    # threads) holds for any grid tile; a contraction's CTA tiling is re-derived for the smaller tile.
    keep = plan.cta is not None and not plan.cta.map and not plan.cta.serial
    cta = (lambda: plan.cta) if keep else (lambda: cta_tiling(plan.kg.key, consumer_wgs=1))
    for _ in range(tries):
        grid = [t for t in gpu.map]
        cand = [i for i, t in enumerate(grid) if t.unit != "p" and t.tile >= 2 * grid_floor and t.tile % 2 == 0
                and plan.roles.get(t.axis) == "grid"]
        ser = list(gpu.serial)
        if cand:
            i = max(cand, key=lambda j: grid[j].tile)
            t = grid[i]
            grid[i] = TileMap(t.unit, t.axis, t.tile // 2, t.dist)
        else:
            js = [j for j, (a, tl) in enumerate(ser) if tl >= 2 * floor]
            if not js:
                break
            j = max(js, key=lambda j: ser[j][1])
            ser[j] = (ser[j][0], ser[j][1] // 2)
        gpu = KTiling(gpu.level, gpu.op, tuple(grid), tuple(ser), gpu.spec, gpu.accept_partial)
        try:
            candidate = derive(plan.kg, gpu, cta(), hooks=plan.hooks, merge_site=site)
            candidate.engine = plan.engine
            yield candidate
        except Exception:  # noqa: BLE001
            break
    # whole axes held in one CTA: loop over them in chunks instead (relaxed plans: an axis both reduced and
    # carried by an output is folded and written chunk by chunk), the largest first, shrinking chunks
    whole = sorted((a for a, r in plan.roles.items() if r == "whole" and plan.kg.axes[a] > 16), key=lambda a: -plan.kg.axes[a])
    for a in whole[:2]:
        for t in (64, 16, 4, 1):
            if plan.kg.axes[a] % t:
                continue
            g2 = KTiling(gpu.level, gpu.op, gpu.map, tuple(gpu.serial) + ((a, t),), gpu.spec, gpu.accept_partial)
            try:
                candidate = derive(plan.kg, g2, cta(), hooks=plan.hooks, relaxed=True, merge_site=site)
                candidate.engine = plan.engine
                yield candidate
            except Exception:  # noqa: BLE001
                continue


def codegen_spec(g, k, e):
    """(kind, spec) of the grouped (packed-row) launch of an indexed plan entry e of window kappa k, or None; every
    other plan is the general engine's (general_codegen_spec: the hand-written skeletons are retired, PLAN_redesign 5.2)"""
    p = e.plan
    if p is None or not getattr(p.kg, "grouped", None):
        return None
    selected = None if hooked(k.modes) else grouped_codegen(p)     # (the packed-row launch takes no hooked boundary)
    return ("grouped", selected[1]) if selected is not None else None


GEN_REV = {"grouped": 2, "general": 2}     # bump when a generator's emitted code changes (stale measurements drop out)


def spec_key(kind, spec):
    """names-free identity of a generated kernel *body* (what a measurement times): hooks and tensor names excluded"""
    import hashlib
    import json
    if kind == "grouped":
        ident = ["grouped"] + [spec[x] for x in ("case", "mode", "BM", "BN", "BK", "STAGES", "a_mmajor", "b_kmajor", "E_loc",
                                               "rows_e", "align")] + [spec.get("K"), spec.get("M"), spec["N"], spec["expr"]] + \
            [sorted(spec["has_tk"].values())]
        if spec.get("indexed"):
            ident.append("indexed")
        if "src" in spec:
            ident.append(spec["src"])
    elif kind == "general":
        ident = ["general", spec["src"].replace(spec["fn"], "k")]
    else:
        raise KeyError(f"no generator of kind {kind} (the hand-written skeletons are retired)")
    if GEN_REV.get(kind, 1) > 1:
        ident = [GEN_REV[kind]] + ident
    return hashlib.sha1(json.dumps(ident, sort_keys=True, default=str).encode()).hexdigest()[:16]


def spec_key_of_exported(kernel):
    """spec_key of a kernel record of an exported plan JSON (the stored spec / generated source)"""
    sp = kernel["spec"]
    kind = sp.get("kind", "gemm")
    return spec_key(kind, dict(sp, fields=[tuple(f) for f in sp.get("fields", [])]))
