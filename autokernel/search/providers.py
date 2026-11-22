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

from autokernel.codegen.adapters import GENERATORS, WRITE, adapter_of, hooked, why_not
from autokernel.kernel.api import PriceStore, SearchBudget, plan_kernels, request_from_ops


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

    def __init__(self, m, budget=None, quick=True, variant_store=None, prices: PriceStore = None, arch_name="sm90",
                 executable=None, general=False, only_general=False):
        """executable(g, kappa, entry) -> bool restricts the result to plans a code generator can emit (end-to-end
        runs); None = the full kernel space (analysis).  general: the general generator (codegen/general.py) is
        one more implementation of every plan, priced as its own row. Hooked entries always carry a constructed
        kernel and edge contract."""
        self.executable = executable
        self.general = general or only_general
        self.only_general = only_general      # acceptance harness: every window through the general engine only
        self.m = m
        self.budget = budget or SearchBudget()
        self.quick = quick
        self.vstore = variant_store
        self.prices = prices
        self.arch = arch_name
        self.cache = {}
        self.calls = 0
        self.secs = 0.0
        self.none = 0

    def price(self, g, k):
        from autokernel.mesh.ir import Illegal

        if not self.general and "peer" in (k.modes or {}).values():
            return None
        t0 = time.time()
        self.calls += 1
        try:
            req = request_from_ops(g, list(k.window.ops), k.tilings, hooks=k.hooks, modes=k.modes, chunks=k.chunks,
                                  budget=self.budget)
            ps = plan_kernels(req, g, self.m, None, variant_store=self.vstore, prices=self.prices, arch_name=self.arch,
                              tilings=k.tilings, quick=self.quick, cache=self.cache, stats=False, warp=self.general)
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
        """the cheapest emittable plan of kappa by expected price (measured body + hook formula, else the analytic price
        scaled by its family ratio); also lists the unmeasured alternatives whose optimistic price (LCB: family ratio
        and spread) beats the chosen one's expected price -- what the next measurement round must look at"""
        import copy
        import math

        from autokernel.price.steps import hook_time
        opts, seen, cands = [], set(), []
        for x in ps.entries:
            if x.provider != "gen":
                continue
            variants = grouped_variants(x.plan) if getattr(x.plan.kg, "grouped", None) else retiled(x.plan) if self.general else (x.plan,)
            for plan in variants:
                entry = copy.copy(x)
                entry.plan = plan
                for kind, spec in codegen_specs(g, k, entry, general=self.general, only_general=self.only_general):
                    skey = spec_key(kind, spec)
                    if skey in seen:
                        continue
                    from autokernel.mesh.frag import KernelContract, LibCall, edge_program, op_frag
                    from autokernel.mesh.ir import Illegal, layout_of
                    from autokernel.mesh.schedule import Realization
                    from autokernel.codegen.general import progress_contract
                    from autokernel.search.caps import edge_layout, mode_cap
                    from autokernel.search.export import _codegen_record, rename_tensors
                    import os
                    ren = getattr(entry, "rename", None) or {}
                    kg, emitted = rename_tensors((plan.kg, spec), ren) if ren else (plan.kg, spec)
                    record = _codegen_record(kg, k.window.ops, kind, emitted)
                    edges = []
                    try:
                        frag = op_frag(g, k.window.ops, k.tilings, k.modes,
                                       LibCall("gen", (("ins", tuple(k.ins.items())), ("outs", tuple(k.outs.items())),
                                                       ("spec", record), ("sms", self.m.gpu.sms),
                                                       ("wait_reserve", int(os.environ.get("AK_WAIT_RESERVE", "0"))))))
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
                    if self.prices is not None:
                        self.prices.note_pred(skey, entry.analytic)
        for x, kind, spec, skey in cands:
            if self.prices is not None and self.prices.failed(skey):
                continue
            price, link = x.price, x.link_load
            meas = self.prices.measured(skey) if self.prices is not None else None
            lcb = price
            if meas is not None:
                kinds, W, chunks, args = x.hook_ctx
                price, link = hook_time(kinds, meas, self.m, W=W, chunks=chunks, **args)
                lcb = price
            elif self.prices is not None:
                price = self.prices.adjust(price, x.family_key)
                lcb = price * math.exp(-self.BETA * self.prices.sigma(x.family_key))
            else:
                lcb = price * math.exp(-self.BETA * 0.08)
            opts.append((price, lcb, link, x, kind, spec, skey, meas is not None))
        if not opts:
            if any(x.provider == "gen" and getattr(x, "plan", None) is not None for x in ps.entries):
                # plans exist but none has code (the general-generator coverage check counts these)
                self.no_code = getattr(self, "no_code", 0) + 1
                self.no_code_examples = getattr(self, "no_code_examples", [])
                if len(self.no_code_examples) < 20:
                    self.no_code_examples.append((tuple(k.window.ops), {t: v for t, v in (k.modes or {}).items() if v}))
            return None
        opts.sort(key=lambda o: o[0])
        price, _, link, x, kind, spec, skey, measured = opts[0]
        e = copy.copy(x)
        e.price, e.link_load = price, link
        e.codegen = (kind, spec)
        e.measure_key = skey
        e.measured = measured
        alts = sorted((o for o in opts[1:] if not o[7] and o[1] < price), key=lambda o: o[1])[:self.ALTS]
        e.alts = [(o[4], o[5], o[6], o[3].analytic, o[3].family_key) for o in alts]
        return e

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


def gemm_skeleton_executable(g, k, e):
    """the GEMM-class sm90 skeleton (codegen/skel/ak_gemm_sm90.cuh) emits this plan"""
    from autokernel.codegen.skeletons.gemm import SpecError, spec_from_plan
    p = e.plan
    if p is None or p.cta.get("pattern") not in ("coop", "coop_pp") or int(p.cta.get("consumer_wgs", 1)) != 2:
        return False
    if p.split > 1 and hooked(k.modes):
        return False
    outs = list(p.kg.outputs) + list(p.kg.stats)
    if len(outs) != 1:
        return False
    try:
        sp = spec_from_plan(p, _plan_storage(g, e, outs)[outs[0]])
    except (SpecError, KeyError):
        return False
    # the adapters (codegen/adapters.py): the staged wait on the A operand's row chunks, with BM 128
    modes = plan_modes(k, e)
    if why_not("gemm", modes, {"A": sp["A"]}) or (hooked(modes) and sp["BM"] != 128):
        return False
    return sp["BM"] in (128, 256) and sp["BN"] in (64, 128, 256) and sp["BK"] in (32, 64, 128) and sp["N"] % 8 == 0 and sp["K"] % 8 == 0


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


EW_MODES = tuple(GENERATORS["ew"].adapters)       # boundary modes the elementwise / row generator executes (codegen/adapters.py)


def ew_modes(modes):
    """ew_spec keyword arguments of a window's boundary modes"""
    return dict(rread=[t for t, v in modes.items() if v == "rread"], lamport=[t for t, v in modes.items() if v == "lamport"],
                mc=[t for t, v in modes.items() if v in ("mc", "mcrs")], mcst=[t for t, v in modes.items() if v == "mcst"])


def ew_skeleton_executable(g, k, e):
    """the elementwise / row-reduction generator (codegen/skeletons/ew.py) emits this window (no hooks yet)"""
    from autokernel.codegen.skeletons.ew import EwError, ew_spec
    p = e.plan
    modes = plan_modes(k, e)
    if p is None or why_not("ew", modes):
        return False
    if any(True for _ in _dots_of(p)):
        return False
    try:
        ew_spec(p.kg, _plan_storage(g, e, p.kg.roots), world=g.mesh.world, **ew_modes(modes))
    except (EwError, KeyError):
        return False
    return True


def _dots_of(plan):
    from autokernel.kernel.kir import _dots
    return _dots(plan.kg, {})


def attn_skeleton_executable(g, k, e):
    """the attention generator (codegen/skeletons/attn.py) emits this plan: two contractions joined by the online
    softmax, verified equal to softmax attention on a tiny instance (no hooks yet)"""
    from autokernel.codegen.skeletons.attn import AttnError, attn_spec
    p = e.plan
    if p is None or why_not("attn", k.modes):
        return False
    if len(_dots_of(p)) != 2:
        return False
    names = list(p.kg.outputs) + list(p.kg.stats) + list(p.kg.inputs)
    try:
        attn_spec(p, _plan_storage(g, e, names))
    except (AttnError, KeyError, ValueError):
        return False
    return True


def skinny_skeleton_executable(g, k, e):
    """the skinny-contraction generator (codegen/skeletons/skinny.py; <= 16 rows whole in the CTA) emits this plan"""
    from autokernel.codegen.skeletons.skinny import SkinnyError, skinny_spec
    p = e.plan
    if p is None or why_not("skinny", k.modes) or not 1 <= len(_dots_of(p)) <= 2:
        return False
    try:
        skinny_spec(p, _plan_storage(g, e, p.kg.roots))
    except (SkinnyError, KeyError, ValueError):
        return False
    return True


def decode_skeleton_executable(g, k, e):
    """the split-KV decode generator (codegen/skeletons/decode.py) emits this plan: softmax attention with <= 16 query
    rows whole in the CTA, keys streamed (optionally split over the grid + derived merge), verified on a tiny instance"""
    from autokernel.codegen.skeletons.decode import AttnError, decode_spec
    p = e.plan
    if p is None or why_not("decode", k.modes) or len(_dots_of(p)) != 2:
        return False
    names = list(p.kg.outputs) + list(p.kg.stats) + list(p.kg.inputs)
    try:
        decode_spec(p, _plan_storage(g, e, names))
    except (AttnError, KeyError, ValueError):
        return False
    return True


def dual_skeleton_executable(g, k, e):
    """the dual-B GEMM (sibling contractions sharing A, outputs elementwise in both accumulators) emits this plan"""
    from autokernel.codegen.skeletons.gemm import SpecError, dual_spec_from_plan
    p = e.plan
    if p is None or p.split > 1 or len(_dots_of(p)) != 2:
        return False
    try:
        sp = dual_spec_from_plan(p, _plan_storage(g, e, p.kg.roots))
    except (SpecError, KeyError, ValueError):
        return False
    if why_not("dual", plan_modes(k, e), {"A": sp["A"]}):  # only the staged all-gather of the shared A operand
        return False
    return sp["BM"] == 128 and sp["BN"] in (128, 256) and sp["BK"] in (32, 64, 128) and sp["N"] % 8 == 0 and len(sp["outs"]) <= 4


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
    """the grouped (MoE expert) generator (codegen/skeletons/grouped.py) emits this plan (all-local boundaries)"""
    p = e.plan
    if p is None or why_not("grouped", k.modes) or not getattr(p.kg, "grouped", None):
        return False
    return grouped_codegen(p) is not None


def any_skeleton_executable(g, k, e):
    if getattr(getattr(e, "plan", None), "kg", None) is not None and getattr(e.plan.kg, "grouped", None):
        return grouped_skeleton_executable(g, k, e)
    return (skinny_skeleton_executable(g, k, e) or gemm_skeleton_executable(g, k, e) or ew_skeleton_executable(g, k, e)
            or decode_skeleton_executable(g, k, e)
            or attn_skeleton_executable(g, k, e) or dual_skeleton_executable(g, k, e))


def codegen_specs(g, k, e, general=False, only_general=False):
    """every (kind, spec) that can execute plan entry e of window kappa k: the specialized generator that accepts it
    and, with `general`, the general engine (any legal plan; hooked boundaries through its src / dst mode adapters,
    codegen/general.py); only_general: the general engine alone"""
    out = []
    plan = getattr(e, "plan", None)
    warp = getattr(plan, "engine", "wgmma") == "warp"      # WGMMA-infeasible: the general engine only
    indexed = plan is not None and plan.kg.grouped is not None
    cs = codegen_spec(g, k, e) if not warp and (not only_general or indexed) else None
    if cs is not None:
        out.append(cs)
    if general:
        gs = general_codegen_spec(g, k, e)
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


def general_codegen_spec(g, k, e):
    p = getattr(e, "plan", None)
    if p is None or getattr(p.kg, "grouped", None):
        return None
    src_modes, dst_modes = {}, {}
    for t, v in hooked(plan_modes(k, e)).items():
        a = adapter_of("general", v)                   # (read | write, adapter): codegen/adapters.py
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
    try:
        positions = _window_mask_positions(g, k, e)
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
        return "general", spec
    except (EngineError, Illegal, ValueError, KeyError, NotImplementedError):
        return None


def retiled(plan, floor=16, tries=16, grid_floor=1):
    """the plan, then the same structure with halved tiles (the largest grid tile first, then the serial tiles): grid
    axes are independent and a serial tile only changes the loop count, so roles, stages and contracts are kept"""
    from autokernel.kernel.kir import KTiling, TileMap, cta_tiling, derive
    yield plan
    gpu = plan.gpu
    site = plan.merge.site if plan.merge is not None else "last_arriver"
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
            candidate = derive(plan.kg, gpu, cta_tiling(plan.kg.key, consumer_wgs=1), hooks=plan.hooks, merge_site=site)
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
                candidate = derive(plan.kg, g2, cta_tiling(plan.kg.key, consumer_wgs=1),
                                   hooks=plan.hooks, relaxed=True, merge_site=site)
                candidate.engine = plan.engine
                yield candidate
            except Exception:  # noqa: BLE001
                continue


def codegen_spec(g, k, e):
    """(kind, spec) of the kernel a generator emits for plan entry e of window kappa k, or None"""
    p = e.plan
    if p is None:
        return None
    nd = len(_dots_of(p))
    outs = list(p.kg.outputs) + list(p.kg.stats)
    if getattr(p.kg, "grouped", None):
        selected = None if why_not("grouped", k.modes) else grouped_codegen(p)
        return ("grouped", selected[1]) if selected is not None else None
    try:
        if _window_mask_positions(g, k, e):
            return None                         # the hand-written emitters only receive local coordinates
        if nd == 0 and ew_skeleton_executable(g, k, e):
            from autokernel.codegen.skeletons.ew import ew_spec
            pm = plan_modes(k, e)
            esp = ew_spec(p.kg, _plan_storage(g, e, outs), world=g.mesh.world, **ew_modes(pm))
            if not (esp["mc"] or esp["mcst"]):              # (keeps the specs of kernels without multicast as before)
                del esp["mc"], esp["mcst"]
            return "ew", dict(esp=esp, kg=p.kg)
        if nd in (1, 2) and skinny_skeleton_executable(g, k, e):
            from autokernel.codegen.skeletons.skinny import skinny_spec
            return "skinny", skinny_spec(p, _plan_storage(g, e, outs))
        if nd == 1 and gemm_skeleton_executable(g, k, e):
            from autokernel.codegen.skeletons.gemm import spec_from_plan
            sp = spec_from_plan(p, _plan_storage(g, e, outs)[outs[0]])
            sp["hooks"] = 1 if any(v.startswith("stream:") for v in k.modes.values()) else 0
            return "gemm", sp
        if nd == 2 and decode_skeleton_executable(g, k, e):
            from autokernel.codegen.skeletons.decode import decode_spec
            sp = decode_spec(p, _plan_storage(g, e, outs + list(p.kg.inputs)))
            sp.pop("head_stride", None)
            return "decode", sp
        if nd == 2 and attn_skeleton_executable(g, k, e):
            from autokernel.codegen.skeletons.attn import attn_spec
            names = outs + list(p.kg.inputs)
            return "attn", attn_spec(p, _plan_storage(g, e, names))
        if nd == 2 and dual_skeleton_executable(g, k, e):
            from autokernel.codegen.skeletons.gemm import dual_spec_from_plan
            sp = dual_spec_from_plan(p, _plan_storage(g, e, outs))
            sp["hooks"] = 1 if any(v.startswith("stream:") for v in k.modes.values()) else 0
            return "dual", sp
    except Exception:  # noqa: BLE001  (a generator rejects the plan)
        return None
    return None


GEN_REV = {"decode": 3, "skinny": 6, "grouped": 2}     # bump when a generator's emitted code changes (stale measurements drop out)


def spec_key(kind, spec):
    """names-free identity of a generated kernel *body* (what a measurement times): hooks and tensor names excluded"""
    import hashlib
    import json
    if kind == "ew":
        from autokernel.codegen.skeletons.ew import source
        esp = spec["esp"]
        remote = bool(esp.get("rread") or esp.get("lamport") or esp.get("mc") or esp.get("mcst"))
        src, _ = source(spec["kg"], dict(esp, rread=[], lamport=[], mc=[], mcst=[], cap=remote), "k")
        body = [ln for ln in src.splitlines() if not ln.startswith(("// tensors:", "// strides:"))]
        rr = esp.get("rread") and len(esp["rread"])
        if esp.get("lamport"):                            # same body and launch cap as a remote-read kernel
            rr = len(esp["lamport"])
        if esp.get("mc") or esp.get("mcst"):              # the body measured with local loads / stores, the cap of a sync kernel
            rr = len(esp.get("mc", [])) + len(esp.get("mcst", []))
        ident = ["ew", body, rr]
    elif kind == "gemm":
        ident = ["gemm", spec["M"], spec["N"], spec["K"], spec["BM"], spec["BN"], spec["BK"], spec["STAGES"], spec.get("split", 1),
                 spec["expr"], [(f[1], f[2]) for f in spec["fields"]], spec["b_kmajor"]]
    elif kind == "dual":
        ident = ["dual", spec["M"], spec["N"], spec["K"], spec["BM"], spec["BN"], spec["BK"], spec["STAGES"], spec["exprs"],
                 [(f[1], f[2]) for f in spec["fields"]]]
    elif kind == "skinny":
        ident = ["skinny"] + [spec[x] for x in ("M", "N", "K", "BN", "BK", "S", "STAGES", "NW", "blay", "pro", "stats")] + \
            [bool(spec.get("persistent"))] + \
            [[(o["expr"], o["off"], o["ctype"]) for o in spec["outs"]], [tuple(f[1:]) for f in spec["fields"]],
             len(spec["kfields"]), len(spec.get("afields", []))]
    elif kind == "grouped":
        ident = ["grouped"] + [spec[x] for x in ("case", "mode", "BM", "BN", "BK", "STAGES", "a_mmajor", "b_kmajor", "E_loc",
                                               "rows_e", "align")] + [spec.get("K"), spec.get("M"), spec["N"], spec["expr"]] + \
            [sorted(spec["has_tk"].values())]
        if spec.get("indexed"):
            ident.append("indexed")
        if "src" in spec:
            ident.append(spec["src"])
    elif kind == "decode":
        ident = ["decode"] + [spec[x] for x in ("H", "R", "Sk", "D", "scale", "S", "BN", "STAGES", "NW")] + [bool(spec.get("persistent"))] + \
            [sorted(spec["rs"].items()), sorted(spec["hs"].items()), bool(spec.get("L"))]
        if spec.get("softcap") or spec.get("norm", "softmax") != "softmax":        # a variant is another kernel
            ident.append([spec.get("softcap"), spec.get("norm"), spec.get("sigmoid_bias")])
    elif kind == "general":
        ident = ["general", spec["src"].replace(spec["fn"], "k")]
    else:
        ident = ["attn"] + [spec[x] for x in ("H", "Sq", "Sk", "D", "scale", "causal", "BN", "pingpong", "persistent")] + \
            [spec["dQ"], spec["dK"], spec["dV"], spec["dO"], bool(spec.get("L"))]
    if GEN_REV.get(kind, 1) > 1:
        ident = [GEN_REV[kind]] + ident
    return hashlib.sha1(json.dumps(ident, sort_keys=True, default=str).encode()).hexdigest()[:16]


def spec_key_of_exported(kernel):
    """spec_key of a kernel record of an exported plan JSON (the stored spec / generated source)"""
    import hashlib
    import json
    sp = kernel["spec"]
    kind = sp.get("kind", "gemm")
    if kind == "ew":
        src = sp["body_src"].replace(sp["body_fn"], "k") if sp.get("body_src") else sp["src"].replace(sp["fn"], "k")
        body = [ln for ln in src.splitlines() if not ln.startswith(("// tensors:", "// strides:"))]
        rr = sp.get("rread") and len(sp["rread"])
        if sp.get("lamport"):
            rr = len(sp["lamport"])
        if sp.get("mc") or sp.get("mcst"):
            rr = len(sp.get("mc", [])) + len(sp.get("mcst", []))
        ident = ["ew", body, rr]
        return hashlib.sha1(json.dumps(ident, sort_keys=True, default=str).encode()).hexdigest()[:16]
    return spec_key(kind, dict(sp, fields=[tuple(f) for f in sp.get("fields", [])]))
