"""Kernel-plan enumeration: for one kernel graph (one rewrite variant) and its boundary
hooks, every legal (roles, stage structure, gpu tiling, cta tiling) -> derive -> sm90 feasibility ->
analytic cost; retention keeps the best few per structure plus a diversity set.

Structure first: role assignments of the reduction axes (serial / whole / split) and their stage structures
(contracts) are derived once; tiles, stages, warpgroups, persistence and raster order vary inside.

Pruning before derive (sound for sm90): an axis that is an M or N side of a dot is tiled >= 64 unless the
whole axis is smaller (WGMMA M granule; narrow N only when the axis is narrow); splits only while the grid
alone does not fill the GPU; in-kernel waits force persistent + rotated order."""
from __future__ import annotations

import itertools
import math
from collections import defaultdict
from dataclasses import dataclass, field, replace

from autokernel.kernel.contract import stage_structures
from autokernel.kernel.cost import kernel_time
from autokernel.kernel.expr import axes_of
from autokernel.kernel.feasible import check
from autokernel.mesh.ir import Illegal, Unsupported
from autokernel.kernel.kir import (INKERNEL_WAIT_HOOKS, SMEM_BYTES, KernelGraph, KernelPlan, _dot_operands, _dots,
                                  _residency_smem, cta_tiling, derive, gpu_tiling)
from autokernel.kernel.lower_plan import _direct_restriction

GRID_T = (64, 128, 256)
SERIAL_T = (32, 64, 128)
SPLITS = (2, 4, 8, 16, 32, 64, 128)
STAGES = (2, 3, 4, 5, 6)
CTA_OPTS = (("coop", 1), ("coop", 2), ("coop_pp", 2), ("pingpong", 2))
WHOLE_SPATIAL_CAP = 256          # a spatial axis may be held whole in a CTA up to this extent
from autokernel.kernel.kir import WHOLE_CAP  # noqa: E402
WHOLE_REDUCE_CAP = 256           # a reduction axis may be reduced in-block (no loop) up to this extent
MAX_STRUCT_KEEP = 3
TOPK = 8


@dataclass
class Candidate:
    plan: KernelPlan
    price: float
    detail: dict
    smem: int
    regs: int
    struct_key: tuple


@dataclass
class EnumResult:
    kept: list
    counts: dict = field(default_factory=dict)


def _axis_classes(kg: KernelGraph):
    """reduced / spatial axes, the M-N axes and batch axes of the dots, and the `outer` axes that take small
    tiles (1, 2, 4): a non-innermost axis of a multi-axis M or N side (W[e,h,d]: N = h x d, h is tiled by 1-2
    heads), and a dot batch axis that an enclosing sum reduces (sum_h sum_d O W: K = h x d, h looped one head
    at a time while d is whole)"""
    cache = {}
    reduced = kg.reduce_axes()
    spatial = kg.spatial_axes()
    mn, batch, outer = set(), set(), set()
    pos = {a: i for i, a in enumerate(kg.order)}

    def innermost(side, operand):
        names = [n for n in kg.inputs if n in {t.name for t in _tensors(operand)}]
        for n in names:
            ax = [a for a in kg.inputs[n].axes if a in side]
            if len(ax) == len(side):
                return ax[-1]
        return max(side, key=lambda a: pos.get(a, 0))
    for fs, r in _dots(kg, cache):
        d = _dot_operands(fs, r, cache)
        exA = set(axes_of(d["A"], cache)) - {r.axis}
        exB = set(axes_of(d["B"], cache)) - {r.axis}
        b = exA & exB
        batch |= b
        mn |= (exA ^ exB)
        outer |= b & reduced
        for side, operand in ((exA - exB, d["A"]), (exB - exA, d["B"])):
            if len(side) >= 2:
                inn = innermost(side, operand)
                outer |= side - {inn}
    return reduced, spatial, mn, batch, outer


def _tensors(e):
    from autokernel.kernel.expr import Tensor, walk
    return [n for n in walk(e) if isinstance(n, Tensor)] if e is not None else []


def _divisors(n, choices):
    return [t for t in choices if t <= n and n % t == 0]


SMALL_T = (1, 2, 4)


def _grid_choices(a, n, mn, batch, outer=frozenset()):
    """tile choices of a spatial axis: None = whole (not grid-mapped)"""
    if n == 1:
        return [None]
    if a in batch:
        return [1] + ([None] if n <= WHOLE_SPATIAL_CAP else [])
    if a in mn:
        ts = _divisors(n, GRID_T) or ([n] if n < GRID_T[0] else [])
        if a in outer:
            ts = [t for t in SMALL_T if n % t == 0 and t < n] + [t for t in ts if t not in SMALL_T]
        return ts + ([None] if n <= WHOLE_SPATIAL_CAP and n not in ts else [])
    ts = _divisors(n, (16, 32, 64, 128, 256))
    if not ts:
        # an axis shorter than the smallest tile (a few rows): its largest proper small tile, which the provider's
        # retiling (search/providers.retiled) halves down to one row per CTA -- otherwise the axis is never split
        ts = [t for t in SMALL_T if n % t == 0 and t < n][-1:]
    return ts + ([None] if n <= WHOLE_SPATIAL_CAP else [])


QUICK_STAGES = (2, 3, 4)


def enumerate_plans(kg: KernelGraph, m, hooks=(), arch_name="sm90", frozen=(), sms=None, topk=TOPK,
                    stages_opts=STAGES, cta_opts=CTA_OPTS, quick=False, warp=False, required_tile=None):
    """quick: the first pricing round of the outer search -- pipeline depth {2, 4}, GM swizzle only 8 when two
    grid axes, persistent only for template plans (a non-persistent twin differs by launch quantization only).  warp: also construct
    and price the general emitter's actual selection, independently of WGMMA/TMA feasibility."""
    hooks = tuple(hooks)
    hk = {h.split(":")[0] for h in hooks}
    ptr_select = "ptr_select" in hk
    # Carried state ports are emitted by KProg and cannot be priced using a skeleton plan.
    carried = bool(hk & {"carry_in", "carry_out"})
    emit_general = (warp or ptr_select or carried) and not kg.grouped
    sliced_input = emit_general and any(_direct_restriction(kg, node) for node in kg.nodes())
    derive_budget = math.inf if sliced_input else SMEM_BYTES
    carry_axes = {axis for h in hooks for role, _, axis in (h.partition(":"),)
                  if role in ("carry_in", "carry_out") and axis}
    if quick:
        stages_opts = QUICK_STAGES
    from autokernel.kernel.kir import _dots
    if not _dots(kg, {}):
        # pingpong / coop_pp schedule MMA consumer warpgroups: without a contraction they are the coop plan again
        cta_opts = tuple(o for o in cta_opts if o[0] == "coop")
    sms = sms or m.gpu.sms
    reduced, spatial, mn, batch, outer = _axis_classes(kg)
    forced_whole = reduced & spatial
    # an output axis whose bound use has its own copy (kernel/lower_ops) stays whole as it was before the copy
    # existed; the copy only adds splitting it where the whole extent does not fit
    copied = {o for o in kg.origins.values() if o in kg.axes and kg.axes[o] <= WHOLE_CAP}
    forced_whole |= copied & spatial
    spatial_only = [a for a in kg.order if a in spatial and a not in reduced and a not in copied]
    reduce_only = [a for a in kg.order if a in reduced and a not in spatial]
    counts = defaultdict(int)
    by_struct = defaultdict(list)
    general_seen = set()
    waits = bool(hk & INKERNEL_WAIT_HOOKS)
    order = "rotated" if "staged_wait" in hk else "natural"
    # the general engine launches a persistent kernel with one CTA per SM (runtime/interp.py Interpreter._sms), so its
    # non-persistent twin is a different occupancy, not only another launch quantization: both stay in quick rounds
    persist_opts = (True,) if (waits or (quick and not emit_general)) else (False, True)
    # ---- reduction-axis roles: serial | whole | split (at most one split)
    role_opts = []
    for a in reduce_only:
        if a.startswith("_fold"):
            # a bound copy of an axis that is also an output axis (kernel/lower_ops renames it): whole, as the shared
            # axis was before the copy existed; looped only where the whole extent does not fit -- what the copy adds
            role_opts.append(["whole"] if kg.axes[a] <= WHOLE_CAP else ["serial"])
            continue
        o = ["serial"]
        if kg.axes[a] <= WHOLE_REDUCE_CAP:
            o.append("whole")
        o.append("split")
        role_opts.append(o)
    grid_opts = [_grid_choices(a, kg.axes[a], mn, batch, outer) for a in spatial_only]
    for rroles in itertools.product(*role_opts) if reduce_only else [()]:
        if list(rroles).count("split") > 1:
            continue
        lowered = {}
        selections = {}
        rmap = dict(zip(reduce_only, rroles))
        if any(rmap.get(axis) != "serial" for axis in carry_axes):
            continue
        loop_axes = [a for a, r in rmap.items() if r in ("serial", "split")]
        roles_for_stages = {a: ("serial" if a in loop_axes else "whole") for a in kg.axes}
        structs = list(itertools.islice(stage_structures(kg.reduces(), roles_for_stages), 3))
        if not structs:
            counts["no_stage_structure"] += 1
            continue
        split_axis = next((a for a, r in rmap.items() if r == "split"), None)
        serial_opts = [([t for t in SMALL_T if kg.axes[a] % t == 0] if a in outer else []) + _divisors(kg.axes[a], SERIAL_T)
                       for a in loop_axes]
        if any(not s for s in serial_opts):
            continue
        for gtiles in itertools.product(*grid_opts) if spatial_only else [()]:
            grid = [(a, t) for a, t in zip(spatial_only, gtiles) if t is not None and kg.axes[a] // t > 1 or (t == 1 and kg.axes[a] > 1)]
            if len(grid) > 3:
                counts["too_many_grid_axes"] += 1
                continue
            P_grid = math.prod(kg.axes[a] // t for a, t in grid) if grid else 1
            gm_opts = ((8,) if quick else (1, 8)) if len(grid) >= 2 else (1,)
            split_opts = [None]
            if split_axis is not None:
                # split while the grid alone fills the GPU poorly: too few tiles, or a ragged last wave
                waves = -(-P_grid // sms)
                ragged = P_grid / (waves * sms) < 0.9
                split_opts = [s for s in SPLITS if kg.axes[split_axis] % s == 0 and P_grid * s <= 8 * sms]
                if P_grid >= sms and not ragged:
                    split_opts = []
                if not split_opts:
                    continue
            for stiles in itertools.product(*serial_opts):
                ser = tuple(zip(loop_axes, stiles))
                for S in split_opts:
                    g2 = list(grid)
                    if S is not None:
                        part = kg.axes[split_axis] // S
                        st_tile = dict(ser)[split_axis]
                        if part % st_tile or part // st_tile < 2:
                            continue
                        if len(g2) >= 3:
                            continue
                        g2.append((split_axis, part))
                    for stages, (pattern, wgs), persist, gm in itertools.product(stages_opts, cta_opts, persist_opts, gm_opts):
                        counts["configs"] += 1
                        try:
                            gpu = gpu_tiling(kg.key, tuple(g2), ser, order=order, stages=stages, persistent=persist, gm=gm)
                            cta = _cta(kg, g2, pattern, wgs)
                            for si, st in enumerate(structs):
                                plan = derive(kg, gpu, cta, hooks=hooks, stages=st, frozen_params=frozen,
                                              smem_budget=derive_budget)
                                # A direct slice loads only part of its input. Let KProg size the generated tile.
                                legacy_fits = (not sliced_input or
                                               _residency_smem(kg, gpu, plan.roles, plan.residency)[1] <= SMEM_BYTES)
                                if legacy_fits:
                                    feas = check(plan, arch_name, smem_sm=m.gpu.smem_sm)
                                    if feas.ok and required_tile is None and not (ptr_select or carried):
                                        t, det = kernel_time(plan, m, arch_name, feas)
                                        counts["feasible"] += 1
                                        key = _struct_key(plan)
                                        by_struct[key].append(Candidate(plan, t, det, feas.smem, feas.regs, key))
                                    elif not feas.ok:
                                        counts["infeasible"] += 1
                                        counts["infeasible:" + feas.reasons[0].split()[0]] += 1
                                else:
                                    counts["infeasible"] += 1
                                    counts["infeasible:smem"] += 1
                                if emit_general:
                                    # Ring depth and the CTA organization select different instruction schedules.
                                    signature = (tuple((t.axis, t.tile) for t in gpu.map), gpu.serial,
                                                 tuple(s.describe() for s in plan.stages), plan.split, wgs,
                                                 pattern, persist, order, gm, stages)
                                    if signature in general_seen:
                                        continue
                                    general_seen.add(signature)
                                    from autokernel.codegen.selection import select
                                    from autokernel.kernel.kstats import analyze_program
                                    merges = (None,) if plan.merge is None else (plan.merge, replace(plan.merge, site="kernel"))
                                    for merge in merges:
                                        selected = replace(plan, merge=merge, engine="warp")
                                        try:
                                            program = _lowered(lowered, (gtiles, stiles, S, si), selected)
                                            selection = _select(selections, (gtiles, stiles, S, si), selected, program)
                                        except (Illegal, Unsupported):
                                            counts["general_unsupported"] += 1
                                            continue
                                        variants = [(selected, program, selection)]
                                        if sms >= 2 and "T1" in selection.tiles:
                                            clustered = replace(program, cluster_m=2)
                                            try:
                                                cluster_selection = _select(selections, (gtiles, stiles, S, si), selected,
                                                                            clustered)
                                            except Unsupported:
                                                pass
                                            else:
                                                cluster_gpu = replace(gpu, spec=tuple(sorted((*gpu.spec, ("cluster_m", 2)))))
                                                variants.append((replace(selected, gpu=cluster_gpu), clustered, cluster_selection))
                                        for selected, program, selection in variants:
                                            if required_tile is not None and required_tile not in selection.tiles:
                                                continue
                                            try:
                                                stats = analyze_program(program, selection, selection.smem, 4 * selection.ws_floats)
                                                spec = dict(selection=selection, stats=stats, smem=selection.smem)
                                                t, det = kernel_time(selected, m, arch_name, spec=spec)
                                            except (Illegal, Unsupported):
                                                counts["general_unsupported"] += 1
                                                continue
                                            selected.smem_bytes, selected.ws_bytes = selection.smem, 4 * selection.ws_floats
                                            counts["warp"] += 1
                                            key = _struct_key(selected)
                                            by_struct[key].append(Candidate(selected, t, det, selection.smem, det["regs"], key))
                        except Illegal as e:
                            counts["illegal"] += 1
                            counts["illegal:" + " ".join(str(e).split()[:3])] += 1
    kept = _retain(by_struct, topk)
    counts["structures"] = len(by_struct)
    counts["kept"] = len(kept)
    return EnumResult(kept, dict(counts))


SELECT_MEMO = True       # enumerate_plans: one selection per distinct input of codegen/selection.select (tests: off)


def _select(memo, config, plan, program):
    """codegen/selection.select(program), once per what it reads: the configuration's lowering (_lowered's key) and
    the variant fields select reads -- ring depth (the stages' pipelines: a program without loop stages reads none),
    CTA organization, merge site, M cluster, and persistence where an
    MMA statement exists (only the WGMMA and FMHA covers read it, codegen/wgmma.py, codegen/fmha.py, and both match
    contractions) -- not raster order or GM swizzle, which only the launch and the price read.  Errors are remembered
    and raised again."""
    from autokernel.codegen.selection import select
    if not SELECT_MEMO:
        return select(program)
    key = (config, tuple(sorted(plan.roles.items())), plan.split, plan.split_axis,
           repr(program.cta), program.merge_site, program.cluster_m, repr([s.pipeline for s in program.stages]),
           program.persistent and any(st.op == "MMA" for st in program.all_stmts()))
    hit = memo.get(key)
    if hit is None:
        try:
            hit = memo[key] = (select(program), None)
        except (Illegal, Unsupported) as e:
            hit = memo[key] = (None, e)
    if hit[1] is not None:
        raise type(hit[1])(*hit[1].args)
    return hit[0]


def _lowered(memo, config, plan):
    """kernel/lower_plan.lower_plan(plan), lowered once per configuration of one role assignment (grid tiles, serial
    tiles, split, stage structure): its variants -- persistence, CTA organization, raster order, GM swizzle, merge
    site, ring depth -- are what Lowering records in KProg fields and TStage.pipeline without reading them, so they
    are written into the configuration's lowering (as the cluster_m variant is)"""
    from autokernel.kernel.lower_plan import lower_plan
    key = (config, tuple(sorted(plan.roles.items())), plan.split, plan.split_axis)
    if key not in memo:
        try:
            memo[key] = lower_plan(plan)
        except (Illegal, Unsupported) as e:
            memo[key] = e
    base = memo[key]
    if isinstance(base, Exception):
        raise base
    gpu = plan.gpu
    depth = int(gpu.get("stages", 4 if base.indexed is not None else 1))

    def stage(s):
        return replace(s, pipeline=depth, pre=stmts(s.pre), body=stmts(s.body), post=stmts(s.post))

    def stmts(sts):
        return [replace(st, attr=dict(st.attr, stage=stage(st.attr["stage"]))) if st.op == "LOOP" else st for st in sts]
    return replace(base, stages=[stage(s) for s in base.stages], epi=stmts(base.epi), persistent=plan.persistent,
                   cta=plan.cta, raster=gpu.get("order", "natural"), gm=int(gpu.get("gm", 1) or 1),
                   merge_site=plan.merge.site if plan.merge is not None else "last_arriver",
                   cluster_m=gpu.get("cluster_m", 1))


def _cta(kg, grid, pattern, wgs):
    """two cooperating warpgroups split the first grid axis (the M side of the dots); batch axes of tile 1 (e.g. the
    expert axis of a grouped contraction) are not split -- the first grid axis past them is"""
    from autokernel.kernel.kir import _dots
    if pattern == "coop" and wgs == 2 and not _dots(kg, {}):
        # without a contraction the second warpgroup only adds threads over the same tile (no M split)
        return cta_tiling(kg.key, pattern=pattern, consumer_wgs=2)
    if pattern in ("coop", "coop_pp") and wgs == 2:
        grid = [x for x in grid if x[1] != 1] or list(grid)
        if not grid:
            raise Illegal("cooperating warpgroups need a grid axis to split")
        a, t = grid[0]
        if t >= 128 and t % 128 == 0:
            return cta_tiling(kg.key, axis=a, tile=t // 2, pattern=pattern, consumer_wgs=2)
        raise Illegal("cooperating warpgroups need an M tile multiple of 128")
    return cta_tiling(kg.key, pattern=pattern, consumer_wgs=wgs)


def _struct_key(plan):
    return (plan.kg.struct(), tuple(sorted(plan.roles.items())), tuple(s.describe() for s in plan.stages),
            plan.split > 1, tuple(sorted(plan.hooks)), plan.cta.get("pattern"), plan.cta.get("consumer_wgs", 1),
            plan.persistent, plan.engine,
            plan.merge.site if plan.merge else None, plan.gpu.get("cluster_m", 1))


def _retain(by_struct, topk):
    """best MAX_STRUCT_KEEP per structure (a config with wave efficiency < 0.6 is dropped when a sibling
    reaches 0.85), then the global top-k by price plus a diversity set: the best non-split, best split,
    best persistent, best non-persistent and the (price, smem) Pareto front"""
    pool = []
    for key, cs in by_struct.items():
        # near-equal prices (0.5% buckets): prefer the deeper pipeline (more latency slack than the model
        # resolves); keep distinct tile shapes, so the measured shortlist spans the tile space, not stage twins
        cs.sort(key=lambda c: (int(math.log(max(c.price, 1e-12)) / math.log(1.005)), -int(c.plan.gpu.get("stages", 2)), c.smem))
        if any(c.detail["eff"] >= 0.85 for c in cs):
            cs = [c for c in cs if c.detail["eff"] >= 0.6] or cs
        seen, keep = set(), []
        for c in cs:
            sig = (tuple((t.axis, t.tile) for t in c.plan.gpu.map), tuple(c.plan.gpu.serial))
            if sig in seen:
                continue
            seen.add(sig)
            keep.append(c)
            if len(keep) >= MAX_STRUCT_KEEP:
                break
        pool += keep
    pool.sort(key=lambda c: c.price)
    kept = pool[:topk]
    ids = {id(c) for c in kept}

    def add(c):
        if c is not None and id(c) not in ids:
            kept.append(c)
            ids.add(id(c))
    add(next((c for c in pool if c.plan.split == 1), None))
    add(next((c for c in pool if c.plan.split > 1), None))
    add(next((c for c in pool if c.plan.persistent), None))
    add(next((c for c in pool if not c.plan.persistent), None))
    add(next((c for c in pool if c.plan.engine == "warp" and c.plan.gpu.get("cluster_m", 1) == 1), None))
    add(next((c for c in pool if c.plan.gpu.get("cluster_m", 1) > 1), None))
    for site in ("last_arriver", "kernel"):
        add(next((c for c in pool if c.plan.engine == "warp" and c.plan.merge and c.plan.merge.site == site), None))
    best_smem = math.inf
    for c in pool:                                     # Pareto front on (price, smem)
        if c.smem < best_smem:
            add(c)
            best_smem = c.smem
    kept.sort(key=lambda c: c.price)
    return kept
