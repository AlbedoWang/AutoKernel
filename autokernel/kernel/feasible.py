"""Hard feasibility of a KernelPlan on sm90: shared memory (pipeline stages + resident
operands + epilogue staging + barriers), registers per consumer thread (CUTLASS-style setmaxnreg budget),
occupancy, TMA box and alignment limits (L4), WGMMA instruction shapes (L5), library-leaf legality with
hooks (L7).  Returns a Feasibility record; `ok` False carries the reasons."""
from __future__ import annotations

from dataclasses import dataclass, field

from autokernel.kernel.kir import INKERNEL_WAIT_HOOKS, KernelPlan
from autokernel.kernel.kstats import KStats, analyze, arch

# hooks that live inside the kernel body / epilogue (a library kernel cannot host them)
KERNEL_HOOKS = INKERNEL_WAIT_HOOKS | {"ptr_select", "partials", "push_owner", "push_a2a", "count_progress", "carry_in",
                                      "carry_out", "accumulate", "peer_fold", "mc_reduce", "mc_store"}


@dataclass
class Feasibility:
    ok: bool
    reasons: list = field(default_factory=list)
    smem: int = 0
    regs: int = 0
    reg_budget: int = 0
    occupancy: int = 0
    threads: int = 0
    stats: KStats = None


def reg_budget(consumer_wgs, A):
    """per-thread registers a consumer warpgroup may take after setmaxnreg (producer warpgroup shrinks to
    `producer_regs`), multiple of 8, capped by the ISA limit"""
    per_thread_total = A["regs_sm"] // A["threads_per_wg"]          # 512 register-columns per warpgroup slot
    b = (per_thread_total - A["producer_regs"]) // max(1, consumer_wgs)
    b = b // 8 * 8
    return min(b, A["regs_per_thread_max"] // 8 * 8)


def consumer_regs(plan: KernelPlan, st: KStats, A):
    """registers per consumer thread: accumulators + RS A fragments + carried state + overhead"""
    wgs = max(1, int(plan.cta.get("consumer_wgs", 1)))
    # coop: the warpgroups split one CTA tile along M; pingpong: each warpgroup holds a whole tile
    threads = A["threads_per_wg"] * (wgs if plan.cta.get("pattern", "coop") != "pingpong" else 1)
    acc = 0
    frag = 0
    for d in st.dots:
        acc += -(-d.tile_m * d.tile_n * max(1, d.batch_tile) // threads)        # fp32 accumulator tile
        if d.a_from_regs:
            frag += -(-d.tile_m * d.tile_k * 2 // (threads * 4))               # bf16 A fragment, 2 per register
    return acc + frag + st.state_regs + 40


def check(plan: KernelPlan, arch_name="sm90", smem_sm=None) -> Feasibility:
    A = arch(arch_name)
    st = analyze(plan, arch_name)
    reasons = []
    wgs = max(1, int(plan.cta.get("consumer_wgs", 1)))
    threads = A["threads_per_wg"] * (1 + wgs)
    # ---- shared memory: the epilogue stages its output slab in the (then free) stage-0 buffer, except in a
    # persistent kernel, whose epilogue overlaps the next tile's mainloop and needs its own buffer
    staging = 0
    if st.dots and plan.persistent:
        staging = min(st.out_tile_elems, max(d.tile_m for d in st.dots) * A["epilogue_slab_cols"]) * 2
    smem = st.smem_mainloop + st.smem_resident + staging + A["barrier_bytes"]
    if smem > A["smem_per_cta_max"]:
        reasons.append(f"smem {smem} > {A['smem_per_cta_max']}")
    # ---- registers
    regs = consumer_regs(plan, st, A)
    budget = reg_budget(wgs, A)
    if regs > budget:
        reasons.append(f"registers {regs}/thread > budget {budget}")
    # ---- WGMMA shapes (L5)
    W = A["wgmma"]
    for d in st.dots:
        if d.tile_n < W["n_min"] or d.tile_n > W["n_max"] or d.tile_n % W["n_step"]:
            reasons.append(f"wgmma N tile {d.tile_n} not in [{W['n_min']},{W['n_max']}] step {W['n_step']}")
        if d.tile_k % W["k_bf16"]:
            reasons.append(f"wgmma K tile {d.tile_k} not a multiple of {W['k_bf16']}")
        if d.batch_tile != 1:
            reasons.append(f"batch axes {d.batch_axes} of a dot must have tile 1 (got {d.batch_tile})")
        if wgs == 2 and plan.cta.get("pattern", "coop") != "pingpong":
            if d.wg_split == "m" and d.tile_m % (W["m"] * 2):
                reasons.append(f"coop: 2 warpgroups split M {d.tile_m}, need a multiple of {2 * W['m']}")
            if d.wg_split == "n" and ((d.tile_n // 2) % W["n_step"] or d.tile_n // 2 < W["n_min"]):
                reasons.append(f"coop: 2 warpgroups split N {d.tile_n} below the wgmma granule")
    # ---- TMA (L4): streamed and smem-resident operands are TMA-loaded tiles
    T = A["tma"]
    for o in st.operands:
        if o.residency not in ("streamed", "smem"):
            continue
        if len(o.axes) > T["dims_max"]:
            reasons.append(f"{o.name}: tensor rank {len(o.axes)} > TMA {T['dims_max']} dims")
            continue
        inner = o.axes[-1]
        inner_tile = _tile_of(plan, inner)
        if (inner_tile * o.esize) % T["inner_bytes_multiple"]:
            reasons.append(f"{o.name}: inner tile {inner_tile} x {o.esize} B not a multiple of {T['inner_bytes_multiple']} B")
        if (plan.kg.axes[inner] * o.esize) % T["gmem_stride_align"] and len(o.axes) > 1:
            reasons.append(f"{o.name}: row stride {plan.kg.axes[inner] * o.esize} B not {T['gmem_stride_align']}-aligned")
        for a in o.axes[:-1]:
            t = _tile_of(plan, a)
            if t > T["box_max"] and t % T["box_max"]:
                reasons.append(f"{o.name}: tile {t} along {a} exceeds the TMA box and is not a multiple of it")
    # ---- library leaf (L7)
    if plan.lib is not None:
        bad = {h.split(":")[0] for h in plan.hooks} & KERNEL_HOOKS
        if bad:
            reasons.append(f"library leaf cannot host in-kernel hooks {sorted(bad)}")
    # ---- occupancy
    smem_sm = smem_sm or A["smem_per_cta_max"] + 1024
    regs_cta = A["threads_per_wg"] * (A["producer_regs"] + wgs * max(regs, 8))
    occ = min(32, max(0, smem_sm // max(1, smem)), max(0, A["regs_sm"] // max(1, regs_cta)))
    if occ < 1:
        reasons.append("occupancy 0")
    return Feasibility(not reasons, reasons, smem, regs, budget, occ, threads, st)


def _tile_of(plan, a):
    from autokernel.kernel.kir import _tile_extent
    return _tile_extent(plan.gpu, plan.roles, plan.kg, a)


def _warp_reason(r):
    """a WGMMA instruction-shape rule (L5) or a TMA box rule (L4): neither binds the general engine (mma.sync on padded
    fragments, scalar global loads)"""
    return (r.startswith(("wgmma N tile", "wgmma K tile", "batch axes")) or "inner tile" in r or "row stride" in r
            or "TMA" in r)


def warp_only(feas: Feasibility, plan: KernelPlan) -> bool:
    """feasible_warp: the plan fails only WGMMA / TMA shape rules (e.g. a decode GEMV's one-row side, a
    contraction over several axes) and runs one consumer warpgroup -- the general engine executes it (its own shared
    memory check at code generation)"""
    return (not feas.ok and int(plan.cta.get("consumer_wgs", 1)) == 1 and not plan.cta.map
            and all(_warp_reason(r) for r in feas.reasons))
