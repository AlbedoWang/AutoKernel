"""Analytic kernel cost of sm90 kernel plans:

  T = max(T_hbm, T_l2, T_smem, T_cmp, T_chain, T_sched) + T_epi + launch(graph) [+ merge kernel]
    T_hbm   = (unique + ws + (1 - hit) * re-read) / hbm.bw(n)      n = active x per-iteration bytes x (stages-1)
    T_l2    = everything the CTAs load / l2.bw(2n)
    T_smem  = (TMA fills + WGMMA smem operand reads) / (smem_bw x SMs x wave efficiency)
    T_cmp   = MMA flops (M padded to 64) / (tc x mma_eff[N tile]) [+ or overlapped with] ew / ew_rate + sfu / sfu_rate,
              all / wave efficiency; pingpong overlaps the softmax with the MMA
    T_chain = waves x (2 L_hbm + iters x max(L_hbm / (stages-1), MMA time of one iteration))
    T_sched = CTAs (or persistent programs) / cta_rate
    hit     = 1 if a wave's working set (distinct operand slabs touched by `active` CTAs under the GM swizzle)
              fits the usable L2 (gpu.l2_usable_frac), else usable L2 / working set
regime = TP when n >= KAPPA x hbm.knee else LAT.  A kernel's boundary hooks are priced on top of this body time by
their step programs (price/steps.hook_time)."""
from __future__ import annotations

import math

from autokernel.kernel.feasible import check
from autokernel.kernel.kir import KernelPlan
from autokernel.kernel.kstats import KStats, Operand, arch

KAPPA = 0.8


def mma_eff(tile_n, A):
    tab = sorted((int(k), v) for k, v in A["mma_eff"].items())
    if tile_n >= tab[-1][0]:
        return tab[-1][1]
    if tile_n < tab[0][0]:
        return max(0.05, tab[0][1] * tile_n / tab[0][0])        # narrow WGMMA: issue-bound, ~linear in N
    for (n0, e0), (n1, e1) in zip(tab, tab[1:]):
        if n0 <= tile_n <= n1:
            return e0 + (e1 - e0) * (tile_n - n0) / (n1 - n0)
    return tab[-1][1]


def _passes(o, st, gm, l2_bytes):
    """how many times operand o streams from HBM under the tile raster order (an operand that fits in L2 is
    read once; l2_bytes: the usable L2, gpu.l2_usable_frac of it, autokernel/probes/l2.py).  CUTLASS / triton gemm_tma raster: tiles grouped by GM along the first grid axis (rows), column-major
    inside a group; batch grid axes outermost.  A column operand (on the second grid axis only) is re-read
    once per row group; a row operand is read once (a group's row panels stay in L2); an operand on neither
    grid axis is shared by every tile (read once if its per-CTA slab fits, else once per tile)."""
    full = o.full_elems * o.esize
    if full <= l2_bytes:
        return 1.0
    axes = list(st.grid_counts)
    if not axes:
        return 1.0
    a1 = axes[0]
    a2 = axes[1] if len(axes) > 1 else None
    on1, on2 = a1 in o.axes, (a2 in o.axes) if a2 else False
    if a2 is None:
        return 1.0 if on1 else float(st.grid_counts[a1])
    tm = st.grid_counts[a1]
    g = max(1, gm or 1)
    if on2 and not on1:
        return float(-(-tm // g))
    if on1 and not on2:
        slab = o.cta_elems * o.esize
        return 1.0 if g * slab <= l2_bytes else float(st.grid_counts[a2])
    if on1 and on2:
        return 1.0
    return float(tm * st.grid_counts[a2])


MODEL_REV = 23    # invalidate cached prices when kernel_time changes


def kernel_time(plan: KernelPlan, m, arch_name="sm90", feas=None, spec=None):
    """(seconds, detail) of one kernel plan on machine m (price/hw.Machine)"""
    if spec is not None:
        return _program_time(spec, m, arch_name)
    A = arch(arch_name)
    feas = feas or check(plan, arch_name, smem_sm=m.gpu.smem_sm)
    st = feas.stats
    gpu = m.gpu
    hbm, l2 = m.memories["hbm"], m.memories["l2"]
    occ = max(1, feas.occupancy)
    pingpong = plan.cta.get("pattern", "coop") == "pingpong"
    # a pingpong CTA hosts one tile per consumer warpgroup
    res = gpu.sms * occ * (max(1, int(plan.cta.get("consumer_wgs", 1))) if pingpong else 1)
    P = st.P
    persistent = plan.persistent
    nprog = min(P, res)
    active = min(P, res)
    waves = -(-P // res)
    eff = P / (waves * res)
    stages = max(2, st.meta["stages"])
    depth = stages - 1 if st.looped else 1
    # ---- memory
    per_iter = sum(o.tile_elems * o.esize for o in st.operands if o.residency == "streamed")
    if not st.looped:
        per_iter = sum(o.cta_elems * o.esize for o in st.operands)
    n = active * per_iter * depth
    unique_in = sum(o.full_elems * o.esize for o in st.operands)
    loaded = float(P) * sum(o.cta_elems * o.esize * o.loads * o.frac for o in st.operands)
    gm = int(plan.gpu.get("gm", 1) or 1)
    dram_in = sum(min(_passes(o, st, gm, gpu.l2_bytes * gpu.l2_usable_frac) * o.loads * o.full_elems * o.esize,
                      float(P) * o.cta_elems * o.esize * o.loads * o.frac)
                  for o in st.operands)
    hit = 1.0 - (dram_in - unique_in) / max(1.0, loaded - unique_in) if loaded > unique_in else 1.0
    dram = dram_in + st.out_bytes + st.ws_bytes
    hs = A.get("hbm_stream")
    if hs and st.looped:                 # streamed operands: the loaded-latency curve (arch json note)
        pp = hs.get("p", 3.0)
        bw = (hs["peak"] ** -pp + (n / hs["latency"]) ** -pp) ** (-1.0 / pp) if n > 0 else hs["peak"]
    else:
        bw = hbm.bw(n) if n > 0 else hbm.peak
    t_hbm = dram / bw
    # tiles stream from L2 by TMA bulk copies: the machine's L2 curve shape, the arch's TMA peak
    l2_peak = max(l2.peak, A.get("l2_tma_bw", l2.peak))
    l2_lin = (2 * n) / l2.latency if n > 0 else math.inf
    l2_bw = (l2_peak ** -l2.p + l2_lin ** -l2.p) ** (-1.0 / l2.p) if n > 0 else l2_peak
    t_l2 = (loaded + st.out_bytes) / l2_bw
    # ---- shared memory traffic
    wgs = max(1, int(plan.cta.get("consumer_wgs", 1)))
    smem_bytes = 0.0
    for d in st.dots:
        a_b = 0 if (d.a_from_regs or d.a_shared) else d.tile_m * d.tile_k * 2
        b_b = d.tile_n * d.tile_k * 2 * (wgs if plan.cta.get("pattern", "coop") != "pingpong" and d.wg_split == "m" else 1)
        smem_bytes += float(P) * max(1, st.iters) * (a_b + b_b)
    smem_bytes += loaded                                    # TMA fills
    smem_bw = A["smem_bw_bytes_per_clk_sm"] * A["clock_hz"] * gpu.sms
    t_smem = smem_bytes / (smem_bw * eff)
    # ---- compute
    comp = gpu.compute
    t_mma = 0.0
    for d in st.dots:
        t_mma += float(P) * d.flops_cta / (comp["tc"] * mma_eff(d.inst_n or d.tile_n, A))
    t_ew = (st.ew_ops + st.rescale_ops) / comp["ew"] + st.sfu_ops / comp["sfu"]
    t_cmp = t_mma + t_ew
    t_cmp /= eff
    # ---- serial chain of one CTA (latency regime) and scheduling
    t_iter_mma = (sum(d.flops_cta for d in st.dots) / max(1, st.iters)) / (comp["tc"] / gpu.sms) if st.dots else 0.0
    tiles_per_prog = -(-P // nprog)
    chain_units = tiles_per_prog if persistent else waves
    t_chain = chain_units * (2 * hbm.latency + max(1, st.iters) * max(hbm.latency / depth, t_iter_mma, gpu.iter_latency))
    t_sched = (nprog if persistent else P) / gpu.cta_rate
    # ---- epilogue (exposed part) and the derived merge kernel of a split
    hbm_w = m.memories.get("hbm_write", hbm)
    t_out = st.out_bytes / hbm_w.bw(max(1.0, active * st.out_tile_elems * 2))
    t_epi = t_out / (tiles_per_prog if persistent else 1)
    t_merge = 0.0
    if plan.split > 1:
        t_merge = (st.ws_bytes + st.out_bytes) / (hbm.bw(st.ws_bytes) if st.ws_bytes else hbm.peak) + m.launch("graph")
    body = max(t_hbm, t_l2, t_smem, t_cmp, t_chain, t_sched)
    t = body + t_epi + m.launch("graph") + t_merge
    regime = "TP" if n >= KAPPA * hbm.knee else "LAT"
    return t, dict(t_hbm=t_hbm, t_l2=t_l2, t_smem=t_smem, t_mma=t_mma, t_ew=t_ew, t_cmp=t_cmp, t_chain=t_chain,
                   t_sched=t_sched, t_epi=t_epi, t_merge=t_merge, n=n, hit=hit, waves=waves, eff=eff, regime=regime,
                   P=P, iters=st.iters, occ=occ, smem=feas.smem, regs=feas.regs, dram=dram)


def _program_time(spec, m, arch_name, *, resident_inputs=()):
    """Analytic selected-tile costs: direct loads, shared intermediates, synchronous MMA, one launch.

    Uses the machine's existing rates and emitted operations: T1 uses TMA/WGMMA rates, T2 its cp.async ring.
    Separate split merges use their own launch and CTA count. Causal skipping is not modeled here.
    Register pressure remains an estimate until compiler resources are available.
    """
    from autokernel.codegen.modes import in_kernel_waits
    from autokernel.mesh.ir import Illegal, Unsupported
    # (the enumeration passes its Selection / KStats objects; saved specs carry their dict forms)
    sel = spec["selection"]
    tiles = sel["tiles"] if isinstance(sel, dict) else sel.tiles
    if any(tile not in ("T0", "T1", "T2", "T3", "T4", "T5", "T6") for tile in tiles):
        raise Unsupported("missing cost rule for selected instruction tile")
    st = spec["stats"] if isinstance(spec["stats"], KStats) else KStats(**spec["stats"])
    operands = [o if isinstance(o, Operand) else Operand(**o) for o in st.operands]
    A, gpu = arch(arch_name), m.gpu
    hbm, l2 = m.memories["hbm"], m.memories["l2"]
    async_read = m.movers.get("hbm_cp_async_per_sm")
    threads = st.meta["threads"]
    regs = st.meta.get("regs", 40 + (10 if st.dots else 0))
    occ = gpu.resident(threads // 32, spec["smem"] + st.smem_resident, regs)
    if occ < 1:
        raise Illegal("selected kernel has zero CTA residency")
    capacity = gpu.sms * occ
    cluster = st.meta.get("cluster_m", 1)
    resident = capacity // cluster * cluster
    if st.meta["persistent"] and (cluster > 1 or in_kernel_waits(spec)):
        # a persistent kernel spinning in-kernel on data other streams deliver (staged chunks, Lamport slots), or a
        # clustered one, runs one CTA per SM (runtime/interp.py Interpreter._sms); any other persistent kernel fills
        # the device's residency (its launcher multiplies the SM count by the occupancy, codegen/general.py)
        resident = min(resident, gpu.sms // cluster * cluster)
    if resident == 0:
        raise Illegal("selected cluster does not fit the device")
    smem_bw = A["smem_bw_bytes_per_clk_sm"] * A["clock_hz"] * gpu.sms
    detail = dict.fromkeys(("t_hbm", "t_l2", "t_smem", "t_mma", "t_ew", "t_cmp", "t_chain", "dram"), 0.0)
    tiles, body, merge, loaded, dram_in, max_inflight = [], 0.0, 0.0, 0.0, 0.0, 0.0
    overlap = {}                       # group -> summed (hbm, l2, smem, mma, ew, chain) of rows that run concurrently
    for row in st.meta["tiles"]:
        if row["tile"] not in ("T0", "T1", "T2", "T3", "T4", "T5", "T6"):
            raise Unsupported(f"missing cost rule for {row['tile']}")
        units, repeats = row["units"], row["iters"]
        count = units * repeats
        phase = row.get("phase", "body")
        phase_capacity = capacity if phase == "merge" else resident
        active = min(units, phase_capacity)
        waves = math.ceil(units / phase_capacity)
        wave_eff = units / (waves * phase_capacity)
        work_eff = wave_eff * row["workers"] / row.get("compute_threads", threads)
        reads, writes = count * row["loaded"], count * row["out_bytes"]
        dram_read = reads
        if "operand" in row:
            o = operands[row["operand"]]
            dram_read = (0.0 if o.name in resident_inputs else
                         min(reads, _passes(o, st, st.meta["gm"], gpu.l2_bytes * gpu.l2_usable_frac) * o.full_elems * o.esize))
        elif "operands" in row:
            dram_read = sum(min(count * nbytes, _passes(operands[i], st, st.meta["gm"], gpu.l2_bytes * gpu.l2_usable_frac)
                                * operands[i].full_elems * operands[i].esize) for i, nbytes in row["operands"]
                            if operands[i].name not in resident_inputs)
        depth = min(row.get("loop_iters", 1), max(1, row.get("pipeline", 1) - 1))
        loaded_inflight = row["loaded"] * depth
        if "levels" in row:
            # independent iterations (a split merge's parts within one round) have their loads in flight together
            loaded_inflight *= max(1.0, repeats / row["levels"])
        if "steps" in row:
            # A synchronous mover (T0 / T4 loop: load, then consume): each thread has one step's loads outstanding
            # (the generated loop consumes a step's loads before it issues the next), not the whole tile's --
            # memory-level parallelism is bounded by the thread count (a region that issues all of a thread's loads
            # first keeps them all in flight: inflight_steps).
            loaded_inflight = row["loaded"] * min(1.0, row["workers"] * row.get("inflight_steps", 1) / row["steps"])
        inflight = active * (loaded_inflight + row["out_bytes"])
        max_inflight = max(max_inflight, inflight)
        th = (dram_read + writes) / hbm.bw(inflight) if inflight else 0.0
        if async_read is not None and row["tile"] == "T2" and row["op"] == "MMA" and dram_read:
            # The cp.async issue rate is bounded by the SMs executing the CTA wave, independently of its in-flight bytes.
            peak = min(active, gpu.sms) * async_read.curve.peak
            hbm_rate = hbm.bw(inflight)
            read_rate = (hbm_rate ** -hbm.p + peak ** -hbm.p) ** (-1 / hbm.p)
            th = dram_read / read_rate + writes / hbm_rate
        tl = (reads + writes) / l2.bw(inflight) if inflight else 0.0
        if row.get("tma", row["tile"] == "T1") and inflight:
            peak = max(l2.peak, A.get("l2_tma_bw", l2.peak))
            bandwidth = (peak ** -l2.p + (2 * inflight / l2.latency) ** -l2.p) ** (-1.0 / l2.p)
            tl = (reads + writes) / bandwidth
        ts = count * row["smem_bytes"] / (smem_bw * wave_eff)
        efficiency = mma_eff(row["inst_n"], A) if "inst_n" in row else 1.0
        tm = count * row["mma_flops"] / (gpu.compute["tc"] * work_eff * efficiency)
        mma_latency = gpu.compute.get("mma_sync_latency", 0.0)
        mma_chains = gpu.compute.get("mma_sync_chains", 0)
        if mma_latency and mma_chains and (dependencies := row.get("mma_dependencies")):
            chain_time = waves * repeats * mma_latency * sum(
                instructions / min(independent, mma_chains) for instructions, independent in dependencies)
            tm = max(tm, chain_time)
        te = count * (row["ew_ops"] / gpu.compute["ew"] + row["sfu_ops"] / gpu.compute["sfu"]) / work_eff
        read_latency = (dram_read * hbm.latency + (reads - dram_read) * l2.latency) / reads if reads else 0.0
        chain = waves * row.get("levels", repeats) * read_latency
        if "pipeline" in row:
            iterations = row["loop_iters"]
            # The first tile must arrive before consumption; the remaining requests share the ring's
            # outstanding slots. Each batch and enclosing-loop invocation starts a fresh ring.
            chain = waves * (repeats / iterations) * read_latency * (1 + (iterations - 1) / depth)
        t = max(th, tl, ts, tm + te, chain)
        if row.get("overlap") and phase != "merge":
            group = overlap.setdefault(row["overlap"], [0.0] * 6)
            for i, value in enumerate((th, tl, ts, tm, te, chain)):
                group[i] += value
        elif phase == "merge":
            merge += t
        else:
            body += t
        loaded += reads
        dram_in += dram_read
        values = dict(t_hbm=th, t_l2=tl, t_smem=ts, t_mma=tm, t_ew=te, t_cmp=tm + te, t_chain=chain,
                      dram=dram_read + writes)
        for key, value in values.items():
            detail[key] += value
        tiles.append(dict(tile=row["tile"], op=row["op"], phase=phase, units=units, iters=repeats,
                          pipeline=row.get("pipeline", 1), time=t, **values))
    for th, tl, ts, tm, te, chain in overlap.values():
        body += max(th, tl, ts, tm, te, chain)
    waves = math.ceil(st.P / resident)
    loop_chain = waves * st.iters * gpu.iter_latency if st.looped else 0.0
    detail["t_chain"] = max(detail["t_chain"], loop_chain)
    scheduled = min(st.P, resident) if st.meta["persistent"] else st.P
    t_sched = scheduled / gpu.cta_rate
    t_merge = 0.0
    if st.meta.get("merge_site") == "kernel":
        t_merge = max(merge, math.prod(st.grid_counts.values()) / gpu.cta_rate) + m.launch("graph")
    t = max(body, loop_chain, t_sched) + m.launch("graph") + t_merge
    unique = {o.name: o.full_elems * o.esize for o in operands}
    unique_in = sum(unique.values()) + st.ws_bytes
    hit = min(1.0, max(0.0, 1.0 - (dram_in - unique_in) / (loaded - unique_in))) if loaded > unique_in else 1.0
    detail.update(t_sched=t_sched, t_epi=0.0, t_merge=t_merge, n=max_inflight,
                  hit=hit, waves=waves, eff=st.P / (waves * resident),
                  regime="TP" if max_inflight >= KAPPA * hbm.knee else "LAT", P=st.P, iters=st.iters,
                  occ=occ, smem=spec["smem"], regs=regs, tiles=tiles)
    return t, detail
