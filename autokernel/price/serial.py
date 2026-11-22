"""Time of a serial (ring / streamed) op.

Per rank, a step-granular serial op runs three timelines: an inbound copy stream fetches the visiting blocks, the
compute stream runs one kernel per step (plus the fold of its result into the carried state), an outbound copy stream
pushes or carries the step's partial.  B staging buffers bound how far the fetches run ahead.  The op's time is the
slowest rank's finish; its link time (the comm row of its segment) is the busiest rank's total transfer time.

Per-step kernel time (library kernels): GEMM-shaped ops from the GEMM table at the step's local shape; attention from
the measured causal-square rate per visible (query, key) pair -- the same efficiency the all-gather-based context
parallel leaf is priced with -- times the exact number of visible pairs of the step's chunk; bandwidth-bound ops
amortized.  Fully masked steps run no kernel (and fetch nothing when the block comes from its owner).
"""
from __future__ import annotations

from autokernel.mesh.ir import Graph, Op, Tiling, bytes_local, layout_of
from autokernel.mesh.regions import length, owned, ranges_of
from autokernel.mesh.steps import StepPlan, step_x_ranges
from autokernel.price.leaf import EW_EFF, op_model, op_time


def visible_pairs(rows, cols):
    """number of (q, k) pairs with q >= k for interval lists of query and key positions"""
    n = 0
    for r0, r1 in rows:
        for c0, c1 in cols:
            a, b = max(r0, c0), min(r1, c1)               # rows inside the column range: q - c0 + 1 keys each
            if b > a:
                n += ((a - c0 + 1) + (b - c0)) * (b - a) // 2
            a2 = max(r0, c1)                               # rows past it: every key
            if r1 > a2:
                n += (r1 - a2) * (c1 - c0)
    return n


def attn_pairs(g, op, sp, r, s):
    """visible (query, key) pairs of rank r's step-s chunk"""
    qax, kax = op.spec.get("query_axis", "s"), op.spec.get("key_axis", "k")
    q_t, k_t = op.inputs[0], op.inputs[1]
    xr = step_x_ranges(g, sp, r, s)
    if sp.axis == kax:
        rows = ranges_of(owned(g, sp.ins_first[q_t], r), g.tensor_axis_containing(q_t, qax, op)[0])
        cols = xr
    else:
        rows = xr
        cols = ranges_of(owned(g, sp.ins_first[k_t], r), g.tensor_axis_containing(k_t, kax, op)[0])
    return visible_pairs(rows, cols) if op.spec.get("causal") else length(rows) * length(cols)


def step_kernel_time(g: Graph, op: Op, tl: Tiling, sp: StepPlan, r: int, s: int, m, tab, base_time, pair_rate=None,
                     gemm_cal=1.0):
    """seconds of the step-s library kernel on rank r (0 if the step is fully masked).  Attention: the base op's
    price (x whole on the unit: the gathered context-parallel leaf, measured or modelled) per visible pair of its
    busiest rank, times this chunk's visible pairs, plus one launch.  GEMM: the table at the step's shape, scaled by
    the base op's measured / modelled ratio (the step and the non-serial op are priced from the same source)."""
    if (r, s) in sp.skip:
        return 0.0
    if op.kind in ("attention", "attention_bwd"):
        return pair_rate * attn_pairs(g, op, sp, r, s) + m.launch("graph")
    if op.kind == "einsum":
        return gemm_cal * op_model(g, op, tl.base(), m, tab, sizes={sp.axis: length(step_x_ranges(g, sp, r, s))})
    return base_time / sp.T + m.launch("graph")


def state_bytes(g, tl, sp, o):
    """fp32 bytes of one rank's carried state of an output (an lse state adds the row max and sum)"""
    lay = layout_of(g, o, tl.base(), "out")
    n = bytes_local(g, lay) // g.tensors[o].esize
    c = sp.contract.get(o)
    inner = [g.axes[a].size for a in g.tensors[o].axes if g.axes[a].has("inner")]
    extra = 2 * n // inner[0] if (c is not None and any(a.kind == "max" for a in c.accs) and inner) else 0
    return 4 * (n + extra)


def _bound_movers(program, fetch_mover, push_mover):
    """Each constructed serial program binds one mover per direction."""
    def bound(direction, default):
        return next((p.mover for row in program.steps.values() for st in row
                     for p in getattr(st, direction) if p.mover), default)

    return bound("fetch", fetch_mover), bound("deliver", push_mover)


def serial_time(g: Graph, op: Op, tl: Tiling, sp: StepPlan, real, m, tab, B=2, program=None, compute=None, body_key=None,
                finish=None):
    """(seconds, link seconds, staging bytes) of a step-granular serial op.  real: the Real of
    its step transfers (mover ce | sm_copy | nccl, route, merge_site).  The step program (mesh/steps.derive_program)
    gives every rank's pieces per step; the step's work is its library kernel (plus the fold of its result into the
    carried state, the fp32 accumulator's read-modify-write, the receiving side's add of a delivered partial); one
    timeline prices it (price/steps.program_time). A generated leaf supplies its selected compute timeline."""
    from autokernel.mesh.steps import StepReal, _check_library_folds, _serial_delivery_slots, derive_program
    from autokernel.price.steps import measured_program, program_time
    route = real.route
    site = real.merge_site or "collective"
    n = g.mesh.gsize(sp.along)
    step_real = StepReal(route, site)
    P = program if program is not None else derive_program(g, op, tl, step_real, sp)
    # Unbound programs from derive_program have no movers yet.
    cm = "sm_copy" if real.mover == "sm_copy" else "ce"
    fetch_mover = "nccl" if (real.mover == "nccl" or route == "neighbor") else cm
    push_mover = "nccl" if (real.mover == "nccl" or site == "carry") else cm
    fetch_mover, push_mover = _bound_movers(P, fetch_mover, push_mover)
    if compute is None:
        if program is None:
            _check_library_folds(g, op, sp, site)
        compute = _library_compute(g, op, tl, sp, P, m, tab)
    worst, link = program_time(P, m, compute, fetch_mover, push_mover, B=B, n=n, finish=finish,
                               delivery_slots=_serial_delivery_slots(sp, step_real))
    staging = B * sum(bytes_local(g, sp.ins_first[t]) // sp.chunks for t in sp.arrive)
    key = serial_key(g, op, tl, P, fetch_mover, push_mover, B, body_key)
    meas = measured_program(key)
    if meas is not None:
        worst = meas
    return worst, link, staging


def _library_compute(g, op, tl, sp, P, m, tab):
    from autokernel.runtime.dispatch import library_op

    op = library_op(g, op)
    base_time = op_time(g, op, tl.base(), m, tab)
    hbm = m.memories["hbm"].peak
    launch = m.launch("graph")
    lse_acc = [o for o, rr in sp.out_rule.items()
               if rr == "accumulate" and sp.contract.get(o) is not None and any(a.kind == "max" for a in sp.contract[o].accs)]
    fold = sum(3 * state_bytes(g, tl, sp, o) for o in lse_acc) / (hbm * EW_EFF) + (launch if lse_acc else 0.0)
    pair_rate = None
    gemm_cal = 1.0
    if op.kind == "einsum":
        mod = op_model(g, op, tl.base(), m, tab)
        gemm_cal = base_time / mod if mod > 0 else 1.0
    # a plain-sum accumulation across steps by library kernels re-reads and re-writes the fp32 accumulator every
    # step after the first (GEMM beta = 1)
    acc_rw = sum(8 * bytes_local(g, layout_of(g, o, tl.base(), "out")) // g.tensors[o].esize
                 for o, rr in sp.out_rule.items()
                 if rr == "accumulate" and not (sp.contract.get(o) is not None and any(a.kind == "max" for a in sp.contract[o].accs)))
    acc_step = acc_rw / hbm
    if op.kind in ("attention", "attention_bwd"):
        busiest = max(sum(attn_pairs(g, op, sp, r, s) for s in range(sp.T)) for r in range(g.mesh.world))
        pair_rate = base_time / max(1, busiest)
    comp = {}
    for r in range(g.mesh.world):
        row = []
        for st in P.steps[r]:
            c = step_kernel_time(g, op, tl, sp, r, st.s, m, tab, base_time, pair_rate, gemm_cal)
            if c and fold:
                c += fold                                         # library kernel: (O, lse) folded into the state
            if c and st.s and acc_step:
                c += acc_step                                     # library kernel: accumulator read-modify-write
            for p in st.deliver:
                c += 2 * p.nbytes / (hbm * EW_EFF) + launch       # the receiving side's accumulate / fold
            row.append(c)
        comp[r] = row
    return comp


def serial_key(g, op, tl, P, fetch_mover, push_mover, B, body_key=None):
    """price key of a serial op's program: the op's library leaf at the base tiling, the program's communication
    structure, the movers and staging slots (names-free: identical layers share it)"""
    from autokernel.price.leaf import leaf_key
    from autokernel.price.steps import program_key
    key = leaf_key(g, op, tl.base()) if body_key is None else ("general", body_key)
    fetch_mover, push_mover = _bound_movers(P, fetch_mover, push_mover)
    return program_key("serial", key, P.key(), fetch_mover, push_mover, B)
