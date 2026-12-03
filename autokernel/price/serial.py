"""Time of a serial (ring / streamed) op.

Per rank, a step-granular serial op runs three timelines: an inbound copy stream fetches the visiting blocks, the
compute stream runs the step's kernel calls and folds their result into the carried state, an outbound copy stream
pushes or carries the step's partial.  B staging buffers bound how far the fetches run ahead.  The op's time is the
slowest rank's finish; its link time (the comm row of its segment) is the busiest rank's total transfer time.

Per-step kernel time (library kernels): GEMM-shaped ops from the GEMM table at the step's local shape; non-causal
attention from the model at the step's shape; standard causal forward from the shapes of the actual regional calls.
Other attention paths share the whole leaf's pair rate. Fully masked steps run no kernel. The whole program is priced
by this model (library leaves plus folds and movers).
"""
from __future__ import annotations

import math
import weakref

from autokernel.mesh.ir import Graph, Op, Tiling, Unsupported, bytes_local, layout_of, local_size
from autokernel.mesh.regions import length, owned
from autokernel.mesh.steps import StepPlan, step_x_ranges
from autokernel.price.leaf_tables import stream_time
from autokernel.price.leaf import attn_waves, noncausal_attention_eff, op_model, op_time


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


def _attention_step_intervals(g, op, sp, r, s):
    from autokernel.runtime.dispatch import _attention_ranges

    qax, kax = op.spec.get("query_axis", "s"), op.spec.get("key_axis", "k")
    q_t, k_t = op.inputs[0], op.inputs[1]
    xr = step_x_ranges(g, sp, r, s)
    rows = xr if sp.axis == qax else _attention_ranges(g, op, q_t, qax, owned(g, sp.ins_first[q_t], r))
    cols = xr if sp.axis == kax else _attention_ranges(g, op, k_t, kax, owned(g, sp.ins_first[k_t], r))
    return rows, cols


def attn_pairs(g, op, sp, r, s):
    """Visible (query, key) pairs of rank r's step-s chunk."""
    rows, cols = _attention_step_intervals(g, op, sp, r, s)
    return visible_pairs(rows, cols) if op.spec.get("causal") else length(rows) * length(cols)


def _causal_step_uses_shape(g, op, sp, impl=None):
    from autokernel.runtime.dispatch import dispatch

    return (op.kind == "attention" and op.spec.get("causal") and not op.spec.get("position_mask")
            and sp.axis in (op.spec.get("query_axis", "s"), op.spec.get("key_axis", "k"))
            and len(op.inputs) == 3 and all(g.tensors[t].dtype in ("bf16", "fp16") for t in op.inputs)
            and (impl or dispatch(g, op)) in ("cudnn", "flash"))


def _causal_piece_time(g, op, tiling, m, flash):
    """Bind the sizes common to the step's regional library calls."""
    from autokernel.runtime.dispatch import attention_roles

    q, k, v = op.inputs
    qa, ka = op.spec.get("query_axis", "s"), op.spec.get("key_axis", "k")
    sizes = [math.prod(local_size(g, op, tiling, a) for a in axes)
             for axes in attention_roles(g, op, q)[1:3]]
    instances = math.prod(sizes)
    score, value = (math.prod(local_size(g, op, tiling, a) for a in attention_roles(g, op, t)[4])
                    for t in (q, v))
    q_bytes = bytes_local(g, layout_of(g, q, tiling, "in")) / local_size(g, op, tiling, qa)
    kv_bytes = sum(bytes_local(g, layout_of(g, t, tiling, "in")) for t in (k, v)) / local_size(g, op, tiling, ka)
    out_bytes = instances * (value * g.tensors[q].esize + 4)
    work_bytes = instances * (4 * value + 4)  # FP32 O and LSE in the regional workspace
    hbm, tc, sms, launch = m.memories["hbm"].peak, m.gpu.compute["tc"], m.gpu.sms, m.launch("graph")
    dense_eff = 1.0 if flash else noncausal_attention_eff(m.name.split("x")[0], tc, hbm, sms)

    def region(pieces, total_rows):
        # CuDNN clears O and zeros LSE before initializing it to -inf. Flash
        # clears once only when the disjoint pieces leave some query rows empty.
        if not flash:
            seconds = stream_time(m, total_rows * (work_bytes + 4 * instances)) + 3 * launch
        elif sum(rows for _, rows, _, _, _ in pieces) != total_rows:
            seconds = stream_time(m, total_rows * work_bytes) + 2 * launch
        else:
            seconds = 0.0
        for _, rows, _, keys, causal in pieces:
            pairs = rows * (2 * keys - rows + 1) // 2 if causal else rows * keys
            eff = 1.0 if causal else dense_eff
            compute = 2 * (score + value) * instances * pairs / (tc * eff * attn_waves(rows, instances, sms))
            resident = (rows * (q_bytes + out_bytes) + keys * kv_bytes) / hbm
            seconds += max(compute, resident) + launch
            if flash or (len(pieces) == 1 and not causal):
                seconds += stream_time(m, rows * (out_bytes + work_bytes)) + 2 * launch
            else:  # the fused regional LSE merge reads both pairs and writes back the accumulator
                seconds += stream_time(m, rows * (out_bytes + 2 * work_bytes)) + launch
        return seconds

    return region


def step_kernel_time(g: Graph, op: Op, tl: Tiling, sp: StepPlan, r: int, s: int, m, tab, base_time, pair_rate=None,
                     gemm_cal=1.0, attn_cal=None, piece_time=None, prefix=False, *, weight_residency="rotation"):
    """seconds of the step-s library kernel on rank r (0 if the step is fully masked).  Non-causal attention forward
    (attn_cal given): the model at the step's shape -- its own SM waves: a few heads of a query shard per step run
    below the base op's occupancy -- scaled by the base op's measured / modelled ratio, as GEMM.  Other attention: the
    base op's price (x whole on the unit: the gathered context-parallel leaf, measured or modelled) per visible pair of
    its busiest rank, times this chunk's visible pairs, plus a launch per library call.  GEMM: the table at the step's shape, scaled by
    the base op's measured / modelled ratio (the step and the non-serial op are priced from the same source)."""
    if (r, s) in sp.skip:
        return 0.0
    if op.kind in ("attention", "attention_bwd"):
        from autokernel.runtime.dispatch import _attention_interval_pieces

        if attn_cal is not None:
            return attn_cal * op_model(g, op, tl.base(), m, tab, sizes={sp.axis: length(step_x_ranges(g, sp, r, s))})
        rows, cols = _attention_step_intervals(g, op, sp, r, s)
        pieces = _attention_interval_pieces(rows, cols, op.spec.get("causal"), prefix=prefix)
        if piece_time is not None:
            return piece_time(pieces, length(rows))
        pairs = sum(q * (q + 1) // 2 if diagonal else q * k for _, q, _, k, diagonal in pieces)
        return pair_rate * pairs + len(pieces) * m.launch("graph")
    if op.kind == "einsum":
        return gemm_cal * _step_gemm(g, op, tl.base(), sp.axis, length(step_x_ranges(g, sp, r, s)), m, tab,
                                    weight_residency)
    return base_time / sp.T + m.launch("graph")


_STEP_GEMM = weakref.WeakKeyDictionary()


def _step_gemm(g, op, base, axis, rows, m, tab, weight_residency):
    """op_model of a GEMM step at its local shape, memoized per graph: every rank and step of every serial candidate
    of the op asks for one of a few shapes"""
    memo = _STEP_GEMM.get(g)
    if memo is None:
        memo = _STEP_GEMM[g] = {}
    key = (op.name, base, axis, rows, id(m), id(tab), weight_residency)
    if key not in memo:
        memo[key] = op_model(g, op, base, m, tab, sizes={axis: rows}, weight_residency=weight_residency)
    result = memo[key]
    if result is None:
        raise Unsupported(f"{op.name}: no {weight_residency} calibration for the regional GEMM")
    return result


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
                finish=None, ranks=None, impl=None, *, weight_residency="rotation"):
    """(seconds, link seconds, staging bytes) of a step-granular serial op.  real: the Real of
    its step transfers (mover ce | sm_copy | nccl, route, merge_site).  The step program (mesh/steps.derive_program)
    gives every rank's pieces per step; the step's work is its library kernel (plus the fold of its result into the
    carried state, the fp32 accumulator's read-modify-write, the receiving side's add of a delivered partial); one
    timeline prices it (price/steps.program_time). A generated leaf supplies its selected compute timeline."""
    from autokernel.mesh.steps import StepReal, _check_library_folds, _serial_delivery_slots, derive_program
    from autokernel.price.steps import program_time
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
        compute = _library_compute(g, op, tl, sp, P, m, tab, site, ranks, impl, weight_residency=weight_residency)
    worst, link = program_time(P, m, compute, fetch_mover, push_mover, B=B, n=n, finish=finish,
                               delivery_slots=_serial_delivery_slots(sp, step_real))
    staging = B * sum(bytes_local(g, sp.ins_first[t]) // sp.chunks for t in sp.arrive)
    return worst, link, staging


def _output_moves(g, op, tl, sp, site, exact_puts=False):
    """per output: (rule, local elements at the base tiling, whether the serial axis cuts it, bytes the executor moves
    per output element besides the step kernel's own (runtime/serial_exec + runtime/lib._run_einsum), kernels for it,
    bytes per element of my own block's local add).  A partial or accumulated output is worked in an fp32 buffer
    (runtime/dispatch._regional_output_dtype): a library GEMM from low-precision inputs zeroes it and accumulates
    into it (beta = 1: written once more, read and written by the GEMM).  A stored or collectively merged step result
    lands in place only as one contiguous block of the output's dtype, else it is copied there (read the work value,
    write the output).  An owner-accumulated partial is copied into the send buffer (the output's dtype) and, for
    my own block, added into my fp32 accumulator here."""
    from autokernel.mesh.shapes import tile_shape
    from autokernel.runtime.dispatch import _regional_output_dtype
    low = any(g.tensors[t].dtype != "fp32" for t in op.inputs)
    out = {}
    for o, rule in sp.out_rule.items():
        shape = tile_shape(g, layout_of(g, o, tl.base(), "out"))
        cut = g.tensor_axis_containing(o, sp.axis, op)[0]
        lead = next((a for a, n in zip(g.tensors[o].axes, shape) if n > 1), None)
        esize = g.tensors[o].esize
        work32 = _regional_output_dtype(op, g.tensors[o].dtype, rule) == "fp32"
        wsize = 4 if work32 else esize
        per, kernels, own = 0, 0, 0
        if op.kind == "einsum" and work32 and low and rule == "partial":
            per, kernels = per + 3 * 4, kernels + 1
        if (rule == "store" or (rule == "partial" and site == "collective")) and not exact_puts:
            if not (cut is not None and cut == lead and wsize == esize):
                per, kernels = per + wsize + esize, kernels + 1
        elif rule == "partial" and site == "owner_acc":
            per, kernels = per + wsize + esize, kernels + 1
            own = 4 + esize + 4
        out[o] = (rule, math.prod(shape), cut is not None, per, kernels, own)
    return out


def _contiguous_block(extents, lens):
    """a block of lens inside a dense array of extents is one contiguous range: unit dims, then one cut dim, then
    whole dims"""
    i = 0
    while i < len(lens) and lens[i] == 1:
        i += 1
    return all(lens[d] == extents[d] for d in range(i + 1, len(lens)))


def _region_moves(g, op, sp, ranks, site, m, launch):
    """rank -> step -> seconds the serial executor spends making each step's operands dense and landing its stored /
    collectively merged results (runtime/serial_exec: an input region that is not one run per dim is copied into a
    dense buffer, one copy per run combination; a result that is not one contiguous block of the output's dtype is
    copied into place from the work buffer), from the regions frozen in the candidate (mesh/serial._serial_state)"""
    from autokernel.mesh.regions import length, nbytes, region_copy
    from autokernel.runtime.dispatch import _regional_output_dtype
    c = sp.chunks
    landed = [o for o, rule in sp.out_rule.items() if rule == "store" or (rule == "partial" and site == "collective")]
    out = {}
    for r, rank in enumerate(ranks):
        state = dict(rank)
        home, fin = dict(state["home"]), dict(state["fin_reg"])
        per = {}
        for (s, t), reg in dict(state["in_regions"]).items():
            if t in sp.arrive and s >= c:
                continue                                        # fetched into a staging slot
            rc = region_copy(home[t], reg)
            if rc["identity"] or all(len(runs) == 1 for runs in rc["runs"]):
                continue
            per[s] = per.get(s, 0.0) + stream_time(m, 2 * nbytes(g, t, reg)) + math.prod(len(x) for x in rc["runs"]) * launch
        for (s, o), reg in dict(state["val_regions"]).items():
            if o not in landed:
                continue
            rc = region_copy(fin[o], reg)
            wsize = 4 if _regional_output_dtype(op, g.tensors[o].dtype, sp.out_rule[o]) == "fp32" else g.tensors[o].esize
            extents = tuple(length(rs) for _, rs in fin[o])
            placed = (all(len(runs) == 1 and runs[0][2] == 0 for runs in rc["runs"]) and wsize == g.tensors[o].esize
                      and _contiguous_block(extents, rc["shape"]))
            if not placed:
                elems = math.prod(rc["shape"])
                per[s] = per.get(s, 0.0) + stream_time(m, (wsize + g.tensors[o].esize) * elems) + \
                    math.prod(len(x) for x in rc["runs"]) * launch
        out[r] = per
    return out


def _library_compute(g, op, tl, sp, P, m, tab, site="collective", ranks=None, impl=None, *,
                     weight_residency="rotation"):
    from autokernel.runtime.dispatch import dispatch, library_op

    op = library_op(g, op)
    if weight_residency != "rotation":
        from autokernel.mesh.semantics import _leaf_axes

        # The warm table covers BF16 store kernels with a dense, locally held RHS.
        # A visiting RHS, a sliced RHS, or an FP32 accumulator uses a different contract.
        if (op.kind != "einsum" or len(op.inputs) != 2 or op.inputs[1] in sp.arrive
                or sp.axis in _leaf_axes(g, op.inputs[1], op)
                or any(rule != "store" for rule in sp.out_rule.values())):
            raise Unsupported(f"{op.name}: warm calibration does not cover the serial GEMM contract")
    regional_causal = _causal_step_uses_shape(g, op, sp, impl)
    prefix = regional_causal and (impl or dispatch(g, op)) == "flash"
    piece_time = _causal_piece_time(g, op, tl.base(), m, prefix) if regional_causal else None
    base_time = op_time(g, op, tl.base(), m, tab) if piece_time is None else None
    hbm = m.memories["hbm"].peak
    launch = m.launch("graph")
    lse_acc = [o for o, rr in sp.out_rule.items()
               if rr == "accumulate" and sp.contract.get(o) is not None and any(a.kind == "max" for a in sp.contract[o].accs)]
    if regional_causal and lse_acc:
        # The geometry already priced the regional workspace. The outer LSE
        # merge reads both FP32 pairs and overwrites the carried pair.
        n = sum(bytes_local(g, layout_of(g, o, tl.base(), "out")) // g.tensors[o].esize
                for o, rule in sp.out_rule.items() if rule == "accumulate")
        fold = stream_time(m, 3 * 4 * n) + launch
    else:
        fold = stream_time(m, sum(5 * state_bytes(g, tl, sp, o) + bytes_local(g, layout_of(g, o, tl.base(), "out"))
                                  for o in lse_acc)) + (3 * launch if lse_acc else 0.0)
    pair_rate = attn_cal = None
    gemm_cal = 1.0
    if op.kind == "einsum":
        mod = op_model(g, op, tl.base(), m, tab)
        gemm_cal = base_time / mod if mod > 0 else 1.0
    if op.kind == "attention" and not op.spec.get("causal"):
        mod = op_model(g, op, tl.base(), m, tab)
        attn_cal = base_time / mod if mod > 0 else 1.0
    # a plain-sum accumulation across steps by library kernels re-reads and re-writes the fp32 accumulator every
    # step after the first (GEMM beta = 1)
    acc_rw = sum(8 * bytes_local(g, layout_of(g, o, tl.base(), "out")) // g.tensors[o].esize
                 for o, rr in sp.out_rule.items()
                 if rr == "accumulate" and not (sp.contract.get(o) is not None and any(a.kind == "max" for a in sp.contract[o].accs)))
    acc_step = acc_rw / hbm
    if piece_time is None and op.kind in ("attention", "attention_bwd") and attn_cal is None:
        busiest = max(sum(attn_pairs(g, op, sp, r, s) for s in range(sp.T)) for r in range(g.mesh.world))
        pair_rate = base_time / max(1, busiest)
    # the executor's output handling (fp32 work values, landing copies, owner_acc packing) is the same for any library
    # leaf with partial / stored step results (runtime/serial_exec.compute); attention prices its own fold above
    moves = _output_moves(g, op, tl, sp, site, exact_puts=ranks is not None) if op.kind in ("einsum", "rowwise") else {}
    regional = _region_moves(g, op, sp, ranks, site, m, launch) if ranks is not None else {}
    comp = {}
    for r in range(g.mesh.world):
        row = []
        spans = [length(step_x_ranges(g, sp, r, s)) for s in range(sp.T)]
        for st in P.steps[r]:
            c = step_kernel_time(g, op, tl, sp, r, st.s, m, tab, base_time, pair_rate, gemm_cal, attn_cal,
                                 piece_time, prefix, weight_residency=weight_residency)
            if c and fold:
                c += fold                                         # library kernel: (O, lse) folded into the state
            if c and st.s and acc_step:
                c += acc_step                                     # library kernel: accumulator read-modify-write
            if c:
                for rule, elems, cut, per, kernels, own in moves.values():
                    n = elems * spans[st.s] / max(1, sum(spans)) if cut else elems
                    c += stream_time(m, (per + (own if not st.deliver else 0)) * n) + (kernels + bool(own and not st.deliver)) * launch
            if c:
                c += regional.get(r, {}).get(st.s, 0.0)
            for p in st.deliver:
                # the receiving side's accumulate / fold: a sum reads and writes its fp32 accumulator and reads the piece
                nbytes = p.nbytes + 8 * p.nbytes // g.tensors[p.tensor].esize if p.merge == "sum" else 2 * p.nbytes
                c += stream_time(m, nbytes) + launch
            row.append(c)
        comp[r] = row
    return comp


def serial_key(g, op, tl, P, fetch_mover, push_mover, B, body_key=None, impl=None):
    """price key of a serial op's program: the op's library leaf at the base tiling, what its steps compute of it
    (which of the op's operands carry the serial axis, rank 0's extent of the axis per step), the program's
    communication structure, the movers and staging slots (names-free: identical layers share it).  The leaf and the
    communication alone do not identify the program: a sequence-sharded attention streamed over its keys and over its
    heads fetches the same blocks per step but runs different step work"""
    from autokernel.price.leaf import leaf_key
    from autokernel.price.steps import program_key
    key = leaf_key(g, op, tl.base()) if body_key is None else ("general", body_key)
    if body_key is None and impl == "flash":
        key = (key, impl)
    fetch_mover, push_mover = _bound_movers(P, fetch_mover, push_mover)
    sp, r0 = P.plan, min(P.steps)
    work = (tuple(g.tensor_axis_containing(t, sp.axis, op)[0] is not None for t in op.inputs + op.outputs),
            tuple(length(step_x_ranges(g, sp, r0, st.s)) for st in P.steps[r0]))
    return program_key("serial", key, P.key(), work, fetch_mover, push_mover, B)
