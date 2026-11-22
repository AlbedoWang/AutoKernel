"""One price for every step program (mesh/steps.py): serial ops, gathers / reduce-scatters / partial sums absorbed
into a kernel or spread over chunked library calls, one-shot exchanges.

Per rank three timelines run side by side: an inbound stream lands the fetched pieces, the compute stream runs the
work of every step once its pieces have landed, an outbound stream sends the pieces a step delivers once that step is
done.  B staging slots bound how far the inbound stream runs ahead of the compute stream.  The program's time is the
slowest rank's finish plus the program's fixed costs; its link time (the comm row of its segment) is the busiest rank's
total moving time.

What differs between programs is only what the parameters say:
  engine host     one kernel per step (its launch inside the step's time); the movers are copy engines / NCCL
          kernel  one kernel runs every step (one launch, in the body time); a step's work is its share of the body
  mover           how a piece moves -- ce (copy engine, one issue per piece), nccl (point-to-point over the subgroup,
                  needs SMs: it serializes with the step's kernel), sm_copy, push (stores from the producing kernel),
                  pull (loads by the consuming kernel itself: its time enters the body, partly overlapped), mc
                  (NVLink multicast: a reduce-load or a store into every peer, done by the kernel itself)
  fixed           barriers and in-kernel waits derived from how the program's buffers are written and read
Piece times come from the machine's movers (price/hw.py); the push / pull constants are the machine's measured
in-kernel exchange constants (arch hook_cal) when it has them."""
from __future__ import annotations

import math

from autokernel.price.transfer import mover_time

EW_EFF = 0.8
TEMPLATE_FLOOR = 3e-6           # fixed execution floor of a tiny generated kernel (kernel/cost.py)
PULL_OVERLAP = 0.3              # share of the shorter of body / pulled time exposed (a kernel's own loads and the
                                # peers' reads share its load path); a machine's hook_cal rread "overlap" replaces it


# ----------------------------------------------------------------------------------------------- measured programs
_PROGRAMS = {}                  # program price key -> measured seconds (tools/loop.py ingests them into the price store)


def program_key(*parts):
    """names-free key of a priced step program (its StepProgram.key() plus how it runs)"""
    import hashlib
    import json
    return "prog|" + hashlib.sha1(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]


def load_program_prices(store):
    """measured step-program times of a kernel price store (kernel/api.PriceStore rows with family 'program')"""
    _PROGRAMS.clear()
    for r in getattr(store, "rows", []):
        if r.get("family") == "program" and r.get("status", "OK") == "OK" and r.get("meas"):
            _PROGRAMS[r["key"]] = float(r["meas"])


def measured_program(key):
    return _PROGRAMS.get(key)


def hook_cal(kind):
    from autokernel.kernel.kstats import arch
    return arch("sm90").get("hook_cal", {}).get(kind)


def sync_latency(m, name, default):
    return m.syncs[name].latency if name in m.syncs else default


def piece_time(m, mover, nbytes, n=2):
    """seconds to move one piece of nbytes with `mover` inside a group of n ranks"""
    if nbytes <= 0:
        return 0.0
    if mover == "nccl":
        return mover_time(m, "nccl_all_to_all", nbytes * n / max(1, n - 1), n)
    if mover in ("ce", "sm_copy"):
        mv = m.movers.get("peer_ce" if mover == "ce" else "peer_sm_copy")
        return (mv.time(nbytes, bidir=True) if mv else nbytes / 3.5e11) + m.launch("graph")
    if mover == "push":
        hc = hook_cal("lamport")
        if hc:
            return nbytes / hc["push_bw"]
        peer = m.memories.get("peer_hbm")
        return nbytes / (peer.peak if peer else 3.5e11)
    if mover == "pull":
        hc = hook_cal("rread")
        if hc:
            return nbytes / hc["bw"]
        peer = m.memories.get("peer_hbm")
        return nbytes / (peer.peak if peer else 3.5e11)
    if mover in ("mc", "mc_reduce", "mc_store"):
        mv = m.movers.get("mc_store" if mover == "mc_store" else "mc_reduce")
        if mv is None:
            raise KeyError(f"machine {getattr(m, 'name', '?')} has no NVLink multicast mover")
        return mv.time(nbytes)
    raise KeyError(f"mover {mover}")


def timeline(fetch, comp, push, B, *, delivery_slots=0):
    """finish time of one rank: fetch[s] lands step s's pieces (in order, at most B ahead of the compute stream),
    comp[s] runs after them and any outbound release needed to reuse its slot, and push[s] sends after comp[s]"""
    T = len(comp)
    f_done, k_done, p_done = [0.0] * T, [0.0] * T, [0.0] * T
    for s in range(T):
        if s:
            slot_free = k_done[s - B] if s >= B else 0.0
            f_done[s] = max(f_done[s - 1], slot_free) + fetch[s]
        else:
            f_done[s] = fetch[s]
        released = p_done[s - delivery_slots] if delivery_slots and s >= delivery_slots else 0.0
        k_done[s] = max(k_done[s - 1] if s else 0.0, f_done[s], released) + comp[s]
        p_done[s] = max(p_done[s - 1] if s else 0.0, k_done[s]) + push[s]
    return max(k_done[-1], p_done[-1]) if T else 0.0


def occupies_sm(mover):
    """the mover's work runs on SMs the step's kernel occupies (NCCL point-to-point kernels: measured not to overlap
    a library kernel), so it lengthens the step instead of running beside it"""
    return mover == "nccl"


def program_time(P, m, comp, fetch_mover, push_mover=None, B=2, n=2, fixed=0.0, finish=None, *, delivery_slots=0):
    """(seconds, link seconds) of step program P.  comp: rank -> [seconds of each step's work] (host engine: incl.
    its kernel's launch; kernel engine: the step's share of the body); n: ranks of the group the pieces move in (an
    NCCL piece is priced as the all-to-all moving the same volume into each rank)"""
    push_mover = push_mover or fetch_mover
    worst, link = 0.0, 0.0
    for r, steps in P.steps.items():
        fetch = [sum(piece_time(m, fetch_mover, p.nbytes, n) for p in st.fetch) for st in steps]
        if P.source == "serial":
            # SerialExec sends one packed buffer for both CE and NCCL deliveries.
            push = [piece_time(m, push_mover, sum(p.nbytes for p in st.deliver), n) for st in steps]
        else:
            push = [sum(piece_time(m, push_mover, p.nbytes, n) for p in st.deliver) for st in steps]
        c = list(comp[r])
        link = max(link, sum(fetch) + sum(push))
        if occupies_sm(fetch_mover):
            c = [a + b for a, b in zip(c, fetch)]
            fetch = [0.0] * len(c)
        if occupies_sm(push_mover):
            c = [a + b for a, b in zip(c, push)]
            push = [0.0] * len(c)
        elapsed = timeline(fetch, c, push, B, delivery_slots=delivery_slots)
        worst = max(worst, elapsed + (finish[r] if finish is not None else 0.0))
    return worst + fixed, link


# ----------------------------------------------------------------------------------------------- kernel engine
def kernel_program_time(P, m, t_body, mover, fixed=0.0, local_bytes=0.0, recv_merge=True):
    """(seconds, link seconds) of a program run inside one generated kernel whose body takes t_body: every step is an
    equal share of the body; pushed / copied pieces land while it runs (the steps that need them wait); pulled pieces
    are the kernel's own loads (max of body and pulls, PULL_OVERLAP of the shorter exposed); delivered pieces leave
    after the share that produced them, and the receiver adds each one (one pass over its bytes)"""
    hbm = m.memories["hbm"].peak
    if mover in ("pull", "mc", "mc_reduce"):
        hc = hook_cal("rread") if mover == "pull" else None
        ovl = hc["overlap"] if hc else PULL_OVERLAP
        worst, link = 0.0, 0.0
        for r, steps in P.steps.items():
            pulled = sum(piece_time(m, mover, p.nbytes) for st in steps for p in st.fetch)
            body = t_body + local_bytes / hbm
            worst = max(worst, max(body, pulled) + ovl * min(body, pulled))
            link = max(link, pulled)
        return max(TEMPLATE_FLOOR, worst) + fixed, link
    comp = {}
    for r, steps in P.steps.items():
        share = (t_body + local_bytes / hbm) / max(1, len(steps))
        c = [share] * len(steps)
        if recv_merge:
            got = sum(p.nbytes for q, sq in P.steps.items() for st in sq for p in st.deliver if p.dst == r)
            if got and c:
                c[-1] += 2 * got / (hbm * EW_EFF)
        comp[r] = c
    return program_time(P, m, comp, mover, mover, B=10 ** 9, n=max(2, len(P.steps)), fixed=fixed)


# ----------------------------------------------------------------------------------------------- edges
TEMPLATE_RATIO = 1.08           # measured TMA-template GEMM / cuBLAS ratio (1.02-1.14 on H200 at W1 shapes)


def template_gemm_time(g, op, tiling, m, t_gemm_lib, frag=None):
    """measured TMA template time for this exact local GEMM if present, else lib time x TEMPLATE_RATIO"""
    if frag is not None:
        t = dict(frag.body.args)["measured_s"]
        return t if t is not None else t_gemm_lib * TEMPLATE_RATIO
    from autokernel.price.leaf import leaf_key, measured
    mm = measured(m.name.split("x")[0] if hasattr(m, "name") else "h200")
    t = mm.t.get("tgemm|" + leaf_key(g, op, tiling)) if mm.t else None
    return t if t is not None else t_gemm_lib * TEMPLATE_RATIO


def _barrier(m):
    return sync_latency(m, "barrier_kernel", 3e-6)


def pull_fixed(m):
    """an in-kernel fold of the peers' partials: the epoch handshake (two flag latencies) or the machine's measured
    fixed cost of the remote-read exchange"""
    hc = hook_cal("rread")
    return hc["fixed_s"] if hc else 2 * sync_latency(m, "flag_poll", 1.5e-6) + m.launch("graph")


def lamport_fixed(m):
    hc = hook_cal("lamport")
    return hc["fixed_s"] if hc else sync_latency(m, "flag_poll", 1.5e-6)


def edge_time(g, cap, op, tiling, t, other, lay, chunks, m, tab, t_lib, static_src=None, frag=None, kernel=None):
    """(seconds, link seconds) of op's library (cap.impl lib: host engine, one library call per step) or template
    (tmpl: kernel engine) kernel absorbing the transfer of tensor t between `other` and `lay` (the capability row's two
    ends: search/caps.edge_layout).  t_lib: op's library time under `tiling`.  static_src: the peers' source is
    complete before the step starts (a graph input; default: t has no producer) -- no barrier before reading it"""
    from autokernel.mesh.steps import fold_program, gather_program, scatter_program
    from autokernel.mesh.transfer import derive_transfer
    from autokernel.price.leaf import gemm_rows_time, local_size
    W = g.mesh.world
    hbm = m.memories["hbm"].peak
    launch = m.launch("graph")
    lead = g.tensors[t].axes[0]
    if cap.pattern == "all_gather":
        if frag is not None:
            P = frag.steps
        else:
            tr = derive_transfer(g, t, other, lay)
            rows = local_size(g, op, tiling, lead) // W
            P = gather_program(g, tr, chunks, rows)
        # the peers' tiles are read in place: they must be complete (a graph input always is)
        static = (g.producer(t) is None) if static_src is None else static_src
        fixed = 0.0 if static else _barrier(m)
        if cap.engine == "host":
            comp = {r: [gemm_rows_time(g, op, tiling, m, tab, max(1, st.rows)) + launch for st in steps]
                    for r, steps in P.steps.items()}
            return program_time(P, m, comp, "ce", B=10 ** 9, n=W, fixed=fixed)
        return kernel_program_time(P, m, template_gemm_time(g, op, tiling, m, t_lib, kernel), "ce", fixed=fixed, recv_merge=False)
    if cap.pattern == "reduce_scatter":
        if frag is not None:
            P = frag.steps
        else:
            tr = derive_transfer(g, t, lay, other)
            rows = local_size(g, op, tiling, lead) // W
            P = scatter_program(g, tr, chunks, rows)
        if cap.engine == "host":
            comp = {}
            for r, steps in P.steps.items():
                got = sum(p.nbytes for sq in P.steps.values() for st in sq for p in st.deliver if p.dst == r)
                own = [st for st in steps if not st.deliver]
                comp[r] = [gemm_rows_time(g, op, tiling, m, tab, max(1, st.rows)) + launch +
                           (2 * got / (hbm * EW_EFF) / max(1, len(own)) if not st.deliver else 0.0) for st in steps]
            return program_time(P, m, comp, "ce", B=10 ** 9, n=W)
        return kernel_program_time(P, m, template_gemm_time(g, op, tiling, m, t_lib, kernel), "ce",
                                   fixed=sync_latency(m, "memop", 14e-6) + launch)
    if cap.pattern == "all_reduce":
        P = frag.steps if frag is not None else fold_program(g, derive_transfer(g, t, other, lay))
        static = (g.producer(t) is None) if static_src is None else static_src
        return kernel_program_time(P, m, t_lib, "pull", fixed=pull_fixed(m) + (0.0 if static else _barrier(m)))
    raise KeyError(cap.pattern)


def hook_time(kinds, t_body, m, W=2, gathered_bytes=0, partial_bytes=0, out_full_bytes=0, chunks=1, barrier=True,
              mc_bytes=0, mcst_bytes=0, edges=(), peer_bytes=0):
    """(seconds, link seconds) of a generated kernel with body time t_body under its boundary hooks (kernel/api.py:
    the hooks know the boundary tensors' sizes, not their layouts): each hook is the byte-level step program of its
    capability row (search/caps.py), the kernel engine prices them in turn"""
    from autokernel.mesh.steps import byte_program
    kinds = {h.split(":")[0] for h in kinds}
    t, link = t_body, 0.0
    if "staged_wait" in kinds:
        P = next((f.steps for f in edges if f.outs[0].mode.startswith("stream:")), None)
        if P is None:
            P = byte_program("gather", W, gathered_bytes // W, chunks)
        t, l1 = kernel_program_time(P, m, t, "ce", fixed=_barrier(m), recv_merge=False)
        link += l1
    if "ptr_select" in kinds:
        P = next((f.steps for f in edges if f.outs[0].mode == "peer"), None)
        if P is None:
            P = byte_program("gather", W, peer_bytes)
        t, peer_link = kernel_program_time(P, m, t, "pull", fixed=_barrier(m) if barrier else 0.0)
        link += peer_link
    if "partials" in kinds or "peer_fold" in kinds:
        P = byte_program("fold", W, partial_bytes, merge="sum")
        t, l2 = kernel_program_time(P, m, t, "pull", fixed=pull_fixed(m) + (_barrier(m) if barrier else 0.0))
        link += l2
    if "lamport" in kinds:
        P = byte_program("fold", W, partial_bytes, merge="sum")
        t, l4 = kernel_program_time(P, m, t, "push", fixed=lamport_fixed(m), local_bytes=2 * (W - 1) * partial_bytes,
                                    recv_merge=False)
        link += l4
    if "mc_reduce" in kinds:
        # one reduce-load per element of the region: the switch sums every rank's copy; the copies must be written
        # (an epoch barrier first, unless they are graph inputs)
        P = byte_program("fold", 2, mc_bytes, merge="sum")
        t, l5 = kernel_program_time(P, m, t, "mc_reduce", fixed=_barrier(m) if barrier else 0.0)
        link += l5
    if "mc_store" in kinds:
        # the row block is stored into every rank's copy instead of the local one: the stores leave with the body;
        # the consumers may read the copies after a barrier
        st = piece_time(m, "mc_store", mcst_bytes)
        t = max(t, st) + PULL_OVERLAP * min(t, st) + _barrier(m)
        link += st
    if "push_owner" in kinds or "count_progress" in kinds:
        P = next((f.steps for f in edges if f.steps.source == "scatter"), None)
        if P is None:
            P = byte_program("scatter", W, out_full_bytes // W)
        t, l3 = kernel_program_time(P, m, t, "ce", fixed=sync_latency(m, "memop", 14e-6) + m.launch("graph"))
        link += l3
    return t, link


def exchange_time(shard_bytes, W, m, frag=None):
    """a one-shot Lamport all-gather (an S -> R reshard as an SM kernel, codegen/skel/ak_lamport_ag.cu): every rank
    pushes its shard into the peers' slots and polls its own; local traffic = the gathered write + the polled reads +
    the sentinel stores.  Returns seconds"""
    from autokernel.mesh.steps import byte_program
    P = frag.steps if frag is not None else byte_program("exchange", W, shard_bytes)
    t, _ = kernel_program_time(P, m, 0.0, "push", fixed=lamport_fixed(m) + m.launch("graph"),
                               local_bytes=(W + 2 * (W - 1)) * shard_bytes, recv_merge=False)
    return t
