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
Piece times come from the machine's movers and memories (price/hw.py), each measured by a standalone probe
(autokernel/probes)."""
from __future__ import annotations

from autokernel.price.transfer import mover_time



def _overlapped(m, body, pulled):
    """a kernel's own streaming and its loads from the peers, in flight together: each slowed by the other as the
    contention probe measures an HBM stream next to a full-grid SM pull (autokernel/probes/contention.py)"""
    if not body or not pulled:
        return body + pulled
    return max(body * m.gamma("hbm_528", "sm_pull_132"), pulled * m.gamma("sm_pull_132", "hbm_528"))


# ----------------------------------------------------------------------------------------------- program identity
def program_key(*parts):
    """names-free key of a step program (its StepProgram.key() plus how it runs): the identity a plan records for it.
    Not a price key: our own programs are priced by the model alone (only library leaves have measured rows)"""
    import hashlib
    import json
    return "prog|" + hashlib.sha1(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]


def piece_time(m, mover, nbytes, n=2):
    """seconds to move one piece of nbytes with `mover` inside a group of n ranks"""
    if nbytes <= 0:
        return 0.0
    if mover == "nccl":
        return mover_time(m, "nccl_all_to_all", nbytes * n / max(1, n - 1), n)
    if mover in ("ce", "sm_copy"):
        return m.movers["peer_ce" if mover == "ce" else "peer_sm_copy"].time(nbytes, bidir=True) + m.launch("graph")
    if mover in ("push", "pull"):
        return nbytes / m.memories["peer_hbm"].peak
    if mover in ("mc", "mc_reduce", "mc_store"):
        mv = m.movers.get("mc_store" if mover == "mc_store" else "mc_reduce")
        if mv is None:
            raise KeyError(f"machine {getattr(m, 'name', '?')} has no NVLink multicast mover")
        return mv.time(nbytes)
    raise KeyError(f"mover {mover}")


def timeline(fetch, comp, push, B, *, delivery_slots=0, ready=None, sent=None):
    """finish time of one rank: fetch[s] lands step s's pieces (in order, at most B ahead of the compute stream),
    comp[s] runs after them, any outbound release needed to reuse its slot and ready[s] (pieces the peers deliver to
    this rank that step s merges), and push[s] sends after comp[s].  sent: a list that receives each step's send end"""
    T = len(comp)
    f_done, k_done, p_done = [0.0] * T, [0.0] * T, [0.0] * T
    for s in range(T):
        if s:
            slot_free = k_done[s - B] if s >= B else 0.0
            f_done[s] = max(f_done[s - 1], slot_free) + fetch[s]
        else:
            f_done[s] = fetch[s]
        released = p_done[s - delivery_slots] if delivery_slots and s >= delivery_slots else 0.0
        k_done[s] = max(k_done[s - 1] if s else 0.0, f_done[s], released, ready[s] if ready else 0.0) + comp[s]
        p_done[s] = max(p_done[s - 1] if s else 0.0, k_done[s]) + push[s]
    if sent is not None:
        sent.extend(p_done)
    return max(k_done[-1], p_done[-1]) if T else 0.0


def occupies_sm(mover):
    """the mover's work runs on SMs the step's kernel occupies (NCCL point-to-point kernels: measured not to overlap
    a library kernel), so it lengthens the step instead of running beside it"""
    return mover == "nccl"


def program_time(P, m, comp, fetch_mover, push_mover=None, B=2, n=2, fixed=0.0, finish=None, *, delivery_slots=0,
                 signal=0.0, merge_waits=False):
    """(seconds, link seconds) of step program P.  comp: rank -> [seconds of each step's work] (host engine: incl.
    its kernel's launch; kernel engine: the step's share of the body); n: ranks of the group the pieces move in (an
    NCCL piece is priced as the all-to-all moving the same volume into each rank).  signal: seconds of the completion
    flag the outbound stream writes into the receiver after each delivered piece.  merge_waits: a step without
    deliveries (a scatter program's own block) merges the pieces the peers deliver to its rank (its chunk's, when the
    pieces carry flag events): it starts once the last of them has been sent"""
    push_mover = push_mover or fetch_mover
    worst, link = 0.0, 0.0
    lanes = {}
    for r, steps in P.steps.items():
        fetch = [sum(piece_time(m, fetch_mover, p.nbytes, n) for p in st.fetch) for st in steps]
        if P.source == "serial":
            # SerialExec sends one packed buffer for both CE and NCCL deliveries.
            push = [piece_time(m, push_mover, sum(p.nbytes for p in st.deliver), n) for st in steps]
        else:
            push = [sum(piece_time(m, push_mover, p.nbytes, n) + signal for p in st.deliver) for st in steps]
        c = list(comp[r])
        link = max(link, sum(fetch) + sum(push))
        if occupies_sm(fetch_mover):
            c = [a + b for a, b in zip(c, fetch)]
            fetch = [0.0] * len(c)
        if occupies_sm(push_mover):
            c = [a + b for a, b in zip(c, push)]
            push = [0.0] * len(c)
        lanes[r] = (fetch, c, push)
    ready = {}
    if merge_waits:
        chunks = max(1, getattr(P, "chunks", 1))
        landed = {}
        for r, (fetch, c, push) in lanes.items():
            sent = []
            timeline(fetch, c, push, B, delivery_slots=delivery_slots, sent=sent)
            for st, done in zip(P.steps[r], sent):
                for p in st.deliver:
                    j = p.event[1] % chunks if p.event else None
                    landed[p.dst, j] = max(landed.get((p.dst, j), 0.0), done)
        for r, steps in P.steps.items():
            ready[r], k = [0.0] * len(steps), 0
            for i, st in enumerate(steps):
                if not st.deliver:
                    ready[r][i] = max(landed.get((r, k % chunks), 0.0), landed.get((r, None), 0.0))
                    k += 1
    for r, (fetch, c, push) in lanes.items():
        elapsed = timeline(fetch, c, push, B, delivery_slots=delivery_slots, ready=ready.get(r))
        worst = max(worst, elapsed + (finish[r] if finish is not None else 0.0))
    return worst + fixed, link


# ----------------------------------------------------------------------------------------------- kernel engine
def kernel_program_time(P, m, t_body, mover, fixed=0.0, local_bytes=0.0, recv_merge=True, *, pull_floor=0.0):
    """(seconds, link seconds) of a program run inside one generated kernel whose body takes t_body: every step is an
    equal share of the body; pushed / copied pieces land while it runs (the steps that need them wait); pulled pieces
    are the kernel's own loads (in flight with the body, each slowed by the other: _overlapped); delivered pieces leave
    after the share that produced them, and the receiver adds each one (one pass over its bytes)"""
    hbm = m.memories["hbm"].peak
    if mover in ("pull", "mc", "mc_reduce"):
        worst, link = 0.0, 0.0
        for r, steps in P.steps.items():
            measured = sum(piece_time(m, mover, p.nbytes) for st in steps for p in st.fetch)
            body = t_body + local_bytes / hbm
            if mover == "mc_reduce" and pull_floor:
                # The CTA waits for its multicast loads before it consumes them.
                # The standalone mover table already includes a launch.
                pulled = max(pull_floor, measured - m.launch("graph"))
                elapsed = body + pulled
            else:
                pulled = max(pull_floor, measured)
                elapsed = _overlapped(m, body, pulled)
            worst = max(worst, elapsed)
            link = max(link, pulled)
        return worst + fixed, link
    comp = {}
    for r, steps in P.steps.items():
        share = (t_body + local_bytes / hbm) / max(1, len(steps))
        c = [share] * len(steps)
        if recv_merge:
            got = sum(p.nbytes for q, sq in P.steps.items() for st in sq for p in st.deliver if p.dst == r)
            if got and c:
                c[-1] += 2 * got / hbm
        comp[r] = c
    return program_time(P, m, comp, mover, mover, B=10 ** 9, n=max(2, len(P.steps)), fixed=fixed)


# ----------------------------------------------------------------------------------------------- edges
def _barrier(m):
    return m.syncs["barrier_kernel"].latency


def pull_fixed(m):
    """an in-kernel fold of the peers' partials: the epoch handshake (two flag latencies)"""
    return 2 * m.syncs["flag_poll"].latency + m.launch("graph")


def lamport_fixed(m):
    return m.syncs["flag_poll"].latency


def edge_time(g, cap, op, tiling, t, other, lay, chunks, m, tab, static_src=None, frag=None):
    """(seconds, link seconds) of op's library kernel (host engine, one library call per step) absorbing the transfer of
    tensor t between `other` and `lay` (the capability row's two ends: search/caps.edge_layout).  static_src: the
    peers' source is complete before the step starts (a graph input; default: t has no producer) -- no barrier before
    reading it"""
    from autokernel.mesh.egraph import produced_in_step
    from autokernel.mesh.steps import gather_program, scatter_program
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
        static = (not produced_in_step(g, t)) if static_src is None else static_src
        fixed = 0.0 if static else _barrier(m)
        comp = {r: [gemm_rows_time(g, op, tiling, m, tab, max(1, st.rows), lead) + launch for st in steps]
                for r, steps in P.steps.items()}
        return program_time(P, m, comp, "ce", B=10 ** 9, n=W, fixed=fixed)
    if cap.pattern == "reduce_scatter":
        if frag is not None:
            P = frag.steps
        else:
            tr = derive_transfer(g, t, lay, other)
            rows = local_size(g, op, tiling, lead) // W
            P = scatter_program(g, tr, chunks, rows)
        comp = {}
        for r, steps in P.steps.items():
            got = sum(p.nbytes for sq in P.steps.values() for st in sq for p in st.deliver if p.dst == r)
            own = [st for st in steps if not st.deliver]
            comp[r] = [gemm_rows_time(g, op, tiling, m, tab, max(1, st.rows), lead) + launch +
                       (2 * got / hbm / max(1, len(own)) if not st.deliver else 0.0) for st in steps]
        # every pushed piece is followed by its peer flag write (a stream memop, runtime/step_exec._signal); the
        # own block waits for those flags before adding the received pieces
        return program_time(P, m, comp, "ce", B=10 ** 9, n=W, signal=m.syncs["memop"].latency, merge_waits=True)
    raise KeyError(cap.pattern)


def hook_time(kinds, t_body, m, W=2, gathered_bytes=0, partial_bytes=0, out_full_bytes=0, chunks=1, barrier=True,
              mc_bytes=0, mcst_bytes=0, edges=(), peer_bytes=0, mc_run=0, mc_reduce_inflight=0,
              lamport_geometry=None):
    """(seconds, link seconds) of a generated kernel with body time t_body under its boundary hooks (kernel/api.py:
    the hooks know the boundary tensors' sizes, not their layouts): each hook is the byte-level step program of its
    capability row (search/caps.py), the kernel engine prices them in turn"""
    from autokernel.mesh.steps import byte_program
    kinds = {h.split(":")[0] for h in kinds}
    t, link = t_body, 0.0
    mc_floor = 0.0
    if mc_bytes and mc_reduce_inflight and (peer := m.memories.get("peer_hbm")) is not None:
        # The mover table uses a streaming launch. The emitted reduce-load also needs enough outstanding requests.
        mc_floor = mc_bytes / peer.bw(min(mc_bytes, mc_reduce_inflight))
    if mc_run:
        # the kernel's multicast reduce-loads / stores come in contiguous runs of mc_run bytes (its tile along the
        # tensor's storage): short runs are many small switch requests -- the same bytes at a fraction of the rate
        # (each mover's run threshold: autokernel/probes/multicast.py)
        mc_bytes *= max(1.0, m.movers["mc_reduce"].run / mc_run)
        mcst_bytes *= max(1.0, m.movers["mc_store"].run / mc_run)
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
        if lamport_geometry and partial_bytes and W > 1:
            active_ctas, workers = lamport_geometry
            remote = (W - 1) * partial_bytes
            # One exchange round (autokernel/probes/lamport.py, the model fitted to its measurements): each T4 worker
            # issues one 16-byte vector to each peer; the SMs executing the mover then read the incoming slots, sum and
            # re-arm them; the round's fixed cost grows with the CTAs it spans.
            inflight = min(remote, (W - 1) * active_ctas * workers * 16)
            active_fraction = min(active_ctas, m.gpu.sms) / m.gpu.sms
            l4 = m.movers["lamport_push"].time(remote, inflight)
            local = m.movers["lamport_local"].time(remote) / active_fraction
            handshake = m.syncs["lamport_exchange"].latency + active_fraction * m.syncs["lamport_exchange_full_sm"].latency
            t += l4 + local + handshake
        else:
            P = byte_program("fold", W, partial_bytes, merge="sum")
            t, l4 = kernel_program_time(P, m, t, "push", fixed=lamport_fixed(m),
                                        local_bytes=2 * (W - 1) * partial_bytes, recv_merge=False)
        link += l4
    if "mc_reduce" in kinds:
        # one reduce-load per element of the region: the switch sums every rank's copy; the copies must be written
        # (an epoch barrier first, unless they are graph inputs)
        P = byte_program("fold", 2, mc_bytes, merge="sum")
        t, l5 = kernel_program_time(P, m, t, "mc_reduce", fixed=_barrier(m) if barrier else 0.0, pull_floor=mc_floor)
        link += l5
    if "mc_store" in kinds:
        # the row block is stored into every rank's copy instead of the local one: the stores leave with the body;
        # the consumers may read the copies after a barrier
        st = piece_time(m, "mc_store", mcst_bytes)
        t = _overlapped(m, t, st) + _barrier(m)
        link += st
    if "push_owner" in kinds or "count_progress" in kinds:
        P = next((f.steps for f in edges if f.steps.source == "scatter"), None)
        if P is None:
            P = byte_program("scatter", W, out_full_bytes // W)
        t, l3 = kernel_program_time(P, m, t, "ce", fixed=m.syncs["memop"].latency + m.launch("graph"))
        link += l3
    return t, link


def exchange_time(shard_bytes, W, m, frag=None, local_bytes=None):
    """a one-shot Lamport exchange (an SM kernel, codegen/skel/ak_lamport_ag.cu): every rank pushes its pieces into the
    peers' slots and polls its own; local traffic (default: an all-gather's) = the gathered write + the polled reads +
    the sentinel stores.  Returns seconds"""
    from autokernel.mesh.steps import byte_program
    P = frag.steps if frag is not None else byte_program("exchange", W, shard_bytes)
    local = (W + 2 * (W - 1)) * shard_bytes if local_bytes is None else local_bytes
    body = 0.0
    if frag is not None and frag.body.impl == "lam_merge":
        args = dict(frag.body.args)
        n, v = args["n"], args["v"]
        local += 4 * (n // v) * (W + 2 * (W - 1))  # source statistics, incoming slots and their re-arms
        vectors = n // 8
        # Each vector's thread recomputes the max, weights and normalizer, then performs W weighted adds.
        elementwise = 3 * W * vectors + (2 * W + 1) * n
        special = (W + 1) * vectors  # exponentials and reciprocal
        sm_fraction = min(args["grid"], m.gpu.sms) / m.gpu.sms
        body = (elementwise / m.gpu.compute["ew"] + special / m.gpu.compute["sfu"]) / sm_fraction
    t, _ = kernel_program_time(P, m, body, "push", fixed=lamport_fixed(m) + m.launch("graph"),
                               local_bytes=local, recv_merge=False)
    return t
