"""Where a boundary transfer can be absorbed into a kernel: one table instead of per-mechanism enumeration code.

A capability row says: a kernel of this implementation class (lib = chunked library calls on the host, tmpl = a
hand-written Triton template, gen = a generated kernel) can absorb, on this side of its boundary (in: an input, out:
an output), a transfer of this pattern and merge, realized by this Real (mover, granularity, merge site).  The search
offers a row on an edge when
  - semantics: the edge's transfer has the row's pattern and merge over every mesh dim (derived from the layouts:
    edge_layout), and the Real is a legal point of search/real.legal_reals for the producer / consumer kinds;
  - implementation: the row's limit() accepts the op / window (what the executor and the generators implement today;
    each refusal names what is missing).
The row's `mode` is the boundary mode the candidate records (needs keys, plan JSON, lowering): <mode>[:<chunks>].
Prices come from the row's step program (price/steps.edge_time / hook_time)."""
from __future__ import annotations

import math
from dataclasses import dataclass

from autokernel.mesh.ir import P, R, S, Graph, Layout
from autokernel.search.real import GEN, LIB, Real, Side, legal_reals

STREAM_CHUNKS = (1, 2, 4)


@dataclass(frozen=True)
class Cap:
    mode: str                 # boundary mode kind: slib | plib | stream | push | rread | lamport | mc | mcrs | mcst | rfold
    impl: str                 # lib | tmpl | gen
    side: str                 # in | out
    pattern: str              # all_gather | reduce_scatter | all_reduce
    merge: str                # "" | sum | lse
    real: Real
    chunked: bool
    gate: str                 # the realization name that enables a lib / tmpl row (search/problem.LIB_REALIZATIONS ...)
    engine: str               # host | kernel
    hook: str = ""            # gen rows: the kernel-request hook kind (kernel/api.HookSpec)
    note: str = ""

    def mode_str(self, chunks=1):
        return f"{self.mode}:{chunks}" if self.chunked else self.mode

    @property
    def realization(self):
        """the named realization (mesh/schedule.Realization kind) of the absorbed transfer"""
        if self.real.mover == "mc":
            return "fused_consumer:mc" if self.side == "in" else "fused_producer:mc"
        return {("in", "all_gather"): "fused_consumer:stream", ("in", "all_reduce"): "fused_consumer:remote_read",
                ("out", "reduce_scatter"): "fused_producer:push"}[(self.side, self.pattern)] + \
            ("_lib" if self.impl == "lib" else "")


CAPS = (
    Cap("slib", "lib", "in", "all_gather", "", Real("ce", "step"), True, "stream_lib", "host",
        note="library GEMM consumer, one call per row chunk of its first operand"),
    Cap("plib", "lib", "out", "reduce_scatter", "sum", Real("ce", "step", merge_site="owner_acc"), True, "push_lib", "host",
        note="library GEMM producer, one call per row chunk, pushed by the copy engine"),
    Cap("stream", "tmpl", "in", "all_gather", "", Real("ce", "tile"), True, "fused_stream", "kernel",
        note="Triton TMA GEMM template spinning on per-chunk flags"),
    Cap("push", "tmpl", "out", "reduce_scatter", "sum", Real("push", "tile", merge_site="owner_acc"), False, "fused_push", "kernel",
        note="Triton GEMM template counting tiles per row block"),
    Cap("rread", "tmpl", "in", "all_reduce", "sum", Real("pull", "tensor", merge_site="consumer"), False, "fused_rread", "kernel",
        note="Triton RMSNorm template reading the peers' partials"),
    Cap("stream", "gen", "in", "all_gather", "", Real("ce", "tile"), True, "", "kernel", "staged_wait"),
    Cap("rread", "gen", "in", "all_reduce", "sum", Real("pull", "tensor", merge_site="consumer"), False, "", "kernel", "partials"),
    Cap("lamport", "gen", "in", "all_reduce", "sum", Real("push", "tensor", merge_site="consumer", handshake="lamport"), False,
        "", "kernel", "lamport"),
    Cap("push", "gen", "out", "reduce_scatter", "sum", Real("push", "tile", merge_site="owner_acc"), False, "", "kernel",
        "push_owner"),
    # NVLink multicast (machines with NVSwitch): a consumer reduce-loads every rank's copy of a plain-sum partial --
    # all of it (one-shot all-reduce) or only its own row block (the reduce-scatter half); a producer stores its row
    # block into every rank's copy (the all-gather half).  Two-shot all-reduce + norm in one kernel (TokenWeave) is a
    # window with an mcrs input and an mcst output.
    Cap("mc", "gen", "in", "all_reduce", "sum", Real("mc", "tensor", merge_site="consumer"), False, "", "kernel", "mc_reduce"),
    Cap("mcrs", "gen", "in", "reduce_scatter", "sum", Real("mc", "tensor", merge_site="consumer"), False, "", "kernel",
        "mc_reduce"),
    Cap("mcst", "gen", "out", "all_gather", "", Real("mc", "tensor"), False, "", "kernel", "mc_store"),
    # an lse-coupled partial (an attention output split over its keys across devices) merged inside its consumer:
    # every rank's copy of the output and of its statistic read through a peer axis (kernel/lower_ops._peer_fold); the
    # recorded mode is rfold:<statistic>
    Cap("rfold", "gen", "in", "all_reduce", "lse", Real("pull", "tensor", merge_site="consumer"), False, "", "kernel",
        "peer_fold"),
)


def caps(impl=None, side=None, gates=None, extra=()):
    """the rows of one implementation class / side; lib and tmpl rows only when their gate is among `gates`"""
    out = []
    for c in CAPS + EXTRA + tuple(extra):
        if impl is not None and c.impl not in ((impl,) if isinstance(impl, str) else impl):
            continue
        if side is not None and c.side != side:
            continue
        if c.impl in ("lib", "tmpl") and gates is not None and c.gate not in gates:
            continue
        out.append(c)
    return out


def mode_cap(kind, side="in"):
    """the capability row recorded as boundary mode `kind` on an input (out: on an output)"""
    for c in CAPS + EXTRA:
        if c.mode == kind and c.side == side:
            return c
    raise KeyError(f"boundary mode {kind} ({side})")


EXTRA = ()                    # rows added by later mechanisms (search/caps.register)


def register(*rows):
    """add capability rows (a mechanism's module registers its rows on import)"""
    global EXTRA
    EXTRA = EXTRA + tuple(r for r in rows if r not in EXTRA)


# ----------------------------------------------------------------------------------------------- semantics
def gemm_natural(g: Graph, op) -> bool:
    """True iff `op` is a 2-operand einsum whose first operand's leading axes are exactly the output's leading axes and
    whose trailing axes are the contraction (A = [M, K] row-major), so the output rows are the first operand's rows --
    the form a row-chunked GEMM (chunked library calls, a pushed row block) requires"""
    if op.kind != "einsum" or len(op.inputs) != 2 or "fn" in op.spec:
        return False

    def leaves(t):
        out = []
        ren = op.spec.get("rename", {}).get(t, {})
        for a in g.tensors[t].axes:
            out += [ren.get(x, x) for x in (g.axes[a].parts or (a,))]
        return out
    a_ax, b_ax, o_ax = leaves(op.inputs[0]), leaves(op.inputs[1]), leaves(op.outputs[0])
    k = [x for x in a_ax if x in b_ax and x not in o_ax]
    m = [x for x in a_ax if x not in b_ax]
    if not k or not m:
        return False
    return a_ax == m + k and o_ax[:len(m)] == m


def _all(lay: Layout, pred):
    return all(pred(st) for _, st in lay.per_unit)


def edge_layout(g: Graph, cap: Cap, t: str, lay: Layout):
    """the other end of the edge the row absorbs, or None if the edge is not of the row's pattern over every mesh dim:
      in  all_gather      lay replicated; the source is the leading axis' block shard over every dim
      in  all_reduce      lay replicated; the source is a partial over every dim (merge cap.merge)
      out reduce_scatter  lay a partial over every dim; the delivered layout is the leading axis' block shard"""
    lead = g.tensors[t].axes[0]
    if g.axes[lead].parts and cap.pattern != "all_reduce":
        return None                                  # a composite leading axis: its block shard is not a row block
    if cap.pattern != "all_reduce" and g.axes[lead].size % g.mesh.world:
        return None                                  # no block shard of the leading axis over every dim exists

    def every(lay0, st):
        out = lay0
        for u in g.mesh.names:
            out = out.with_state(u, st)
        return out
    rows = lambda st: st.kind == "S" and st.axis == lead and st.dist.kind == "block"     # noqa: E731
    if cap.side == "in":
        if cap.pattern == "reduce_scatter":          # the consumer needs its own row block of the sum
            return every(lay, P(cap.merge or "sum")) if _all(lay, rows) else None
        if not _all(lay, lambda st: st.kind == "R"):
            return None
        return every(lay, S(lead) if cap.pattern == "all_gather" else P(cap.merge or "sum"))
    if cap.pattern == "all_gather":                  # the producer writes its row block into every rank's copy
        return every(lay, R) if _all(lay, rows) else None
    if not _all(lay, lambda st: st.kind == "P" and st.merge == (cap.merge or "sum")):
        return None
    return every(lay, S(lead))


def source_matches(g: Graph, cap: Cap, t: str, src: Layout) -> bool:
    """a candidate source layout of an absorbed input: the pattern's source over every dim"""
    lead = g.tensors[t].axes[0]
    if cap.pattern == "all_gather":
        return len(g.mesh.dims) == sum(1 for _, st in src.per_unit if st.kind == "S") and \
            _all(src, lambda st: st.kind == "S" and st.axis == lead and st.dist.kind == "block")
    if cap.pattern in ("all_reduce", "reduce_scatter"):
        return _all(src, lambda st: st.kind == "P" and st.merge == (cap.merge or "sum"))
    return False


def sides(cap: Cap):
    """(producer, consumer) kinds of an edge the row is offered on: a library kernel on the far side; on the row's side
    a generated / template kernel, or a library kernel run in row chunks"""
    near = Side(True, True) if cap.impl == "lib" else GEN
    return (LIB, near) if cap.side == "in" else (near, LIB)


def legal(cap: Cap) -> bool:
    """the row's Real is a point of the realization product (search/real.legal_reals) for its producer / consumer"""
    r = cap.real
    prod, cons = sides(cap)
    return any((x.mover, x.gran, x.merge_site) == (r.mover, r.gran, r.merge_site)
               for x in legal_reals(cap.pattern, cap.merge, prod, cons, movers=(r.mover,), grans=(r.gran,)))


# ----------------------------------------------------------------------------------------------- implementation
def limit_op(g: Graph, cap: Cap, op, t: str):
    """None if a library / template kernel of `op` implements the row on tensor t; else what is missing"""
    if op.phase == "opt":
        return "optimizer ops keep their own kernels"
    if cap.pattern in ("all_gather", "reduce_scatter") and not gemm_natural(g, op):
        return "row-chunked kernels exist for GEMMs in natural [M, K] x [K, N] form only"
    if cap.pattern == "all_gather":
        if op.inputs[0] != t:
            return "only the row operand of a GEMM is gathered by rows"
        if t in g.params or g.tensors[t].role == "param":
            return "parameters are gathered by the parameter layout choice, not streamed"
    if cap.pattern == "reduce_scatter" and cap.impl == "tmpl":
        lead = g.tensors[t].axes[0]
        if (g.axes[lead].size // g.mesh.world) % 128:
            return "the row block is not a multiple of the 128-row template tile"
    if cap.pattern == "all_reduce":
        if not (op.kind == "rowwise" and op.spec.get("fn") == "rmsnorm" and op.inputs[0] == t):
            return "the remote-read template exists for the RMSNorm forward only"
        if g.producer(t) is None:
            return "the template reads a produced partial (a graph-input partial: the generated kernels)"
    return None


def chunks_fit(g: Graph, t: str, block_lay, c: int) -> bool:
    """a chunked gather / push moves the sharded block of t in c row chunks along its leading axis (runtime/lower.py:
    fused_stream, fused_push); c must divide the block's rows (e.g. a batch of 8 split 8 ways is one row: no chunks)"""
    if c <= 1:
        return True
    from autokernel.runtime.shapes import local_shape
    return local_shape(g, t, block_lay)[0] % c == 0


def staged_rows_fit(g: Graph, t: str, block_lay, c: int, bm: int = 128, flat: bool = True) -> bool:
    """a staged wait (a streamed all-gather into a generated / template GEMM) waits per M tile on the chunk flags of the
    tile's owner block: the block's GEMM rows (flat: every axis but the contracted last one; else the leading axis) must
    be whole bm-row tiles per chunk (runtime/interp._staged_tpb, ch_t; a 32-row block under BM 128 fails at run time,
    a tile spanning two chunks would wait on one flag)"""
    from autokernel.runtime.shapes import local_shape
    shp = local_shape(g, t, block_lay)
    rows = math.prod(shp[:-1]) if flat else shp[0]
    return rows % (bm * max(1, c)) == 0


def has_multicast(m) -> bool:
    """the machine has NVLink multicast movers (an NVSwitch node; price/hw movers mc_reduce / mc_store)"""
    return m is not None and "mc_reduce" in m.movers and "mc_store" in m.movers


def limit_window(g: Graph, cap: Cap, w, t: str, m=None):
    """None if a generated kernel of window w implements the row on boundary tensor t; else what is missing"""
    members = [g.op_by_name(n) for n in w.ops]
    if cap.real.mover == "mc":
        if not has_multicast(m):
            return "no NVLink multicast on this machine"
        if g.tensors[t].dtype != "bf16":
            # the switch sums bf16 / fp16 / fp32, but the elementwise generator's multicast loads / stores are 16-byte
            # bf16 vectors (and an fp32 state summed by the switch keeps its precision only in fp32 -- not generated)
            return "the generator's multicast loads / stores are bf16 vectors"
        if w.n_dots or not all(op.kind in ("rowwise", "elementwise") for op in members):
            return "multicast loads / stores exist in the elementwise / row generator only"
    if cap.side == "in":
        cons = [op for op in members if t in op.inputs]
        if t in g.params or g.tensors[t].role == "param":
            return "parameters are not absorbed (their layout is a residency choice)"
        if cap.pattern == "all_gather":
            a_side = any(op.kind == "einsum" and _n_dots(op) and op.inputs[0] == t and gemm_natural(g, op) for op in cons)
            prologue = w.n_dots > 0 and all(op.kind in ("rowwise", "elementwise") for op in cons)
            if not (a_side or prologue):
                return "staged waits exist on a GEMM's row operand (directly or through an elementwise / rowwise prologue)"
            return None
        if cap.mode == "rfold":
            from autokernel.mesh.partial import coupled_stat
            if g.producer(t) is None:
                return "graph inputs are not lse partials"
            try:
                if coupled_stat(g, t) is None:
                    return "an lse partial without its statistic"
            except NotImplementedError as e:
                return str(e)
            return None                              # any consumer: the general generator reads through the peer axis
        if not all(op.kind in ("rowwise", "elementwise") for op in cons):
            return "peer partials are folded by elementwise / rowwise consumers only"
        if cap.real.mover == "mc":
            return None
        if cap.mode == "lamport" and w.n_dots:
            return "the Lamport handshake exists in the elementwise / row generator only"
        return None
    prod = next(op for op in members if t in op.outputs)
    if cap.pattern == "all_gather":
        return None                                  # (checked above: an elementwise / row producer)
    if not gemm_natural(g, prod):
        return "pushed row blocks exist for GEMM producers in natural form only"
    lead = g.tensors[t].axes[0]
    f = g.mesh.world
    if g.axes[lead].size % f or (g.axes[lead].size // f) % 128:
        return "the row block is not a multiple of the 128-row tile"
    return None


def _n_dots(op):
    if op.kind == "attention":
        return 2
    if op.kind == "einsum" and len(op.inputs) >= 2 and op.contract_axes and "fn" not in op.spec:
        return 1
    if op.kind == "grouped_einsum":
        return 1
    return 0
