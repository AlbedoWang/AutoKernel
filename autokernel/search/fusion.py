"""Fusion as one decision per edge (user decision 2026-12-04, replacing the enumeration of convex fusion windows).

Every lowerable contraction-free op is priced alone by the general kernel generator (a window of one op,
search/windows.single_op_windows).  Two such ops of one phase can share a kernel along an edge:

  flow      producer -> consumer of a tensor
  sibling   two readers of one non-parameter value, neither a descendant of the other, in one block of the fold
            (search/cluster.py) or both outside its runs: a kernel joining the independent work of several repeated
            blocks would give each block other windows, and the plan is periodic in the blocks

An edge can be fused only in a layout both endpoints' chosen candidates agree on (the tensor as the producer writes
it and the consumer reads it, or as both siblings read it; the tensor itself neither absorbed by the reader nor pushed
by the writer -- other inputs may be), and fused edges save, by the roofline of the leaf (bytes over HBM bandwidth):

  read      a reader's read of the tensor, when a flow or sibling edge into it is fused   (per read)
  write     the producer's write of the tensor, when every reader fuses with it           (per tensor)
  launch    one kernel launch, when an op joins an earlier op's kernel                    (per op)

The fused edges of a solution are proposals (search): windows are assembled from them, edge by edge, as long as the
union is a legal window (search/windows.window_checker: convex under every extraction, lowerable, within the cap)
(propose), and the next problem prices them with the generator like any window.  Rounds repeat until no new
window is proposed; the plan is the last problem solved without the edges, over priced windows only."""
from __future__ import annotations

from dataclasses import dataclass, field

from autokernel.mesh.egraph import optional_ops, value_sources
from autokernel.mesh.ir import alloc_bytes

PROPOSAL_GAP = 1e-2     # relative MIP gap of a proposal round: it selects windows to price, the last solve selects the plan


@dataclass(frozen=True)
class Edge:
    producer: str        # op (a sibling edge: the earlier reader)
    consumer: str        # op (a sibling edge: the later reader)
    tensor: str          # the value between them (flow: the producer's output; sibling: the value both read)
    port: str            # the consumer's input reading it (an e-graph class, or the tensor itself)
    phase: str
    kind: str = "flow"   # "flow" | "sibling"
    port0: str = ""      # sibling: the earlier reader's input reading it


@dataclass
class Fusion:
    edges: list
    options: dict                      # edge -> {layout str: (bytes, endpoint-0 cand idxs, endpoint-1 cand idxs)}
    writes: dict                       # tensor -> (producer op, [flow edges of its readers], bytes by layout str)
    roles: dict                        # op -> (role, instance) of subgraph clustering, for shared decisions
    provider: object                   # GenProvider
    bandwidth: float                   # HBM bytes / s
    launch: float                      # seconds
    regions: dict                      # op -> its pointwise region (search/windows.window_regions)
    stats: dict = field(default_factory=dict)


def _single(c):
    """a generated candidate of one op"""
    return getattr(c, "provider", None) == "gen" and len(c.window) == 1 and getattr(c, "kappa", None) is not None


def _reads(c, port):
    """the layout candidate c reads `port` in from memory: None when its kernel absorbs the read (a mode)"""
    return None if c.modes.get(port) else c.ins.get(port)


def _writes(c, t):
    """the layout candidate c writes t in to memory: None when its kernel delivers t to peers (a scatter edge)"""
    if any(e.steps.source == "scatter" and e.outs[0].tensor == t for e in getattr(c, "edges", ())):
        return None
    return c.outs.get(t)


def plan(g, p, provider, m):
    """the fusion edges of problem p (after its candidates are built)"""
    from autokernel.search.windows import _dag, _descendants, window_regions
    seq, pos = p.seq, p.pos
    gen = {}                                           # op -> [cand idx] of its single-op generated candidates
    for op, idx in p.by_op.items():
        ok = [i for i in idx if _single(p.cands[i])]
        if ok:
            gen[op] = ok
    edges, options = [], {}

    def add(e, a_side, b_side):
        opts = {}
        for i, lay in a_side:
            opts.setdefault(str(lay), [alloc_bytes(g, lay), [], []])[1].append(i)
        for i, lay in b_side:
            if str(lay) in opts:
                opts[str(lay)][2].append(i)
        opts = {k: tuple(v) for k, v in opts.items() if v[1] and v[2]}
        if opts:
            edges.append(e)
            options[e] = opts
    readers = {}                                       # value -> [(op, port)] of the ops with single-op candidates
    for c_op in seq:
        if c_op not in gen:
            continue
        cop = g.op_by_name(c_op)
        for port in dict.fromkeys(cop.inputs):
            if port not in g.params:
                readers.setdefault(port, []).append((c_op, port))
            for t in value_sources(g, port):
                prod = g.producer(t)
                if prod is None or prod.name not in gen or prod.name == c_op or prod.phase != cop.phase:
                    continue
                add(Edge(prod.name, c_op, t, port, cop.phase),
                    [(i, _writes(p.cands[i], t)) for i in gen[prod.name] if _writes(p.cands[i], t) is not None],
                    [(i, _reads(p.cands[i], port)) for i in gen[c_op] if _reads(p.cands[i], port) is not None])
    desc = {}
    for phase in dict.fromkeys(g.op_by_name(n).phase for n in gen):
        desc.update(_descendants(_dag(g, [n for n in seq if g.op_by_name(n).phase == phase])))
    fold = getattr(p, "fold", None)

    def block(n):
        """the fold block of op n (run, index), None outside every run"""
        at = fold.place(pos[n]) if fold is not None else None
        return None if at is None else (id(at[0]), at[1])
    for value, rs in readers.items():
        for k, (a, pa) in enumerate(rs):
            for b, pb in rs[k + 1:]:
                if a == b or g.op_by_name(a).phase != g.op_by_name(b).phase or b in desc.get(a, ()):
                    continue
                if block(a) != block(b):
                    continue                           # (siblings of two blocks of a fold: see the module doc)
                add(Edge(a, b, value, pb, g.op_by_name(b).phase, "sibling", pa),
                    [(i, _reads(p.cands[i], pa)) for i in gen[a] if _reads(p.cands[i], pa) is not None],
                    [(i, _reads(p.cands[i], pb)) for i in gen[b] if _reads(p.cands[i], pb) is not None])
    by_pair = {(e.producer, e.consumer): e for e in edges if e.kind == "flow"}
    readers_of = {}                                    # tensor -> every op reading it (through any class it is in)
    for op in g.ops:
        for i in op.inputs:
            for t in value_sources(g, i):
                readers_of.setdefault(t, {})[op.name] = None
    writes = {}
    optional = optional_ops(g)
    for t in dict.fromkeys(e.tensor for e in edges if e.kind == "flow"):
        prod = g.producer(t).name
        rs = list(readers_of.get(t, ()))
        if not rs or t in g.outputs or any(r in optional for r in rs):
            continue
        es = [by_pair.get((prod, r)) for r in rs]
        if any(x is None or x.tensor != t for x in es):
            continue
        sizes = {}
        for i in gen[prod]:
            lay = _writes(p.cands[i], t)
            if lay is not None:
                sizes[str(lay)] = (alloc_bytes(g, lay), i)
        writes[t] = (prod, es, sizes)
    rep = getattr(p, "repeated", None)
    roles = dict(rep.roles) if rep is not None else {}
    regions = window_regions(g, seq)
    f = Fusion(edges, options, writes, roles, provider, m.memories["hbm"].peak, m.launch("graph"), regions)
    f.stats = dict(edges=len(edges), flow=sum(e.kind == "flow" for e in edges),
                   sibling=sum(e.kind == "sibling" for e in edges),
                   options=sum(len(v) for v in options.values()), writes=len(writes))
    return f


def add_rows(fz, p, m, x, comp, GRB, gp, US):
    """the fusion variables and rows; the savings enter the segment compute rows `comp`.  Variables of ops in one
    role of subgraph clustering, at one distance in instances, are shared.  Returns the variables."""
    shared = {}

    def var(cls):
        if cls not in shared:
            shared[cls] = m.addVar(vtype=GRB.BINARY, name=f"fuse[{len(shared)}]")
        return shared[cls]

    def role(n):
        return fz.roles.get(n, (n, 0))

    def pair(a, b):
        (ra, ia), (rb, ib) = role(a), role(b)
        return ra, rb, ib - ia

    def index(op, port):
        return list(dict.fromkeys(p.g.op_by_name(op).inputs)).index(port)
    f, fused, into = {}, {}, {}
    for e in fz.edges:
        terms = []
        for lay, (nbytes, side0, side1) in fz.options[e].items():
            key = (e.kind, *pair(e.producer, e.consumer), index(e.consumer, e.port),
                   index(e.producer, e.port0) if e.kind == "sibling" else p.g.op_by_name(e.producer).outputs.index(e.tensor),
                   lay)
            v = f[e, lay] = var(key)
            m.addConstr(v <= gp.quicksum(x[i] for i in side0))
            m.addConstr(v <= gp.quicksum(x[i] for i in side1))
            terms.append(v)
            into.setdefault((e.consumer, e.port, lay), (nbytes, []))[1].append(v)
        fused[e] = gp.quicksum(terms)
        m.addConstr(fused[e] <= 1)
    # a read saved: the reader's port fed by a fused flow or sibling edge (in the layout it reads)
    for (c_op, port, lay), (nbytes, vs) in into.items():
        r = var(("read", *role(c_op), index(c_op, port), lay))
        m.addConstr(r <= gp.quicksum(vs))
        comp[p.pos[c_op]] -= nbytes / fz.bandwidth * US * r
    # one launch fewer when an op joins an earlier op's kernel
    joined = {}
    for e in fz.edges:
        joined.setdefault(e.consumer, []).append(fused[e])
    for c_op, terms in joined.items():
        j = var(("launch", *role(c_op)))
        m.addConstr(j <= gp.quicksum(terms))
        comp[p.pos[c_op]] -= fz.launch * US * j
    # the producer's write, when every reader is fused with it (in the layout it writes)
    unwritten = 0
    for t, (prod, es, sizes) in fz.writes.items():
        for lay, (nbytes, i) in sizes.items():
            u = var(("write", *role(prod), p.g.op_by_name(prod).outputs.index(t), lay))
            unwritten += 1
            for e in es:
                m.addConstr(u <= f.get((e, lay), 0))
            m.addConstr(u <= x[i])
            comp[p.pos[prod]] -= nbytes / fz.bandwidth * US * u
    fz.stats.update(variables=len(shared), fused_vars=len(f), joined=len(joined), unwritten=unwritten)
    return dict(f=f, fused=fused)


def propose(fz, p, fused_edges):
    """the windows a proposal round's fused edges (edge -> roofline saving) form.  The solver does not bound a group
    (its edges may chain a whole residual stream), so the groups are assembled from the edges: in segment order (by the
    later endpoint), an edge joins its endpoints' windows when the union is a legal window (search/windows.window_checker:
    the conditions convex_windows puts on a set) of at most MAX_WINDOW_OPS expressions (a pointwise region counted
    once, as convex_windows counts it); once more in reverse order (by the earlier endpoint, from the last).  Both
    assemblies' windows are proposed, and every legal window of consecutive members of one that its fused edges
    connect (the readers of one value chained in segment order), each with its
    occurrences in the other instances of the repeated structure (the same roles, every instance index shifted by one
    amount): the next problem prices them and its solution chooses the partition.  Returns tuples of op names, each in
    segment order"""
    from autokernel.search.space import MAX_WINDOW_OPS
    from autokernel.search.windows import window_checker
    pos = p.pos
    legal = window_checker(p.g, p.seq)

    def units(names):
        regions = {fz.regions[n] for n in names if n in fz.regions}
        return len(names) - sum(len(r) - 1 for r in regions if r <= set(names))

    def valid(names):
        return units(names) <= MAX_WINDOW_OPS and legal(names)

    def assemble(edges):
        owner = {}                                     # op -> its window (a tuple in segment order)
        for e in edges:
            a = owner.get(e.producer, (e.producer,))
            b = owner.get(e.consumer, (e.consumer,))
            if a == b:
                continue
            merged = tuple(sorted(a + b, key=pos.get))
            if valid(merged):
                for n in merged:
                    owner[n] = merged
        return {w for w in owner.values() if len(w) > 1}
    edges = list(fused_edges)
    forward = sorted(edges, key=lambda e: (pos[e.consumer], pos[e.producer]))
    backward = sorted(edges, key=lambda e: (-pos[e.producer], -pos[e.consumer]))
    whole = assemble(forward) | assemble(backward)
    # and every legal window of consecutive members of one (in segment order) its fused edges connect: the pieces the
    # next problem partitions it into (n(n - 1) / 2 at most for n members: the connected subsets of a wide window are
    # exponentially many).  The readers of one value inside a window are linked in segment order, not each to each
    out = set(whole)
    for w in whole:
        inside = {n: set() for n in w}
        siblings = {}
        for e in edges:
            if e.producer in inside and e.consumer in inside:
                if e.kind == "sibling":
                    siblings.setdefault(e.tensor, set()).update((e.producer, e.consumer))
                else:
                    inside[e.producer].add(e.consumer)
                    inside[e.consumer].add(e.producer)
        for readers in siblings.values():
            chain = sorted(readers, key=pos.get)
            for a, b in zip(chain, chain[1:]):
                inside[a].add(b)
                inside[b].add(a)
        for i in range(len(w)):
            for j in range(i + 2, len(w) + 1):
                names = w[i:j]
                if names not in out and _connected(names, inside) and valid(names):
                    out.add(names)
    # every occurrence of a window in the repeated structure: the edges of a folded problem are only where it is built
    # (a block the representative stands for proposes nothing), and every block is to have the windows of the others
    rep = getattr(p, "repeated", None)
    if rep is not None:
        at = {rep.roles[n]: n for n in p.seq}
        span = max(i for _, i in at)
        for names in list(out):
            keys = [rep.roles[n] for n in names]
            low, high = min(i for _, i in keys), max(i for _, i in keys)
            for d in range(-low, span - high + 1):
                moved = [at.get((r, i + d)) for r, i in keys]
                if d == 0 or None in moved:
                    continue
                other = tuple(sorted(moved, key=pos.get))
                if other not in out and rep.binding(tuple(names), tuple(moved)) is not None and valid(other):
                    out.add(other)
    return sorted(out, key=lambda names: [pos[n] for n in names])


def _connected(names, adj):
    """names joined by adj (node -> neighbours) within names"""
    inside, seen, stack = set(names), {names[0]}, [names[0]]
    while stack:
        for b in adj[stack.pop()] & inside:
            if b not in seen:
                seen.add(b)
                stack.append(b)
    return len(seen) == len(inside)


def search(g, m, tab, time_limit, threads, mem_cap=float("inf"), verbose=False, **kw):
    """the plan of g by rounds of proposals: a round builds the problem over the single-op windows plus the windows
    proposed so far (each priced by the generator over its joint tilings and boundary specs, like any window) and
    solves it with the fusion edges between single-op candidates (their roofline savings); the groups its fused edges
    form are the next round's new windows.  When a round proposes no new window, the last problem is solved without
    the fusion edges: the plan selects among priced windows only, and is assembled and replayed as usual.  A round
    is solved to PROPOSAL_GAP, the last solve to milp.solve's gap, started from the last round's selection.
    Returns (problem, solution, rounds)"""
    import time
    from autokernel.search import milp
    from autokernel.search.problem import build
    fused, rounds = [], []
    while True:
        t0 = time.time()
        p = build(g, m, tab, mem_cap=mem_cap, verbose=verbose, fused=fused, **kw)
        build_s = time.time() - t0
        sol = milp.solve(p, time_limit=time_limit, threads=threads, gap=PROPOSAL_GAP)
        if sol is None:
            return p, None, rounds
        new = [w for w in propose(p.fusion, p, sol["fused_edges"]) if w not in set(fused)]
        rounds.append(dict(windows=p.search_stats.windows, kappas=p.search_stats.kappas, candidates=len(p.cands),
                           build_s=build_s, milp_s=sol["secs"], obj_us=sol["obj"] * 1e6, fusion=dict(p.fusion.stats),
                           fused_edges=len(sol["fused_edges"]), new_windows=len(new)))
        if verbose:
            print(f"fusion round {len(rounds)}: {rounds[-1]}", flush=True)
        if not new:
            break
        fused += new
    p.fusion = None
    picked = set(sol["pick"].values())                 # (the last round's selection: feasible without the edges)
    sol = milp.solve(p, time_limit=time_limit, threads=threads,
                     hint=dict(x=[1.0 if i in picked else 0.0 for i in range(len(p.cands))]))
    if sol is not None:
        sol["fusion_rounds"] = rounds
        sol["fused_windows"] = [list(w) for w in fused]
    return p, sol, rounds
