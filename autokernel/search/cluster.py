"""Subgraph clustering as meta-pytorch/autoparallel does it (optimize_sharding: decision variables for the root region
only, no rows for linked nodes, a row joining a linked node to an unlinked one resolved onto the root's variables, the
root's cost times its copies, the solution copied to the linked nodes), for a problem whose rows are per segment of a
schedule (search/milp.py: a segment's time is the max of its compute and its link time; transfers are issued up to
D_MAX segments ahead; memory is per segment).

Blocks are the instances of the graph's repeated regions (search/repeated.py: found from the graph's structure alone),
joined across regions by the tensors between them, and placed in the order as parts with steps (Run).  Within a run:
  generic blocks  every block within `reach` of it is in the run and regular (the run's block signature): its decisions
                  are the representative's (Twins) and its rows are the representative's rows (weight)
  owners          the other blocks of the run (near its ends, near an irregular block): built, rows of their own
  representative  the first generic block: built, its rows stand for every generic block
  carriers        the ops of a generic block that put a term on a segment priced on its own or join a relation an owned
                  object reads: built, their decisions the representative's, no rows of their own
Ops outside every run are built and own their rows.  The solution is expanded onto every block (expand)."""
from __future__ import annotations

from collections import Counter, defaultdict
from copy import copy
from dataclasses import dataclass, replace

from autokernel.kernel.expr import Tensor, walk
from autokernel.mesh.egraph import optional_ops, optional_residents, value_sources
from autokernel.mesh.ir import Illegal


@dataclass(frozen=True)
class Run:
    """`count` blocks of one structure.  A block is an interval of segments per part: part (start, length, step) holds
    segments start + i * step .. + length - 1 of block i (a negative step: the blocks run backwards in the order, as a
    backward pass runs the layers).  `owners` are the blocks with rows of their own, `rep` the representative of the
    others (the generic blocks); `reach` the blocks an object of a block can touch (a transfer issued ahead, a tensor
    read in another block, a window across blocks)."""
    parts: tuple
    count: int
    owners: frozenset = frozenset()
    rep: int = 0
    reach: int = 1

    @property
    def generic(self):
        return [i for i in range(self.count) if i not in self.owners]

    @property
    def stands_for(self):
        return self.count - len(self.owners)

    @property
    def start(self):
        return min(min(self.segments(i)) for i in range(self.count))

    @property
    def period(self):
        return sum(length for _, length, _ in self.parts)

    def at(self, s):
        """(block, part) of segment s, None outside the run"""
        for m, (start, length, step) in enumerate(self.parts):
            base = start if step > 0 else start + (self.count - 1) * step
            q, r = divmod(s - base, abs(step))
            if 0 <= q < self.count and r < length:
                return (q if step > 0 else self.count - 1 - q), m
        return None

    def block(self, s):
        a = self.at(s)
        return None if a is None else a[0]

    def segments(self, i):
        return [start + i * step + k for start, length, step in self.parts for k in range(length)]

    def move(self, s, d):
        """segment s, d blocks on in its part; None outside the run or past its ends"""
        a = self.at(s)
        if a is None or not 0 <= a[0] + d < self.count:
            return None
        return s + d * self.parts[a[1]][2]


class Fold:
    """The runs of an order and the ops of their generic blocks that are built (carriers)."""

    def __init__(self, runs, seq, carriers=frozenset()):
        self.runs, self.seq = tuple(runs), tuple(seq)
        self.pos = {n: s for s, n in enumerate(self.seq)}
        self.carriers = frozenset(carriers)

    def place(self, s):
        """(run, block index) of segment s, None outside every run"""
        for run in self.runs:
            i = run.block(s)
            if i is not None:
                return run, i
        return None

    def owned(self, s):
        """segment s has rows of its own: outside every run, in an owner block or in the representative"""
        at = self.place(s)
        return at is None or at[1] in at[0].owners or at[1] == at[0].rep

    def weight(self, s):
        """the real segments that segment s is priced for: the generic blocks for the representative's, 0 for another
        generic block's (its rows are the representative's)"""
        at = self.place(s)
        if at is None or at[1] in at[0].owners:
            return 1
        return at[0].stands_for if at[1] == at[0].rep else 0

    def built(self, s):
        return self.owned(s) or s in self.carriers

    def move(self, s, d):
        """segment s, d blocks on in its run (Run.move); None outside every run"""
        at = self.place(s)
        return None if at is None else at[0].move(s, d)

    def role(self, s):
        """(run, "rep") for a segment of a representative, (run, "linked") for one of another generic block, else None.
        s: an object's home segment (None: an object of no block)"""
        at = self.place(s) if s is not None else None
        if at is None or at[1] in at[0].owners:
            return None
        return at[0], "rep" if at[1] == at[0].rep else "linked"

    def spread(self, values):
        """the built problem's per-segment values as every real segment's: a generic block takes the representative's"""
        out = list(values)
        for run in self.runs:
            for s in run.segments(run.rep):
                for i in run.generic:
                    if i != run.rep:
                        out[run.move(s, i - run.rep)] = values[s]
        return out

    def residents(self, g, resident):
        """of `resident`, the parameters a built op can read (one no op reads stays)"""
        users = readers(g)
        return {w: lays for w, lays in resident.items()
                if not users.get(w) or any(self.built(self.pos[n]) for n in users[w])}

    def keeps(self, clusters, key, segs, d_max):
        """A need (key: tensor, phase, layout) with consumers at `segs` is built when its writers are built -- and,
        written in a generic block, its readers too: the readers that are not built of a tensor written there are the
        representative's again -- and an owned segment can see it: an op of one writes or reads it, a consumer lies
        within d_max segments after one (a transfer issued up to d_max segments ahead), or a writer within d_max
        segments before one (an optimizer-phase transfer issued up to d_max segments after its producer)."""
        g, t = clusters.g, key[0]
        writers = [self.pos[g.producer(v).name] for v in value_sources(g, t) if g.producer(v) is not None]
        users = [self.pos[n] for n, _ in clusters.users.get(t, ())]
        if not all(map(self.built, writers)):
            return False
        if any(self.role(s) is not None and self.role(s)[1] == "linked" for s in writers) \
                and not all(map(self.built, users)):
            return False
        return (any(map(self.owned, writers + users))
                or any(self.owned(max(0, s - k)) for s in segs for k in range(d_max + 1))
                or (key[1] == "opt" and any(self.owned(min(len(self.seq) - 1, s + k))
                                            for s in writers for k in range(d_max + 1))))


def readers(g):
    """tensor -> the ops that can read it: an input, a source of a class an op reads, or -- through the derived
    resident whose definition reads it -- what that resident's readers read"""
    out = defaultdict(set)
    for op in g.ops:
        for t in op.inputs:
            for source in (t, *value_sources(g, t)):
                out[source].add(op.name)
    reads = {d: {n.name for n in walk([root]) if isinstance(n, Tensor)} for d, root in g.definitions.items()}
    changed = True
    while changed:
        changed = False
        for d, names in reads.items():
            for name in names:
                if not out[d] <= out[name]:
                    out[name] |= out[d]
                    changed = True
    return out


def _instances(clusters, pos):
    """[[ops of instance i, in the order of the region's first instance] per instance] per region"""
    out = []
    for maps in clusters.region_maps:
        ops = [n for n in maps[0] if n in pos]
        out.append([[m[n] for n in ops] for m in maps])
    return out


def _blocks(clusters, pos, notes):
    """op -> its block index: the blocks are the instances of the largest region with the most common instance count N
    (by the ops they cover); a region of at least N instances joins them by the tensors between them -- its instance j
    is block a * j + c when most tensors between them pass between such blocks and all within a neighbour of it (a
    layer's output is the next layer's input; a layer's backward runs the layers backwards: a = -1; a region with one
    more instance than layers, the last in the model's tail, keeps that one outside the blocks)"""
    regions = _instances(clusters, pos)
    if not regions:
        return {}, 0
    cover = Counter()
    for inst in regions:
        cover[len(inst)] += len(inst) * len(inst[0])
    count = max(cover, key=lambda n: (cover[n], n))
    chosen = [inst for inst in regions if len(inst) >= count]
    chosen.sort(key=lambda inst: (len(inst) != count, -len(inst[0])))
    g = clusters.g
    where = {}
    for k, inst in enumerate(chosen):
        for i, ops in enumerate(inst):
            for n in ops:
                where[n] = (k, i)
    pairs = defaultdict(set)
    for t in g.tensors:
        writers = [where.get(g.producer(v).name) for v in value_sources(g, t) if g.producer(v) is not None]
        for w in writers:
            for n, _ in clusters.users.get(t, ()):
                r = where.get(n)
                if w is not None and r is not None and r[0] != w[0]:
                    pairs[w[0], r[0]].add((w[1], r[1]))
                    pairs[r[0], w[0]].add((r[1], w[1]))
    maps, stack = {0: (1, 0)}, [0]                    # region -> (a, c): its instance j is block a * j + c
    while stack:
        x = stack.pop()
        ax, cx = maps[x]
        for y in range(len(chosen)):
            if y in maps or not pairs.get((x, y)):
                continue
            for a in (1, -1):
                offsets = [j - a * i for i, j in pairs[x, y]]          # (y's instance j = a * x's i + c)
                c = max(set(offsets), key=lambda v: (offsets.count(v), -abs(v)))
                if all(abs(v - c) <= 1 for v in offsets):
                    # x's instance i is block ax * i + cx; y's j = a i + c -> i = a (j - c) -> block ax a (j - c) + cx
                    maps[y] = (ax * a, cx - ax * a * c)
                    stack.append(y)
                    break
    # the blocks every joined region has an instance of (a region shifted by one block -- the next layer's first ops
    # joined with this layer's -- covers one block fewer at an end): the others are outside the blocks
    lo = max(min(c, a * (len(chosen[k]) - 1) + c) for k, (a, c) in maps.items())
    hi = min(max(c, a * (len(chosen[k]) - 1) + c) for k, (a, c) in maps.items())
    lo, hi = max(lo, 0), min(hi, count - 1)
    block = {}
    for k, (a, c) in maps.items():
        for j, ops in enumerate(chosen[k]):
            b = a * j + c
            if lo <= b <= hi:
                block.update((n, b - lo) for n in ops)
    # a region of m instances per block (two branches of a layer alike): each instance in the block it exchanges the
    # most tensors with; when every block gets m, the instances of one rank in their blocks are one role -- its
    # representative the rank's op in the first block, a real op of the role
    for inst in regions:
        if any(n in block for n in inst[0]) or len(inst) < 2 * (hi - lo + 1):
            continue
        home = []
        for ops in inst:
            near = Counter()
            for n in ops:
                op = g.op_by_name(n)
                for t in (*op.inputs, *op.outputs):
                    for v in value_sources(g, t):
                        w = g.producer(v)
                        if w is not None and w.name in block:
                            near[block[w.name]] += 1
                    for u, _ in clusters.users.get(t, ()):
                        if u in block:
                            near[block[u]] += 1
            home.append(near.most_common(1)[0][0] if near else None)
        per = Counter(b for b in home if b is not None)
        m = len(inst) // (hi - lo + 1)
        if set(per) != set(range(hi - lo + 1)) or set(per.values()) != {m}:
            continue
        ranks = defaultdict(list)
        for ops, b in zip(inst, home):
            if b is not None:
                ranks[b].append(ops)
        for b, members in ranks.items():
            members.sort(key=lambda ops: pos[ops[0]])
        for r in range(m):
            reps = ranks[0][r]
            for b in range(hi - lo + 1):
                for n, rep in zip(ranks[b][r], reps):
                    block[n] = b
                    clusters.roles[n] = (rep, b)
    for k, inst in enumerate(chosen):
        if k not in maps and not any(n in block for ops in inst for n in ops):
            notes.append(f"a region of {len(inst)} instances x {len(inst[0])} ops is joined to no block by its tensors")
    return block, hi - lo + 1


def _placement(block, roles, count, pos, notes):
    """the Run parts of the blocks: every role (roles: op -> (role, block)) has one op per block; the longest stretch of
    blocks first .. last in which each role moves by one step from block to block; the parts are the roles in the order
    of block `first`, cut where that step changes or where a role's op does not follow the one before it in every block
    of the stretch -> ([(start, length, step)] with starts in block `first`, first, last), None without two such
    blocks"""
    at = defaultdict(dict)                             # role -> block -> position
    for n, b in block.items():
        at[roles[n][0]][b] = pos[n]
    if any(len(blocks) != count for blocks in at.values()):
        notes.append("a role is not in every block once")
        return None
    order = sorted(at, key=lambda r: at[r][0])
    steps = [tuple(at[r][b + 1] - at[r][b] for r in order) for b in range(count - 1)]
    first, last, i = 0, 0, 0
    while i < len(steps):
        j = i
        while j + 1 < len(steps) and steps[j + 1] == steps[i]:
            j += 1
        if j + 1 - i > last - first:
            first, last = i, j + 1
        i = j + 1
    if last == first:
        return None
    if (first, last) != (0, count - 1):
        notes.append(f"blocks {first} .. {last} of {count} are placed periodically; the others are outside the run")
    order = sorted(order, key=lambda r: at[r][first])
    step = [at[r][first + 1] - at[r][first] for r in order]
    parts, k = [], 0
    while k < len(order):
        m = k
        while (m + 1 < len(order) and step[m + 1] == step[k]
               and all(at[order[m + 1]][b] == at[order[m]][b] + 1 for b in range(first, last + 1))):
            m += 1
        parts.append((at[order[k]][first], m - k + 1, step[k]))
        k = m + 1
    return parts, first, last


def find(clusters, seq, groups, library_key, d_max, notes=None):
    """The runs of seq, None when there is none.  clusters: the RepeatedGraph; groups: the occurrence groups of every
    fusion window (RepeatedGraph.windows); library_key(op): the class of an op's library candidates; d_max: the segments
    a transfer may be issued ahead of its consumer.  notes: a list that receives why blocks are not a run.

    A block's signature is, per op, its library class and the shapes of the window classes it is a member of; the
    run's most common signature is regular.  The reach is the largest block distance an object can span: a tensor
    written in one block and read in another, a window across blocks, a transfer issued d_max segments from its
    consumer (d_max // |step| + 1 blocks in a part of step `step`).  A block is generic when every block within the
    reach is in the run and regular; the first generic block is the representative; the others of the run are owners."""
    notes = notes if notes is not None else []
    g = clusters.g
    pos = {n: s for s, n in enumerate(seq)}
    block, count = _blocks(clusters, pos, notes)
    if count < 2:
        return None
    # every role's instances numbered by block: the regions number their instances by their seeds' order, which runs
    # backwards for a backward pass; the window shapes, fusion edges and proposals (search/fusion.py) compare those
    # numbers across regions
    for n, b in block.items():
        clusters.roles[n] = (clusters.roles[n][0], b)
    placed = _placement(block, clusters.roles, count, pos, notes)
    if placed is None:
        notes.append("the blocks are not placed periodically in the order")
        return None
    parts, first, last = placed
    run = Run(tuple(parts), last - first + 1)          # (the stretch's blocks from 0: the part starts are block first's)
    cover = defaultdict(list)
    for group in groups:
        for w, _ in group:
            keys = [clusters.roles[n] for n in w.ops]
            shape = tuple((r, i - keys[0][1]) for r, i in keys)
            for i, n in enumerate(w.ops):
                cover[n].append((shape, i))

    def signature(i):
        return tuple((library_key(seq[s]), tuple(sorted(cover.get(seq[s], ())))) for s in run.segments(i))
    sigs = [signature(i) for i in range(run.count)]
    regular = Counter(sigs).most_common(1)[0][0]
    irregular = {i for i, sig in enumerate(sigs) if sig != regular}
    reach = max(1, max(d_max // abs(step) + 1 for _, _, step in run.parts))
    fold0 = Fold((run,), seq)
    for t in g.tensors:
        writers = [fold0.place(pos[g.producer(v).name]) for v in value_sources(g, t) if g.producer(v) is not None]
        for n, _ in clusters.users.get(t, ()):
            u = fold0.place(pos[n])
            for w in writers:
                if u is not None and w is not None:
                    reach = max(reach, abs(u[1] - w[1]))
    for group in groups:
        for w, _ in group:
            at = [fold0.place(pos[n]) for n in w.ops]
            if all(a is not None for a in at):
                reach = max(reach, max(a[1] for a in at) - min(a[1] for a in at))
    owners = frozenset(i for i in range(run.count)
                       if i - reach < 0 or i + reach >= run.count or any(abs(i - j) <= reach for j in irregular))
    generic = [i for i in range(run.count) if i not in owners]
    if not generic:
        notes.append(f"run of {run.count} blocks (reach {reach}, irregular {sorted(irregular)}): no generic block")
        return None
    run = replace(run, owners=owners, rep=generic[0], reach=reach)
    folded = Fold((run,), seq)
    return Fold((run,), seq, _carriers(clusters, folded, groups, d_max))


def _carriers(clusters, fold, groups, d_max):
    """the ops of generic blocks (other than the representative) to build, within the reach of an owner block or the
    representative (further ones touch no owned segment, and their rows are the representative's): an endpoint of a
    tensor one of whose endpoints is owned (its writers, its readers -- through a class or a derived resident); one
    within d_max segments after an owned segment (its transfers may be issued there) or before one (an
    optimizer-phase transfer issued after its producer), with the endpoints of what it reads or writes; and every op of
    a window occurrence holding one of those (the occurrence is the class's candidate there)"""
    g, seq, pos = clusters.g, fold.seq, fold.pos
    users = readers(g)
    near = set()
    for run in fold.runs:
        owned = sorted(run.owners | {run.rep})
        near |= {(id(run), i) for i in run.generic if i != run.rep and min(abs(i - j) for j in owned) <= run.reach}

    def linked(n):
        at = fold.place(pos[n])
        return at is not None and (id(at[0]), at[1]) in near

    def endpoints(t):
        return ({g.producer(v).name for v in value_sources(g, t) if g.producer(v) is not None} | users.get(t, set()))
    out = set()
    for t in g.tensors:
        ends = endpoints(t)
        if any(fold.owned(pos[n]) for n in ends):
            out |= {n for n in ends if linked(n)}
    S = len(seq)
    for s, n in enumerate(seq):
        if not linked(n):
            continue
        if any(fold.owned(s - k) for k in range(1, d_max + 1) if s - k >= 0) \
                or any(fold.owned(s + k) for k in range(1, d_max + 1) if s + k < S):
            op = g.op_by_name(n)
            out.add(n)
            for t in (*op.inputs, *op.outputs):
                out |= {m for m in endpoints(t) if linked(m)}
    for group in groups:
        for w, _ in group:
            if any(n in out for n in w.ops):
                out |= {n for n in w.ops if linked(n)}
    return frozenset(pos[n] for n in out)


class _Moved:
    """Names of the graph moved by whole blocks of a run: an op by its position in its part; a tensor through the ports of
    the op that writes it or of its first reader (RepeatedGraph.binding: a tensor every block reads moves onto
    itself); a class's value source and a tensor a derived resident's definition reads by their index."""

    def __init__(self, clusters, fold):
        self.clusters, self.g, self.seq, self.pos, self.fold = clusters, clusters.g, fold.seq, fold.pos, fold
        self.source_of, self.read_by, self.reads = {}, {}, {}
        extraction = getattr(self.g, "extraction", None)
        for cls, sources in (extraction.sources.items() if extraction is not None else ()):
            for k, source in enumerate(sources):
                if source != cls:
                    self.source_of.setdefault(source, (cls, k))
        for derived, root in self.g.definitions.items():
            self.reads[derived] = list(dict.fromkeys(n.name for n in walk([root]) if isinstance(n, Tensor)))
            for k, name in enumerate(self.reads[derived]):
                self.read_by.setdefault(name, (derived, k))
        self._ports, self._tensors = {}, {}

    def op(self, n, d):
        """op n, d blocks on (Fold.move); None outside every run or past its ends"""
        if not d:
            return n
        s = self.fold.move(self.pos[n], d)
        return None if s is None else self.seq[s]

    def ports(self, n, d):
        """the names of op n and its ports -> those of the op d blocks on, None when the two do not bind"""
        key = n, d
        if key not in self._ports:
            m = self.op(n, d)
            self._ports[key] = self.clusters.binding((n,), (m,)) if m is not None else None
        return self._ports[key]

    def names(self, ops, d):
        """ports() of several ops as one map, None when they do not bind together"""
        target = [self.op(n, d) for n in ops]
        return None if None in target else self.clusters.binding(tuple(ops), tuple(target))

    def tensor(self, t, d):
        key = t, d
        if key not in self._tensors:
            self._tensors[key] = self._tensor(t, d)
        return self._tensors[key]

    def _tensor(self, t, d):
        if d == 0:
            return t
        writer = self.g.producer(t)
        ops = ([writer.name] if writer is not None else []) + [n for n, _ in self.clusters.users.get(t, ())]
        for n in ops:                                  # (a tensor every block reads: its writer does not move)
            names = self.ports(n, d)
            if names is not None and t in names:
                return names[t]
        sources = value_sources(self.g, t)
        if writer is None and sources != (t,):
            # an e-graph class none of whose readers moves (they lie outside the runs): the class of its moved sources
            moved = [self.tensor(v, d) for v in sources]
            if None not in moved and moved[0] in self.source_of:
                cls = self.source_of[moved[0]][0]
                if tuple(value_sources(self.g, cls)) == tuple(moved):
                    return cls
        if ops:
            return None
        if t in self.source_of:
            cls, k = self.source_of[t]
            moved = self.tensor(cls, d)
            sources = value_sources(self.g, moved) if moved is not None else ()
            return sources[k] if k < len(sources) else None
        if t in self.read_by:
            derived, k = self.read_by[t]
            reads = self.reads.get(self.tensor(derived, d), ())
            return reads[k] if k < len(reads) else None
        return None


def _moved_seg(fold, s, d):
    """segment s, d blocks on in its run; itself outside every run or past the run's ends"""
    m = fold.move(s, d) if d else s
    return s if m is None else m


def _window(c):
    return tuple(getattr(c, "window", None) or (c.op, *c.cover_tilings))


def _homes(p):
    """the home segment of every tensor a need, a transfer, a resident or a prefetch of p is about: where it (a source
    of it) is written; of a tensor no op writes, the first of its readers when they lie in one block of a run or all
    outside every run; None for a tensor several blocks read"""
    fold, g = p.fold, p.g
    users = readers(g)
    memo = {}

    def home(t):
        if t not in memo:
            written = [fold.pos[g.producer(v).name] for v in value_sources(g, t) if g.producer(v) is not None]
            if written:
                memo[t] = min(written)
            else:
                at = sorted(fold.pos[n] for n in users.get(t, ()))
                memo[t] = at[0] if at and len({fold.place(s) for s in at}) == 1 else None
        return memo[t]
    return home


class Twins:
    """The decisions of a folded problem that are one decision: per family of variables ("x" candidates, "need",
    "y" transfers, "prefetch" options, "use" / "mat" of the extraction), member -> the member that stands for it.
    Two objects of a run are equivalent when, moved onto the representative block, they have the same ops and tensors,
    segments and description; equivalent objects are one decision (subgraph clustering's semantics).  An object of a
    generic block (a carrier) has an equivalent object in the representative, which stands for it: otherwise the
    block's neighbourhood is not what the representative's is (Illegal)."""

    def __init__(self, p):
        fold, g, S = p.fold, p.g, len(p.seq)
        moved = _Moved(p.repeated, fold)
        self.home = home = _homes(p)
        self.same = {family: {} for family in ("x", "need", "y", "prefetch", "use", "mat")}
        entries = []                                    # (family, member, home segment, key or None)

        def to_rep(s):
            """blocks from home segment s to the representative block, None outside every run"""
            at = fold.place(s) if s is not None else None
            return None if at is None else at[0].rep - at[1]

        def seg(s, d):
            return s if s < 0 else "end" if s == S - 1 else _moved_seg(fold, s, d)

        seen = defaultdict(int)

        def join(family, member, at, key):
            if None in key:
                key = None
            else:                                      # (objects of one block with one description: by their order)
                seen[family, key, fold.place(at)] += 1
                key = (*key, seen[family, key, fold.place(at)])
            entries.append((family, member, at, key))

        for ci, c in enumerate(p.cands):
            d = to_rep(c.seg)
            if d is None or hasattr(c, "repeat_key"):
                continue                               # (a class of occurrences is one decision already)
            ins, outs = list(c.ins), list(c.outs)
            tiling = c.tiling
            join("x", ci, c.seg, (
                tuple(moved.op(n, d) for n in _window(c)), _moved_seg(fold, c.seg, d), getattr(c, "provider", "lib"),
                c.frag.body.impl if c.frag is not None else "", tiling.level, tiling.map, repr(tiling.serial),
                tuple((u, ins.index(t)) for u, t in tiling.accept_partial if t in ins),
                tuple(str(c.ins[t]) + c.modes.get(t, "") for t in ins),
                tuple(str(c.outs[t]) + c.modes.get(t, "") for t in outs),
                tuple(ins.index(t) for t in getattr(c, "prefetched", ())), c.time, c.link))
        for key in p.needs:
            at = home(key[0])
            d = to_rep(at)
            if d is not None:
                join("need", key, at, (moved.tensor(key[0], d), key[1], key[2]))
        self.xfer_home = [home(x.tensor) for x in p.xfers]
        for i, x in enumerate(p.xfers):
            at = self.xfer_home[i]
            d = to_rep(at)
            if d is None:
                continue
            real = x.real
            join("y", i, at, (
                moved.tensor(x.tensor, d), x.phase, x.nk or str(x.dst), real.kind, real.depth, real.chunks,
                real.deferred, real.sync, x.rs_desc, str(x.src), str(x.dst), moved.tensor(x.src.tensor, d),
                x.via_need, seg(x.p_seg, d), seg(x.c_first, d), seg(x.c_last, d)))
        for (layout, s), (options, _) in getattr(p, "prefetch", {}).items():
            at = home(layout.tensor)
            d = to_rep(at)
            for j in range(len(options) if d is not None else 0):
                join("prefetch", ((layout, s), j), at,
                     (moved.tensor(layout.tensor, d), str(layout), _moved_seg(fold, s, d), j, len(options)))
        for n in sorted(optional_ops(g)):
            d = to_rep(fold.pos[n])
            if d is not None and p.by_op.get(n):
                join("use", n, fold.pos[n], (moved.op(n, d),))
        for w in sorted(optional_residents(g)):
            d = to_rep(home(w))
            if d is not None and w in p.resident:
                join("mat", w, home(w), (moved.tensor(w, d),))

        def at_role(at, name):
            r = fold.role(at)
            return r is not None and r[1] == name
        groups = defaultdict(list)
        for family, member, at, key in entries:
            if key is not None:
                groups[family, key].append((member, at))
        for (family, key), group in groups.items():
            lead = next((m for m, at in group if at_role(at, "rep")), group[0][0])
            for member, at in group:
                if member != lead:
                    self.same[family][member] = lead
        for family, member, at, key in entries:
            if at_role(at, "linked") and (key is None or not any(at_role(a, "rep") for _, a in groups[family, key])):
                raise Illegal(f"fold: {family} {member} of a generic block has no equivalent in the representative "
                              f"(the generic blocks' neighbourhood differs from the representative's)")

    def classes(self, family, keys, classes):
        """`classes` (key -> the key that stands for it; a key alone stands for itself) with this fold's ties: key ->
        identity, for every key"""
        parent = {}

        def find(a):
            while parent.setdefault(a, a) != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a
        keys = list(keys)
        for k in keys:
            parent[find(k)] = find(classes.get(k, k))
        for member, lead in self.same[family].items():
            parent[find(member)] = find(lead)
        return {k: find(k) for k in keys}


def _moved_frag(frag, names, seg):
    """a transfer fragment with its tensors renamed and its segments mapped by seg()"""
    from autokernel.mesh.placement import Place
    from autokernel.search.export import rename_tensors

    f = rename_tensors(frag, names)
    live = f.place.live
    place = Place(seg(f.place.seg), tuple(map(seg, f.place.issue)),
                  tuple(range(seg(live[0]), seg(live[-1]) + 1)) if live else ())
    buffers = tuple(replace(b, live=("seg", *map(seg, b.live[1:]))) if b.live[0] == "seg" else b for b in f.buffers)
    args = dict(f.body.args)
    if "index_seg" in args:
        args["index_seg"] = seg(args["index_seg"])
    return replace(f, place=place, buffers=buffers, key=(*f.key[:-3], *map(seg, f.key[-3:])),
                   body=replace(f.body, args=tuple(args.items())))


def expand(p, sol):
    """The folded problem's solution on the whole graph: (problem, solution) of the selection alone -- for every real
    op, need and resident its selected candidate, transfer and layout, those of a block the representative stands for
    moved from the representative block by whole blocks (a segment after the blocks stood for stays: a landing at the
    end of the step) -- over which the plan is exported and replayed.  sol's per-segment rows are already every real
    segment's (milp.solve: Fold.spread)."""
    from autokernel.mesh.placement import Place
    from autokernel.search.mesh_problem import _needs
    from autokernel.search.program import ProgCand
    from autokernel.search.repeated import CandidateOccurrence, TransferOccurrence

    fold, g, seq, pos = p.fold, p.g, p.seq, p.pos
    moved, home = _Moved(p.repeated, fold), _homes(p)

    def stood(s):
        """[(run, blocks moved)] of the blocks that the block of home segment s stands for"""
        r = fold.role(s)
        if r is None or r[1] != "rep":
            return []
        return [(r[0], i - r[0].rep) for i in r[0].generic if i != r[0].rep]

    def linked(s):
        r = fold.role(s)
        return r is not None and r[1] == "linked"

    def offset(s):
        """blocks from the representative to the generic block of segment s (0 elsewhere)"""
        return fold.place(s)[1] - fold.place(s)[0].rep if linked(s) else 0
    built = {}

    def real(ci):
        if ci not in built:
            c = p.cands[ci]
            built[ci] = c.materialize() if isinstance(c, CandidateOccurrence) else c
        return built[ci]

    def on(ci, d):
        """built candidate ci, d segments on"""
        c = real(ci)
        if not d:
            return c
        names = moved.names(_window(c), d)
        if names is None:
            raise Illegal(f"fold: candidate {_window(c)} does not bind {d} blocks on")
        return CandidateOccurrence(c, names, _moved_seg(fold, c.seg, d)).materialize()
    cands, service, at, pick = [], [], {}, {}          # the view's columns; real ops of a column -> its index
    warm = []                                           # (view index, built index, segments moved) of a warm column
    for n in seq:
        d = offset(pos[n])
        ci = sol["pick"].get(seq[fold.move(pos[n], -d)] if d else n)
        if ci is None:
            continue
        ops = tuple(moved.op(o, d) for o in _window(p.cands[ci]))
        if ops not in at:
            at[ops] = len(cands)
            cands.append(on(ci, d))
            service.append(p.hbm_service[ci] if hasattr(p, "hbm_service") else None)
            if ci in getattr(p, "_prefetch_cold", {}):
                warm.append((at[ops], ci, d))
        pick[n] = at[ops]
    needs = _needs(g, seq, cands, p.phase_of_seg, p.output_layouts)
    programs = [ProgCand((), i, c.time, tuple(dict(f.body.args)["anchor"] for f in dict(c.frag.body.args)["members"]))
                for i, c in enumerate(cands) if c.frag is not None and c.frag.body.impl == "program"]
    cold = {}
    for vi, ci, d in warm:                              # the cold column a warm one is priced against
        cold[vi] = len(cands)
        cands.append(on(p._prefetch_cold[ci], d))
        service.append(p.hbm_service[p._prefetch_cold[ci]])
    res = {}
    for w in p.repeated.resident:
        d = offset(home(w)) if home(w) is not None else 0
        j = sol["res"].get(moved.tensor(w, -d))
        if j is not None:
            res[w] = j

    def around(t):
        return ([g.producer(v).name for v in value_sources(g, t) if g.producer(v) is not None]
                + [n for n, _ in p.repeated.users.get(t, ())])
    xfers, chosen = [], {}
    for key, xi in sol["real"].items():
        if xi is None or linked(home(key[0])):
            continue                                   # (a block stood for: moved from the representative below)
        x = p.xfers[xi]
        x = x.materialize() if isinstance(x, TransferOccurrence) else x
        chosen[key] = len(xfers)
        xfers.append(x)
        for run, d in stood(home(key[0])):
            def seg(s, d=d, run=run):
                # (a segment outside the run, or of the blocks after those stood for, stays: a landing at the end of
                # the step)
                return s if s < 0 or run.move(s, d) is None else run.move(s, d)
            t = moved.tensor(x.tensor, d)
            names = {}
            for n in around(x.tensor):                 # (the ports of the ops that write and read it: its companions)
                names.update(moved.ports(n, d) or {})
            names.update((lay.tensor, moved.tensor(lay.tensor, d)) for lay in (x.src, x.dst, *x.sources))
            names.update(zip(value_sources(g, x.tensor), value_sources(g, t) if t is not None else ()))
            if t is None or None in names.values():
                raise Illegal(f"fold: transfer {x.name} does not bind {d} blocks on")
            src, dst = (replace(lay, tensor=names[lay.tensor]) for lay in (x.src, x.dst))
            live = x.place.live
            place = Place(seg(x.place.seg), tuple(map(seg, x.place.issue)),
                          tuple(range(seg(live[0]), seg(live[-1]) + 1)) if live else ())
            chosen[t, key[1], key[2]] = len(xfers)
            xfers.append(replace(x, transfer=replace(x.transfer, tensor=t, src=src, dst=dst), p_seg=seg(x.p_seg),
                                 c_last=seg(x.c_last), place=place,
                                 frag=None if x.frag is None else _moved_frag(x.frag, names, seg)))
    prefetch, fetched = {}, []
    for (layout, s), j in sol.get("prefetch", ()):
        if linked(home(layout.tensor)):
            continue
        frag = p.prefetch[layout, s][0][j]
        prefetch[layout, s] = ((frag,), [])
        fetched.append(((layout, s), 0))
        for _, d in stood(home(layout.tensor)):
            t = moved.tensor(layout.tensor, d)
            if t is None:
                raise Illegal(f"fold: prefetch of {layout.tensor} does not bind {d} segments on")
            key = replace(layout, tensor=t), _moved_seg(fold, s, d)
            prefetch[key] = ((_moved_frag(frag, {layout.tensor: t},
                                          lambda q, d=d: q if q < 0 else _moved_seg(fold, q, d)),), [])
            fetched.append((key, 0))
    view = copy(p)
    view.cands, view.xfers, view.needs, view.resident = cands, xfers, needs, p.repeated.resident
    view.by_op = {n: [pick[n]] if n in pick else [] for n in seq}
    view.fold = view.repeated = None
    if hasattr(p, "hbm_service"):
        view.hbm_service, view._prefetch_cold, view.prefetch = service, cold, prefetch
    if hasattr(p, "programs"):
        view.programs = programs
    out = dict(sol, pick=pick, res=res, real=chosen, prefetch=fetched, programs=list(range(len(programs))))
    return view, out
