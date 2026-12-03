"""Folding a run of equivalent blocks of the repeated structure (search/repeated.py): the problem is built on the
blocks at the two ends of the run and one representative between them, priced for every block it stands for, and the
solution is expanded onto the whole graph."""
from __future__ import annotations

from collections import defaultdict
from copy import copy
from dataclasses import dataclass, replace

from autokernel.kernel.expr import Tensor, walk
from autokernel.mesh.egraph import optional_ops, optional_residents, value_sources
from autokernel.mesh.ir import Illegal

MIN_RUN = 5     # the first block, the representative, a halo on each side of the blocks it stands for, the last block


@dataclass(frozen=True)
class Run:
    """`count` consecutive blocks of `period` segments from segment `start`, every op of a block covered by the same
    columns as the op at its position in the others.  Block 1 is the representative of blocks 2 .. count - 2; of those,
    blocks 2 and count - 2 (the halo) are built, beside the neighbours whose rows read them, and the rest are not."""
    start: int
    period: int
    count: int

    @property
    def stands_for(self):
        return self.count - 2                 # the representative itself and blocks 2 .. count - 2

    @property
    def after(self):
        return self.start + (self.count - 1) * self.period      # the first segment after the blocks stood for

    def block(self, s):
        i = (s - self.start) // self.period
        return i if 0 <= i < self.count else None

    def segments(self, i):
        return range(self.start + i * self.period, self.start + (i + 1) * self.period)


class Fold:
    """The runs of an order to fold."""

    def __init__(self, runs, seq):
        self.runs, self.seq = tuple(runs), tuple(seq)
        self.pos = {n: s for s, n in enumerate(self.seq)}

    def place(self, s):
        """(run, block index) of segment s, None outside every run"""
        for run in self.runs:
            i = run.block(s)
            if i is not None:
                return run, i
        return None

    def weight(self, s):
        """the real segments that segment s is priced for: 0 for a block its run's representative stands for"""
        at = self.place(s)
        if at is None:
            return 1
        run, i = at
        return run.stands_for if i == 1 else int(i in (0, run.count - 1))

    def built(self, s):
        at = self.place(s)
        return at is None or not 3 <= at[1] <= at[0].count - 3

    def role(self, s):
        """(run, "rep") for a segment of a representative block, (run, "halo") for one of a block it stands for, else
        None.  s: an object's home segment (None: an object of no block)"""
        at = self.place(s) if s is not None else None
        if at is None or not 1 <= at[1] <= at[0].count - 2:
            return None
        return at[0], "rep" if at[1] == 1 else "halo"

    def spread(self, values, ramps=None):
        """the built problem's per-segment values as every real segment's: a block the representative stands for takes
        the representative's, plus its run's ramp per block of distance (ramps: run -> value)"""
        out = list(values)
        for run in self.runs:
            ramp = (ramps or {}).get(run, 0.0)
            for i in range(2, run.count - 1):
                for s in run.segments(1):
                    out[s + (i - 1) * run.period] = values[s] + (i - 1) * ramp
        return out

    def residents(self, g, resident):
        """of `resident`, the parameters a built op can read (one no op reads stays)"""
        users = readers(g)
        return {w: lays for w, lays in resident.items()
                if not users.get(w) or any(self.built(self.pos[n]) for n in users[w])}

    def keeps(self, clusters, t, segs, d_max):
        """A need on tensor t with consumers at `segs` is built when its writers are built -- and, written in a block
        its representative stands for, its readers too: the readers that are not built of a tensor written elsewhere
        are those of the representative block again -- and a priced segment can see it: an op of one writes or reads
        t, or a consumer lies within d_max segments after one (a transfer is issued up to d_max segments ahead)."""
        g = clusters.g
        writers = [self.pos[g.producer(v).name] for v in value_sources(g, t) if g.producer(v) is not None]
        users = [self.pos[n] for n, _ in clusters.users.get(t, ())]
        if not all(map(self.built, writers)):
            return False
        if any(self.role(s) is not None and self.role(s)[1] == "halo" for s in writers) \
                and not all(map(self.built, users)):
            return False
        return (any(self.weight(s) for s in writers + users)
                or any(self.weight(max(0, s - k)) for s in segs for k in range(d_max + 1)))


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


def find(clusters, seq, groups, library_key, d_max, notes=None):
    """The runs of seq to fold, None when there is none.  clusters: the RepeatedGraph; groups: the occurrence groups of
    every fusion window (RepeatedGraph.windows), one class of columns each; library_key(op): the class of an op's
    library candidates; d_max: the segments a transfer may be issued ahead of its consumer.  notes: a list that
    receives why a run of equivalent blocks is not folded.

    A block structure is a period P and an interval of seq whose op at s has the role of the op at s + P.  Two of its
    blocks are equivalent when the ops at each position have the same library class and are members, at the same
    index, of windows of the same classes: a window class fixes its members' relative positions and the roles of what
    reads and writes its ports, so equal blocks have the same columns over their ops, the windows that reach into
    their neighbours included.  A run is folded when what a priced block needs stays within the built blocks: no
    window joins a priced op and an unbuilt one; a tensor written in a block the representative stands for is read
    within that block and its two neighbours, and one read there is written in the reader's block or a neighbour of
    it, or outside the run (a tensor every block reads: the blocks' binding maps it onto itself)."""
    g = clusters.g
    role = [clusters.roles[n][0] for n in seq]
    where = defaultdict(list)
    for s, r in enumerate(role):
        where[r].append(s)
    cover = defaultdict(list)
    for gid, group in enumerate(groups):
        for w, _ in group:
            for i, n in enumerate(w.ops):
                cover[n].append((gid, i))

    def signature(a, period):
        return tuple((library_key(n), tuple(sorted(cover.get(n, ())))) for n in seq[a:a + period])

    runs, a, S = [], 0, len(seq)
    while a < S:
        # the nearest later op of the same role whose distance repeats the whole block at a
        period = next((s - a for s in where[role[a]]
                       if s > a and 2 * (s - a) <= S - a and role[a:s] == role[s:2 * s - a]), None)
        if period is None:
            a += 1
            continue
        end = a + period                               # seq[a:end] repeats `period` later
        while end + period < S and role[end] == role[end + period]:
            end += 1
        starts = range(a, end + 1, period)             # the whole blocks of seq[a:end + period]
        blocks = [seq[s:s + period] for s in starts]
        same = [signature(s, period) for s in starts]
        first = 0
        for i in range(1, len(starts) + 1):
            if (i < len(starts) and same[i] == same[first]
                    and clusters.binding(blocks[i - 1], blocks[i]) is not None):
                continue
            if i - first >= MIN_RUN:
                runs.append(Run(starts[first], period, i - first))
            first = i
        a = starts[-1] + period
    folded = Fold(runs, seq)
    pos = folded.pos
    kept = []
    for run in folded.runs:
        alone = Fold((run,), seq)
        why = None
        if run.period <= d_max:
            why = f"its blocks of {run.period} segments are not longer than the issue window {d_max}"
        for group in groups if why is None else ():
            for w, _ in group:
                at = [pos[n] for n in w.ops]
                if any(alone.weight(s) for s in at) and not all(alone.built(s) for s in at):
                    why = f"window {w.ops} joins a priced op and an unbuilt one"
                    break
            if why is not None:
                break
        def stood(at):
            return at is not None and 2 <= at[1] <= run.count - 2
        for t in g.tensors if why is None else ():
            writers = [alone.place(pos[g.producer(v).name]) for v in value_sources(g, t) if g.producer(v) is not None]
            users = [alone.place(pos[n]) for n, _ in clusters.users.get(t, ())]
            if any(map(stood, writers)):
                far = None in writers + users or any(abs(a[1] - w[1]) > 1 for w in writers for a in writers + users)
            else:                                      # (written in a priced block or outside the run, or an input)
                far = any(stood(u) and w is not None and abs(u[1] - w[1]) > 1 for u in users for w in writers)
            if far:
                why = f"tensor {t} of a block the representative stands for is read or written beyond its neighbours"
                break
        if why is None:
            kept.append(run)
        elif notes is not None:
            notes.append(f"run of {run.count} blocks at segment {run.start} not folded: {why}")
    return Fold(kept, seq) if kept else None


class _Moved:
    """Names of the graph moved by whole segments of the order: an op by its position; a tensor through the ports of
    the op that writes it or of its first reader (RepeatedGraph.binding: a tensor every block reads moves onto
    itself); a class's value source and a tensor a derived resident's definition reads by their index."""

    def __init__(self, clusters, fold):
        self.clusters, self.g, self.seq, self.pos = clusters, clusters.g, fold.seq, fold.pos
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
        s = self.pos[n] + d
        return self.seq[s] if 0 <= s < len(self.seq) else None

    def ports(self, n, d):
        """the names of op n and its ports -> those of the op d segments on, None when the two do not bind"""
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
    Two objects of a run are the same when, moved onto the representative block, they have the same ops and tensors,
    segments and description.  An object of a block the representative stands for is one decision with the same object
    of the representative block, which must exist (its rows are the representative's); so is a need the representative
    block reads from the block before it, with the same need the next block reads from the representative."""

    def __init__(self, p):
        fold, g, S = p.fold, p.g, len(p.seq)
        moved = _Moved(p.repeated, fold)
        self.home = home = _homes(p)
        self.same = {family: {} for family in ("x", "need", "y", "prefetch", "use", "mat")}
        entries = []                                    # (family, member, home segment, key or None)

        def to_rep(s):
            """segments from home segment s to its place in the representative block, None outside every run"""
            at = fold.place(s) if s is not None else None
            return None if at is None else (1 - at[1]) * at[0].period

        def seg(s, d):
            return s if s < 0 else "end" if s == S - 1 else s + d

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
                tuple(moved.op(n, d) for n in _window(c)), c.seg + d, getattr(c, "provider", "lib"),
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
                     (moved.tensor(layout.tensor, d), str(layout), s + d, j, len(options)))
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

        def crossing(family, member, at):
            """a need (or a transfer of one) written in the first block of a run and read in its representative
            block: what the representative reads from the block before it is what every block it stands for reads"""
            where = fold.place(at)
            if family not in ("need", "y") or where is None or where[1] != 0:
                return False
            key = member if family == "need" else p.xfers[member].need_key()
            if key not in read_by_rep:
                read_by_rep[key] = any(fold.place(s) == (where[0], 1) for s in set(p.needs[key]["segs"]))
            return read_by_rep[key]

        def reaching(family, member, at):
            """a transfer or a prefetch of the first or the last block of a run that is placed in a block the
            representative stands for: that block's rows are the representative's, so what runs in it is what the
            block next to the representative places in the representative block"""
            if family not in ("y", "prefetch") or fold.role(at) is not None:
                return False
            place = p.xfers[member].place if family == "y" else p.prefetch[member[0]][0][member[1]].place
            return any(s >= 0 and fold.role(s) is not None for s in (place.seg, *place.issue))
        read_by_rep = {}
        lead = {}
        for (family, key), group in groups.items():
            lead[family, key] = rep = next((m for m, at in group if at_role(at, "rep")), None)
            for member, at in group:
                if rep is not None and member != rep and (at_role(at, "halo") or crossing(family, member, at)
                                                          or reaching(family, member, at)):
                    self.same[family][member] = rep
        for family, member, at, key in entries:
            if (at_role(at, "halo") or reaching(family, member, at)) and (key is None or lead[family, key] is None):
                raise Illegal(f"fold: {family} {member}, of or placed in a block the representative stands for, has "
                              f"no twin in the representative block")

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
        """[(run, segments moved)] of the blocks that the block of home segment s stands for"""
        r = fold.role(s)
        if r is None or r[1] != "rep":
            return []
        return [(r[0], (i - 1) * r[0].period) for i in range(2, r[0].count - 1)]

    def halo(s):
        r = fold.role(s)
        return r is not None and r[1] == "halo"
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
            raise Illegal(f"fold: candidate {_window(c)} does not bind {d} segments on")
        return CandidateOccurrence(c, names, c.seg + d).materialize()
    cands, service, at, pick = [], [], {}, {}          # the view's columns; real ops of a column -> its index
    warm = []                                           # (view index, built index, segments moved) of a warm column
    for n in seq:
        r = fold.role(pos[n])
        d = (fold.place(pos[n])[1] - 1) * r[0].period if r is not None and r[1] == "halo" else 0
        ci = sol["pick"].get(seq[pos[n] - d])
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
        r = fold.role(home(w))
        d = (fold.place(home(w))[1] - 1) * r[0].period if r is not None and r[1] == "halo" else 0
        j = sol["res"].get(moved.tensor(w, -d))
        if j is not None:
            res[w] = j

    def around(t):
        return ([g.producer(v).name for v in value_sources(g, t) if g.producer(v) is not None]
                + [n for n, _ in p.repeated.users.get(t, ())])
    xfers, chosen = [], {}
    for key, xi in sol["real"].items():
        if xi is None or halo(home(key[0])):
            continue                                   # (a block stood for: moved from the representative below)
        x = p.xfers[xi]
        x = x.materialize() if isinstance(x, TransferOccurrence) else x
        chosen[key] = len(xfers)
        xfers.append(x)
        for run, d in stood(home(key[0])):
            def seg(s, d=d, run=run):
                return s if s < 0 or s >= run.after else s + d
            t = moved.tensor(x.tensor, d)
            names = {}
            for n in around(x.tensor):                 # (the ports of the ops that write and read it: its companions)
                names.update(moved.ports(n, d) or {})
            names.update((lay.tensor, moved.tensor(lay.tensor, d)) for lay in (x.src, x.dst, *x.sources))
            names.update(zip(value_sources(g, x.tensor), value_sources(g, t) if t is not None else ()))
            if t is None or None in names.values():
                raise Illegal(f"fold: transfer {x.name} does not bind {d} segments on")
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
        if halo(home(layout.tensor)):
            continue
        frag = p.prefetch[layout, s][0][j]
        prefetch[layout, s] = ((frag,), [])
        fetched.append(((layout, s), 0))
        for _, d in stood(home(layout.tensor)):
            t = moved.tensor(layout.tensor, d)
            if t is None:
                raise Illegal(f"fold: prefetch of {layout.tensor} does not bind {d} segments on")
            key = replace(layout, tensor=t), s + d
            prefetch[key] = ((_moved_frag(frag, {layout.tensor: t}, lambda q, d=d: q if q < 0 else q + d),), [])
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
