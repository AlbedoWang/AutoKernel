"""IR-B program -> common.plan.Plan.  Theta gives every block's devices, time and launch; everything else is derived:

order   instances run in the order of their statement-schedule key (beta_0, t_1 shared, beta_1, t_1, t_2): Program.nest
        groups share t_1.  A time group = one op's instances with one key.  Per device the groups run one after the
        other (step > the device's previous group); a step is the earliest its inputs allow (ASAP compaction of the
        schedule).  Legality = every dependence goes forward in the key order (dependences()).
data    a group's inputs are fetched during the device's previous group (double buffering): forwarded from the device
        that read the same block in the op's previous time group (the image of the reuse direction under Theta: a
        rotation), else moved directly from the devices that created it (builders.Builder.fetch: all-gather /
        all-to-all / permutation, or a reduction of partials).  OpMap.comm hoists an input to an outer time level.  A
        fully masked causal block computes nothing but still passes its rotating inputs on (the systolic chain).
merges  a split contraction leaves partial pieces; they fold by the op's merge algebra (online softmax, sum) either at
        the devices that read the values ("owner": reduce-scatter, all-reduce as RS + AG, passing back to the query
        owner) or along the time order of the contributions ("carry": accumulate in place, or pass to the next
        contributor).  Pieces that only ever meet pieces of the same device fold as they appear; pieces sent from other
        devices fold when a reader needs the values (devices run ASAP, so a later group may deliver an earlier step).
params  a parameter -- or the resident parameter G' takes for a class (a derived resident, e.g. a precomputed weight
        product) -- starts where its readers need it, or block-sharded along one axis over all devices (then gathered).
"""
from __future__ import annotations

from collections import defaultdict

from proto.ir_study.common.builders import (Builder, block, coverage, covers, intersect, ivs, make_box, project,
                                            union_box)
from proto.ir_study.common.cases import leaves
from proto.ir_study.ir_b.ir import TIME, instances, mesh_problems, rotating


class Illegal(ValueError):
    pass


def computed(case, choice):
    """the ops G' computes for the case outputs, in topological order"""
    need, keep, ops = list(case.outputs), set(), set(case.ops)
    while need:
        n = choice.get(need.pop())
        if n in ops and n not in keep:
            keep.add(n)
            need.extend(case.g.op_by_name(n).inputs)
    return [n for n in case.ops if n in keep]


def lower(case, prog):
    return _Lower(case, prog).run()


def _union(g, boxes):
    """distinct boxes, joined into one when they differ along one axis"""
    boxes = list(dict.fromkeys(boxes))
    u = union_box(g, boxes) if len(boxes) > 1 else None
    return [u] if u is not None else boxes


def _slices(g, t, x, k):
    """x cut into k even slices along the first leaf axis of t that allows it, else [x]"""
    for a in leaves(g, t):
        (lo, hi), *rest = ivs(g, x, a)
        if k > 1 and not rest and (hi - lo) % k == 0:
            w = (hi - lo) // k
            return [make_box(g, {**dict(x.ranges), a: ((lo + i * w, lo + (i + 1) * w),)}) for i in range(k)]
    return [x]


class _Lower:
    def __init__(self, case, prog):
        self.case, self.g, self.prog = case, case.g, prog
        g = self.g
        self.choice = {**case.choice, **prog.choice}
        self.order = computed(case, self.choice)
        if set(self.order) != set(prog.ops):
            raise Illegal(f"program ops differ from G': {sorted(set(self.order) ^ set(prog.ops))}")
        for op, m in prog.ops.items():
            bad = mesh_problems(g, op, m, prog.mesh)
            if bad:
                raise Illegal(f"{op}: {bad}")
        pos = {op: i for i, op in enumerate(self.order)}
        member = {}
        for grp in prog.nest:
            grp = sorted(grp, key=pos.get)
            if [pos[o] for o in grp] != list(range(pos[grp[0]], pos[grp[0]] + len(grp))):
                raise Illegal(f"nest {grp}: not contiguous in topological order")
            sizes = {next((d.size for _, d in prog.ops[o].digits() if d.to == (TIME, 1)), None) for o in grp}
            if len(sizes) != 1 or None in sizes:
                raise Illegal(f"nest {grp}: members need level-1 loops of one size, got {sizes}")
            member.update((o, (pos[grp[0]], j)) for j, o in enumerate(grp))
        self.inst = {}
        for op in self.order:
            b0, j = member.get(op, (pos[op], None))
            rows = []
            for it in instances(g, op, prog.ops[op], prog.mesh):
                t1, t2 = it.time
                rows.append(((b0, t1, j, 0, t2) if j is not None else (b0, 0, 0, t1, t2), it))
            self.inst[op] = rows
        self.b = Builder(case, prog.mesh, prog.name, prog.choice)
        self.needs = defaultdict(list)                  # class -> [(dev, box)] its readers need as values
        for op in self.order:
            o = g.op_by_name(op)
            for _, it in self.inst[op]:
                for t in dict.fromkeys(o.inputs) if not it.masked else ():
                    self.needs[t] += [(d, project(g, o, it.region, t)) for d in it.devs]
        _, contract = case.io(prog.mesh)
        for t, places in contract.items():
            self.needs[t] += places
        self.last = defaultdict(lambda: -1)             # device -> step of its last time group
        self.reads = defaultdict(list)                  # (op, input) -> [(group, dev, box)]
        self.hoisted = set()
        self.pending = defaultdict(list)                # (dev, class) -> boxes where partial pieces fold

    # ------------------------------------------------------------------------------------------- legality
    def dependences(self):
        """violations of: every block's producer blocks run earlier in the key order"""
        g, out = self.g, []
        made = defaultdict(list)
        for op in self.order:
            o = g.op_by_name(op)
            for key, it in self.inst[op]:
                for t, cls in self.b.written(op) if not it.masked else ():
                    made[cls].append((key, project(g, o, it.region, t)))
        for op in self.order:
            o = g.op_by_name(op)
            for key, it in self.inst[op]:
                for t in self.reads_of(op, it):
                    need = project(g, o, it.region, t)
                    late = [k for k, box in made.get(t, ()) if k >= key and intersect(g, box, need) is not None]
                    if late:
                        out.append(f"{op} at {key} reads {t}{need} produced at {late[0]}")
        return out

    def chains(self, op):
        """per output block (region without contraction axes): its contributions [(key, devs)] in key order"""
        o = self.g.op_by_name(op)
        ch = defaultdict(list)
        for key, it in self.inst[op]:
            if it.masked:
                continue
            y = make_box(self.g, {a: iv for a, iv in it.region.ranges if a not in o.contract_axes})
            ch[y].append((key, it.devs))
        for y, rows in ch.items():
            rows.sort()
            for (k1, d1), (k2, d2) in zip(rows, rows[1:]):
                if k1 == k2 and d1 != d2:
                    raise Illegal(f"{op}: carry needs one contributor per time, {y} at {k1} on {d1} and {d2}")
        return ch

    def reads_of(self, op, it):
        """the inputs an instance fetches: all of them, or only the rotating ones when masked (pass-through)"""
        ts = dict.fromkeys(self.g.op_by_name(op).inputs)
        return [t for t in ts if not it.masked or rotating(self.g, op, self.prog.ops[op], t)]

    # ------------------------------------------------------------------------------------------- run
    def run(self):
        bad = self.dependences()
        if bad:
            raise Illegal(f"dependences against the schedule: {bad[:3]}")
        b, prog = self.b, self.prog
        self.place_params()
        self.chain = {op: self.chains(op) for op, m in prog.ops.items() if m.merge == "carry"}
        self.remote = {(c, cls) for op in self.order if prog.ops[op].merge == "owner" for _, it in self.inst[op]
                       if not it.masked for cls, y in self.partial_outputs(op, it.region)
                       for c, _, far in self.sends(cls, it.devs[0], y, it.devs) if far}
        runs = defaultdict(list)
        for op in self.order:
            for key, it in self.inst[op]:
                runs[(key, op)].append(it)
        for gi, (key, op) in enumerate(sorted(runs)):
            its = runs[(key, op)]
            self.group(gi, op, key, its)
        for t, places in self.case.io(prog.mesh)[1].items():
            self.flush(t)
            b.fetch(t, dict(places))
        return b.plan

    def place_params(self):
        """every parameter read, and every resident parameter G' takes for a class read (placed by the parameter's
        name, held as the class): where its readers need it, or block-sharded along Program.params' axis"""
        g, b, W = self.g, self.b, self.b.mesh.world
        for t in dict.fromkeys(t for op in self.order for t in g.op_by_name(op).inputs):
            w = t if t in self.case.params else self.choice.get(t)
            if w not in self.case.params:
                continue
            axis = self.prog.params.get(w)
            if axis is not None:
                for r in range(W):
                    b.place(w, r, make_box(g, {axis: block(r, W, g.axes[axis].size)}))
                continue
            per = defaultdict(list)
            for d, box in self.needs[t]:
                per[d].append(box)
            for d in sorted(per):
                for box in _union(g, per[d]):
                    b.place(w, d, box)

    def group(self, gi, op, key, its):
        g, b, m = self.g, self.b, self.prog.ops[op]
        o = g.op_by_name(op)
        on = defaultdict(list)
        for it in its:
            for d in it.devs if not it.masked else ():
                on[d].append((it.region, it.devs))
        self.fetch(gi, op, its)
        label = m.kernel or op
        kept = tuple(t for lv, t in zip((1, 2), its[0].time) if lv not in m.carry)
        kid = f"{label}@{key[0]}:{kept}"
        created = []
        for d, regions in sorted(on.items()):
            step = self.last[d] + 1
            for r, _ in regions:
                for t in dict.fromkeys(o.inputs):
                    ready = b.present(d, t, project(g, o, r, t))
                    if ready is None:
                        raise Illegal(f"{op} at {key} on {d}: {t} not present")
                    step = max(step, ready)
            for r, devs in regions:
                b.compute(d, op, r, at=step, kernel=kid, fetch=False)
                created += [(d, cls, b.held[(d, cls)][-1], devs) for _, cls in b.written(op)]
            self.last[d] = step
        self.settle(op, key, [x for x in created if x[2].cov is not None], kid)

    def fetch(self, gi, op, its):
        g, b, m = self.g, self.b, self.prog.ops[op]
        o = g.op_by_name(op)
        L, comm = m.levels(), dict(m.comm)
        for t in dict.fromkeys(o.inputs):
            self.flush(t)
            lv, scope = comm.get(t, L), its
            if lv < L:
                prefix = its[0].time[:lv]
                if (op, t, prefix) in self.hoisted:
                    continue
                self.hoisted.add((op, t, prefix))
                scope = [it for _, it in self.inst[op] if it.time[:lv] == prefix]
            span = defaultdict(list)
            for it in scope:
                for d in it.devs if t in self.reads_of(op, it) else ():
                    span[d].append(it.region)
            need = {d: _union(g, [project(g, o, r, t) for r in rs]) for d, rs in span.items()}
            rounds = defaultdict(dict)
            for d, boxes in need.items():
                for i, box in enumerate(boxes):
                    if b.present(d, t, box) is not None:
                        continue
                    src = self.forward_source(op, t, d, box) if lv == L else None
                    if src is not None:
                        step = max(b.floor, self.last[d], b.present(src, t, box), b.last.get((t, d), -1) + 1)
                        b.move(t, box, src, d, step)
                    else:
                        rounds[i][d] = box
            for direct in rounds.values():
                floor = b.floor
                b.floor = max([floor] + [self.last[d] for d in direct])
                b.fetch(t, direct)
                b.floor = floor
            for d, boxes in need.items():
                self.reads[(op, t)] += [(gi, d, box) for box in boxes]

    def forward_source(self, op, t, d, box):
        """the device that read t[box] in the op's latest earlier time group and still holds it (reuse chain)"""
        for _, src, have in reversed(self.reads[(op, t)]):
            if src != d and covers(self.g, [have], box) and self.b.present(src, t, box) is not None:
                return src
        return None

    # ------------------------------------------------------------------------------------------- partials
    def unfolded(self, d, cls, box):
        g = self.g
        return [p for p in self.b.held[(d, cls)] if p.cov is not None and covers(g, [p.box], box)
                and not any(intersect(g, f, box) for f in p.folded)]

    def fold(self, d, cls, box, kernel=None):
        """merge the partial pieces of cls over box on d when two or more, or when they are complete; -> complete"""
        b = self.b
        ps = self.unfolded(d, cls, box)
        if not ps:
            return False
        step = max(p.ready for p in ps)
        done = b.complete(d, cls, box, step)
        if len(ps) > 1 or done:
            b.merge(d, cls, box, step, kernel=kernel)
        return done

    def settle(self, op, key, created, kid):
        g, b, m = self.g, self.b, self.prog.ops[op]
        carried = kid if m.carry else None
        if m.merge == "carry":
            o = g.op_by_name(op)
            for d, cls in dict.fromkeys((d, cls) for d, cls, _, _ in created):
                for y in dict.fromkeys(p.box for dd, c, p, _ in created if (dd, c) == (d, cls)):
                    if self.fold(d, cls, y, carried):
                        continue
                    nxt = self.next_contributor(op, o, d, y, key)
                    if nxt is None or nxt == d:
                        continue
                    p, = self.unfolded(d, cls, y)
                    b.move(cls, y, d, nxt, max(p.ready, b.last.get((cls, nxt), -1) + 1), cov=p.cov)
                    p.folded.append(y)
            return
        for d, cls, p, devs in created:
            sites = self.sends(cls, d, p.box, devs)
            local = [x for c, x, _ in sites if c == d]
            for c, x, far in sites:
                if far:
                    b.move(cls, x, d, c, p.ready, cov=p.cov)
                    if not any(intersect(g, x, z) for z in local):      # sent away, not also folded here
                        p.folded.append(x)
                if x not in self.pending[(c, cls)]:
                    self.pending[(c, cls)].append(x)
        for (c, cls), boxes in self.pending.items():
            if (c, cls) in self.remote:
                continue                    # pieces from other devices: folded when read (flush)
            for x in list(boxes):
                if self.fold(c, cls, x, carried if c in {d for d, *_ in created} else None):
                    boxes.remove(x)

    def flush(self, cls):
        """fold every pending partial of cls (all its contributions to what a reader needs are emitted by now)"""
        for (c, t), boxes in self.pending.items():
            if t == cls:
                for x in boxes:
                    self.fold(c, t, x)
                boxes.clear()

    def partial_outputs(self, op, region):
        """(class, box) of the outputs a block over region leaves partial"""
        g = self.g
        o = g.op_by_name(op)
        return [(cls, project(g, o, region, t)) for t, cls in self.b.written(op)
                if coverage(g, o, t, region) is not None]

    def sites(self, cls, d, y):
        """owner merge sites of a partial piece over y made on d: each part of y its readers need goes to its reader;
        a part several devices read is cut into even slices, one per reader (reduce-scatter; the other readers then
        gather the values: the all-reduce as RS + AG)"""
        g = self.g
        per = defaultdict(set)
        for c, x in self.needs.get(cls, ()):
            cut = intersect(g, x, y)
            if cut is not None:
                per[c].add(cut)
        if not per:
            return [(d, y)]
        by_box = defaultdict(list)
        for c, boxes in sorted(per.items()):
            for x in boxes:
                if not any(z != x and covers(g, [z], x) for z in boxes):
                    by_box[x].append(c)
        return [site for x, cs in by_box.items() for site in zip(cs, _slices(g, cls, x, len(cs)))]

    def sends(self, cls, d, y, devs):
        """(site, box, moved) for the partial piece over y a replica d (of devs) made: a site that is a replica folds
        its own copy, the first replica sends to the others"""
        out = []
        for c, x in self.sites(cls, d, y):
            if c == d:
                out.append((c, x, False))
            elif c not in devs and d == devs[0]:
                out.append((c, x, True))
        return out

    def next_contributor(self, op, o, d, y, key):
        """the device of the next contribution (in key order) to the output block holding y, or None"""
        g = self.g
        for yy, rows in self.chain[op].items():
            if any(intersect(g, project(g, o, yy, t), y) is not None for t, _ in self.b.written(op)):
                for k, devs in rows:
                    if k > key:
                        return devs[0]
        return None
