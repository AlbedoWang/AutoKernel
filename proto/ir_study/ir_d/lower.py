"""Lowering an IR-D program to the common plan (common/plan.py) through common/builders.Builder (NOTES.md section 2).

Execution order: the computed ops (G') in topological order; a loop runs where its first member stands.
- An op outside a loop: every input fetched for all devices in one collective step (Builder.fetch: direct moves of
  values, or a reduction of partials), then one block per device.
- A loop: inputs from outside whose need does not change with the phase are fetched before it; a phase-dependent
  one is hoisted (the union over the phases fetched before), streamed (fetched at each phase) or rotated (phase 0
  fetched, then forwarded each phase from the device that held it).  Phase by phase, every member computes its block
  on every device (fully masked blocks skipped), fetching what it lacks.  Partials over a contract axis bound to a
  phase are folded on the device each phase.  Partials over mesh factors: `after` (reduced by the consumer after the
  loop), `drain` (each phase's pieces moved to the devices the consumer's type needs them on and folded there),
  `chain` (passed to the device that computes the same output block next, folded there).
Kernel labels: ops sharing a label in one phase share a launch; a carried label one launch over every phase.
A fence before an op: it and everything after start once every earlier task has ended (Builder.barrier).
"""
from __future__ import annotations

import itertools
import math

from proto.ir_study.common.builders import (Builder, coverage, covers, intersect, ivs, make_box, masked, merge_ivs,
                                            project)
from proto.ir_study.ir_d.ir import (Coords, VIAS_IN, VIAS_OUT, intervals, loop_errors, normalize, phase_points,
                                    region, type_errors)


class LoweringError(ValueError):
    pass


def computed(case, choice):
    """the ops G' (case.choice overridden by `choice`; a class may take its resident parameter, which no op computes)
    computes for the case outputs, in case order"""
    pick, need, seen, keep = {**case.choice, **choice}, list(case.outputs), set(), set()
    while need:
        t = need.pop()
        if t in seen or pick.get(t) not in case.ops:
            continue
        seen.add(t)
        keep.add(pick[t])
        need.extend(case.g.op_by_name(pick[t]).inputs)
    return [o for o in case.ops if o in keep]


def hull(g, boxes):
    axes = {a for b in boxes for a, _ in b.ranges}
    return make_box(g, {a: merge_ivs(iv for b in boxes for iv in ivs(g, b, a)) for a in axes})


def lower(case, prog):
    return _Lower(case, prog).run()


class _Lower:
    def __init__(self, case, prog):
        self.case, self.g, self.prog = case, case.g, prog
        self.mesh = tuple(tuple(d) for d in prog.mesh)
        choice = {c: n for c, n in case.choice.items() if len(case.alternatives.get(c, ())) > 1}
        self.b = Builder(case, self.mesh, prog.name, {**choice, **prog.choice})
        self.coords = Coords(self.mesh)
        self.resident = {c: w for w, c in self.b.resident.items()}     # class -> its chosen resident parameter
        self.ops = computed(case, prog.choice)
        self.types = {o: normalize(self.mesh, prog.types.get(o, {})) for o in self.ops}
        self.loop_of = {o: lp for lp in prog.loops for o in lp.members}
        self.kids = {}
        bad = loop_errors(self.g, self.ops, prog.loops)
        bad += [f"{o} typed or looped but not computed under G'" for o in (*prog.types, *self.loop_of)
                if o not in self.ops]
        for o in self.ops:
            lp = self.loop_of.get(o)
            bad += type_errors(self.g, self.mesh, o, self.types[o], lp.phases if lp else ())
        bad += [f"via {k}: {v}" for k, v in prog.via.items() if v not in (VIAS_IN if isinstance(k, tuple) else VIAS_OUT)]
        if bad:
            raise LoweringError("; ".join(bad))

    @property
    def devices(self):
        return self.b.devices

    def region(self, o, d, phase):
        return region(self.g, o, self.types[o], self.coords, d, phase)

    def nearest(self, dst):
        c = self.coords.mesh.coords(dst)
        return sorted((d for d in self.devices if d != dst),
                      key=lambda d: (sum(x != y for x, y in zip(c, self.coords.mesh.coords(d))), d))

    def kernel(self, o, d, k):
        lab = self.prog.kernels.get(o)
        if lab is None:
            return None
        key = (lab, d) if lab in self.prog.carried else (lab, d, k)
        if key not in self.kids:
            self.kids[key] = self.b.kernel(d)
        return self.kids[key]

    # ---- program
    def run(self):
        self.place_params()
        done = set()
        for o in self.ops:
            if o in done:
                continue
            lp = self.loop_of.get(o)
            if self.prog.fences & set(lp.members if lp else (o,)):
                self.b.barrier()
            if lp:
                self.run_loop(lp)
                done |= set(lp.members)
            else:
                self.run_op(o)
                done.add(o)
        _, outs = self.case.io(self.mesh)
        for t, places in outs.items():
            self.fetch(t, dict(places))
        return self.b.plan

    def place_params(self):
        """every parameter starts in its resident type, by default where its first reader needs it; a class G' takes
        as its resident parameter is placed under the parameter's name (the Builder holds it as the class)"""
        g, b = self.g, self.b
        for o in self.ops:
            op = g.op_by_name(o)
            lp = self.loop_of.get(o)
            pts = phase_points(lp) if lp else [{}]
            for t in dict.fromkeys(op.inputs):
                w = self.resident.get(t, t)
                if w not in self.case.params or w in b.plan.inputs:
                    continue
                typ = normalize(self.mesh, self.prog.resident[w]) if w in self.prog.resident else None
                for d in self.devices:
                    if typ is not None:
                        box = make_box(g, {a: intervals(s, g.axes[a].size, self.coords, d, {}) for a, s in typ.items()})
                    else:
                        box = hull(g, [project(g, op, self.region(o, d, ph), t) for ph in pts])
                    b.place(w, d, box)

    def run_op(self, o):
        g, b = self.g, self.b
        op = g.op_by_name(o)
        boxes = {d: self.region(o, d, {}) for d in self.devices}
        for t in dict.fromkeys(op.inputs):
            self.fetch(t, {d: project(g, op, boxes[d], t) for d in self.devices})
        for d in self.devices:
            self.settle(o, d, boxes[d], b.compute(d, o, boxes[d], kernel=self.kernel(o, d, None)))

    def settle(self, o, d, region, step):
        """an output whose contract axes no factor splits is complete on its device alone; when the region cut its
        keys to the mask's prefix it is a partial: folded into values in the compute's own step"""
        g, b = self.g, self.b
        op = g.op_by_name(o)
        split = {a for a, s in self.types[o].items() if s.factors}
        for out, cls in b.written(o):
            box = project(g, op, region, out)
            if not set(op.out_contract(out)) & split and coverage(g, op, out, region) is not None \
                    and b.complete(d, cls, box, step, same_step=True):
                b.merge(d, cls, box, step, same_step=True)

    # ---- moves
    def fetch(self, t, need):
        """Builder.fetch (one collective step: a gather of values, else a reduction of partials), except that partials
        whose pieces do not each hold a device's whole need are reduced over atoms (reduce_atoms)"""
        g, b = self.g, self.b
        lack = {d: box for d, box in need.items() if b.present(d, t, box) is None}
        if not lack:
            return
        values = [p.box for d in self.devices for p in b.held[(d, t)] if p.cov is None and p.origin]
        if all(covers(g, values + [p.box for p in b.held[(d, t)] if p.cov is None], box) for d, box in lack.items()):
            b.fetch(t, need)
            return
        parts = {d: self.open_partials(t, box) for d, box in lack.items()}
        if all(covers(g, [p.box], lack[d]) for d, ps in parts.items() for _, p in ps) and \
                all(len({p.cov for _, p in ps}) == len(ps) for ps in parts.values()):
            b.fetch(t, need)
        else:
            self.reduce_atoms(t, lack)

    def open_partials(self, t, box):
        """(device, piece): the unfolded partial pieces of t created on any device that intersect box"""
        g, b = self.g, self.b
        return [(d, p) for d in self.devices for p in b.held[(d, t)] if p.cov is not None and p.origin
                and intersect(g, p.box, box) is not None and not any(intersect(g, f, box) for f in p.folded)]

    def atoms(self, box, boxes):
        """box cut into boxes that each of `boxes` holds whole or misses (cells of all their bounds, those held by the
        same boxes merged when they form a product)"""
        g = self.g
        axes = sorted({a for x in (box, *boxes) for a, _ in x.ranges})
        cells = []
        for a in axes:
            cut = sorted({v for x in (box, *boxes) for iv in ivs(g, x, a) for v in iv})
            cells.append([(lo, hi) for lo, hi in zip(cut, cut[1:]) if any(l <= lo and hi <= h for l, h in ivs(g, box, a))])
        groups = {}
        for cell in itertools.product(*cells):
            held = frozenset(i for i, x in enumerate(boxes)
                             if all(any(l <= lo and hi <= h for l, h in ivs(g, x, a)) for a, (lo, hi) in zip(axes, cell)))
            groups.setdefault(held, []).append(cell)
        out = []
        for group in groups.values():
            proj = [sorted({c[i] for c in group}) for i in range(len(axes))]
            if len(group) == math.prod(len(p) for p in proj):
                out.append(make_box(g, dict(zip(axes, proj))))
            else:
                out += [make_box(g, {a: [iv] for a, iv in zip(axes, c)}) for c in group]
        return out

    def reduce_atoms(self, t, lack):
        """every device's need cut into atoms; each atom's partial pieces (one replica per coverage) moved to the
        device in one step and folded"""
        b = self.b
        plan = {}
        for d, box in lack.items():
            parts = self.open_partials(t, box)
            near = {x: i for i, x in enumerate([d] + self.nearest(d))}
            plan[d] = []
            for a in self.atoms(box, [p.box for _, p in parts]):
                one = {}                    # one replica per coverage: replicated producers hold identical partials
                for s, p in sorted(parts, key=lambda sp: near[sp[0]]):
                    if intersect(self.g, p.box, a) is not None:
                        one.setdefault(p.cov, (s, p))
                plan[d].append((a, list(one.values())))
        for d, items in plan.items():                   # atoms that values cover
            for a in [a for a, ps in items if not ps]:
                b.gather(t, {d: a})
            plan[d] = [(a, ps) for a, ps in items if ps]
        step = max([b.floor] + [p.ready for items in plan.values() for _, ps in items for _, p in ps]
                   + [b.last.get((t, d), -1) + 1 for d in plan])
        for d, items in plan.items():
            for a, ps in items:
                for s, p in ps:
                    if s != d:
                        b.move(t, a, s, d, step, cov=p.cov)
        for d, items in plan.items():
            for a, _ in items:
                b.merge(d, t, a, step + 1)

    # ---- loops
    def run_loop(self, lp):
        g, b = self.g, self.b
        pts = phase_points(lp)
        made = {self.case.class_of[t] for m in lp.members for t in g.op_by_name(m).outputs}
        rotating = []
        for o in lp.members:
            op = g.op_by_name(o)
            for t in dict.fromkeys(op.inputs):
                if t in made:
                    continue
                need = {(d, k): project(g, op, self.region(o, d, ph), t) for d in self.devices
                        for k, ph in enumerate(pts)}
                first = {d: need[(d, 0)] for d in self.devices}
                if all(need[(d, k)] == first[d] for d, k in need):
                    self.fetch(t, first)
                    continue
                how = self.prog.via.get((t, o)) or ("rotate" if self.forwardable(need, len(pts)) else "stream")
                if how == "hoist":
                    self.fetch(t, {d: hull(g, [need[(d, k)] for k in range(len(pts))]) for d in self.devices})
                elif how == "rotate":
                    if not self.forwardable(need, len(pts)):
                        raise LoweringError(f"{t} -> {o}: no device holds a phase's block at the phase before")
                    self.fetch(t, first)
                    rotating.append((o, t, need))
        clock, floor = {}, b.floor                   # member -> the step its previous phase ran at
        for k, ph in enumerate(pts):
            for o in lp.members:
                op = g.op_by_name(o)
                regs, steps = {}, {}
                b.floor = max(floor, clock.get(o, floor))    # what a phase fetches moves at most one phase ahead
                for d in self.devices:
                    regs[d] = self.region(o, d, ph)
                    if o in clock:                   # a device that skipped a masked phase does not run ahead
                        b.last[(o, d)] = max(b.last.get((o, d), -1), clock[o])
                    if not masked(g, op, regs[d]):
                        for t in dict.fromkeys(op.inputs):
                            self.fetch(t, {d: project(g, op, regs[d], t)})
                        steps[d] = b.compute(d, o, regs[d], kernel=self.kernel(o, d, k), fetch=False)
                        self.settle(o, d, regs[d], steps[d])
                clock[o] = max(steps.values(), default=clock.get(o, floor - 1) + 1)
                self.partials(lp, o, k, pts, regs, steps)
                if k + 1 < len(pts):
                    for o2, t, need in rotating:
                        if o2 == o:
                            self.forward(t, need, k, steps)
        b.floor = floor

    def forwardable(self, need, n):
        """every phase's block of every device was held by some device at the phase before"""
        return all(need[(d, k)] == need[(d, k - 1)] or any(need[(x, k - 1)] == need[(d, k)] for x in self.devices)
                   for d in self.devices for k in range(1, n))

    def forward(self, t, need, k, steps):
        """move to every device the block it needs at phase k+1 from the nearest device that needed it at phase k"""
        b = self.b
        ref = max(steps.values(), default=0)
        for dst in self.devices:
            box = need[(dst, k + 1)]
            if b.present(dst, t, box) is not None:
                continue
            src = next(d for d in self.nearest(dst) if need[(d, k)] == box)
            b.move(t, box, src, dst, max(steps.get(src, ref), b.present(src, t, box)))

    def fold(self, d, cls, box, step, kernel=None):
        """merge d's partials of cls over box when there are several or they are complete; -> merged"""
        if len(self.b.partials(d, cls, box, step)) > 1 or self.b.complete(d, cls, box, step):
            self.b.merge(d, cls, box, step, kernel=kernel)
            return True
        return False

    def partials(self, lp, o, k, pts, regs, steps):
        g, b = self.g, self.b
        op, typ = g.op_by_name(o), self.types[o]
        phases = {n for n, _ in lp.phases}
        timed = {a for a, s in typ.items() if any(f.on in phases for f in s.factors)}
        spatial = {a for a, s in typ.items() if any(f.on in self.coords.mf for f in s.factors)}
        outs = [(out, cls) for out, cls in b.written(o) if set(op.out_contract(out)) & (timed | spatial)]
        for out, cls in outs:
            if set(op.out_contract(out)) & timed:
                for d, s in steps.items():
                    self.fold(d, cls, project(g, op, regs[d], out), s + 1, self.kernel(o, d, k))
        spread = [(out, cls) for out, cls in outs if not set(op.out_contract(out)) & timed]
        how = {self.prog.via.get(cls, "after") for _, cls in spread}
        if len(how) > 1:
            raise LoweringError(f"{o}: its partial outputs are realized differently: {how}")
        if how == {"drain"}:
            self.drain(o, spread, regs, steps)
        elif how == {"chain"}:
            for d, s in steps.items():
                self.chain(o, spread, d, k, pts, regs[d], s)

    def consumer_need(self, o, cls):
        """device -> the box of cls the first computed reader of cls needs (over all its phases), else the contract"""
        g = self.g
        for c in self.ops[self.ops.index(o) + 1:]:
            op = g.op_by_name(c)
            if cls in op.inputs:
                lp = self.loop_of.get(c)
                pts = phase_points(lp) if lp else [{}]
                return {d: hull(g, [project(g, op, self.region(c, d, ph), cls) for ph in pts]) for d in self.devices}
        _, outs = self.case.io(self.mesh)
        return dict(outs[cls]) if cls in outs else None

    def drain(self, o, spread, regs, steps):
        """this phase's partial pieces moved to the devices the consumer needs them on, folded there"""
        g, b = self.g, self.b
        op = g.op_by_name(o)
        owners = next((n for _, cls in spread if (n := self.consumer_need(o, cls)) is not None), None)
        if owners is None:
            raise LoweringError(f"drain {o}: no output read")
        arrive = {}
        for d, s in steps.items():
            for dst, nd in owners.items():
                cut = intersect(g, regs[d], nd)
                if cut is None:
                    continue
                for out, cls in spread:
                    box = project(g, op, cut, out)
                    if dst != d:
                        b.move(cls, box, d, dst, s + 1, cov=coverage(g, op, out, regs[d]))
                    key = (dst, cls, box)
                    arrive[key] = max(arrive.get(key, 0), s + 2)
        for (dst, cls, box), step in arrive.items():
            self.fold(dst, cls, box, step)

    def chain(self, o, spread, d, k, pts, reg, s):
        """fold d's piece when it can; while incomplete, pass it to the next device computing the same output block"""
        g, b = self.g, self.b
        op = g.op_by_name(o)
        for out, cls in spread:
            box = project(g, op, reg, out)
            send = s + 2 if self.fold(d, cls, box, s + 1) else s + 1
            if not b.partials(d, cls, box, send):
                continue
            nxt = next(((k2, d2) for k2 in range(k + 1, len(pts)) for d2 in [d] + self.nearest(d)
                        if not masked(g, op, r2 := self.region(o, d2, pts[k2])) and project(g, op, r2, out) == box),
                       None)
            if nxt is not None and nxt[1] != d:
                b.move(cls, box, d, nxt[1], send, cov=b.partials(d, cls, box, send)[0].cov)
