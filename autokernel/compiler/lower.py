"""Lower a Block IR program to a task graph (TaskGraph).

Every family is instantiated (ir.instantiate), then emitted through common.builders.Builder family by family in
topological order, slot by slot; the families of one fused group ("group:<name>" kernels) together, slot by slot, every
member task of a (device, slot) placed after the last external input of the group's slot is present.  The
communication tasks of every edge are derived, never written:
  route of a consumer input  stream  per slot, the computed tasks' needs fetched in one collective step from the
                                     devices that created the values (gather)
                             hoist   before the first slot, the union of every slot's block need
                             relay   fetched when the shifted time digit it follows is at its first step; at every
                                     other step each device forwards the block it used one step earlier to its
                                     successor (ir.successor), once it holds it and its task of that step has started
                                     (double buffering)
  merge of a partial output  consumer  a value block with one contribution (complete under the mask) is folded where
                                       it is computed; otherwise after each slot every partial piece is moved, per box
                                       of it some consumer fetches directly, to the first device needing that box and
                                       folded there once two pieces or a mask-complete one are held (lower.sweep);
                                       other devices needing the box fetch the values
                             replicated  fold equal, fully demanded plain sums at every contributor in one round;
                                       otherwise keep the consumer route
                             chain     each device folds its own contributions to a value block as they come and,
                                       after its last one, passes the folded partial to the next contributing device
                                       (order of last contribution, rank on ties), which folds it in; the last holds
                                       the values
Replicas (devices differing only on dims the family has no digit on) compute the same blocks and never exchange
partials.  Steps are not written: Builder runs every task at the earliest step its inputs allow (dataflow), so
pipelines across families follow from the dependences.  Weights start where the program says, else where their
readers fetch them directly; a weight's gradient (Case.paired) ends where its weight starts.  A training step's
backward (ops of phase bwd) starts after its forward: its families are emitted after every forward family, behind a
barrier (the gradient of the layer's output, a case input, is otherwise there from the start).
"""
from __future__ import annotations

import math
from collections import defaultdict

from autokernel.compiler.frontend import Region
from autokernel.compiler.ir.block import (
    TIME, BlockProgram, blocks, check_family, instantiate, relay_digit, successor, timed, values,
)
from autokernel.compiler.ir.geometry import Builder, _axes, coverage, covers, intersect, ivs, make_box, merge_ivs, project
from autokernel.compiler.ir.tasks import TaskGraph
from autokernel.compiler.topology import remote
from autokernel.mesh.ir import Illegal, Mesh, merge_label_of


def computed(case, choice):
    """the ops G' (`choice`: class -> op or resident) computes for the case outputs, in case order"""
    need, seen, keep = list(case.outputs), set(), set()
    while need:
        t = need.pop()
        if t in seen or t not in choice:
            continue
        seen.add(t)
        if choice[t] in case.ops:
            keep.add(choice[t])
            need.extend(case.g.op_by_name(choice[t]).inputs)
    return [o for o in case.ops if o in keep]


def hull(g, boxes):
    """the smallest Box holding every box (per axis the union of their intervals), or None"""
    boxes = [x for x in boxes if x is not None]
    if not boxes:
        return None
    axes = {a for x in boxes for a, _ in x.ranges}
    return make_box(g, {a: merge_ivs(iv for x in boxes for iv in ivs(g, x, a)) for a in axes})


class _Lowering:
    def __init__(self, case, mesh, prog, name):
        self.case, self.g, self.prog = case, case.g, prog
        self.mesh = Mesh(tuple(tuple(d) for d in mesh))
        self.choice = {**case.choice, **dict(prog.graph_selection)}
        self.order = sorted(computed(case, self.choice), key=lambda op: case.g.op_by_name(op).phase == "bwd")
        self.fams = {f.op: f for f in prog.mappings}
        if set(self.fams) != set(self.order):
            raise Illegal(f"C0 the program's families {sorted(set(self.fams) ^ set(self.order))} differ from G'")
        dims = dict(self.mesh.dims)
        for op in self.order:
            check_family(self.g, dims, self.fams[op])
        self.tasks = {op: instantiate(self.g, self.mesh, self.fams[op]) for op in self.order}
        self.readers = defaultdict(list)
        for op in self.order:
            for t in dict.fromkeys(self.g.op_by_name(op).inputs):
                self.readers[t].append(op)
        _, self.contract = case.io(self.mesh.dims)
        alt = {c: n for c, n in case.choice.items() if len(case.alternatives.get(c, ())) > 1}
        self.b = Builder(case, self.mesh.dims, name, {**alt, **dict(prog.graph_selection)})
        self.kid, self.carry, self.contrib, self.needs, self.sites, self.sent = {}, {}, {}, {}, set(), {}
        self.paired, self.backward = case.paired, False

    # ---- what a device fetches directly
    def direct(self, op, t, dev):
        """the boxes of input t op's family on dev fetches from the creators (relayed slots excluded)"""
        o, route, slots = self.g.op_by_name(op), self.fams[op].route(t), self.tasks[op]
        if route == "relay":
            lvl = TIME.index(relay_digit(self.g, self.fams[op], t)[1].role)
            boxes = [per[dev][0] for tau, per in slots if tau[lvl] == 0]
        elif route == "hoist":
            boxes = [per[dev][0] for _, per in slots]
        else:
            boxes = [per[dev][1] for _, per in slots]
        return [project(self.g, o, x, t) for x in boxes if x is not None]

    def need(self, t, dev):
        """what dev fetches of class t directly over all its readers (and the output contract)"""
        if (t, dev) not in self.needs:
            boxes = [x for op in self.readers.get(t, ()) for x in self.direct(op, t, dev)]
            boxes += [x for d, x in self.contract.get(t, ()) if d == dev]
            self.needs[(t, dev)] = hull(self.g, boxes)
        return self.needs[(t, dev)]

    def replica(self, fam, dev):
        return tuple(self.mesh.coord(dev, u) for u in self.mesh.names if not any(d.role == u for d in fam.splits))

    def kernel(self, fam, dev, k):
        if fam.kernel == "own":
            return None
        key = (fam.op, dev) if fam.kernel == "carry" else (fam.kernel, dev, k)
        if key not in self.kid:
            self.kid[key] = self.b.kernel(dev)
        return self.kid[key]

    # ---- emission
    def run(self):
        self.place_params()
        if self.paired:                         # the weights' gradients end where the weights start
            _, self.contract = self.case.io(self.mesh.dims, self.b.plan.inputs)
            self.b.plan.outputs = {t: list(v) for t, v in self.contract.items()}
        for ops in self.units():
            self.emit(ops)
        for t, places in self.contract.items():
            self.b.fetch(t, {d: x for d, x in places})
        return self.b.plan

    def units(self):
        """the families in emission order: an op alone, or the members of one fused group ("group:<name>" kernels) as
        one unit; every unit after the units making its inputs, else in case order"""
        unit = {op: self.fams[op].kernel if self.fams[op].kernel.startswith("group:") else op for op in self.order}
        members = defaultdict(list)
        for op in self.order:
            members[unit[op]].append(op)
        after = {u: {unit[p] for op in ops for t in self.g.op_by_name(op).inputs
                     for p in [self.choice.get(t)] if p in unit and unit[p] != u} for u, ops in members.items()}
        out, done = [], set()
        while len(out) < len(members):
            u = next((u for u in members if u not in done and after[u] <= done), None)
            if u is None:
                raise Illegal(f"C9 fused groups read each other's outputs: {sorted(set(members) - done)}")
            out.append(members[u])
            done.add(u)
        return out

    def emit(self, ops):
        """the families `ops` -- one op, or the members of one fused group -- slot by slot: input fetches, tasks, relays
        and merges.  A group's tasks of one (device, slot) share a launch; every one of them runs no earlier than the
        last external input of any member is present (S1 runs a device's launches in (first step, position) order, so a
        launch placed at its producer's step would wait for work queued behind it)"""
        g, b = self.g, self.b
        phases = {g.op_by_name(op).phase for op in ops}
        if len(phases) > 1:
            raise Illegal(f"C10 fused group {ops} spans the forward and the backward")
        backward = not self.backward and phases == {"bwd"}
        self.backward |= backward
        if backward or any(op in self.prog.fences for op in ops):
            b.barrier()
        made = {self.case.class_of[t] for op in ops for t in g.op_by_name(op).outputs}
        ext = {op: [t for t in dict.fromkeys(g.op_by_name(op).inputs) if t not in made] for op in ops}
        for op in ops:
            for t in ext[op]:
                if self.fams[op].route(t) == "hoist":
                    need = {d: hull(g, self.direct(op, t, d)) for d in b.devices}
                    b.fetch(t, {d: x for d, x in need.items() if x is not None})
        slots = {len(self.tasks[op]) for op in ops}
        if len(slots) > 1:
            raise Illegal(f"C9 fused group {ops}: different slot counts {sorted(slots)}")
        for k in range(slots.pop()):
            for op in ops:
                self.fetch(op, ext[op], k)
            floor = self.inputs_ready(ops, ext, k) if len(ops) > 1 else {}
            steps = {}
            for op in ops:
                fam, per = self.fams[op], self.tasks[op][k][1]
                steps[op] = {d: b.compute(d, op, reg, fetch=False, kernel=self.kernel(fam, d, k),
                                          at=max(floor[d], self.earliest(op, reg, d)) if floor else None)
                             for d, (_, reg) in per.items() if reg is not None}
            for op in ops:
                fam, o, (tau, per) = self.fams[op], g.op_by_name(op), self.tasks[op][k]
                for t in ext[op]:
                    if fam.route(t) == "relay":
                        self.forward(fam, o, t, k, tau, per, steps[op])
                for out in o.outputs:
                    self.merge(fam, o, out, k, per, steps[op])
        self.sweep()

    def fetch(self, op, ins, k):
        """slot k's fetches of op's inputs `ins` (stream; relay at the first step of its time digit)"""
        g, fam, o, (tau, per) = self.g, self.fams[op], self.g.op_by_name(op), self.tasks[op][k]
        for t in ins:
            if fam.route(t) == "stream":
                need = {d: project(g, o, reg, t) for d, (_, reg) in per.items() if reg is not None}
            elif fam.route(t) == "relay" and tau[TIME.index(relay_digit(g, fam, t)[1].role)] == 0:
                need = {d: project(g, o, nominal, t) for d, (nominal, _) in per.items()}
            else:
                continue
            if need:
                self.b.fetch(t, need)

    def inputs_ready(self, ops, ext, k):
        """device -> the step from which every external input of slot k's tasks of the group `ops` is present"""
        out = defaultdict(int)
        for op in ops:
            o = self.g.op_by_name(op)
            for d, (_, reg) in self.tasks[op][k][1].items():
                if reg is not None:
                    out[d] = max([out[d]] + [self.b.present(d, t, project(self.g, o, reg, t)) for t in ext[op]])
        return out

    def earliest(self, op, region, dev):
        """the step Builder.compute gives op's task over region on dev: inputs present, the op's previous block run.
        Illegal (C9) when an input is not present: a fused member reads in this slot values the group makes later"""
        o, b = self.g.op_by_name(op), self.b
        steps = [b.floor, b.last.get((op, dev), -1) + 1]
        for t in dict.fromkeys(o.inputs):
            need = project(self.g, o, region, t)
            r = b.present(dev, t, need)
            if r is None:
                raise Illegal(f"C9 fused {op} on {dev}: {t}{need} not present when its slot runs")
            steps.append(r)
        return max(steps)

    def place_params(self):
        g, b, mesh = self.g, self.b, self.mesh
        layouts = dict(self.prog.parameter_placement)
        resident = {n: c for c, n in self.choice.items() if n in self.case.params}
        for t in self.readers:
            if t not in self.case.params and t not in resident.values():
                continue
            name = next((n for n, c in resident.items() if c == t), t)
            for dev in b.devices:
                if name in layouts:
                    digits = layouts[name]
                    box = make_box(g, blocks(g, digits, values(mesh, digits, dev)))
                else:
                    box = self.need(t, dev)
                if box is not None:
                    b.place(t, dev, box)
            if name != t:                       # a resident parameter: TaskGraph.inputs names it, plans read its class
                b.plan.inputs[name] = b.plan.inputs.pop(t)

    def forward(self, fam, o, t, k, tau, per, steps):
        g, b = self.g, self.b
        i, digit = relay_digit(g, fam, t)
        lvl = TIME.index(digit.role)
        if tau[lvl] + 1 >= digit.n:
            return
        later = self.tasks[fam.op][k + self._stride(fam, lvl)]
        for dev in b.devices:
            box = project(g, o, per[dev][0], t)
            dst = successor(self.mesh, fam.splits, i, dev)
            if not covers(g, [box], project(g, o, later[1][dst][0], t)):
                raise Illegal(f"C8 relay {t} -> {fam.op}: device {dst} needs other data than {dev} forwards")
            b.move(t, box, dev, dst, max(b.present(dev, t, box), steps.get(dev, 0)))

    def _stride(self, fam, lvl):
        """slot-index distance of one step of time level lvl"""
        out = 1
        for _, d in timed(fam.splits)[lvl + 1:]:
            out *= d.n
        return out

    def merge(self, fam, o, out, k, per, steps):
        g, b = self.g, self.b
        c = self.case.class_of[out]
        if c not in self.readers and c not in self.contract:
            return                              # a dead output (e.g. the attention's unread LSE)
        got = []
        for dev in sorted(steps):
            cov = coverage(g, o, out, per[dev][1])
            if cov is not None:
                got.append((dev, project(g, o, per[dev][1], out), cov))
        if fam.reduction == "chain":
            self.chain(fam, o, out, c, k, got, steps)
            return
        order = self._contributions(fam, o, out)
        for dev, v, cov in got:
            contributors = order[(v, self.replica(fam, dev))]
            if len(contributors) == 1:
                b.merge(dev, c, v, steps[dev], same_step=True)      # the only contribution: complete under the mask
                continue
            sites = {}
            if any(d.shift for d in fam.splits):
                # Reduce a rotated block once at its original owner. Readers can fetch the
                # completed value without racing an in-place fold against outgoing partials.
                sites[v] = contributors[0][1]
            else:
                for e in b.devices:
                    need = self.need(c, e) if self.replica(fam, e) == self.replica(fam, dev) else None
                    x = intersect(g, v, need) if need is not None else None
                    if x is not None:
                        sites.setdefault(x, e)  # one fold per needed box, at the first device needing it
            destinations = sites.items()
            send = steps[dev] + 1
            if (fam.reduction == "replicated" and not any(d.shift for d in fam.splits)
                    and all(slot == k for slot, _ in contributors)
                    and all(merge_label_of(g, o, out, a) == "sum" for a in _axes(cov))):
                ranks = [d for _, d in contributors]
                # Across hosts a full sum can be cheaper than routing partial
                # slices. The usual fetch projects it to each consumer's need.
                if all(self.need(c, d) == v for d in ranks) or remote(ranks):
                    destinations = [(v, d) for d in ranks]
                    send = max(steps[d] for d in ranks) + 1
            for x, e in destinations:
                self.sites.add((c, e, x))
                if e != dev:
                    b.move(c, x, dev, e, send, cov=cov)
                    self.sent[(c, dev)] = max(self.sent.get((c, dev), 0), send)

    def sweep(self):
        """after a family's last slot, the folds of every consumer site, scheduled by step as check runs them: a Merge
        at step r folds every piece held then, the pieces the device itself writes at r included (they precede the
        merge in list order; received pieces arrive at the end of their move's step).  At each step a piece becomes
        visible, a fold once two pieces or a mask-complete one are visible -- never before the device's last move of
        a partial of the tensor (a move reads its piece at the start of its step)"""
        b = self.b
        for c, e, x in sorted(self.sites, key=lambda s: (s[0], s[1], s[2].ranges)):
            pieces = b.partials(e, c, x, math.inf)
            first = self.sent.get((c, e), 0)
            for r in sorted({max(first, p.ready - 1 if p.origin else p.ready) for p in pieces}):
                if len(b.partials(e, c, x, r, True)) > 1 or b.complete(e, c, x, r, True):
                    b.merge(e, c, x, r, same_step=True)
        self.sites.clear()
        self.sent.clear()

    def chain(self, fam, o, out, c, k, got, steps):
        """a device folds its own contributions to a value block as they come and, after its last one (and the
        arrival of its predecessor's partial), passes the folded partial to the next device; devices in the order of
        their last contribution (rank on ties).  A partial is passed once: a Move copies, so a device that passed it
        must never fold that block again"""
        b = self.b
        order = self._contributions(fam, o, out)
        for dev, v, _ in got:
            key = (v, self.replica(fam, dev))
            seq = order[key]
            last = {d: j for j, (_, d) in enumerate(seq)}
            devs = sorted(last, key=lambda d: (last[d], d))
            final = last[dev] == seq.index((k, dev))
            r = max(steps[dev] + 1, self.carry.get((c, key, dev), 0) if final else 0)
            if len(b.partials(dev, c, v, r)) > 1 or b.complete(dev, c, v, r):
                b.merge(dev, c, v, r, kernel=self.kernel(fam, dev, k))
                r += 1
            nxt = devs.index(dev) + 1
            if final and nxt < len(devs):
                piece, = b.partials(dev, c, v, r)
                b.move(c, v, dev, devs[nxt], r, cov=piece.cov)
                self.carry[(c, key, devs[nxt])] = r + 1

    def _contributions(self, fam, o, out):
        """(value box, replica) -> [(slot, device)] of the tasks contributing partials to it, in time order"""
        key = (fam.op, out)
        if key not in self.contrib:
            order = defaultdict(list)
            for k, (_, per) in enumerate(self.tasks[fam.op]):
                for dev, (_, reg) in sorted(per.items()):
                    if reg is not None and coverage(self.g, o, out, reg) is not None:
                        order[(project(self.g, o, reg, out), self.replica(fam, dev))].append((k, dev))
            self.contrib[key] = order
        return self.contrib[key]


# The default name is part of the existing plan JSON format.
def lower(case: Region, mesh, prog: BlockProgram, name="ir_c") -> TaskGraph:
    """the task graph of block program `prog` on `case` and `mesh`"""
    return _Lowering(case, mesh, prog, name).run()
