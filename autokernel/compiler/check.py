"""The semantic checker of the IR study (README section 3): check(case, plan) executes an instance-level plan (plan.py)
on the small instance in numpy fp64 and reports V1 (every contribution folded once, merges legal), V2 (every read
present on its device at its time), V3 (peak resident bytes per device, bookkeeping), V4 (the case's I/O contract),
the outputs' error against the reference and counts.  An invalid plan is reported, never raised.

Ops evaluate their lowered expression (kernel/refeval through mesh.sim.OpEnv) on the data of their region, with the
global positions of its indices (causal masks); a partial holds the raw state of its contract
(mesh/partial.partial_contract, OpEnv.raw_state), folds by mesh.sim.fold and becomes values by mesh.sim.finalize.

Beyond plan.py (NOTES_check.md):
- a coverage is held as the set of contributions it covers (a bool array over the output's contract axes), so any
  union of disjoint Boxes folds;
- a partial over several contract axes needs the output's reduces over its contract axes to be nested plain sums
  (its state is then the sum over the covered contributions); otherwise a partial covers part of one contract axis;
- the contributions a mask removes (plan.py: masked contributions) are those of a mask whose removed positions every
  reduce over its column axis folds as its identity, removed for every row of the piece's box; a Compute still
  writes values only when its region spans the contract axes, so a mask-complete partial becomes values in a Merge;
- an op without an expression is evaluated only when it is an index_copy (a cache write at one or more
  positions, runtime/lib._run_scatter): the state over the region with the slot the index names replaced by the source;
- the tolerance follows the case's numerics: v1 keeps its declared rounding points (Casts) in fp64, v2 has none.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from itertools import groupby
from types import SimpleNamespace

import numpy as np

from autokernel.kernel.expr import (Concat, Mask, Reduce, Restrict, Tensor as Read, Unary, add_terms, axes_of,
                                   mul_factors, refs, struct_key, walk)
from autokernel.kernel.refeval import align, random_env, rel_err, result
from autokernel.mesh.ir import Illegal, Mesh
from autokernel.mesh.partial import op_kernel_graph, partial_contract, root_of
from autokernel.mesh.regions import elems, index, intersect, local_positions, subset
from autokernel.mesh.schedule import order
from autokernel.mesh.sim import OpEnv, finalize, fold, put, shape_of, take

from autokernel.compiler.cost import nbytes
from autokernel.compiler.frontend import Region
from autokernel.compiler.ir.block import BlockProgram
from autokernel.compiler.ir.geometry import covers
from autokernel.compiler.ir.tasks import Box, Compute, Merge, Move, TaskGraph, leaves
from autokernel.compiler.physical.layout import Replay
from autokernel.compiler.search.weights import program_weights
from autokernel.compiler.topology import WORLD

# by numerics version: fp64 keeps v1's declared rounding points (Casts), which a reordered sum may cross; v2 has none
TOL = {1: 1e-6, 2: 1e-9}


def check_schedule(cs: Region, mesh, program: BlockProgram, plan: TaskGraph, s1):
    """Check the full-size boundary, parameter placement and launch coverage before freezing."""
    inputs, outputs = cs.io(mesh, plan.inputs)
    if plan.outputs != outputs or any(plan.inputs[t] != b for t, b in inputs.items()):
        raise ValueError("boundary or gradient layout mismatch")
    world = Mesh(mesh).world
    for w in program_weights(cs, program):
        if len(cs.g.tensors[w].axes) > 1:
            sizes = [0] * world
            for rank, box in plan.inputs[w]:
                sizes[rank] += nbytes(cs.g, w, box)
            if any(size * world != nbytes(cs.g, w, Box()) for size in sizes):
                raise ValueError(f"{w} is not evenly sharded: {sizes}")
        elif world > WORLD:
            places = plan.inputs[w]
            shards = {box for _, box in places}
            if (len(places) != world or len(dict(places)) != world or len(shards) < 2
                    or not covers(cs.g, list(shards), Box())
                    or any(nbytes(cs.g, w, b) * len(shards) != nbytes(cs.g, w, Box()) for b in shards)):
                raise ValueError(f"{w} is not evenly partitioned across at least two shards")
    if sorted(i for node in s1["nodes"] for i in node["tasks"]) != list(range(len(plan.tasks))):
        raise ValueError("schedule does not partition the plan tasks")
    if world > WORLD:
        for node in s1["nodes"]:
            for j in node["tasks"]:
                task = plan.tasks[j]
                if isinstance(task, Move) and task.src // WORLD != task.dst // WORLD and node["kind"] != "nccl":
                    raise ValueError(f"cross-node move {j} requires NCCL")
    Replay(cs, plan)


@dataclass
class Report:
    violations: dict = field(default_factory=dict)   # "plan" | "V1" | "V2" | "V4" | "unsupported" -> [message]
    peak_bytes: dict = field(default_factory=dict)   # V3 (bookkeeping): device -> peak resident bytes
    error: dict = field(default_factory=dict)        # output -> max relative error against the reference
    counts: dict = field(default_factory=dict)       # tasks, kernels, moves, bytes_moved
    tol: float = TOL[1]                              # the error bound of `ok` (the case's numerics)

    @property
    def ok(self):
        return not self.violations and all(e <= self.tol for e in self.error.values())


@dataclass(eq=False)
class _Piece:
    tensor: str                 # a class of the case
    region: tuple               # ((leaf axis, ranges), ...) in the tensor's leaf order
    coverage: object            # bool array over the producing op's contract axes of it (its coverage); None: values
    data: object                # values: ndarray; a partial: (op output, raw state, contract, OpEnv)
    born: float
    last: float = -math.inf


def check(case, plan) -> Report:
    if case.size != "small":
        raise ValueError("check executes the small instance")
    run = _Run(case, plan)
    run.run()
    return run.report


class _Run:
    def __init__(self, case, plan):
        self.case, self.plan, self.g = case, plan, case.g
        self.world = math.prod(n for _, n in plan.mesh)
        self.held = {d: [] for d in range(self.world)}
        self.made = []                                  # (device, piece), every piece: V3
        self.step = -math.inf
        self.values = _values(case)
        self.choice = dict(case.choice)
        residents = case.g.extraction.residents
        self.resident = {residents[c]: c for c in residents}
        self.tensors = set(case.class_of.values()) | {t for n in case.ops for t in self.g.op_by_name(n).inputs}
        self.report = Report(counts=dict(tasks=len(plan.tasks), moves=sum(isinstance(t, Move) for t in plan.tasks),
                                         kernels=len({(t.dev, t.kernel) for t in plan.tasks
                                                      if isinstance(t, (Compute, Merge))}), bytes_moved=0),
                             tol=TOL[case.traced.numerics_version])

    def run(self):
        if self.plan.case != self.case.name:
            self.bad("plan", f"a plan of {self.plan.case} checked against {self.case.name}")
        for c, n in self.plan.choice.items():
            if n in self.case.alternatives.get(c, ()) or self.resident.get(n) == c:
                self.choice[c] = n
            else:
                self.bad("plan", f"choice {c} -> {n}: neither a producer of {c} in the case nor its resident")
        self.place_inputs()
        tasks = []
        for t in self.plan.tasks:
            if isinstance(t, (Compute, Move, Merge)) and isinstance(t.step, int):
                tasks.append(t)
            else:
                self.bad("plan", f"{t!r} is not a task at an integer step")
        steps = []
        for s, now in groupby(sorted(tasks, key=lambda t: t.step), key=lambda t: t.step):
            self.step, now = s, list(now)
            steps.append(s)
            arriving = [self.move(t) for t in now if isinstance(t, Move)]
            for t in now:
                if isinstance(t, Compute):
                    self.compute(t)
                elif isinstance(t, Merge):
                    self.merge(t)
            for got in arriving:
                if got is not None:
                    self.add(*got)
        self.check_outputs()
        for d in range(self.world):
            mine = [p for dev, p in self.made if dev == d]
            self.report.peak_bytes[d] = max(sum(elems(p.region) * self.g.tensors[p.tensor].esize for p in mine
                                                if p.born <= s <= max(p.last, p.born)) for s in steps or [0])

    # ---- bookkeeping
    def bad(self, kind, msg):
        self.report.violations.setdefault(kind, []).append(msg)

    def add(self, dev, piece):
        self.held[dev].append(piece)
        self.made.append((dev, piece))

    def device(self, d, what):
        if isinstance(d, int) and 0 <= d < self.world:
            return True
        self.bad("plan", f"{what}: no device {d} on mesh {self.plan.mesh}")
        return False

    def region(self, box, axes, what):
        """a plan Box over `axes` as ((axis, ranges), ...) in that order (an absent axis: its full range); None,
        reported, when malformed"""
        given = dict(box.ranges)
        out = []
        for a in axes:
            n = self.g.axes[a].size
            iv = tuple(given.pop(a, ((0, n),)))
            if not iv or any(not 0 <= lo < hi <= n for lo, hi in iv) or any(p[1] > q[0] for p, q in zip(iv, iv[1:])):
                self.bad("plan", f"{what}: {a} ranges {iv} are not sorted disjoint intervals of [0, {n})")
                return None
            out.append((a, _union([iv])))
        if given:
            self.bad("plan", f"{what}: axes {sorted(given)} are not among {axes}")
            return None
        return tuple(out)

    def producer(self, t):
        """(op, its output tensor) of class t's chosen producer in the case, or None"""
        n = self.choice.get(t)
        if n not in self.case.ops:
            return None
        op = self.g.op_by_name(n)
        return op, next(o for o in op.outputs if self.case.class_of[o] == t)

    def cov_axes(self, op, o):
        """the contract axes of op's output o in its kernel graph's order: the axes of o's coverages"""
        return tuple(a for a in op_kernel_graph(self.g, op).order if a in op.out_contract(o))

    def coverage(self, spec, axes, what):
        """a plan coverage -- a Box, or a tuple of disjoint Boxes, over `axes` -- as a bool array over them; None,
        reported, when malformed"""
        regions = [self.region(b, axes, what) for b in ((spec,) if isinstance(spec, Box) else tuple(spec))]
        if not regions or any(r is None for r in regions):
            return None if regions else self.bad("plan", f"{what}: an empty coverage")
        covers = [_cover(self.g, r) for r in regions]
        union = np.logical_or.reduce(covers)
        if union.sum() != sum(x.sum() for x in covers):
            return self.bad("plan", f"{what}: the coverage's Boxes overlap")
        return union

    def kept(self, op, o, box):
        """the contributions (over o's coverage axes) op's masks keep for the output box: a mask whose removed
        positions every reduce over its column axis folds as its identity (_skippable) removes the columns its
        position predicate rejects for every row of the box (the global indices the evaluator masks with)"""
        g, axes = self.g, self.cov_axes(op, o)
        keep = np.ones([g.axes[a].size for a in axes], bool)
        rows = {a: index(r) for a, (_, r) in zip(_view(g, op, o), box)}
        for row, col, window in _skippable(root_of(op_kernel_graph(g, op), o), axes):
            if row in rows:
                r, k = rows[row][:, None], np.arange(g.axes[col].size)[None, :]
                k = k + op.spec.get("key_position_start", 0)
                hit = (r >= k) & (r - k < window) if window is not None else r >= k
                shape = [1] * len(axes)
                shape[axes.index(col)] = -1
                keep &= hit.any(axis=0).reshape(shape)
        return keep

    # ---- pieces
    def place_inputs(self):
        contract, _ = self.case.io(self.plan.mesh)
        for t, places in self.plan.inputs.items():
            if t not in self.case.inputs and t not in self.case.params:
                self.bad("V4", f"TaskGraph.inputs: {t} is neither an input nor a parameter of {self.case.name}")
                continue
            c = self.resident.get(t, t)
            for dev, box in places:
                what = f"TaskGraph.inputs {t} on device {dev}"
                reg = self.region(box, leaves(self.g, c), what)
                if reg is None or not self.device(dev, what):
                    continue
                if t in contract and not any(d == dev and subset(reg, self.region(b, leaves(self.g, c), what))
                                             for d, b in contract[t]):
                    self.bad("V4", f"{what}: {reg} is not held there under the input contract")
                    continue
                self.add(dev, _Piece(c, reg, None, take(self.values[t], _full(self.g, c), reg), -math.inf, math.inf))

    def gather(self, dev, t, need):
        """the values of region `need` of t from dev's value pieces; None when they do not cover it"""
        arr, got = np.zeros(shape_of(need)), np.zeros(shape_of(need), bool)
        for p in self.held[dev]:
            x = intersect(p.region, need) if p.tensor == t and p.coverage is None else None
            if x is not None:
                put(arr, need, x, take(p.data, p.region, x))
                put(got, need, x, True)
                p.last = max(p.last, self.step)
        return arr if got.all() else None

    def cut(self, p, box):
        """partial piece p's raw state and environment restricted to the sub-box `box` of its region"""
        out, state, _, ev = p.data
        ren = ev.op.spec.get("rename", {}).get(out, {})
        sel = {ren.get(a, a): local_positions(have, want)
               for (a, have), (_, want) in zip(p.region, box) if have != want}
        if not sel:
            return state, ev
        data = {t: _select(v, _view(self.g, ev.op, t), sel) for t, v in ev.env.items()}
        pos = {a: x[sel[a]] if a in sel else x for a, x in ev.pos.items()}
        return ({k: _select(v, ev.kg.order, sel) for k, v in state.items()},
                _env(self.g, ev.op, ev.kg.order, data, pos))

    def consume(self, dev, p, box):
        """a merge folded the sub-box `box` of partial piece p: the rest of p stays held"""
        p.last = max(p.last, self.step)
        self.held[dev].remove(p)
        out, _, c, _ = p.data
        for rest in _minus(p.region, box):
            state, ev = self.cut(p, rest)
            self.add(dev, _Piece(p.tensor, rest, p.coverage, (out, state, c, ev), self.step))

    # ---- tasks
    def compute(self, task):
        g, what = self.g, f"step {task.step} device {task.dev} compute {task.op}"
        if task.op not in self.case.ops:
            return self.bad("plan", f"{what}: not an op of {self.case.name}")
        op = g.op_by_name(task.op)
        kg = op_kernel_graph(g, op)
        if kg is None and not _index_write(op):
            return self.bad("unsupported", f"{what}: the op has no expression to evaluate")
        region = self.region(task.region, kg.order if kg is not None else op.iter_axes, what)
        if region is None or not self.device(task.dev, what):
            return
        why = _unevaluable(g, op, region)
        if why:
            return self.bad("unsupported", f"{what}: {why}")
        classes = [self.case.class_of[o] for o in op.outputs]
        if any(self.choice.get(c) != op.name for c in classes):
            return self.bad("V1", f"{what}: not the chosen producer (G') of {classes}")
        data = {}
        for t in dict.fromkeys(op.inputs):
            need = _project(g, op, t, region)
            data[t] = self.gather(task.dev, t, need)
            if data[t] is None:
                return self.bad("V2", f"{what}: reads {t} {need}, not held as values")
        if kg is None:
            (o, c), = zip(op.outputs, classes)
            v = _index_copy(g, op, data, {a: index(r) for a, r in region})
            return self.add(task.dev, _Piece(c, _project(g, op, o, region), None, v, self.step))
        axes, spans = _order(kg, op), dict(region)
        ev = _env(g, op, axes, data, {a: index(spans.get(a, ((0, g.axes[a].size),))) for a in axes})
        for o, c in zip(op.outputs, classes):
            root, box, cov = root_of(kg, o), _project(g, op, o, region), self.cov_axes(op, o)
            partial = [a for a in cov if spans[a] != ((0, g.axes[a].size),)]
            if not partial:
                self.add(task.dev, _Piece(c, box, None, ev.to_storage(o, ev.eval(root), root).reshape(shape_of(box)),
                                          self.step))
                continue
            contract = self.contract(op, o, partial, what)
            if contract is not None:
                self.add(task.dev, _Piece(c, box, _cover(g, tuple((a, spans[a]) for a in cov)),
                                          (o, ev.raw_state(contract), contract, ev), self.step))

    def contract(self, op, o, partial, what):
        """the contract output o's partial over the contract axes `partial` is held in; None, reported, when none"""
        top = _sum_chain(root_of(op_kernel_graph(self.g, op), o), op.out_contract(o))
        if top is None and len(partial) > 1:
            return self.bad("unsupported", f"{what}: {o} partial over {partial}, contract axes that are not nested "
                                           f"plain sums")
        try:
            c = partial_contract(self.g, op, o, top.axis if top is not None else partial[0])
        except Illegal as e:
            return self.bad("V1", f"{what}: {o} partial over {partial} has no merge: {e}")
        if any(a.pulled for a in c.accs):
            return self.bad("unsupported", f"{what}: {o}'s merge has pulled factors (mesh.sim.finalize)")
        return c

    def move(self, m):
        g, t, what = self.g, m.tensor, f"step {m.step} move {m.tensor} {m.src}->{m.dst}"
        if t not in self.tensors:
            return self.bad("plan", f"{what}: not a tensor of {self.case.name}")
        box = self.region(m.box, leaves(g, t), what)
        if box is None or not (self.device(m.src, what) and self.device(m.dst, what)):
            return None
        self.report.counts["bytes_moved"] += elems(box) * g.tensors[t].esize
        if m.coverage is None:
            arr = self.gather(m.src, t, box)
            if arr is None:
                return self.bad("V2", f"{what}: the source holds no values of {box}")
            return m.dst, _Piece(t, box, None, arr, self.step)
        made = self.producer(t)
        if made is None:
            return self.bad("V2", f"{what}: {t} has no producer in the case to make a partial")
        cov = self.coverage(m.coverage, self.cov_axes(*made), what)
        if cov is None:
            return None
        src = next((p for p in self.held[m.src] if p.tensor == t and p.coverage is not None
                    and np.array_equal(p.coverage, cov) and subset(box, p.region)), None)
        if src is None:
            return self.bad("V2", f"{what}: the source holds no partial over {box} with coverage {m.coverage}")
        src.last = max(src.last, self.step)
        out, _, c, _ = src.data
        state, ev = self.cut(src, box)
        return m.dst, _Piece(t, box, cov, (out, state, c, ev), self.step)

    def merge(self, task):
        g, t, what = self.g, task.tensor, f"step {task.step} device {task.dev} merge {task.tensor}"
        if t not in self.tensors:
            return self.bad("plan", f"{what}: not a tensor of {self.case.name}")
        box = self.region(task.box, leaves(g, t), what)
        if box is None or not self.device(task.dev, what):
            return
        parts = [p for p in self.held[task.dev] if p.tensor == t and p.coverage is not None and subset(box, p.region)]
        if not parts:
            return self.bad("V2", f"{what}: no partial piece over {box}")
        out, _, c, _ = parts[0].data
        if any(p.data[2] is not c for p in parts):
            return self.bad("unsupported", f"{what}: partials held in different contracts (contract axes)")
        for i, p in enumerate(parts):
            for q in parts[:i]:
                if (p.coverage & q.coverage).any():
                    return self.bad("V1", f"{what}: two partial pieces share {int((p.coverage & q.coverage).sum())} "
                                          f"contributions (folded twice)")
        cov = np.logical_or.reduce([p.coverage for p in parts])
        cuts = [self.cut(p, box) for p in parts]
        state = None
        for s, _ in cuts:
            state = fold(c, state, s)
        ev = cuts[0][1]
        for p in parts:
            self.consume(task.dev, p, box)
        if (cov | ~self.kept(ev.op, out, box)).all():
            v = finalize(c, state, ev, out, root_of(op_kernel_graph(g, ev.op), out))
            self.add(task.dev, _Piece(t, box, None, v.reshape(shape_of(box)), self.step))
        else:
            self.add(task.dev, _Piece(t, box, cov, (out, state, c, ev), self.step))

    def check_outputs(self):
        _, contract = self.case.io(self.plan.mesh, self.plan.inputs)        # (a weight's gradient: where it starts)

        def places(ps, t):
            return {(d, self.region(b, leaves(self.g, t), f"TaskGraph.outputs {t}")) for d, b in ps}
        if set(self.plan.outputs) != set(contract) or any(places(self.plan.outputs[t], t) != places(ps, t)
                                                          for t, ps in contract.items()):
            self.bad("V4", "TaskGraph.outputs is not the case's output contract")
        self.step = math.inf                            # the outputs' pieces stay resident to the end
        for t, ps in contract.items():
            for dev, box in ps:
                reg = self.region(box, leaves(self.g, t), "output contract")
                got = self.gather(dev, t, reg)
                if got is None:
                    self.bad("V4", f"device {dev} ends without the values of {t} {reg}")
                    continue
                err = rel_err(got, take(self.values[t], _full(self.g, t), reg))
                self.report.error[t] = max(self.report.error.get(t, 0.0), err)


# ----------------------------------------------------------------------------------------------- helpers
def _full(g, t):
    return tuple((a, ((0, g.axes[a].size),)) for a in leaves(g, t))


def _shape(g, t):
    return tuple(g.axes[a].size for a in leaves(g, t))


def _view(g, op, t):
    """the op's axes of tensor t's leaf axes (op.spec["rename"])"""
    ren = op.spec.get("rename", {}).get(t, {})
    return tuple(ren.get(p, p) for p in leaves(g, t))


def _project(g, op, t, region):
    """a region over the op's axes projected onto tensor t (t's leaf axes)"""
    spans = dict(region)
    return tuple((p, spans[a]) for p, a in zip(leaves(g, t), _view(g, op, t)))


def _offset_axes(nodes):
    """the axes concatenations and restrictions address by offset"""
    out = []
    for n in nodes:
        if isinstance(n, Concat):
            out += [n.axis, *(p for p, _ in n.parts)]
        elif isinstance(n, Restrict):
            out += [a for a in (n.axis, n.part) if a is not None]
    return out


def _order(kg, op):
    """the kernel graph's axis order and the parts a concatenation names (refeval.evaluate looks them up in it)"""
    return list(dict.fromkeys((*kg.order, *_offset_axes(walk(list(op.roots.values()))))))


def _env(g, op, axes, data, pos):
    """an OpEnv over arbitrary index sets per axis (OpEnv() takes layout tiles; mesh.sim._full_x_env and
    _bwd_kg_stub build one the same way): data holds each input in its view's axis order, pos every axis's indices"""
    ev = OpEnv.__new__(OpEnv)
    ev.g, ev.op, ev.kg, ev.env, ev.pos = g, op, SimpleNamespace(order=axes), data, pos
    ev.sizes = {a: len(x) for a, x in pos.items()}
    return ev


def _unevaluable(g, op, region):
    """why refeval (through OpEnv) cannot evaluate op on region, or None"""
    nodes = walk(list(op.roots.values()))
    for t in dict.fromkeys(n.name for n in nodes if isinstance(n, Read)):
        views = {n.axes for n in nodes if isinstance(n, Read) and n.name == t}
        if views != {_view(g, op, t)}:
            return f"{t} is read as {sorted(views)}, not as its renamed storage view"
    offset = set(_offset_axes(nodes))
    cut = [a for a, r in region if a in offset and r != ((0, g.axes[a].size),)]
    return f"the region cuts {cut}, which a concatenation / restriction addresses by offset" if cut else None


def _index_write(op):
    return op.kind == "scatter" and op.spec.get("fn") == "index_copy"


def _index_copy(g, op, data, pos):
    """Replace each indexed destination with its corresponding source over the given region."""
    state, index_t, src = op.inputs
    axes = leaves(g, state)
    slot = g.tensors[state].axes[op.spec["dim"]]
    if not op.spec["point"]:
        indices = np.asarray(data[index_t]).reshape(-1).astype(np.int64)
        if not np.array_equal(pos[slot], np.arange(g.axes[slot].size)):
            raise ValueError("vector index_copy requires the entire destination axis")
        if np.unique(indices).size != indices.size or np.any(indices < 0):
            raise ValueError("expected unique nonnegative index_copy positions")
        dst = data[state].copy()
        select = [slice(None)] * len(axes)
        select[axes.index(slot)] = indices
        dst[tuple(select)] = data[src]
        return dst
    shape = [1] * len(axes)
    shape[axes.index(slot)] = -1
    at = pos[slot] == int(np.asarray(data[index_t]).reshape(-1)[0])
    return np.where(at.reshape(shape), align(data[src], leaves(g, src), axes), data[state])


def _cover(g, region):
    """the contributions a region over contract axes covers: a bool array over the axes' full ranges"""
    out = np.zeros([g.axes[a].size for a, _ in region], bool)
    out[np.ix_(*(index(r) for _, r in region))] = True
    return out


def _skippable(root, axes):
    """(row axis, column axis, window) of root's masks over a contract axis whose removed positions every reduce over
    that axis folds as its identity: a max of the masked score plus terms free of it, or a sum whose operand carries
    it only through one exp / exp2 of the masked score plus terms free of it (a removed position: max -inf, exp 0)"""
    nodes = walk(root)
    groups = {}
    for n in nodes:
        if isinstance(n, Mask) and n.col_axis in axes:
            groups.setdefault(struct_key(n), []).append(n)
    out = []
    for ms in groups.values():
        mask = {n.id for n in ms}
        reds = [n for n in nodes if isinstance(n, Reduce) and n.axis == ms[0].col_axis]
        stop = mask | {r.id for r in reds}

        def alone(e):
            terms = add_terms(e)
            return sum(t.id in mask for t in terms) == 1 and not any(refs(t, stop) & mask for t in terms
                                                                     if t.id not in mask)

        def removes(r):
            if r.op == "max":
                return alone(r.x)
            fs = mul_factors(r.x)
            carry = [f for f in fs if isinstance(f, Unary) and f.fn in ("exp", "exp2") and alone(f.x)]
            return len(carry) == 1 and not any(refs(f, stop) & mask for f in fs if f is not carry[0])
        if all(removes(r) for r in reds):
            out.append((ms[0].row_axis, ms[0].col_axis, ms[0].window))
    return out


def _sum_chain(root, axes):
    """the outermost of root's reduces over `axes` when they are plain sums, one per axis, nested, each the next one's
    operand times factors free of them -- a partial over any of the axes is then the sum over its box; else None"""
    reds = [n for n in walk(root) if isinstance(n, Reduce) and n.axis in axes]
    ids = {n.id for n in reds}
    hit = refs(root, ids)
    if sorted(n.axis for n in reds) != sorted(axes) or any(n.op != "sum" for n in reds) or len(hit) != 1:
        return None
    top = cur = next(n for n in reds if n.id in hit)
    for _ in reds[1:]:
        factors = mul_factors(cur.x, ids)
        nxt = [f for f in factors if f.id in ids]
        if len(nxt) != 1 or any(refs(f, ids) for f in factors if f is not nxt[0]):
            return None
        cur = nxt[0]
    return top if not refs(cur.x, ids) else None


def _select(arr, axes, sel):
    """arr (one dim per axis of `axes`, or a scalar) at the positions sel[axis] along its non-broadcast dims"""
    if arr.ndim != len(axes):
        return arr
    for d, a in enumerate(axes):
        if a in sel and arr.shape[d] > 1:
            arr = np.take(arr, sel[a], axis=d)
    return arr


def _union(ivs):
    """the union of interval lists as sorted disjoint intervals"""
    out = []
    for lo, hi in sorted(x for iv in ivs for x in iv):
        if out and lo <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], hi))
        else:
            out.append((lo, hi))
    return tuple(out)


def _diff(have, want):
    """the intervals of `have` outside `want` (sorted)"""
    out = []
    for lo, hi in have:
        for a, b in want:
            if a < hi and b > lo:
                if a > lo:
                    out.append((lo, a))
                lo = max(lo, b)
        if lo < hi:
            out.append((lo, hi))
    return tuple(out)


def _minus(region, box):
    """region minus its sub-box `box`, as disjoint boxes"""
    out = []
    for i, ((a, have), (_, want)) in enumerate(zip(region, box)):
        rest = _diff(have, want)
        if rest:
            out.append((*box[:i], (a, rest), *region[i + 1:]))
    return out


def _values(case):
    """tensor -> leaf-form array of the case's boundary tensors and parameters: the traced layer's inputs and
    parameters drawn by kernel.refeval.random_env (seed 0), the layer evaluated op by op on them (the reference; it is
    mesh.sim.reference's loop, which itself stops at the rotary halves: OpEnv() sizes only the axes of its inputs),
    a resident parameter's definition evaluated on the parameters; the trace's constants (a cache write's position)
    keep their values"""
    g0, g = case.traced, case.g
    vals = random_env({t: g0.tensors[t].axes for t in (*g0.inputs, *g0.params)},
                      {a: x.size for a, x in g0.axes.items()})
    vals.update((t, np.asarray(x)) for t, x in g0.meta.get("torch", {}).get("consts", {}).items())
    for n in order(g0):
        op = g0.op_by_name(n)
        kg = op_kernel_graph(g0, op)
        data = {t: vals[t].reshape(_shape(g0, t)) for t in op.inputs}
        if kg is None:
            if not _index_write(op):
                raise ValueError(f"{case.model}: the reference cannot evaluate {op.name} (no expression)")
            vals[op.outputs[0]] = _index_copy(g0, op, data, {a: np.arange(g0.axes[a].size) for a in op.iter_axes})
            continue
        axes = _order(kg, op)
        ev = _env(g0, op, axes, data, {a: np.arange(g0.axes[a].size) for a in axes})
        vals.update((o, ev.to_storage(o, ev.eval(root_of(kg, o)), root_of(kg, o))) for o in op.outputs)
    out = {t: vals[case.traced_names.get(t, t)].reshape(_shape(g, t))
           for t in (*case.inputs, *case.outputs, *case.params) if t not in g.definitions}
    for t in case.params:
        if t in g.definitions:
            e = g.definitions[t]
            nodes = walk(e)
            reads = [n for n in nodes if isinstance(n, Read)]
            axes = list(dict.fromkeys([a for n in reads for a in n.axes] + _offset_axes(nodes)
                                      + [n.axis for n in nodes if isinstance(n, Reduce)]))
            v = result(e, {n.name: vals[n.name].reshape(_shape(g, n.name)) for n in reads}, axes,
                       sizes={a: g.axes[a].size for a in axes})
            present = [a for a in axes if a in axes_of(e)]
            out[t] = np.transpose(v, [present.index(a) for a in leaves(g, t)])
    return out
