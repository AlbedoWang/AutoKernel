"""Run a fixed C8 program in trace order, without AK's scheduling or fusion passes."""
from functools import partial

import torch
import torch.distributed as dist

from autokernel.kernel.expr import Binary
from autokernel.price.machine import load as machine
from proto.ir_study.common.cases import leaves
from proto.ir_study.common.cost import Blocks
from proto.ir_study.common.plan import Compute, Merge, Move
from proto.ir_study.h100_anchor.execute import Executor
from proto.ir_study.h100_anchor.plans import load
from proto.ir_study.h100_anchor.stack import Stack


def late_fetch(ex):
    """Queue next-layer weight transfers after this layer's work.

    Preserve the first occurrence of every compulsory load in the cold start.
    The same executor, streams, events and number of transfers are retained.
    """
    def postpone(order, current):
        body, following = [], []
        for item in order:
            _, k = item
            if k in current:
                current.remove(k)
                body.append(item)
            elif k in ex.fetches:
                following.append(item)
            else:
                body.append(item)
        if current:
            raise ValueError("missing cold-start transfer")
        return body + following

    ex.initial = postpone(ex.initial, set(ex.loads[0]))
    ex.lookahead = {pair: postpone(order, set()) for pair, order in ex.lookahead.items()}


class Direct(Stack):
    # Use the single-op implementation, not Stack's matrix-layout pass.
    compute = Executor.compute

    def prepare(self, source):
        if self.case.name != "C8" or self.world != 8:
            raise ValueError("direct replay expects C8 on eight ranks")
        self._cut()
        self.matrix_orders, self.active, self.fixed, self.scratch = {}, None, set(), {}
        nodes = self.s1["nodes"]
        order = [k for k, n in enumerate(nodes) if any(d == self.rank for _, d in n["res"])]
        order.sort(key=lambda k: min(nodes[k]["tasks"]))
        if self.fused or any(n["kind"] == "ce" for n in nodes):
            raise ValueError("expected an unfused collective-only program")
        self.order_by_phase = [[k for k in order if self.phase.get(k, False) == b] for b in (False, True)]
        self.ops, self.moves, self.merges, self.values = {}, {}, {}, {}
        for k in order:
            j = nodes[k]["tasks"][0]
            task = self.plan.tasks[j]
            if isinstance(task, Move):
                self.moves[task.tensor] = k
                continue
            if isinstance(task, Compute):
                self.ops[task.op] = k
            elif isinstance(task, Merge):
                self.merges[task.tensor] = k
            for p in self.rp.writes[j]:
                if p.cov is None:
                    self.values[p.tensor] = p.box
        self.calls = {k: partial(Executor.run_node, self, k) for k in order}
        self.extra_marks, self.parameters_for, self.pending_grad = {}, {}, {}
        self.rotary = {self.moves[t] for t in ("cos", "sin")}
        if bool(self.fetches) != (source == "ap") and source != "serial":
            raise ValueError("source does not match the attention weight placement")
        self.source = source
        if source == "ap":
            self._ap()
        elif source == "tt":
            self._tt()
        elif source != "serial":
            raise ValueError(source)

    def _out(self, name):
        return self.case.class_of[self.g.op_by_name(name).outputs[0]]

    def _view(self, t):
        box = self.values[t] if t in self.values else self._edge(t, self.plan.inputs)
        return self.output(t, box)

    def _assign(self, t, x):
        box = self.values[t]
        self.write(self.L.tile(self.rank, t, box), box, x.reshape(self.dense_shape(t, box)))

    def _adds(self, inputs):
        # Follow the adjoint's binary-add tree in the traced layer. Keep replay
        # independent of the optimizer and its CPU-only solver dependencies.
        live, chain = set(inputs), []
        for name in self.ops:
            op = self.g.op_by_name(name)
            if op.kind == "elementwise" and len(set(op.inputs)) == 2 and live.issuperset(op.inputs):
                expr = op.roots[op.outputs[0]]
                if not isinstance(expr, Binary) or expr.op != "add":
                    raise ValueError(("expected an input gradient sum", name))
                live.difference_update(op.inputs)
                live.add(self._out(name))
                chain.append(name)
        if len(live) != 1 or len(chain) != len(inputs) - 1:
            raise ValueError(("incomplete adjoint sum", inputs))
        return chain

    def _ap(self):
        # Match AP's joint graph: convert each projection before starting the next.
        fwd, bwd = self.order_by_phase
        for name, k in self.ops.items():
            op = self.g.op_by_name(name)
            if op.kind != "einsum":
                continue
            t = self._out(name)
            if op.phase == "fwd" and op.inputs[1] in self.moves:
                x, w = op.inputs
                if t in self.moves:
                    fwd.remove(self.moves[t])
                    fwd.insert(fwd.index(k) + 1, self.moves[t])
                else:
                    fwd.remove(self.moves[w])
                    fwd.insert(fwd.index(self.moves[x]), self.moves[w])
            if t in self.case.paired and t in self.moves:
                # The weight scatter follows the corresponding input-gradient product.
                dx, = [kk for n, kk in self.ops.items()
                       if self.g.op_by_name(n).inputs == (op.inputs[0], self.case.paired[t])]
                bwd.remove(dx)
                bwd.insert(bwd.index(k) + 1, dx)
                # AP marks FSDP parameter gathers MUST_RECOMPUTE at partitioning.
                bwd.insert(bwd.index(dx), self.moves[self.case.paired[t]])
        # AP shares the Down dY gather after common-subexpression elimination.
        # Gate and Up are the partial dX products and share one scatter.
        dx = [n for n in self.ops if (op := self.g.op_by_name(n)).kind == "einsum"
              and op.phase == "bwd" and op.inputs[1] in self.case.params and self._out(n) in self.merges]
        tensors = [self._out(n) for n in dx]
        add, = self._adds(tensors)
        for t in tensors:
            del self.calls[self.moves[t]], self.calls[self.merges[t]]
        self.calls[self.ops[add]] = partial(self._scatter_sum, dx, self._out(add))

    def _scatter_sum(self, dx, dst):
        def operand(name):
            j, = self.s1["nodes"][self.ops[name]]["tasks"]
            p, = self.rp.writes[j]
            return self.tensor(p.buf[0], self.rank)
        a, b = map(operand, dx)
        dist.reduce_scatter_tensor(self._view(dst), a + b)

    def _tt(self):
        # The native TP plan packs QKV and Gate+Up and saves only a K-shard
        # of their gathered input. Bind the original AsyncTP library functions.
        self.fixed = self.rotary
        groups = {}
        for name, k in self.ops.items():
            op = self.g.op_by_name(name)
            if op.kind != "einsum":
                continue
            del self.calls[k]
            if op.phase == "fwd":
                x, w = op.inputs
                groups.setdefault(x, []).append((w, self._out(name), k))
        for x, group in groups.items():
            weights, ys, forward = zip(*group, strict=True)
            dys, grads, dxs, adjoints = [], [], [], []
            for w in weights:
                dw, = [t for t, p in self.case.paired.items() if p == w]
                op, = [self.g.op_by_name(n) for n in self.ops if self._out(n) == dw]
                dy = op.inputs[0]
                dx, = [n for n in self.ops if self.g.op_by_name(n).inputs == (dy, w)]
                dys.append(dy)
                grads.append(dw)
                dxs.append(self._out(dx))
                adjoints.extend((self.ops[op.name], self.ops[dx]))
            column = len(group) > 1
            if column:
                chain = self._adds(dxs)
                for n in chain:
                    del self.calls[self.ops[n]]
                dst = self._out(chain[-1])
            else:
                dst, = dxs
            gather = x if column else dys[0]
            del self.calls[self.moves[gather]]
            for t in dxs if column else ys:
                del self.calls[self.moves[t]], self.calls[self.merges[t]]
            self.parameters_for[x] = weights
            self.calls[forward[0]] = partial(self._project, x, ys)
            last = max(adjoints, key=self.order_by_phase[1].index)
            self.calls[last] = partial(self._adjoint, x, dys, grads, dst)
            self.extra_marks[last] = grads

    def _rows(self, t, weight):
        # The token axis can be non-leading in the Q/K adjoints and has a
        # different name for V. It is the one axis absent from the weight.
        features = leaves(self.g, weight)
        row, = [i for i, axis in enumerate(leaves(self.g, t)) if axis not in features]
        return self._view(t).movedim(row, 0).flatten(1)

    def _project(self, x, ys):
        from torchtitan.models.common.linear.async_linear import AsyncAllGatherLinear, AsyncLinearReduceScatter
        column = len(ys) > 1
        op = AsyncAllGatherLinear if column else AsyncLinearReduceScatter
        pg = dist.group.WORLD
        a = self._rows(x, self.parameters_for[x][0])
        # Row-parallel backward saves the activation. Isolate its version counter
        # from subsequent writes into the same AK arena.
        a = (a if column else a.clone()).detach().requires_grad_()
        w, rows = self.weights[self.layer, x]
        with torch.enable_grad():
            y = op.apply(a, w, None, pg, pg.group_name)
        self.pending_grad[self.layer, x] = a, w, y, rows
        for t, part in zip(ys, y.detach().split(rows, 1), strict=True):
            self._assign(t, part)

    def _adjoint(self, x, dys, grads, dst):
        a, w, y, rows = self.pending_grad.pop((self.layer, x))
        parts = [self._rows(t, g) for t, g in zip(dys, grads, strict=True)]
        dy = torch.cat(parts, 1) if len(parts) > 1 else parts[0]
        with torch.enable_grad():
            da, dw = torch.autograd.grad(y, (a, w), dy)
        self._assign(dst, da)
        for t, part in zip(grads, dw.split(rows, 0), strict=True):
            self._assign(t, part)

    def reset_stack(self, values):
        super().reset_stack(values)
        if self.source == "tt":
            self.weights = {}
            for i, arena in enumerate(self.arenas):
                self.bind(*arena, self.symm)
                for x, names in self.parameters_for.items():
                    parts = [self._view(w).flatten(0, -2) if len(names) > 1 else self._view(w).flatten(1) for w in names]
                    self.weights[i, x] = torch.cat(parts).requires_grad_(), [p.shape[0] for p in parts]

    def stack(self, mark=None):
        layers = range(len(self.arenas))
        for side, indices in enumerate((layers, reversed(layers))):
            src, dst = ("dX0", "dX1") if side else ("X1", "X0")
            for pos, i in enumerate(indices):
                self.layer = i
                self.bind(*self.arenas[i], self.symm)
                if pos:
                    box = self._edge(dst, self.plan.inputs)
                    self.write(self.L.tile(self.rank, dst, box), box, boundary)
                for k in self.order_by_phase[side]:
                    if k not in self.calls or k in self.fixed:
                        continue
                    if k in self.rotary and self.source == "ap" and pos:
                        continue
                    self.calls[k]()
                    if k in self.rotary and self.source == "ap":
                        t = self.plan.tasks[self.s1["nodes"][k]["tasks"][0]].tensor
                        for tl in self.L.tiles[self.rank, t]:
                            block = self.tensor(tl, self.rank)
                            for buffers in self.arenas[1:]:
                                self.bind(*buffers, self.symm)
                                self.tensor(tl, self.rank).copy_(block)
                            self.bind(*self.arenas[i], self.symm)
                    if mark:
                        ready = set(self.extra_marks.get(k, ()))
                        for j in self.s1["nodes"][k]["tasks"]:
                            ready.update(p.tensor for p in self.rp.writes[j]
                                         if p.tensor in self.plan.outputs and p.cov is None)
                        for t in sorted(ready):
                            mark(f"{'B' if side else 'F'} {i} {t}")
                boundary = self._view(src)
            self.symm.barrier()


def build(cs, values, symm, source):
    plan, schedule, _ = load("winner.json")
    world = dist.get_world_size()
    ex = Direct(cs, plan, schedule, Blocks(cs, *machine("h100x8")), dist.get_rank(), world)
    ex.prepare(source)
    ex.build(symm)
    ex.symm = symm
    ex.arenas = [symm.tensor((max(ex.L.size.values()),), torch.uint8) for _ in values]
    ex.reset_stack(values)
    return ex
