"""Interpret tile geometry identically on meta storage and bound device storage."""
import math
from collections import defaultdict

from autokernel.compiler.ir.geometry import ivs, project
from autokernel.compiler.physical.layout import axis_map


def _matrix_view(x, axes, rows, cols):
    """Collapse each axis group only when it is a single affine dimension."""
    if x is None or len(axes) != x.ndim or len(set(axes)) != x.ndim:
        return None
    dims = {key: (size, stride) for key, size, stride in zip(axes, x.shape, x.stride())}
    for group in (rows, cols):
        active = [(dims[key]) for key in group if dims[key][0] > 1]
        if any(s0 != n1*s1 for (_, s0), (n1, s1) in zip(active, active[1:])):
            return None
    m = math.prod(dims[key][0] for key in rows)
    n = math.prod(dims[key][0] for key in cols)
    result = x.permute([axes.index(key) for key in rows + cols]).view(m, n)
    a, b = result.stride()
    return result if (a == 1 and b >= m) or (b == 1 and a >= n) else None


def _shard_runs(targets):
    """Consecutive rank rows forming one affine view of a receiver tile."""
    targets.sort(key=lambda p: p[0])
    i = 0
    while i < len(targets):
        first, dst = targets[i]
        stop, step = i + 1, 0
        while stop < len(targets):
            rank, view = targets[stop]
            delta = view.storage_offset() - dst.storage_offset()
            if stop == i + 1:
                step = delta
            if (rank != first + stop - i or step <= 0 or delta != step * (stop - i)
                    or view.shape != dst.shape or view.stride() != dst.stride()):
                break
            stop += 1
        count = stop - i
        run = dst if count == 1 else dst.as_strided((count, *dst.shape), (step, *dst.stride()))
        yield first, count, run
        i = stop


class TileViews:
    """The backing storage supplies tensor(tile, rank). The view rules are independent of it."""

    def maps(self, tl, box, dense=False):
        """per axis the axis_map of box between tile tl and box's dense sorted order (dense: box -> tile)"""
        g = self.g
        return [axis_map(ivs(g, box, x), at, ivs(g, box, x)) if dense else axis_map(at, ivs(g, box, x), ivs(g, box, x))
                for x, at in zip(tl.axes, tl.atoms)]

    def view(self, tl, dev, box):
        """box of tile tl on dev as one strided view in the box's sorted order, or None"""
        mp = self.maps(tl, box)
        if any(len(m) != 1 for m in mp):
            return None
        v = self.tensor(tl, dev)
        for k, ((p, _, n),) in enumerate(mp):
            v = v.narrow(k, p, n)
        return v

    def fields(self, p):
        return p.buf

    def _ordered(self, tl, x):
        order = self.matrix_orders.get(id(tl))
        if order is None:
            return x
        return x.view([tl.shape[i] for i in order]).permute([order.index(i) for i in range(len(order))])

    def _gather_destinations(self, k, members):
        targets = defaultdict(list)
        for j in self.s1["nodes"][k]["tasks"]:
            mv = self.plan.tasks[j]
            if mv.dst != self.rank or (part := self.parts[0].get(j)) is None:
                continue
            t, box = mv.tensor, self.rp.reads[j][0][1]
            row = members.index(mv.src)
            tile = self.L.tile(self.rank, t, part)
            if part == box and (dst := self.view(tile, self.rank, part)) is not None:
                targets[id(tile)].append((row, dst))
            else:
                yield row, 1, (tile, t, box, part)
        for rows in targets.values():
            yield from _shard_runs(rows)

    def _matrix_axes(self, i):
        from autokernel.runtime.lib import _op_axes

        g, task = self.g, self.plan.tasks[i]
        op = g.op_by_name(task.op)
        if op.kind != "einsum" or len(op.inputs) != 2 or len(op.outputs) != 1 or op.spec.get("fn"):
            return None
        a, b, y = (_op_axes(g, op, t) for t in (*op.inputs, *op.outputs))
        k = [x for x in a if x in b]
        m, n = [x for x in a if x not in k], [x for x in b if x not in k]
        if not k or not m or not n or set(y) != set(m + n):
            return None
        return op, a, b, y, m, k, n

    def _matrix(self, i, packed=None):
        axes = self._matrix_axes(i)
        if axes is None:
            return None
        op, a, b, y, m, k, n = axes
        g, task = self.g, self.plan.tasks[i]
        p, = self.rp.writes[i]
        if p.cov is None:
            dst = self.view(self.L.tile(self.rank, p.tensor, p.box), self.rank, p.box)
        else:
            fields = self.fields(p)
            if len(fields) != 1:
                return None
            dst = self.tensor(fields[0], self.rank)
        out = _matrix_view(dst, y, m, n)
        if out is None:
            return None
        inputs = []
        for t, axes, r, c in zip(op.inputs, (a, b), (m, k), (k, n)):
            box = project(g, op, task.region, t)
            x = self.view(self.L.tile(self.rank, t, box), self.rank, box)
            v = _matrix_view(x, axes, r, c)
            if v is None and packed is not None and x is not None and len(set(axes)) == len(axes) == x.ndim:
                # Only a joined product can amortize this copy. Reuse shared inputs.
                key = t, box, tuple(r), tuple(c)
                if key not in packed:
                    order = r + c
                    dense = x.permute([axes.index(a) for a in order]).contiguous()
                    packed[key] = _matrix_view(dense, order, r, c)
                v = packed[key]
            if v is None or v.dtype != out.dtype:
                return None
            inputs.append(v)
        lhs, rhs = inputs
        if lhs.size(1) != rhs.size(0) or out.shape != (lhs.size(0), rhs.size(1)):
            raise ValueError("inconsistent GEMM views")
        return lhs, rhs, out
