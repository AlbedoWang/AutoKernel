"""KernelPlan -> tile program.  Reads only the derived plan: roles and tiles (grid, serial,
whole, split), the stage structure with its contracts (independent max / sum fields, coupled rescales, pulled
finalize factors, nested inner stages), and the expression DAG.  Every MMA-shaped contraction (a sum whose operand
splits into a row side and a column side, kir._dot_operands) becomes an MMA statement; any other reduction a RED.
"""
from __future__ import annotations

import math
from dataclasses import replace as dc_replace

from autokernel.kernel.contract import Contract, _subtract_max
from autokernel.kernel.expr import (Cast, HOMOMORPHISMS, Binary, Concat, Const, Mask, Reduce, Restrict, Tensor, Unary, axes_of,
                                   mul_chain, mul_factors, struct_key)
from autokernel.kernel.kir import BoundaryTensor, Illegal, KernelPlan, _dot_operands, _grid_tile
from autokernel.kernel.tir import INF, Field, IndexedAxis, KProg, TStage, TStmt, TVal


def _direct_restriction(kg, node):
    """Bind a chain of slices along one physical axis to a single input read."""
    if not isinstance(node, Restrict) or node.part is None or kg.grouped:
        return None
    part = axis = node.part
    offset = 0
    while isinstance(node, Restrict):
        if node.part != axis or node.offset + kg.axes[node.part] > kg.axes[node.axis]:
            return None
        axis, offset = node.axis, offset + node.offset
        node = node.x
    if not isinstance(node, Tensor) or part in node.axes:
        return None
    mode = kg.inputs[node.name].mode.partition(":")[0]
    if mode in ("mat", "peer", "stream"):
        return node, (axis, part, offset)
    return None


def _masked_normalizers(kg):
    """Recognize exponentials of masked scores and the sums that normalize them."""
    nodes = kg.nodes()
    maxima = {r.id: r.x for r in nodes if isinstance(r, Reduce) and r.op == "max"
              and isinstance(r.x, Mask) and r.axis == r.x.col_axis}
    shifted, weights = {}, {}
    for node in nodes:
        if not isinstance(node, Unary) or node.fn not in HOMOMORPHISMS:
            continue
        factors = mul_factors(node.x)
        args = [x for x in factors if not isinstance(x, Const)]
        if len(args) != 1 or any(not 0 < x.value < math.inf for x in factors if isinstance(x, Const)):
            continue
        arg = args[0]
        if isinstance(arg, Mask):
            weights[node.id] = arg
            continue
        parts = _subtract_max(arg, maxima)
        if parts is not None:
            score, maximum = parts
            mask = maxima[maximum.id]
            if struct_key(score) == struct_key(mask):
                weights[node.id] = shifted[node.id] = mask
    denominators = {r.id: r.x.id for r in nodes if isinstance(r, Reduce) and r.op == "sum"
                    and r.x.id in weights and r.axis == weights[r.x.id].col_axis}
    return shifted, denominators


class _Ctx:
    """an emission context: the values already computed (expr id -> TVal) and the axes looped here"""

    def __init__(self, env, chunk):
        self.env = dict(env)
        self.chunk = dict(chunk)          # axis -> elements per iteration


class Lowering:
    def __init__(self, plan: KernelPlan):
        self.plan = plan
        self.kg = kg = plan.kg
        self.order = list(kg.order)
        self.cache = {}
        self.n = 0
        self.masked_shifts, self.masked_denominators = _masked_normalizers(kg)
        roles, gpu = plan.roles, plan.gpu
        self.ser = dict(gpu.serial)
        grid = [(t.axis, _grid_tile(gpu, t.axis)) for t in gpu.map if t.unit != "p" and roles.get(t.axis) in ("grid", "split")]
        ext = {}
        for a in self.order:
            r = roles.get(a, "whole")
            ext[a] = _grid_tile(gpu, a) if r in ("grid", "split") else kg.axes[a]
        split = (plan.split_axis, plan.split) if plan.split > 1 else None
        indexed = None
        if kg.grouped:
            from autokernel.kernel.lower_ops import GROUP_ROWS
            indexed = IndexedAxis(GROUP_ROWS, kg.grouped["ex"])
        self.P = KProg(kg, grid, split, ext, [], [], persistent=plan.persistent, cta=plan.cta,
                       raster=gpu.get("order", "natural"), gm=int(gpu.get("gm", 1) or 1), indexed=indexed,
                       merge_site=plan.merge.site if plan.merge is not None else "last_arriver",
                       cluster_m=gpu.get("cluster_m", 1))
        self.concat = {}

    # ------------------------------------------------------------------------------------------- helpers
    def axes(self, e):
        return tuple(a for a in self.order if a in axes_of(e, self.cache))

    def sort_axes(self, axs):
        return tuple(a for a in self.order if a in set(axs))

    def fresh(self, kind, axes, hint="v", dtype="fp32"):
        self.n += 1
        return TVal(f"{hint}{self.n}", kind, self.sort_axes(axes), dtype)

    def _whole_tile(self, axis, ctx):
        role = self.plan.roles.get(axis, "whole")
        return role in ("whole", "grid") and axis not in ctx.chunk and self.P.ext[axis] == self.kg.axes[axis]

    def _load(self, tensor, ctx, out, restriction=None):
        boundary = self.kg.inputs[tensor.name]
        axes = tensor.axes
        attr = dict(tensor=tensor.name, mover="peer" if boundary.mode == "peer" else "direct")
        if restriction is not None:
            axis, part, offset = restriction
            axes = tuple(part if a == axis else a for a in axes)
            attr.update(storage=tensor.axes, part=part, offset=offset)
        value = self.fresh("smem", axes, "t", boundary.dtype if boundary.dtype.startswith("int") else "fp32")
        indexed = self.P.indexed
        if indexed is not None and indexed.axis in axes:
            # Packed rows carry the group in their address range rather than a storage dimension.
            attr["axes"] = tuple(a for a in axes if a != indexed.group)
        else:
            attr["axes"] = axes
        out.append(TStmt("LOAD", value, (), attr))
        axis = next((a for a in axes if a in ctx.chunk), None)
        if axis is not None:
            self.P.streams.setdefault(axis, set()).add(tensor.name)
        elif tensor.name not in self.P.resident:
            self.P.resident.append(tensor.name)
        return value

    def _mask(self, value, mask, out):
        v = self.fresh("frag", value.axes + (mask.row_axis, mask.col_axis))
        out.append(TStmt("EW", v, (value,), dict(fn="mask", row=mask.row_axis, col=mask.col_axis,
                                                row_map=mask.row_map, col_map=mask.col_map, window=mask.window)))
        return v

    def _normalizes_masked_weights(self, denominator, numerator):
        weight = self.masked_denominators.get(denominator.id)
        if weight is None:
            return False
        for factor in mul_factors(numerator):
            if factor.id == weight:
                return True
            if (isinstance(factor, Reduce) and factor.op == "sum" and factor.axis == denominator.axis
                    and any(x.id == weight for x in mul_factors(factor.x))):
                return True
        return False

    def _nonzero_denominator(self, value, out):
        """The numerator of an empty masked normalization is zero. Divide it by one."""
        zero = self.fresh("frag", (), "c")
        empty = self.fresh("frag", value.axes)
        safe = self.fresh("frag", value.axes)
        out.extend((TStmt("CONST", zero, attr=dict(value=0.0)), TStmt("EW", empty, (value, zero), dict(fn="eq")),
                    TStmt("EW", safe, (value, empty), dict(fn="add"))))
        return safe

    def _product_operand(self, node, other, ctx, out):
        if not (isinstance(node, Unary) and node.fn == "inv" and self._normalizes_masked_weights(node.x, other)):
            return self.emit(node, ctx, out)
        value = self._nonzero_denominator(self.emit(node.x, ctx, out), out)
        inv = self.fresh("frag", value.axes)
        out.append(TStmt("EW", inv, (value,), dict(fn="inv")))
        return inv

    # ------------------------------------------------------------------------------------------- emission
    def emit(self, e, ctx, out):
        if e.id in ctx.env:
            return ctx.env[e.id]
        if isinstance(e, Tensor):
            v = self._load(e, ctx, out)
        elif isinstance(e, Const):
            v = self.fresh("frag", (), "c")
            out.append(TStmt("CONST", v, (), dict(value=e.value)))
        elif isinstance(e, Cast):
            x = self.emit(e.x, ctx, out)
            v = self.fresh("frag", x.axes)
            out.append(TStmt("EW", v, (x,), dict(fn="cast_" + e.dst_dtype)))
        elif isinstance(e, Unary):
            x = self.emit(e.x, ctx, out)
            if e.id in self.masked_shifts:
                # The subtraction can be -inf - -inf on an empty row. Mask it again before exp.
                x = self._mask(x, self.masked_shifts[e.id], out)
            v = self.fresh("frag", x.axes)
            out.append(TStmt("EW", v, (x,), dict(fn=e.fn)))
        elif isinstance(e, Binary):
            if e.op == "mul":
                a = self._product_operand(e.a, e.b, ctx, out)
                b = self._product_operand(e.b, e.a, ctx, out)
            else:
                a, b = self.emit(e.a, ctx, out), self.emit(e.b, ctx, out)
                if e.op == "div" and self._normalizes_masked_weights(e.b, e.a):
                    b = self._nonzero_denominator(b, out)
            v = self.fresh("frag", a.axes + b.axes)
            out.append(TStmt("EW", v, (a, b), dict(fn=e.op)))
        elif isinstance(e, Mask):
            v = self._mask(self.emit(e.x, ctx, out), e, out)
        elif isinstance(e, Concat):
            parts = tuple(a for a, _ in e.parts)
            if sum(self.kg.axes[a] for a in parts) != self.kg.axes[e.axis]:
                raise Illegal(f"concat components do not cover axis {e.axis}")
            if any(not self._whole_tile(a, ctx) for a in parts):
                raise Illegal("concat component storage must be whole in the tile")
            values = tuple(self.emit(x, ctx, out) for _, x in e.parts)
            dtype = ("int64" if any(x.dtype == "int64" for x in values) else "int32") \
                if all(x.dtype.startswith("int") for x in values) else "fp32"
            v = self.fresh("frag", self.axes(e), dtype=dtype)
            out.append(TStmt("EW", v, values, dict(fn="concat", axis=e.axis, parts=parts)))
        elif isinstance(e, Restrict):
            if e.offset + (1 if e.part is None else self.kg.axes[e.part]) > self.kg.axes[e.axis]:
                raise Illegal(f"restriction of {e.axis} does not contain {e.part} at offset {e.offset}")
            direct = _direct_restriction(self.kg, e)
            if direct is not None:
                tensor, restriction = direct
                v = self._load(tensor, ctx, out, restriction=restriction)
            else:
                if not self._whole_tile(e.axis, ctx):
                    raise Illegal("restriction source storage must be whole in the tile")
                x = self.emit(e.x, ctx, out)
                v = self.fresh("frag", self.axes(e), dtype=x.dtype)
                out.append(TStmt("EW", v, (x,), dict(fn="restrict", axis=e.axis, part=e.part, offset=e.offset)))
        elif isinstance(e, Reduce):
            if e.axis in ctx.chunk:
                raise Illegal(f"reduce over the looped axis {e.axis} outside its stage")
            v = self.chunk_reduce(e, e.x, ctx, out)
        else:
            raise TypeError(e)
        ctx.env[e.id] = v
        return v

    def chunk_reduce(self, red, operand, ctx, out):
        """Reduce(red.op, red.axis, operand) over the part of red.axis present in this context"""
        k = red.axis
        ext = ctx.chunk.get(k, self.P.ext[k])
        if k not in axes_of(operand, self.cache):
            v = self.emit(operand, ctx, out)
            if red.op == "max":
                return v
            c = self.fresh("frag", (), "c")
            out.append(TStmt("CONST", c, (), dict(value=float(ext))))
            w = self.fresh("frag", v.axes)
            out.append(TStmt("EW", w, (v, c), dict(fn="mul")))
            return w
        if red.op == "sum":
            fs = [f for f in mul_factors(operand) if not isinstance(f, Const)]
            consts = [f for f in mul_factors(operand) if isinstance(f, Const)]
            with_k = [f for f in fs if k in axes_of(f, self.cache)]
            without = [f for f in fs if k not in axes_of(f, self.cache)]
            d = None
            if len(with_k) >= 2:
                try:
                    d = _dot_operands(with_k, red, self.cache)
                except Illegal:
                    d = None
                if d is not None:
                    exA = set(axes_of(d["A"], self.cache)) - {k}
                    exB = set(axes_of(d["B"], self.cache)) - {k}
                    if not (exA - exB) or not (exB - exA):
                        d = None
            if d is not None and self.kg.numerics_version:
                if without or consts or len(with_k) != 2 or not all(self._bf16_operand(d[k]) for k in ("A", "B")):
                    d = None
            if d is not None:
                A = self.emit(d["A"], ctx, out)
                B = self.emit(d["B"], ctx, out)
                v = self.fresh("frag", tuple(a for a in A.axes + B.axes if a != k), "mma")
                out.append(TStmt("MMA", v, (A, B), dict(k=k)))
                rest = without + consts
                if rest:
                    f = self.emit(mul_chain(rest), ctx, out)
                    w = self.fresh("frag", v.axes + f.axes)
                    out.append(TStmt("EW", w, (v, f), dict(fn="mul")))
                    v = w
                return v
        x = self.emit(operand, ctx, out)
        v = self.fresh("frag", tuple(a for a in x.axes if a != k), "r")
        out.append(TStmt("RED", v, (x,), dict(op=red.op, along=k)))
        return v

    def _bf16_operand(self, node):
        if isinstance(node, Cast):
            return node.dst_dtype == "bf16"
        if isinstance(node, Tensor):
            return self.kg.inputs[node.name].dtype == "bf16"
        if isinstance(node, Restrict):
            return self._bf16_operand(node.x)
        if isinstance(node, Concat):
            return all(self._bf16_operand(x) for _, x in node.parts)
        return False

    # ------------------------------------------------------------------------------------------- stages
    def emit_roots(self, roots, ctx, out):
        for name, root in roots:
            v = self.emit(root, ctx, out)
            storage = v.axes
            mover = "direct"
            indexed = self.P.indexed
            if indexed is not None and indexed.axis in storage:
                storage = tuple(a for a in storage if a != indexed.group)
                mover = "indexed"         # sorted row -> token/slot pair via the inverse table
            attr = dict(tensor=name, axes=v.axes, storage=storage, mover=mover)
            if name in self.kg.point_stores:
                attr["point"] = self.kg.point_stores[name]
            out.append(TStmt("STORE", None, (v,), attr))

    def stage(self, axis, contract: Contract, inner, fin, chunk_outer, roots=()):
        """one serial loop folding `contract` over `axis` (inner: (inner_axis, inner contract) nested per
        iteration); fin: finals of earlier stages; chunk_outer: the enclosing loop's chunk axes"""
        tile = self.ser.get(axis, self.P.ext[axis])
        chunk = dict(chunk_outer)
        chunk[axis] = tile
        ctx = _Ctx(fin, chunk)
        fields, fvals = [], {}
        for a in contract.accs:
            span = self.sort_axes(axes_of(a.node, self.cache))
            if a.node.id in self.concat:
                # R-CONCAT: this sum accumulates into an earlier stage's field (x.w + (x.a).b: one
                # accumulator, the second contraction's loop folds into it)
                fvals[a.name] = TVal(self.concat[a.node.id][0], "field", span)
                continue
            if any(f.name == a.name for f in fields):
                continue                    # a structurally equal reduction (written twice in the graph): one field
            fields.append(Field(a.name, a.kind, span, -INF if a.kind == "max" else 0.0,
                                norm=a.norm.name if a.norm is not None else "", g=getattr(a, "g", "") or ""))
        fvals.update({f.name: TVal(f.name, "field", f.axes) for f in fields})
        default_depth = 4 if self.P.indexed is not None else 1
        S = TStage(axis, tile, self.P.ext[axis] if axis not in chunk_outer else chunk_outer[axis], fields, [], [], {},
                   contract, pipeline=int(self.plan.gpu.get("stages", default_depth)))
        if inner is not None:
            ia, ic = inner
            IS = self.stage(ia, ic, None, ctx.env, chunk)
            S.body.append(TStmt("LOOP", None, (), dict(stage=IS)))
            ctx.env.update(IS.finals)
        accs = contract.accs
        folded = set()                      # one fold per structural name (equal reductions share their field)
        for a in [x for x in accs if x.kind == "max"]:
            if a.name not in folded:
                folded.add(a.name)
                v = self.chunk_reduce(a.node, a.operand, ctx, S.body)
                coupled = list(dict.fromkeys(b.name for b in accs if b.norm is not None and b.norm.name == a.name))
                S.body.append(TStmt("FOLD", fvals[a.name], (v,), dict(field=a.name, kind="max", coupled=coupled,
                                                                      g=getattr(a, "_g", "exp"))))
            ctx.env[a.node.id] = fvals[a.name]                  # coupled operands use the updated max
        for a in [x for x in accs if x.kind == "sum"]:
            if a.name in folded:
                continue
            folded.add(a.name)
            v = self.chunk_reduce(a.node, a.operand, ctx, S.body)
            S.body.append(TStmt("FOLD", fvals[a.name], (v,), dict(field=fvals[a.name].name, kind="sum",
                                                                  norm=a.norm.name if a.norm is not None else "")))
        # outputs carrying the loop axis (relaxed plans): one chunk written per iteration
        self.emit_roots(roots, ctx, S.body)
        # finalize: pulled (loop-invariant) factors, evaluated with this contract's raw fields as the reduce values
        post = _Ctx(fin, chunk_outer)
        for a in accs:
            post.env[a.node.id] = fvals[a.name]
        finished = {}
        for a in accs:
            if a.pulled and a.name not in finished:
                f = self.emit(mul_chain(list(a.pulled)), post, S.post)
                w = self.fresh("frag", fvals[a.name].axes + f.axes, "fin")
                S.post.append(TStmt("EW", w, (fvals[a.name], f), dict(fn="mul")))
                finished[a.name] = w
            S.finals[a.node.id] = finished.get(a.name, fvals[a.name])
        return S

    def concat_pairs(self):
        """R-CONCAT sites: a root's add(X, Y) of two plain sum accumulators of different stages with the same axes, the
        earlier one (X) used nowhere else -> {Y's node id: (X's field name, the add's node id)}"""
        from autokernel.kernel.expr import Binary, children, walk
        plan = self.plan
        if plan.split > 1:
            return {}
        acc = {}
        for i, st in enumerate(plan.stages):
            for a in st.contract.accs:
                acc[a.node.id] = (i, a)
        nodes = walk(list(self.kg.roots.values()))
        parents = {}
        for n in nodes:
            for c in children(n):
                parents[c.id] = parents.get(c.id, 0) + 1
        for r in self.kg.roots.values():
            parents[r.id] = parents.get(r.id, 0) + 1
        out = {}
        for n in nodes:
            if not (isinstance(n, Binary) and n.op == "add" and n.a.id in acc and n.b.id in acc):
                continue
            (i, x), (j, y) = sorted([acc[n.a.id], acc[n.b.id]], key=lambda t: t[0])
            if i == j or x.kind != "sum" or y.kind != "sum" or x.pulled or y.pulled or x.norm is not None or \
                    y.norm is not None or set(axes_of(x.node, self.cache)) != set(axes_of(y.node, self.cache)) or \
                    parents.get(x.node.id, 0) != 1 or y.node.id in out:
                continue
            out[y.node.id] = (x.name, n.id)
        return out

    def run(self):
        plan, kg, P = self.plan, self.kg, self.P
        self.concat = self.concat_pairs()
        if plan.split > 1:
            last = plan.stages[-1].axis if plan.stages else None
            if last != plan.split_axis:
                raise Illegal("general engine: the split contraction must be the last stage")
        # outputs carrying a serial axis (relaxed plans) are written inside that axis' loop: the loop of its stage if
        # it is also reduced, else a concat loop of its own after the stages
        # an axis looped only as a stage's inner (nested) loop is held at full extent by the enclosing stage's
        # fields: an output carrying it is stored from those finals in the epilogue, not in a loop of its own
        inner_only = {st.inner_axis for st in plan.stages if st.inner} - {st.axis for st in plan.stages}
        serial = [a for a in self.order if plan.roles.get(a) == "serial" and a not in inner_only]
        in_loop, epi_roots = {}, []
        for name, root in list(kg.outputs.items()) + list(kg.stats.items()):
            lo = [a for a in serial if a in self.axes(root)]
            if len(lo) > 1:
                raise Illegal(f"{name}: written inside {len(lo)} serial loops (one supported)")
            if lo:
                in_loop.setdefault(lo[0], []).append((name, root))
            else:
                epi_roots.append((name, root))
        staged_axes = [st.axis for st in plan.stages]
        fin = {}
        if P.indexed is not None and not plan.stages:
            # A whole contraction still has a TMA load/fold stage. Its indexed K range can
            # span a different number of packed tiles for each group at runtime.
            from autokernel.kernel.contract import NotDerivable, derive_contract

            roots = tuple(kg.outputs.values())
            if len(roots) != 1 or not isinstance(roots[0], Reduce):
                raise Illegal("indexed whole-axis contraction needs one reduction root")
            root = roots[0]
            try:
                contract = derive_contract([root], root.axis, cache=self.cache)
            except NotDerivable as error:
                raise Illegal(str(error)) from error
            stage = self.stage(root.axis, contract, None, fin, {})
            P.stages.append(stage)
            fin.update(stage.finals)
        for i, st in enumerate(plan.stages):
            inner = (st.inner_axis, st.inner_contract) if st.inner else None
            roots = in_loop.pop(st.axis, [])
            if roots and i != len(plan.stages) - 1:
                raise Illegal(f"outputs written in the loop of {st.axis} must follow every other stage")
            S = self.stage(st.axis, st.contract, inner, fin, {}, roots)
            P.stages.append(S)
            fin.update(S.finals)
            for yid, (_, add_id) in self.concat.items():
                if yid in S.finals:
                    fin[add_id] = S.finals[yid]               # the shared field holds x + y
        for x, roots in in_loop.items():                       # pure output (concat) loops
            if x in staged_axes:
                raise Illegal(f"{x}: concat loop after its own stage")
            from autokernel.kernel.contract import Contract as _C
            S = self.stage(x, _C(x, [], ()), None, fin, {}, roots)
            P.stages.append(S)
        ctx = _Ctx(fin, {})
        self.emit_roots(epi_roots, ctx, P.epi)
        P.nvals = self.n
        return P


def lower_plan(plan: KernelPlan) -> KProg:
    program = Lowering(plan).run()
    names = []

    def fields(stages):
        for S in stages:
            names.extend(f.name for f in S.fields)
            fields(st.attr["stage"] for st in S.body if st.op == "LOOP")
    fields(program.stages)
    if len(names) != len(set(names)):
        raise Illegal("two accumulators of one kernel share a structural name")
    hooks = [h.partition(":") for h in sorted(plan.hooks) if h.split(":", 1)[0] in ("carry_in", "carry_out")]
    if not hooks:
        return program
    if program.indexed is not None:
        raise Illegal("indexed stages do not bind carry ports")
    inputs, dtypes = dict(program.kg.inputs), dict(program.kg.dtypes)
    for direction, _, axis in hooks:
        stages = [stage for stage in program.stages if not axis or stage.axis == axis]
        if len(stages) != 1 or not stages[0].fields:
            raise Illegal(f"{direction} needs one top-level contract stage with state")
        stage = stages[0]
        if direction == "carry_in" and program.split:
            raise Illegal("a carried state cannot seed multiple split parts")
        grid_axes = {a for a, _ in program.grid if not program.split or a != program.split[0]}
        for f in stage.fields:
            if not grid_axes <= set(f.axes):
                raise Illegal(f"carry field {f.name} must be private to a single grid tile")
            value = TVal(f.name, "field", f.axes)
            port = f"{direction}:{f.name}"
            if port in inputs or port in dtypes:
                raise Illegal(f"duplicate carry port {port}")
            dtypes[port] = "fp32"
            attr = dict(tensor=port, axes=f.axes, mover="direct")
            if direction == "carry_in":
                inputs[port] = BoundaryTensor(port, f.axes, "fp32")
                stage.pre.append(TStmt("LOAD", value, attr=attr))
            else:
                stage.post.append(TStmt("STORE", None, (value,), dict(attr, storage=f.axes)))
    return dc_replace(program, kg=dc_replace(program.kg, inputs=inputs, dtypes=dtypes))
