"""The spatial space of a coarse graph (the full-layer plan, M1, Stage 1's options): per MacroOp (coarsen.py) every
spatial macro family -- spatial digits only (no time digit, no local digit) over the macro's axes, space.spatials
(symmetric_dims: one listing order of an axis's digits across mesh dims); a causal axis's first digit zigzag or not
(ir.check_family rule C2, ir.py:98-102, allows zigzag on the first digit of any causal axis of any op), so every macro
whose spatial split is on a causal axis has both forms, the causal attention or not; consumer folds and replicated folds for plain sums -- priced:
  dur, saving   per device, coarsen.macro_compute_price (S1's compute and fusion formula on the macro's own tasks)
  prod_keys     exit class -> the exact interface its member writes (price._prod_key: per device the written box, its
                coverage, the replica) and the zigzag flags of the family's causal axes
  need_keys     external input class -> per member reading it the exact need (price._need_key: per device the box it
                fetches) and the zigzag flags
Pairs (class t, producer key, need key): price.pair -- lower.py's emission of the producer's member family (or the case
input, or a weight's 1/N start placement, space.param_options) and the reading members' families (a fused group: one
reader; the case output contract: one need key, a weight gradient's (Case.paired) one per start placement of its weight,
the gradient ending where that placement starts the weight), every other input everywhere, priced by S1 with both
realizations of legal transfers (CE and NCCL: price.realizations) -- in `procs`
processes, each kept as `compact` (what Stage 1 reads of its gaps). Inference can price missing attention rows
by geometry. Full-size paired training retains the measured-row requirement.
"""
from __future__ import annotations

import itertools
import time
from collections import defaultdict
from dataclasses import dataclass, replace
from multiprocessing import Pool

from autokernel.mesh.ir import Illegal, Mesh, Tiling
from autokernel.compiler.topology import remote
from autokernel.runtime.dispatch import capable_impls
from autokernel.compiler.ir.geometry import make_box
from autokernel.compiler.cost import Blocks
from autokernel.compiler.search.coarsen import macro_compute_price, member_family
from autokernel.compiler.ir.block import AxisSplit, OpMapping, blocks as digit_blocks, check_family, instantiate, values
from autokernel.compiler.search.price import CONTRACT, INPUT, _need_key, _prod_key, pair
from autokernel.compiler.search.space import param_options, spatials


@dataclass
class SpatialOption:
    macro: str
    splits: tuple                   # spatial digits only; a causal axis's first digit may be zigzag
    reduction: str
    dur: tuple                      # per device: compute net of the fusion saving
    saving: tuple                   # per device: the fusion saving
    prod_keys: dict                 # exit class -> key
    need_keys: dict                 # external input class -> key

    @property
    def fam(self):
        return OpMapping(self.macro, self.splits, self.reduction)


def zigzags(g, spatial):
    """the spatial tuple with every causal axis's first digit plain and zigzag (C2 divisibility applied)"""
    first = {}
    for i, d in enumerate(spatial):
        first.setdefault(d.axis, i)
    causal = [i for a, i in first.items() if g.axes[a].has("causal")]
    for flags in itertools.product((False, True), repeat=len(causal)):
        on = {i for i, f in zip(causal, flags) if f}
        yield tuple(AxisSplit(d.axis, d.n, d.role, d.shift, i in on) for i, d in enumerate(spatial))


def macro_digits(cg, macro, mesh, symmetric_dims=True):
    """every legal spatial digit tuple of the macro: space.spatials over its axes x zigzag, each member family
    passing ir.check_family"""
    g, dims = cg.case.g, dict(mesh)
    # Multi-part score support depends on the operand identity and inner axes, which no digit can cut.
    for name in macro.ops:
        op = g.op_by_name(name)
        if op.spec.get("score_parts") and not capable_impls(g, op, Tiling("mesh", name, ())):
            return
    for spatial in spatials(g, list(macro.axes), mesh, symmetric_dims):
        for digits in zigzags(g, spatial):
            try:
                for f in member_family(cg, macro, OpMapping(macro.name, digits)).values():
                    check_family(g, dims, f)
            except Illegal:
                continue
            yield digits


def option(cg, macro, digits, mesh, blocks):
    g, M = cg.case.g, Mesh(tuple(tuple(d) for d in mesh))
    fam = OpMapping(macro.name, digits)
    fams = member_family(cg, macro, fam)
    zig = tuple((d.axis, d.zigzag) for d in digits if g.axes[d.axis].has("causal"))
    slots = {op: instantiate(g, M, f) for op, f in fams.items()}
    dur, saving = macro_compute_price(cg, macro, fam, blocks, mesh)
    prod, need = {}, {}
    for t in macro.outputs:
        p = next(op for op in macro.ops if t in [cg.case.class_of[x] for x in g.op_by_name(op).outputs])
        o = g.op_by_name(p)
        out = next(x for x in o.outputs if cg.case.class_of[x] == t)
        prod[t] = (_prod_key(cg.case, M, fams[p], o, slots[p], out), zig)
    for t in macro.inputs:
        rd = [op for op in macro.ops if t in g.op_by_name(op).inputs]
        need[t] = (tuple(_need_key(g, M, fams[op], g.op_by_name(op), slots[op], t) for op in rd), zig)
    return SpatialOption(macro.name, digits, fam.reduction, dur, saving, prod, need)


def _options(cg, macro, mesh, blocks, symmetric_dims):
    for digits in macro_digits(cg, macro, mesh, symmetric_dims):
        try:
            base = option(cg, macro, digits, mesh, blocks)
        except Illegal as exc:
            if not remote(range(Mesh(mesh).world)):
                raise
            print("excluded spatial option", macro.name, digits, exc, flush=True)
            continue
        yield base
        prod = {}
        for t, ((op, merge, pieces), zig) in base.prod_keys.items():
            if merge is None:
                continue
            o = cg.case.g.op_by_name(op)
            out = next(x for x in o.outputs if cg.case.class_of[x] == t)
            if all(blocks.summed(o, out, p[1]) for slot in pieces for p in slot if p and p[1]):
                prod[t] = ((op, "replicated", pieces), zig)
        if prod:
            yield replace(base, reduction="replicated", prod_keys={**base.prod_keys, **prod})


_W = {}


def compact(pr):
    """the Pair with only what Stage 1 reads of its gaps (spatial_milp: milp._lags, the input and contract rows; M2c,
    the SpatialSpace's memory): per reader device the largest after_last gap from the latest producer devices and the
    largest after_first gap, keyed from one latest device; the largest tail gap from the latest devices; a case
    input's or weight's pair (no producer devices) as it is.  Every quantity those rows take is unchanged"""
    if pr is None or not pr.latest:
        return pr if pr is None else replace(pr, nccl=compact(pr.nccl))
    e0 = min(pr.latest)
    last, first = {}, {}
    for (e, d), v in pr.after_last.items():
        if e in pr.latest:
            last[e0, d] = max(last.get((e0, d), v), v)
    for (e, d), v in pr.after_first.items():
        first[e0, d] = max(first.get((e0, d), v), v)
    tail = [v for (e, _), v in pr.tail.items() if e in pr.latest]
    return replace(pr, after_last=last, after_first=first, tail={(e0, e0): max(tail)} if tail else {},
                   latest=frozenset((e0,)), nccl=compact(pr.nccl))


def _work(task):
    cg, mesh, blocks = _W["cg"], _W["mesh"], _W["blocks"]
    key, t, producer, readers, placement, contract = task
    seen = sum(blocks.fallback.values())
    try:
        pr = compact(pair(cg.case, mesh, t, blocks, producer, readers, placement, contract))
    except Illegal:
        pr = None
    return key, pr, sum(blocks.fallback.values()) - seen


class SpatialSpace:
    def __init__(self, cg, mesh, m, tab, symmetric_dims=True, procs=16, blocks=None):
        self.cg, self.case, self.g = cg, cg.case, cg.case.g
        self.mesh = tuple(tuple(d) for d in mesh)
        self.m, self.tab = m, tab
        self.blocks = blocks or Blocks(self.case, m, tab)
        t0 = time.time()
        self.options = {mc.name: list(_options(cg, mc, self.mesh, self.blocks, symmetric_dims))
                        for mc in cg.macros}
        self.option_seconds = time.time() - t0
        self.residents = {c: w for c, w in self.g.extraction.residents.items() if w in self.case.params}
        self.placements = {w: param_options(self.g, w, self.mesh) for w in self.case.params}
        self.prod, self.need = self._classes()
        t0 = time.time()
        tasks = []
        for t in self.need:
            for i, ps in self.prod.get(t, {}).items():
                for j, cs in self.need[t].items():
                    tasks.append(((t, i, j), t, *self._ends(t, ps[0], cs[0])))
        _W.update(cg=cg, mesh=self.mesh, blocks=self.blocks)
        seen = sum(self.blocks.fallback.values())
        if procs > 1:
            with Pool(procs) as pool:
                res = pool.map(_work, tasks, chunksize=max(1, len(tasks) // (procs * 8)))
        else:
            res = [_work(x) for x in tasks]
        self.pairs = {k: pr for k, pr, _ in res if pr is not None}
        if len(self.pairs) < len(res):
            print("excluded illegal transfers", len(res) - len(self.pairs), "of", len(res), flush=True)
        self.fallback = sum(f for _, _, f in res) + sum(self.blocks.fallback.values())
        self.option_fallback = sum(self.blocks.fallback.values()) - seen
        self.pair_seconds = time.time() - t0
        if self.case.paired and self.case.size != "small":
            assert self.fallback == 0, f"{self.fallback} attention pieces priced by the roofline (Blocks.fallback)"

    def readers(self, t):
        return [mc for mc in self.cg.macros if t in mc.inputs]

    def _classes(self):
        """class t -> {producer key: [(kind, macro or tensor, index)]}, t -> {need key: [(kind, macro, index)]}; kinds
        "macro" (option `index` of the macro), "place" (1/N start placement `index` of weight), INPUT, CONTRACT"""
        cs = self.case
        prod, need = defaultdict(lambda: defaultdict(list)), defaultdict(lambda: defaultdict(list))
        tensors = {t for mc in self.cg.macros for t in mc.inputs} | set(cs.outputs)
        for t in tensors:
            for mc in self.cg.macros:
                if t in mc.outputs:
                    for r, o in enumerate(self.options[mc.name]):
                        prod[t][o.prod_keys[t]].append(("macro", mc.name, r))
            w = self.residents.get(t, t if t in cs.params else None)
            for k, digits in enumerate(self.placements.get(w, ())):
                prod[t][("place", w, digits)].append(("place", w, k))
            if t in cs.inputs:
                prod[t][(INPUT, t)].append((INPUT, t, 0))
            for mc in self.readers(t):
                for r, o in enumerate(self.options[mc.name]):
                    need[t][o.need_keys[t]].append(("macro", mc.name, r))
            if t in cs.paired:                  # one contract per start placement of the gradient's weight
                for k in range(len(self.placements[cs.paired[t]])):
                    need[t][(CONTRACT, t, k)].append((CONTRACT, t, k))
            elif t in cs.outputs:
                need[t][(CONTRACT, t)].append((CONTRACT, t, 0))
        return {t: dict(v) for t, v in prod.items() if t in need}, {t: dict(v) for t, v in need.items()}

    def _ends(self, t, p, c):
        """(producer member OpMapping or None, reader OpMapping / fused readers or None, placement or None, the contract of a
        weight gradient's need key or None: its weight's start placement k, [(dev, Box)])"""
        producer = placement = readers = contract = None
        if p[0] == "macro":
            mc = self.cg.macro_by_name[p[1]]
            fams = member_family(self.cg, mc, self.options[p[1]][p[2]].fam)
            producer = next(f for op, f in fams.items()
                            if t in [self.case.class_of[x] for x in self.g.op_by_name(op).outputs])
        elif p[0] == "place":
            placement = (p[1], self.placements[p[1]][p[2]])
        if c[0] == "macro":
            mc = self.cg.macro_by_name[c[1]]
            fams = member_family(self.cg, mc, self.options[c[1]][c[2]].fam)
            rd = tuple(f for op, f in fams.items() if t in self.g.op_by_name(op).inputs)
            readers = rd if len(mc.ops) > 1 else rd[0]
        elif c[0] == CONTRACT and t in self.case.paired:
            digits, M = self.placements[self.case.paired[t]][c[2]], Mesh(self.mesh)
            contract = [(d, make_box(self.g, digit_blocks(self.g, digits, values(M, digits, d))))
                        for d in range(M.world)]
        return producer, readers, placement, contract

    def counts(self):
        """macro -> (options, distinct need keys over its inputs, distinct producer keys over its exits, pairs whose
        reader is it)"""
        out = {}
        for mc in self.cg.macros:
            opts = self.options[mc.name]
            need = sum(len({o.need_keys[t] for o in opts}) for t in mc.inputs)
            prod = sum(len({o.prod_keys[t] for o in opts}) for t in mc.outputs)
            keys = {o.need_keys[t] for o in opts for t in mc.inputs}
            pairs = sum(1 for (t, _, j) in self.pairs if t in mc.inputs and j in keys)
            out[mc.name] = (len(opts), need, prod, pairs)
        return out
