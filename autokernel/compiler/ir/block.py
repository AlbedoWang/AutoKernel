"""Block IR describes the placement and traversal of operator blocks.

A Program gives every computed op a task Family, where every weight starts, G' and fences.  A Family cuts the op's
iteration domain into blocks with digits -- splits of one axis, outer to inner in listed order -- and maps each block to
(device, time) by the digits' roles:
  a mesh dim   the digit's value is (part of) the device's coordinate on that dim: digits sharing a dim form it in mixed
               radix (listed order); a dim without digits replicates the family along it
  "t0" / "t1"  a time level (t0 outer): a device runs the family's blocks in slot order; a shifted time digit visits value
               (sigma - tau) mod n at slot tau, sigma the mixed-radix value of the spatial digits it names (rotation)
  "-"          local: the task covers every value (strided / cyclic blocks when outer to other digits of the axis)
An axis's leading run of spatial digits is one block index (mixed radix) distributed by block or zigzag; every later
digit cuts each interval of the block so far into n chunks.  A causal op's task computes only what its mask keeps (its
key range clipped to the visible intervals); a task the mask removes entirely does not exist.  Edges, communication, merges
and steps are not written: lower.py derives them from the families, the consumers' routes and the merge rules.
"""
from __future__ import annotations

import itertools
import math
from collections import defaultdict
from dataclasses import dataclass, replace

from autokernel.mesh.ir import Illegal
from autokernel.compiler.ir.geometry import block, chunk_of, cut_ivs, ivs, make_box, merge_ivs, visible_keys
from autokernel.compiler.ir.tasks import leaves

TIME = ("t0", "t1")
LOCAL = "-"
ROUTES = ("stream", "hoist", "relay")
MERGES = ("consumer", "chain", "replicated")


@dataclass(frozen=True)
class Digit:
    axis: str
    n: int
    role: str                   # a mesh dim | "t0" | "t1" | "-"
    shift: tuple = ()           # a time digit: indices (into Family.digits) of the spatial digits it is shifted by
    zigzag: bool = False        # on the axis's first digit: the leading block index distributed zigzag


@dataclass(frozen=True)
class Family:
    op: str
    digits: tuple = ()
    merge: str = "consumer"     # partial outputs: folded at the consumers' devices | passed along contributions in time
    kernel: str = "own"         # "own": a launch per task | "carry": one per device for all slots | "group:<name>"
    routes: tuple = ()          # ((input class, route), ...); unlisted inputs: "stream"

    def route(self, t):
        return dict(self.routes).get(t, "stream")


@dataclass(frozen=True)
class Program:
    families: tuple
    params: tuple = ()          # ((param, digits), ...): where a weight starts (spatial digits); unlisted: where it is read
    choice: tuple = ()          # ((class, op or resident parameter), ...): G' over case.choice
    fences: tuple = ()          # ops whose family starts after every task emitted before it


def is_spatial(d):
    return d.role not in TIME and d.role != LOCAL


def timed(digits):
    """[(index, digit)] of the time digits, outer level first"""
    return sorted(((i, d) for i, d in enumerate(digits) if d.role in TIME), key=lambda x: x[1].role)


def reads(g, op, t):
    """the op's names of input t's axes"""
    ren = op.spec.get("rename", {}).get(t, {})
    return {ren.get(x, x) for x in leaves(g, t)}


def relay_digit(g, fam, t):
    """(index, digit) of the shifted time digit over an axis of input t that a relay route of t follows: exactly one,
    and none of its shift digits on t's axes (the successor then needs exactly the block forwarded to it)"""
    axes = reads(g, g.op_by_name(fam.op), t)
    hit = [(i, d) for i, d in timed(fam.digits) if d.shift and d.axis in axes]
    if len(hit) != 1 or any(fam.digits[j].axis in axes for j in hit[0][1].shift):
        raise Illegal(f"C7 relay {t} -> {fam.op}: needs one shifted time digit over {t}'s axes, shifted by digits off "
                      f"them; has {hit}")
    return hit[0]


def whole_axes(op):
    """Axes unavailable for independent cuts. A paired square rotation is checked as a unit."""
    if op.kind == "scatter" and "shard_axes" in op.spec:
        return set(op.iter_axes) - set(op.spec["shard_axes"])
    if op.kind == "attention_bwd":
        return {op.spec["query_axis"], op.spec["key_axis"]}
    return set()


def _square_rotation(g, op, digits):
    """An aligned square leaf at every slot, either diagonal, fully visible or masked."""
    axes = whole_axes(op)
    if not axes or {d.axis for d in digits} != axes or len({g.axes[a].size for a in axes}) != 1:
        return False
    spatial, tick = digits[:-1], digits[-1]
    return (op.spec.get("causal") and spatial and all(is_spatial(d) and d.axis != tick.axis for d in spatial)
            and not any(d.zigzag for d in digits) and tick.role == TIME[0]
            and tick.shift == tuple(range(len(spatial))) and tick.n == math.prod(d.n for d in spatial))


def check_family(g, dims, fam):
    """the family's local rules C1-C7; raises Illegal naming the rule"""
    op = g.op_by_name(fam.op)
    whole = set() if _square_rotation(g, op, fam.digits) else whole_axes(op)
    per_axis = defaultdict(list)
    for i, d in enumerate(fam.digits):
        if d.axis not in op.iter_axes or g.axes[d.axis].has("inner") or d.axis in whole:
            raise Illegal(f"C1 {fam.op}: {d.axis} is not a non-inner iteration axis its leaf may split")
        if not (d.role in dims or d.role in TIME or d.role == LOCAL) or d.n < 2:
            raise Illegal(f"C1 {fam.op}: digit {d}")
        per_axis[d.axis].append(d)
    for a, ds in per_axis.items():
        if g.axes[a].size % (math.prod(d.n for d in ds) * (2 if ds[0].zigzag else 1)):
            raise Illegal(f"C2 {fam.op}: {a} ({g.axes[a].size}) does not split into {[d.n for d in ds]}")
        if any(d.zigzag for d in ds[1:]) or (ds[0].zigzag and not g.axes[a].has("causal")):
            raise Illegal(f"C2 {fam.op}: zigzag only on the first digit of a causal axis ({a})")
        if ds[-1].role == LOCAL:
            raise Illegal(f"C6 {fam.op}: a local digit is the last of {a}")
    for u, n in dims.items():
        ext = [d.n for d in fam.digits if d.role == u]
        if ext and math.prod(ext) != n:
            raise Illegal(f"C3 {fam.op}: digits on dim {u} make {math.prod(ext)}, not {n}")
    levels = [d.role for _, d in timed(fam.digits)]
    if levels != list(TIME[:len(levels)]):
        raise Illegal(f"C4 {fam.op}: time levels {levels}")
    for _, d in timed(fam.digits):
        ref = [fam.digits[j] for j in d.shift]
        if d.shift and (not all(is_spatial(r) and r.axis != d.axis for r in ref) or math.prod(r.n for r in ref) != d.n):
            raise Illegal(f"C5 {fam.op}: {d} shifted by {ref}")
    if fam.merge not in MERGES or not (fam.kernel in ("own", "carry") or fam.kernel.startswith("group:")):
        raise Illegal(f"C7 {fam.op}: merge {fam.merge} / kernel {fam.kernel}")
    if fam.kernel == "carry" and not levels:
        raise Illegal(f"C7 {fam.op}: a carried kernel needs a time digit")
    for t, r in fam.routes:
        if r not in ROUTES or t not in op.inputs:
            raise Illegal(f"C7 {fam.op}: route {t} {r}")
        if r == "relay":
            relay_digit(g, fam, t)


def spatial_values(mesh, digits, dev):
    """digit index -> value of every spatial digit on device dev"""
    val = {}
    for u in mesh.names:
        c = mesh.coord(dev, u)
        for i in reversed([i for i, d in enumerate(digits) if d.role == u]):
            val[i] = c % digits[i].n
            c //= digits[i].n
    return val


def radix(digits, idx, val):
    out = 0
    for j in idx:
        out = out * digits[j].n + val[j]
    return out


def values(mesh, digits, dev, tau=()):
    """digit index -> value of the block device dev runs at slot tau (local digits absent: every value)"""
    val = spatial_values(mesh, digits, dev)
    for (i, d), k in zip(timed(digits), tau):
        val[i] = (radix(digits, d.shift, val) - k) % d.n if d.shift else k
    return val


def blocks(g, digits, val):
    """axis -> intervals of the block with digit values `val`"""
    by_axis = defaultdict(list)
    for i, d in enumerate(digits):
        by_axis[d.axis].append(i)
    out = {}
    for a, idx in by_axis.items():
        size = g.axes[a].size
        run = list(itertools.takewhile(lambda i: is_spatial(digits[i]), idx)) or idx[:1]
        alts = []
        for vs in itertools.product(*(range(digits[i].n) if val.get(i) is None else (val[i],) for i in run)):
            alts.append(block(radix(digits, run, dict(zip(run, vs))), math.prod(digits[i].n for i in run), size,
                              digits[idx[0]].zigzag))
        for i in idx[len(run):]:
            vs = range(digits[i].n) if val.get(i) is None else (val[i],)
            alts = [chunk_of(iv, v, digits[i].n) for iv in alts for v in vs]
        out[a] = merge_ivs(x for iv in alts for x in iv)
    return out


def clip(g, op, box):
    """the part of a task's block its causal mask keeps; None when it keeps nothing"""
    sp = op.spec
    if not sp.get("causal"):
        return box
    q, k = sp["query_axis"], sp["key_axis"]
    keys = cut_ivs(ivs(g, box, k), visible_keys(sp, ivs(g, box, q)))
    return make_box(g, {**dict(box.ranges), k: keys}) if keys else None


def instantiate(g, mesh, fam):
    """[(tau, {dev: (block, computed region or None)})] in slot order: every device runs one block per slot"""
    op = g.op_by_name(fam.op)
    out = []
    for tau in itertools.product(*(range(d.n) for _, d in timed(fam.digits))):
        per = {}
        for dev in range(mesh.world):
            nominal = make_box(g, blocks(g, fam.digits, values(mesh, fam.digits, dev, tau)))
            per[dev] = (nominal, clip(g, op, nominal))
        out.append((tau, per))
    return out


def successor(mesh, digits, i, dev):
    """the device that runs, one slot of time digit i later, the block dev runs now: its shift value is one higher"""
    d = digits[i]
    val = spatial_values(mesh, digits, dev)
    sigma = (radix(digits, d.shift, val) + 1) % d.n
    for j in reversed(d.shift):
        val[j] = sigma % digits[j].n
        sigma //= digits[j].n
    coords = []
    for u in mesh.names:
        idx = [j for j, x in enumerate(digits) if x.role == u]
        coords.append(radix(digits, idx, val) if idx else mesh.coord(dev, u))
    return mesh.rank(tuple(coords))


def translate(prog, src, dst):
    """prog, written for case `src`, with the names of case `dst` (the same cut at another size): classes and e-graph
    alternatives carry shape hashes, so ops are matched by position in the case order (same kind and arity), tensors by
    op and input / output position, resident weights by their class; axes and the model's weights keep their names"""
    name = {}
    for x, y in zip(src.ops, dst.ops):
        a, b = src.g.op_by_name(x), dst.g.op_by_name(y)
        if (a.kind, len(a.inputs), len(a.outputs)) != (b.kind, len(b.inputs), len(b.outputs)):
            raise ValueError(f"{src.name}: op {x} has no counterpart in the {dst.size} case ({y})")
        name[x] = y
        name.update(zip(a.inputs, b.inputs))
        name.update((src.class_of[u], dst.class_of[v]) for u, v in zip(a.outputs, b.outputs))
    name.update((w, dst.g.extraction.residents[name[c]]) for c, w in src.g.extraction.residents.items() if c in name)
    fams = tuple(replace(f, op=name[f.op], routes=tuple((name[t], r) for t, r in f.routes)) for f in prog.families)
    return replace(prog, families=fams, params=tuple((name.get(w, w), d) for w, d in prog.params),
                   choice=tuple((name[c], name.get(n, n)) for c, n in prog.choice),
                   fences=tuple(name[op] for op in prog.fences))
