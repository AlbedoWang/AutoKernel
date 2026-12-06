"""IR D: time-indexed placement types (NOTES.md section 1).

A program gives every computed op a type: per iteration axis a Split -- the axis cut into equal blocks by an ordered
list of factors (major first), each factor bound to a mesh factor (the device's coordinate), to a phase (the loop's
counter), or free (every value) -- so the block an op works on is a function of (device, phase).  A phase factor may
be skewed by mesh factors: its digit is (r - p) mod size, r their composite coordinate (a rotation).  The mesh is the
product of its binary factors (a dim of size 2^k is k factors "<dim>.<k-1>" .. "<dim>.0"; a dim of size 2 keeps its
name), so a type may bind parts of one mesh dim to different axes.

Placements are derived: the type of tensor t read or written by op o is the projection of o's type onto t's axes
(renames applied); per mesh factor, an axis bound to it = Shard, none = Replicate, a contract axis of an output bound
to it = Partial; a phase-bound axis makes the block a function of the phase (time-indexed Shard / Partial: a
contract axis bound to a phase is accumulated over the loop).  A Loop is a phase variable (one or two nested levels)
shared by a convex set of ops.  Nothing here names an op, an axis or a pattern.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

from autokernel.mesh.ir import Mesh
from proto.ir_study.common.builders import block, make_box, merge_ivs
from proto.ir_study.common.cases import leaves

VIAS_IN = ("hoist", "stream", "rotate")          # a phase-dependent input produced outside the loop
VIAS_OUT = ("after", "drain", "chain")           # a partial over mesh factors produced inside a loop


@dataclass(frozen=True)
class Factor:
    size: int
    on: str | None = None           # a mesh factor or dim, a phase, or None (every block: free)
    skew: tuple = ()                # phase factors: mesh factors whose composite coordinate r gives digit (r - p) mod size


@dataclass(frozen=True)
class Split:
    factors: tuple                  # major -> minor; the product of their sizes is the number of blocks
    zigzag: bool = False            # block i of B = pieces i and 2B-1-i of 2B (a causal axis)
    prefix: bool = False            # the key axis of a causal op, unsplit: the keys its mask keeps for the region's
                                    # queries (a range that depends on the query block, hence on device and phase)


@dataclass(frozen=True)
class Loop:
    phases: tuple                   # ((name, size), ...): one or two levels, outer first
    members: tuple                  # ops, in topological order


@dataclass
class Program:
    case: str
    mesh: tuple
    types: dict                                       # op -> {axis: Split}; an absent op is replicated whole
    loops: tuple = ()
    resident: dict = field(default_factory=dict)      # parameter -> {axis: Split} (default: its first reader's need)
    via: dict = field(default_factory=dict)           # (class, op) -> VIAS_IN; class -> VIAS_OUT
    kernels: dict = field(default_factory=dict)       # op -> kernel label (same label in one loop: one launch)
    carried: frozenset = frozenset()                  # labels whose launch spans every phase of the loop
    choice: dict = field(default_factory=dict)        # G': class -> op
    name: str = ""
    fences: frozenset = frozenset()                   # ops before which every earlier task has ended (a barrier);
                                                      # elsewhere work not ordered by data may overlap


# ----------------------------------------------------------------------------------------------- mesh factors
def mesh_factors(mesh):
    """the binary factors of `mesh`, major first: name -> (dim, bit)"""
    out = {}
    for u, n in mesh:
        k = n.bit_length() - 1
        if n != 2 ** k or k == 0:
            raise ValueError(f"mesh dim {u} of size {n} is not a power of two > 1")
        for i in reversed(range(k)):
            out[u if k == 1 else f"{u}.{i}"] = (u, i)
    return out


def expand(mesh, factors):
    """factors with every mesh dim name replaced by its binary factors (a phase or free factor kept)"""
    mf, dims = mesh_factors(mesh), dict(mesh)
    out = []
    for f in factors:
        sk = tuple(x for s in f.skew for x in (_parts(mf, s) if s in dims else (s,)))
        if f.on in dims and f.on not in mf:
            if f.size != dims[f.on]:
                raise ValueError(f"factor {f}: dim {f.on} has size {dims[f.on]}")
            out += [Factor(2, x) for x in _parts(mf, f.on)]
        else:
            out.append(Factor(f.size, f.on, sk))
    return tuple(out)


def _parts(mf, u):
    return [x for x, (d, _) in mf.items() if d == u]


def normalize(mesh, typ):
    return {a: Split(expand(mesh, s.factors), s.zigzag, s.prefix) for a, s in typ.items()}


class Coords:
    """device -> coordinate of each binary mesh factor"""

    def __init__(self, mesh):
        self.mesh = Mesh(tuple(mesh))
        self.mf = mesh_factors(mesh)

    def of(self, dev, f):
        u, bit = self.mf[f]
        return (self.mesh.coord(dev, u) >> bit) & 1

    def composite(self, dev, fs):
        r = 0
        for f in fs:
            r = 2 * r + self.of(dev, f)
        return r


# ----------------------------------------------------------------------------------------------- regions
def digits(f, coords, dev, phase):
    if f.on is None:
        return range(f.size)
    if f.on in phase:
        p = phase[f.on]
        return [(coords.composite(dev, f.skew) - p) % f.size] if f.skew else [p]
    return [coords.of(dev, f.on)]


def intervals(split, n, coords, dev, phase):
    """the intervals of an axis of size n that `split` gives device dev at `phase`"""
    sizes = [f.size for f in split.factors]
    B = math.prod(sizes)
    out = []
    for ds in itertools.product(*(digits(f, coords, dev, phase) for f in split.factors)):
        i = 0
        for d, s in zip(ds, sizes):
            i = i * s + d
        out += block(i, B, n, split.zigzag)
    return merge_ivs(out)


def region(g, op, typ, coords, dev, phase):
    """the Box over op's axes that type `typ` gives dev at `phase`"""
    sp = g.op_by_name(op).spec
    r = {a: intervals(s, g.axes[a].size, coords, dev, phase) for a, s in typ.items() if not s.prefix}
    for a, s in typ.items():
        if s.prefix:
            q = r.get(sp["query_axis"], ((0, g.axes[sp["query_axis"]].size),))
            r[a] = ((0, q[-1][1]),)
    return make_box(g, r)


def phase_points(loop):
    """the loop's phase tuples in execution order (outer level major)"""
    names = [n for n, _ in loop.phases]
    return [dict(zip(names, p)) for p in itertools.product(*(range(s) for _, s in loop.phases))]


def tensor_type(g, op, typ, t, output=False):
    """the type of tensor t that op's type gives it (typing rule): the splits of the op axes t carries (renames
    applied), and for an output its partial part (the splits of its contract axes); factors on other axes leave t
    replicated along them, phases on other axes leave it stationary in them"""
    o = g.op_by_name(op)
    ren = o.spec.get("rename", {}).get(t, {})
    mine = {ren.get(x, x) for x in leaves(g, t)} | (set(o.out_contract(t)) if output else set())
    return frozenset((a, s) for a, s in typ.items() if a in mine)


# ----------------------------------------------------------------------------------------------- typing rules
def type_errors(g, mesh, op, typ, phases=()):
    """violations of the typing rules T1-T6 (NOTES.md section 1.3) by `typ` for `op` inside a loop over `phases`
    ((name, size), ...); [] = well typed"""
    o, mf, sizes = g.op_by_name(op), mesh_factors(mesh), dict(phases)
    bad, bound = [], {}
    for a, s in typ.items():
        if a not in o.iter_axes:
            bad.append(f"T1 {a} is not an axis of {op}")
            continue
        if g.axes[a].has("inner"):
            bad.append(f"T1 {a} is inner (addressed by offset): not splittable")
        B = math.prod(f.size for f in s.factors) * (2 if s.zigzag else 1)
        if g.axes[a].size % B:
            bad.append(f"T3 {a} of size {g.axes[a].size} does not split into {B} blocks")
        if s.zigzag and not g.axes[a].has("causal"):
            bad.append(f"T3 zigzag on {a}, which is not causal")
        if s.prefix and (s.factors or not o.spec.get("causal") or o.spec.get("key_axis") != a):
            bad.append(f"T3 prefix on {a}: only the unsplit key axis of a causal op")
        for f in s.factors:
            if f.on is None:
                continue
            if f.on in bound:
                bad.append(f"T2 {f.on} binds {bound[f.on]} and {a}")
            bound[f.on] = a
            if f.on in mf and f.size != 2:
                bad.append(f"T2 mesh factor {f.on} has size 2, not {f.size}")
            elif f.on not in mf and f.on not in sizes:
                bad.append(f"T4 {f.on} is neither a mesh factor nor a phase of {op}'s loop")
            elif f.on in sizes and f.size != sizes[f.on]:
                bad.append(f"T6 phase {f.on} has size {sizes[f.on]}, not {f.size}")
            if f.skew and f.on not in sizes:
                bad.append(f"T5 skew on {f.on}, which is not a phase")
    for a, s in typ.items():
        for f in s.factors:
            for x in f.skew:
                if x not in mf or bound.get(x) in (None, a):
                    bad.append(f"T5 skew factor {x} of {a} is not a mesh factor bound to another axis of {op}")
            if f.skew and 2 ** len(f.skew) != f.size:
                bad.append(f"T5 skew {f.skew} has {2 ** len(f.skew)} coordinates, the phase {f.size}")
    for p in sizes:
        if p not in bound:
            bad.append(f"T4 {op} is in the loop over {p} but does not iterate it")
    return bad


def loop_errors(g, computed, loops):
    """violations of the loop rules L1-L3: members convex, at most two levels, an op in at most one loop"""
    bad, seen = [], {}
    succ = {n: set() for n in computed}
    made = {t: n for n in computed for t in g.op_by_name(n).outputs}
    for n in computed:
        for t in g.op_by_name(n).inputs:
            if t in made:
                succ[made[t]].add(n)
    for lp in loops:
        if not 1 <= len(lp.phases) <= 2:
            bad.append(f"L2 {len(lp.phases)} levels")
        for n in lp.members:
            if n in seen:
                bad.append(f"L3 {n} in two loops")
            seen[n] = lp
        inside = set(lp.members)
        down = _reach(succ, inside) - inside
        up = _reach({n: {m for m in computed if n in succ[m]} for n in computed}, inside) - inside
        if down & up:
            bad.append(f"L1 loop {lp.members} not convex: {sorted(down & up)} leave and re-enter it")
    return bad


def _reach(succ, start):
    out, todo = set(start), list(start)
    while todo:
        for m in succ.get(todo.pop(), ()):
            if m not in out:
                out.add(m)
                todo.append(m)
    return out


def describe(prog):
    """the program as text: one line per op type, loops, residents, realizations, kernels"""
    def fs(s):
        def f(x):
            on = "*" if x.on is None else x.on
            sk = f"~{'.'.join(x.skew)}" if x.skew else ""
            return f"{on}{sk}:{x.size}"
        return "[" + " ".join(f(x) for x in s.factors) + "]" + ("z" if s.zigzag else "") + ("<" if s.prefix else "")

    def ts(t):
        return " ".join(f"{a}={fs(s)}" for a, s in sorted(t.items())) or "R"
    out = [f"program {prog.name} on {prog.mesh}"]
    out += [f"  loop {lp.phases}: {' '.join(lp.members)}" for lp in prog.loops]
    out += [f"  {op}: {ts(t)}" + (f"  kernel {prog.kernels[op]}" if op in prog.kernels else "")
            for op, t in prog.types.items()]
    out += [f"  resident {w}: {ts(t)}" for w, t in prog.resident.items()]
    out += [f"  via {k}: {v}" for k, v in prog.via.items()]
    out += [f"  fence before {o}" for o in sorted(prog.fences)]
    return "\n".join(out)
