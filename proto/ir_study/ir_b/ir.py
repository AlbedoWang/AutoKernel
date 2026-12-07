"""IR-B: space-time mapping -- per op a piecewise quasi-affine map (with floor / mod) from block coordinates to
(device per mesh dim, time vector, kernel launch).  Design and report: NOTES.md.

Blocks.  Every split axis a of op o carries a block index j_a written in mixed radix, digits most significant first
(AxisMap.digits); block j_a covers the interval [c |a| / n_a, (c + 1) |a| / n_a) of a, c the data position of j_a.
A digit is the quasi-affine function floor(j_a / r) mod b of j_a.

Theta_o (OpMap), every coordinate quasi-affine in the digits:
  device  mesh dim u of size S_u is factorized into mesh digits (OpMap.mesh_digits, sizes msd first); mesh digit
          (u, k) takes the value of the axis digit placed on it (Digit.to = ("mesh", u, k)); the coordinate along u is
          the mixed-radix number of u's digits.  A mesh digit no axis digit is placed on replicates the block along
          it (the map is then a relation, one block -> several devices).
  time    at most two levels.  Level l takes the value of the axis digit placed on it (("time", l)) minus, mod the
          digit's size P, the mixed-radix value of its skew mesh digits: t_l = (j - dev) mod P (a rotation / ring;
          the mod is what makes the map quasi-affine rather than affine).  Ops are ordered by a 2d+1 statement
          schedule (beta_0, t_1, beta_1, t_2): Program.nest groups ops that share their level-1 loop.
  kernel  a launch per (kernel label, device, time coordinates not in OpMap.carry).
  local   a digit placed nowhere puts several blocks on one device at one time (block-cyclic orders, intra-device
          blocking).
  pieces  AxisMap.fold (zigzag): the leading digit h (size 2) reflects the rest r, data position c = r (h = 0) or
          n - 1 - r (h = 1): the map is piecewise quasi-affine in c, two pieces.
Data placement over time and all communication are derived (lower.py): a block's inputs are fetched from their
producers (or forwarded from the device that read them in the op's previous time step: data flows along the image of
the reuse direction), partial results of split contraction axes fold by the op's merge algebra at the readers
("owner") or along the contributions' time order ("carry").
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

from autokernel.mesh.ir import Mesh
from proto.ir_study.common.builders import make_box
from proto.ir_study.common.cases import leaves

MESH, TIME, LOCAL = "mesh", "time", "local"
MERGES = ("owner", "carry")


@dataclass(frozen=True)
class Digit:
    size: int
    to: tuple                   # (MESH, dim, k) | (TIME, level) | (LOCAL,)
    skew: tuple = ()            # TIME only: ((dim, k), ...) mesh digits, a mixed-radix number in this order


@dataclass(frozen=True)
class AxisMap:
    digits: tuple               # Digit, most significant first
    fold: bool = False          # zigzag: the leading digit (size 2) reflects the rest

    @property
    def blocks(self):
        return math.prod(d.size for d in self.digits)


@dataclass(frozen=True)
class OpMap:
    axes: tuple                 # ((axis, AxisMap), ...) sorted by axis; an absent axis is not split
    mesh_digits: tuple          # per mesh dim: its digit sizes, most significant first
    merge: str = "owner"        # partial results fold at the readers ("owner") or along their time order ("carry")
    comm: tuple = ()            # ((input, level), ...): input fetched once per level-`level` iteration (0: before
                                # the op's time loops); any other input: per time group
    kernel: str = ""            # launch label ("" = the op's own)
    carry: tuple = ()           # time levels one launch spans

    def axis(self, a):
        return dict(self.axes).get(a)

    def digits(self):
        """((axis, Digit), ...) of every split axis"""
        return tuple((a, d) for a, am in self.axes for d in am.digits)

    def levels(self):
        return sum(1 for _, d in self.digits() if d.to[0] == TIME)


@dataclass
class Program:
    case: str
    mesh: tuple
    ops: dict                   # computed op -> OpMap
    choice: dict = field(default_factory=dict)      # G': class -> op (overrides Case.choice)
    nest: tuple = ()            # tuples of ops (contiguous in topological order) sharing their level-1 time loop
    params: dict = field(default_factory=dict)      # parameter (or resident parameter G' takes) -> None (starts
                                                    # where its readers need it) | axis (block-sharded along it over
                                                    # all devices in rank order)
    name: str = ""


@dataclass(frozen=True)
class Inst:
    devs: tuple                 # ranks computing the block (several: replicated)
    time: tuple                 # (t_1, t_2)
    region: object              # Box over the op's axes (causal key range clipped to the block's last query)
    masked: bool = False        # the causal mask removes every contribution: no compute, data passes through


def mixed(values, sizes):
    x = 0
    for v, s in zip(values, sizes):
        x = x * s + v
    return x


def mesh_problems(g, op, m, mesh):
    """the structural rules an OpMap violates on `mesh` (empty: well formed)"""
    o = g.op_by_name(op)
    bad = []
    names = [u for u, _ in mesh]
    if len(m.mesh_digits) != len(mesh) or any(math.prod(ds) != n for ds, (_, n) in zip(m.mesh_digits, mesh)):
        bad.append(f"mesh digits {m.mesh_digits} do not factorize {mesh}")
        return bad
    sizes = {(u, k): s for u, ds in zip(names, m.mesh_digits) for k, s in enumerate(ds)}
    placed, levels = {}, {}
    for a, am in m.axes:
        if a not in o.iter_axes or g.axes[a].has("inner"):
            bad.append(f"{a}: not a splittable axis of {op}")
        elif g.axes[a].size % am.blocks:
            bad.append(f"{a}: {am.blocks} blocks do not divide {g.axes[a].size}")
        if am.fold and (am.digits[0].size != 2 or am.digits[0].to != (LOCAL,) or not g.axes[a].has("causal")):
            bad.append(f"{a}: a fold needs a causal axis and a leading local digit of size 2")
        for d in am.digits:
            if d.to[0] == MESH:
                k = (d.to[1], d.to[2])
                if sizes.get(k) != d.size or k in placed:
                    bad.append(f"{a}: mesh digit {k} missing, of another size or placed twice")
                placed[k] = a
            elif d.to[0] == TIME:
                if d.to[1] not in (1, 2) or d.to[1] in levels:
                    bad.append(f"{a}: time level {d.to[1]} invalid or used twice")
                levels[d.to[1]] = d
            elif d.to != (LOCAL,) or d.skew:
                bad.append(f"{a}: digit target {d.to}")
    for lv, d in levels.items():
        if d.skew and (any(k not in sizes for k in d.skew) or math.prod(sizes[k] for k in d.skew) != d.size):
            bad.append(f"level {lv}: skew {d.skew} is not a mesh number of size {d.size}")
    for lv, d in levels.items():
        if any(k not in placed for k in d.skew):
            bad.append(f"level {lv}: skew by a replicated mesh digit")
    if 2 in levels and 1 not in levels:
        bad.append("time level 2 without level 1")
    if any(dict(m.axes).get(a) for a in o.contract_axes) and len(placed) < len(sizes):
        bad.append("a split contraction on a replicated op (contributions computed twice)")
    if m.merge not in MERGES:
        bad.append(f"merge {m.merge}")
    if any(not 0 <= lv <= len(levels) for _, lv in m.comm) or any(lv not in levels for lv in m.carry):
        bad.append("comm / carry levels outside the op's time levels")
    return bad


def instances(g, op, m, mesh):
    """every block of op under Theta_o; a fully masked causal block is kept with masked=True (its region unclipped)"""
    o = g.op_by_name(op)
    M = Mesh(tuple(mesh))
    names = [u for u, _ in mesh]
    dsize = {(u, k): s for u, ds in zip(names, m.mesh_digits) for k, s in enumerate(ds)}
    flat = [(a, am, i, d) for a, am in m.axes for i, d in enumerate(am.digits)]
    sp = o.spec if o.spec.get("causal") else {}
    out = []
    for vals in itertools.product(*(range(d.size) for *_, d in flat)):
        region, md, tv = {}, {}, {}
        for a, am in m.axes:
            vs = [v for (b, _, _, _), v in zip(flat, vals) if b == a]
            n = am.blocks
            if am.fold:
                r = mixed(vs[1:], [d.size for d in am.digits[1:]])
                c = r if vs[0] == 0 else n - 1 - r
            else:
                c = mixed(vs, [d.size for d in am.digits])
            size = g.axes[a].size
            region[a] = (c * size // n, (c + 1) * size // n)
            for v, d in zip(vs, am.digits):
                if d.to[0] == MESH:
                    md[(d.to[1], d.to[2])] = v
                elif d.to[0] == TIME:
                    tv[d.to[1]] = (v, d)
        time = []
        for lv in (1, 2):
            v, d = tv.get(lv, (0, None))
            s = mixed([md[k] for k in d.skew], [dsize[k] for k in d.skew]) if d is not None else 0
            time.append((v - s) % d.size if d is not None else 0)
        coords = []
        for u, ds in zip(names, m.mesh_digits):
            opts = [[md[(u, k)]] if (u, k) in md else range(s) for k, s in enumerate(ds)]
            coords.append([mixed(c, ds) for c in itertools.product(*opts)])
        devs = tuple(sorted(M.rank(c) for c in itertools.product(*coords)))
        masked = False
        if sp:
            q, k = sp["query_axis"], sp["key_axis"]
            q_hi = region.get(q, (0, g.axes[q].size))[1]
            lo, hi = region.get(k, (0, g.axes[k].size))
            masked = lo >= q_hi
            if not masked:
                region[k] = (lo, min(hi, q_hi))
        out.append(Inst(devs, tuple(time), make_box(g, {a: (iv,) for a, iv in region.items()}), masked))
    return out


def rotating(g, op, m, t):
    """input t of op changes with the op's time on a device: one of the axes it is read over has a time digit"""
    ren = g.op_by_name(op).spec.get("rename", {}).get(t, {})
    axes = {ren.get(a, a) for a in leaves(g, t)}
    return any(d.to[0] == TIME for a, d in m.digits() if a in axes)
