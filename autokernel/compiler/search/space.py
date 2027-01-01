"""The bounded space of Block IR (NOTES.md section 2), generated from the primitives only -- digits on an op's non-inner
iteration axes and their roles -- never from op names, axis names or shapes.

Bounds: a mesh dim takes no digit, one digit of its size, or two digits (different axes) whose extents from SPLITS
multiply to its size; at most MAX_TIME time digits, each unshifted with an extent from SPLITS (chunks) or shifted by a
non-empty set of the family's spatial digits on other axes (its extent their product: ring steps); a local digit
(extent from LOCALS) may precede an axis's other digits; a causal axis may be zigzag; merge / kernel / route knobs per
NOTES.md 1.2.  Time digits follow the spatial digits of their axis (chunks of the device's block); spatial digits of
one axis follow mesh order.

`skeletons` enumerates the signature-relevant part (spatial and time digits, divisibility applied; `spatials` its
spatial part); `multiplicity` counts the knobs of one skeleton analytically; `cores` / `family_options` enumerate the
same space explicitly (every object checked by ir.check_family), used to validate the counts on small ops and to sample
programs.
"""
from __future__ import annotations

import itertools
import math

from autokernel.mesh.ir import Illegal, Mesh
from autokernel.compiler.ir.tasks import leaves
from autokernel.compiler.ir.tasks import Compute
from autokernel.compiler.ir.signature import _op_structure
from autokernel.compiler.topology import remote
from autokernel.compiler.ir.block import (LOCAL, MERGES, TIME, AxisSplit, OpMapping, BlockProgram, check_family, instantiate, reads,
                                    timed, whole_axes)

SPLITS = (2, 4)
LOCALS = (2, 4, 8)
MAX_TIME = 2


def splittable(g, op, sums=False):
    """the axes a digit may split: non-inner iteration axes its library leaf does not run whole (ir.whole_axes);
    `sums`: also the direct-sum output axes of an einsum (the component-digit extension, NOTES.md 11.2: a digit cuts
    every component in proportional blocks)"""
    whole = whole_axes(op)
    return [a for a in op.iter_axes if a not in whole and (not g.axes[a].has("inner") or sums and op.kind == "einsum"
                                                         and g.axes[a].sum_of and a not in op.contract_axes)]


def two_adic(n):
    """the largest power of two dividing n"""
    return n & -n


def cap(g, a):
    """the largest power of two the digits on axis a may multiply to: of its size, of each component of a sum"""
    return min(two_adic(g.axes[c].size) for c in g.axes[a].sum_of or (a,))


def dim_options(X, n):
    """the digit lists one mesh dim of size n can take: none, one digit, two joined digits on different axes"""
    out = [()] + [((a, n),) for a in X]
    for e in SPLITS:
        if n % e == 0 and n // e in SPLITS:
            out += [((a1, e), (a2, n // e)) for a1 in X for a2 in X if a1 != a2]
    return out


def time_options(X, spatial):
    """(axis, extent, shift) of one time digit given the spatial digits"""
    out = [(a, n, ()) for a in X for n in SPLITS]
    for r in range(1, len(spatial) + 1):
        for q in itertools.combinations(range(len(spatial)), r):
            n = math.prod(spatial[j].n for j in q)
            out += [(a, n, q) for a in X if a not in {spatial[j].axis for j in q}]
    return out


def orders(spatial, symmetric_dims=True):
    """the listing orders of the spatial digits of one axis cut by several mesh dims (the axis's block index is their
    mixed radix in listed order): symmetric_dims, only the canonical one -- each axis's digits in the order of their
    dims' names, in the positions the axis's digits hold --; otherwise every order of every such axis.  The
    canonical order is the mesh order when the mesh lists its dims by name (common/cases.MESHES)"""
    slots = {}
    for i, d in enumerate(spatial):
        slots.setdefault(d.axis, []).append(i)
    multi = [ix for ix in slots.values() if len(ix) > 1]
    if symmetric_dims:
        out = list(spatial)
        for ix in multi:
            for i, d in zip(ix, sorted((spatial[i] for i in ix), key=lambda d: d.role)):
                out[i] = d
        yield tuple(out)
        return
    for perm in itertools.product(*(itertools.permutations(ix) for ix in multi)):
        out = list(spatial)
        for ix, p in zip(multi, perm):
            for i, j in zip(ix, p):
                out[i] = spatial[j]
        yield tuple(out)


def spatials(g, X, mesh, symmetric_dims=True):
    """every spatial digit tuple over axes X on mesh: per mesh dim one of dim_options, divisibility by cap applied, the
    digits of an axis cut by several dims in `orders`"""
    top = {a: cap(g, a) for a in X}
    for combo in itertools.product(*(dim_options(X, n) for _, n in mesh)):
        spatial = tuple(AxisSplit(a, e, u) for (u, _), ch in zip(mesh, combo) for a, e in ch)
        used = {a: 1 for a in X}
        for d in spatial:
            used[d.axis] *= d.n
        if any(top[a] % used[a] for a in X):
            continue
        yield from orders(spatial, symmetric_dims)


def _rotations(g, op, mesh):
    """Full-mesh rotations between independent, equally partitioned operand axes."""
    axes = [a for a in op.iter_axes if not g.axes[a].has("inner")]
    inputs = {a: {t for t in op.inputs if a in reads(g, op, t)} for a in axes}
    world = math.prod(n for _, n in mesh)
    for fixed in axes:
        if not inputs[fixed] or g.axes[fixed].size % world:
            continue
        spatial = tuple(AxisSplit(fixed, n, u) for u, n in mesh)
        for axis, n, shift in time_options(axes, spatial):
            if not shift or n != world or g.axes[axis].size != g.axes[fixed].size:
                continue
            if not inputs[axis] or inputs[axis] & inputs[fixed] or not {fixed, axis}.intersection(op.contract_axes):
                continue
            digits = spatial + (AxisSplit(axis, n, TIME[0], shift),)
            try:
                check_family(g, dict(mesh), OpMapping(op.name, digits))
            except Illegal:
                continue
            yield digits


def skeletons(g, op, mesh, sums=False, symmetric_dims=True):
    """every legal (spatial + time digits) tuple of op on mesh (no local digit, no zigzag); `sums`: splittable's;
    symmetric_dims: the spatial digits of an axis several mesh dims cut in one order only (`orders`)"""
    X = splittable(g, op, sums)
    if whole_axes(op):
        for ds in _rotations(g, op, mesh):
            if any(d.axis in whole_axes(op) for d in ds):
                yield ds
    top = {a: cap(g, a) for a in X}
    for spatial in spatials(g, X, mesh, symmetric_dims):
        used = {a: 1 for a in X}
        for d in spatial:
            used[d.axis] *= d.n
        opts = time_options(X, spatial)
        for k in range(MAX_TIME + 1):
            for ts in itertools.product(opts, repeat=k):
                u2 = dict(used)
                for a, n, _ in ts:
                    u2[a] *= n
                if any(top[a] % u2[a] for a in X):
                    continue
                yield spatial + tuple(AxisSplit(a, n, TIME[i], shift=q) for i, (a, n, q) in enumerate(ts))


def live_outputs(case, op):
    read = {t for n in case.ops for t in case.g.op_by_name(n).inputs}
    return [o for o in op.outputs if case.class_of[o] in read or case.class_of[o] in case.outputs]


def partial(case, op, digits):
    """some live output of op is left partial by a digit on one of its contract axes"""
    return any(d.axis in op.out_contract(o) for o in live_outputs(case, op) for d in digits)


def route_options(g, op, digits, t):
    """the routes input t may take under these digits: stream; hoist when the family has time digits (a need changes
    with time through t's axes or through a causal clip); relay per ir.relay_digit"""
    axes = reads(g, op, t)
    shifted = [d for _, d in timed(digits) if d.axis in axes and d.shift]
    relay = len(shifted) == 1 and not any(digits[j].axis in axes for j in shifted[0].shift)
    return ["stream"] + (["hoist"] if timed(digits) else []) + (["relay"] if relay else [])


def multiplicity(case, op, digits):
    """(layouts, rules): the digit tuples with this skeleton -- local digits x zigzag, divisibility applied per axis --
    and the rule choices per digit tuple -- merge rules x kernels x routes.  Families = layouts x rules."""
    g = case.g
    layouts = 1
    # Axes admitted only as an aligned rotation cannot take a local digit or zigzag.
    for a in {d.axis for d in digits} - whole_axes(op):
        size, used = g.axes[a].size, math.prod(d.n for d in digits if d.axis == a)
        zig = (1, 2) if g.axes[a].has("causal") else (1,)
        layouts *= sum(size % (used * e * z) == 0 for e in (1, *LOCALS) for z in zig)
    rules = (len(MERGES) if partial(case, op, digits) else 1) * (2 if timed(digits) else 1)
    for t in dict.fromkeys(op.inputs):
        rules *= len(route_options(g, op, digits, t))
    return layouts, rules


def op_signature(mesh, digits):
    """the signature entry (signature.py) of a non-causal op's family: per mesh dim the axes of its digits; per axis
    with time digits one loop (axis, the dims of their shift digits)"""
    loops = {}
    for _, d in timed(digits):
        loops.setdefault(d.axis, set()).update(digits[j].role for j in d.shift)
    return (tuple((u, frozenset(d.axis for d in digits if d.role == u)) for u, _ in mesh),
            frozenset((a, frozenset(S)) for a, S in loops.items()))


def op_entry(g, mesh, fam):
    """the family's signature entry: the closed rule for a non-causal op; for a causal op the entry signature.py's
    own per-op routine gives on the family's tasks (its causal fill -- a block also covers the keys after its last
    query and the queries before its first key -- and the tasks the mask removes change bindings and shifts)"""
    op = g.op_by_name(fam.op)
    if not op.spec.get("causal"):
        return op_signature(mesh, fam.splits)
    m = Mesh(tuple(mesh))
    tasks = [Compute(dev, fam.op, reg, k, "") for k, (_, per) in enumerate(instantiate(g, m, fam))
             for dev, (_, reg) in per.items() if reg is not None]
    bind, loops, _ = _op_structure(g, m, fam.op, tasks)
    return bind, loops


def canon(digits):
    """a digit tuple up to the listing order of digits on different axes and dims: per axis its digits outer to inner
    (extent, role, zigzag, shift digits in radix order), per mesh dim the axes of its digits in radix order"""
    per_axis, per_dim = {}, {}
    for d in digits:
        per_axis.setdefault(d.axis, []).append((d.n, d.role, d.zigzag, tuple((digits[j].axis, digits[j].n,
                                                                               digits[j].role) for j in d.shift)))
        if d.role not in TIME and d.role != LOCAL:
            per_dim.setdefault(d.role, []).append(d.axis)
    return (frozenset((a, tuple(v)) for a, v in per_axis.items()), frozenset((u, tuple(v)) for u, v in per_dim.items()))


_SKELETONS = {}


def contains(case, mesh, fam):
    """the generated space holds family `fam`: legal, its local digits from LOCALS each first on its axis, its digits
    without them and without zigzag a generated skeleton, its rules among family_options'"""
    g = case.g
    op = g.op_by_name(fam.op)
    check_family(g, dict(mesh), fam)
    first = {}
    for i, d in enumerate(fam.splits):
        first.setdefault(d.axis, i)
    loc = [i for i, d in enumerate(fam.splits) if d.role == LOCAL]
    if any(fam.splits[i].n not in LOCALS or first[fam.splits[i].axis] != i for i in loc):
        return False
    keep = [i for i in range(len(fam.splits)) if i not in loc]
    sk = tuple(AxisSplit(d.axis, d.n, d.role, tuple(keep.index(j) for j in d.shift)) for d in (fam.splits[i] for i in keep))
    key = (case.model, case.size, fam.op, tuple(mesh))      # op names repeat across the traced models
    if key not in _SKELETONS:
        _SKELETONS[key] = {canon(x) for x in skeletons(g, op, mesh)}
    if canon(sk) not in _SKELETONS[key]:
        return False
    return any(canon(f.splits) == canon(fam.splits) and (f.reduction, f.kernel, dict(f.routing)) ==
               (fam.reduction, fam.kernel, dict(fam.routing)) for f in family_options(case, op, fam.splits))


# ----------------------------------------------------------------------------------------------- closed forms
def skeletons_closed(x, mesh):
    """skeletons of an op with x splittable axes when no divisibility binds: sum over the spatial digit lists P of
    1 + tau + tau^2, tau(P) = 2x + sum over non-empty Q in P of (x - |axes of Q|)"""
    X = range(x)
    out = 0
    for combo in itertools.product(*(dim_options(X, n) for _, n in mesh)):
        axes = [a for ch in combo for a, _ in ch]
        tau = 2 * x + sum(x - len({axes[j] for j in q}) for r in range(1, len(axes) + 1)
                          for q in itertools.combinations(range(len(axes)), r))
        out += 1 + tau + tau * tau
    return out


def skeletons_flat(x):
    """skeletons_closed on a 1-D mesh of 8: (1 + 2x + 4x^2) + x (1 + t1 + t1^2) + 2x(x-1) (1 + t2 + t2^2), t1 = 3x - 1
    (one digit), t2 = 5x - 4 (two joined digits)"""
    t1, t2 = 3 * x - 1, 5 * x - 4
    return 1 + 2 * x + 4 * x * x + x * (1 + t1 + t1 * t1) + 2 * x * (x - 1) * (1 + t2 + t2 * t2)


def signatures_closed(x, mesh):
    """distinct op entries when no divisibility binds: sum over per-dim binding sets B (none, one axis, two axes on a
    dim of size >= 4) of 1 + sum_a w_a + sum_{a<b} w_a w_b (at most two loop axes), w_a = 2^|D_a| shift-dim sets of a
    loop over a, D_a = the dims binding some axis other than a (non-causal ops)"""
    X = range(x)
    per_dim = [[frozenset()] + [frozenset((a,)) for a in X] +
               ([frozenset(c) for c in itertools.combinations(X, 2)] if n >= 4 else []) for _, n in mesh]
    out = 0
    for B in itertools.product(*per_dim):
        w = [2 ** sum(bool(b - {a}) for b in B) for a in X]
        out += 1 + sum(w) + sum(w[i] * w[j] for i, j in itertools.combinations(range(x), 2))
    return out


# ----------------------------------------------------------------------------------------------- explicit space
def cores(g, op, mesh):
    """every legal digit tuple of op with local digits and zigzag, each checked by ir.check_family"""
    dims = dict(mesh)
    for sk in skeletons(g, op, mesh):
        axes = list(dict.fromkeys(d.axis for d in sk))
        per_axis = [[(e, z) for e in (None, *LOCALS) for z in ((False, True) if g.axes[a].has("causal") else (False,))]
                    for a in axes]
        for choice in itertools.product(*per_axis):
            loc = tuple(AxisSplit(a, e, LOCAL) for a, (e, _) in zip(axes, choice) if e)
            digits = loc + tuple(AxisSplit(d.axis, d.n, d.role, tuple(j + len(loc) for j in d.shift)) for d in sk)
            zig = {a for a, (_, z) in zip(axes, choice) if z}
            first = {}
            for i, d in enumerate(digits):
                first.setdefault(d.axis, i)
            digits = tuple(AxisSplit(d.axis, d.n, d.role, d.shift, zigzag=d.axis in zig and first[d.axis] == i)
                           for i, d in enumerate(digits))
            try:
                check_family(g, dims, OpMapping(op.name, digits))
            except Illegal:
                continue
            yield digits


def family_options(case, op, digits):
    """every OpMapping over one digit tuple: merge rules x kernels x routes"""
    g = case.g
    merges = MERGES if partial(case, op, digits) else ("consumer",)
    kernels = ("own", "carry") if timed(digits) else ("own",)
    ins = list(dict.fromkeys(op.inputs))
    for m, k in itertools.product(merges, kernels):
        for rs in itertools.product(*(route_options(g, op, digits, t) for t in ins)):
            yield OpMapping(op.name, digits, m, k, tuple((t, r) for t, r in zip(ins, rs) if r != "stream"))


def param_options(g, w, mesh):
    """Shard matrices over the mesh. Across hosts, vectors must use at least one nontrivial dimension."""
    multi_host = remote(range(math.prod(n for _, n in mesh)))
    X = [a for a in leaves(g, w) if not g.axes[a].has("inner")]
    out = []
    for combo in itertools.product(*([(a,) for a in X] for _ in mesh)):
        digits = tuple(AxisSplit(a, n, u) for (u, n), ch in zip(mesh, combo) for a in ch)
        if all(g.axes[a].size % math.prod(d.n for d in digits if d.axis == a) == 0 for a in X):
            # The two mixed-radix orders give different peers contiguous subtiles.
            out.extend(orders(digits, symmetric_dims=False) if multi_host else (digits,))
    if len(g.tensors[w].axes) == 1:
        if multi_host:
            for k in range(1, len(mesh)):
                for dims in itertools.combinations(mesh, k):
                    extent = math.prod(n for _, n in dims)
                    if extent > 1:
                        out.extend(tuple(AxisSplit(a, n, u) for u, n in dims)
                                   for a in X if g.axes[a].size % extent == 0)
        else:
            out.append(())
    return out


def sample_family(case, op, mesh, rng):
    """a uniformly random skeleton's family with random knobs (rejection over the explicit construction)"""
    g, dims = case.g, dict(mesh)
    X = splittable(g, op)
    while True:
        combo = [rng.choice(dim_options(X, n)) for _, n in mesh]
        spatial = tuple(AxisSplit(a, e, u) for (u, _), ch in zip(mesh, combo) for a, e in ch)
        opts = time_options(X, spatial)
        ts = [rng.choice(opts) for _ in range(rng.randrange(MAX_TIME + 1))]
        digits = spatial + tuple(AxisSplit(a, n, TIME[i], shift=q) for i, (a, n, q) in enumerate(ts))
        if rng.random() < 0.3 and digits:
            a = rng.choice([d.axis for d in digits])
            loc = AxisSplit(a, rng.choice(LOCALS), LOCAL)
            digits = (loc,) + tuple(AxisSplit(d.axis, d.n, d.role, tuple(j + 1 for j in d.shift)) for d in digits)
        fams = list(family_options(case, op, digits))
        fam = rng.choice(fams)
        try:
            check_family(g, dims, fam)
        except Illegal:
            continue
        return fam


def sample_program(case, mesh, rng, order):
    """a random program over the computed ops `order` (G' = case.choice), every weight where it is read"""
    return BlockProgram(tuple(sample_family(case, case.g.op_by_name(op), mesh, rng) for op in order))
