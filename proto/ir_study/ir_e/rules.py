"""IR E, the space: the distribution rewrites as generators of e-graph nodes over the named-axis graph (Case.g), within
the shared bounds.  Nothing here names an op, an axis or a pattern: an op contributes its iteration axes (candidates:
not inner, size >= MIN_AXIS, as IR-0's mesh/candidates.py:13), which of them are causal, and its outputs' contract
axes.  NOTES.md section 3 states the rules and section 4 the counts derived from them.

Op nodes (tilings) are the closure of the empty tiling under
  split(axis, atom, position)      bind one mesh atom to a part of the axis's chain (atoms of an axis in rank order)
  loop(axis, kind, position)       a time level over the axis: a chunk loop (CHUNKS) or a rotation by atoms F bound to
                                   other axes of the op (2^|F| steps, the block visited shifted by F's coordinate)
  local(axis, size, position)      a strided block structure: a part covered whole, before a bound or timed part
  zigzag(axis)                     zigzag block order of a causal axis
Collect nodes per op output: local | reduce(target placement) when a contract axis is split over atoms | chain when a
level rotates over exactly the atoms that split the output's contract axes.  Supply nodes per (reader, input): hold /
fetch from the producer's value, rotate (a rotation level over an axis the input is read over), resident (fetch the
union, then hold), shared (the producer's stream when equal).
"""
from __future__ import annotations

import itertools
import math
from functools import lru_cache

from proto.ir_study.common.cases import leaves
from proto.ir_study.ir_e.tile import Part, Tiling, atoms

MIN_AXIS = 4                # IR-0's candidate axis size (mesh/candidates.py:13)
CHUNKS = (2, 4)             # unshifted chunk counts (the shared bound: 1, 2, 4 per time loop; 1 = no loop)
LOCALS = (2, 4, 8)          # strided local parts: products of mesh atom groups
MAX_LEVELS = 2              # time levels per op


def candidates(g, op):
    return tuple(a for a in op.iter_axes if not g.axes[a].has("inner") and g.axes[a].size >= MIN_AXIS)


def twos(n):
    """the exponent of 2 in n: how many binary splits an axis of size n takes"""
    return (n & -n).bit_length() - 1


def _sum_budget(g, a):
    """rule S: the binary budget of direct-sum axis a (that of its smallest component) when every component has
    >= MIN_AXIS elements, else None"""
    ax = g.axes[a]
    if ax.sum_of and all(g.axes[c].size >= MIN_AXIS for c in ax.sum_of):
        return min(twos(g.axes[c].size) for c in ax.sum_of)
    return None


def sum_axes(g, op):
    """rule S, the extension for packed projections (NOTES.md section 11.2; counted, never generated): the direct-sum
    axes of op's outputs that op does not contract and whose components all have >= MIN_AXIS elements -> their binary
    budget (a part over such an axis cuts every component, tile._block)"""
    return {a: b for y in op.outputs for a in leaves(g, y) if a not in op.contract_axes
            for b in [_sum_budget(g, a)] if b is not None}


def _with_sums(X, budget, extra):
    extra = {a: b for a, b in extra.items() if a not in X}
    return X + tuple(extra), {**budget, **extra}


def _axis_info(g, op, rule_s=False):
    X = candidates(g, op)
    causal = {a for a in X if g.axes[a].has("causal")}
    budget = {a: twos(g.axes[a].size) for a in X}
    if rule_s:
        X, budget = _with_sums(X, budget, sum_axes(g, op))
    return X, causal, budget


def _levels(X, sigma, nbits, levels=MAX_LEVELS, relaxed=False):
    """every list of time-level specs (axis, kind): kind = chunk size c, or the rotation atoms F (atoms bound to other
    axes, rank order; relaxed: any atom not bound to the axis -- a reader's view of a tensor whose other axes it
    drops)"""
    def kinds(a):
        other = [k for k in range(nbits) if sigma[k] != a and (relaxed or sigma[k] is not None)]
        out = [("c", c) for c in CHUNKS]
        for r in range(1, len(other) + 1):
            out += [("r", F) for F in itertools.combinations(other, r)]
        return out
    one = [(a, k) for a in X for k in kinds(a)]
    out = [()]
    for L in range(1, levels + 1):
        out += list(itertools.product(one, repeat=L))
    return out


def _size(kind):
    return kind[1] if kind[0] == "c" else 1 << len(kind[1])


@lru_cache(maxsize=None)
def n_chains(k, tbits, causal, budget, locals_=LOCALS):
    """the number of chains of an axis with k bound atoms and time parts of tbits binary digits each (tuple): the
    orders of its elements (atoms keep rank order), times an optional local part before a non-local element, times
    zigzag for a causal axis -- within the axis's binary budget"""
    j = len(tbits)
    if k + j == 0:
        return 1
    base = k + sum(tbits)
    orders = math.factorial(k + j) // math.factorial(k)
    total = 0
    for zz in ((0, 1) if causal else (0,)):
        room = budget - zz - base
        if room < 0:
            continue
        loc = sum(1 for s in locals_ if s.bit_length() - 1 <= room)
        total += orders * (1 + (k + j) * loc)
    return total


def count_space(X, causal, budget, nbits, levels=MAX_LEVELS, locals_=LOCALS, relaxed=False, where=None):
    """the number of canonical tilings over axes X: sum over atom assignments sigma and time specs of the product of
    per-axis chain counts (`where(sigma, spec)` restricts the sum)"""
    total = 0
    for sigma in itertools.product((None, *X), repeat=nbits):
        k = {a: sum(1 for s in sigma if s == a) for a in X}
        for spec in _levels(X, sigma, nbits, levels, relaxed):
            if where is not None and not where(sigma, spec):
                continue
            tb = {a: tuple(sorted(_size(kd).bit_length() - 1 for b, kd in spec if b == a)) for a in X}
            total += math.prod(n_chains(k[a], tb[a], a in causal, budget[a], locals_) for a in X)
    return total


def count_tilings(g, op, nbits, levels=MAX_LEVELS, locals_=LOCALS, where=None, rule_s=False):
    """|T_o|: the op nodes of op in the bounded space (rule_s: with rule S's axes)"""
    return count_space(*_axis_info(g, op, rule_s), nbits, levels, locals_, where=where)


def tilings(g, op, nbits, levels=MAX_LEVELS, locals_=LOCALS, rule_s=False):
    """every op node (canonical Tiling) of op in the bounded space, explicitly"""
    X, causal, budget = _axis_info(g, op, rule_s)
    for sigma in itertools.product((None, *X), repeat=nbits):
        for spec in _levels(X, sigma, nbits, levels):
            per = [list(_axis_chains(a, sigma, spec, a in causal, budget[a], locals_)) for a in X]
            for combo in itertools.product(*per):
                yield Tiling(tuple(sorted(c for c in combo if c is not None)))


def _axis_chains(a, sigma, spec, causal, budget, locals_=LOCALS):
    ats = [k for k, s in enumerate(sigma) if s == a]
    tps = [Part("t", _size(kd), kd[1] if kd[0] == "r" else (), lv) for lv, (b, kd) in enumerate(spec) if b == a]
    if not ats and not tps:
        yield None
        return
    base = len(ats) + sum(p.size.bit_length() - 1 for p in tps)
    for zz in ((False, True) if causal else (False,)):
        room = budget - zz - base
        if room < 0:
            continue
        n = len(ats) + len(tps)
        for slots in itertools.permutations(range(n), len(tps)):        # where the time parts sit
            seq, it = [], iter(ats)
            for i in range(n):
                seq.append(tps[slots.index(i)] if i in slots else Part("m", 2, (next(it),)))
            yield a, _merge(seq), zz
            for s in locals_:
                if s.bit_length() - 1 <= room:
                    for i in range(n):
                        yield a, _merge(seq[:i] + [Part("l", s)] + seq[i:]), zz


def _merge(seq):
    """canonical parts: consecutive mesh parts merged (their atoms concatenated)"""
    out = []
    for p in seq:
        if out and p.kind == "m" and out[-1].kind == "m":
            out[-1] = Part("m", out[-1].size * p.size, out[-1].atoms + p.atoms)
        else:
            out.append(p)
    return tuple(out)


def canonical(T):
    """a Tiling in canonical form: mesh parts split into single atoms and re-merged, consecutive locals merged,
    trailing locals dropped, empty chains dropped"""
    chains = []
    for a, ps, zz in T.chains:
        seq = []
        for p in ps:
            if p.kind == "m":
                seq += [Part("m", 2, (x,)) for x in p.atoms]
            elif p.kind == "l" and seq and seq[-1].kind == "l":
                seq[-1] = Part("l", seq[-1].size * p.size)
            else:
                seq.append(Part(p.kind, p.size, p.atoms, p.level) if p.kind == "t" else Part("l", p.size))
        while seq and seq[-1].kind == "l":
            seq.pop()
        if seq:
            chains.append((a, _merge(seq), bool(zz)))
    return Tiling(tuple(sorted(chains)))


def in_space(g, op, T, nbits, rule_s=False):
    """T (canonical) is an op node of op in the bounded space: the grammar of `tilings`, checked directly"""
    return _grammar(*_axis_info(g, op, rule_s), T, nbits)


def placement_in_space(g, axes, P, nbits):
    """P (canonical) is a value placement of a tensor over leaf `axes`: the grammar without time levels"""
    ok = _grammar(*tensor_axes(g, axes), P, nbits)
    return ok and not any(p.kind == "t" for _, ps, _ in P.chains for p in ps)


def _grammar(X, causal, budget, T, nbits):
    bound, levels = {}, {}
    for a, ps, zz in T.chains:
        if a not in X or (zz and a not in causal):
            return False
        ats = [x for p in ps if p.kind == "m" for x in p.atoms]
        if ats != sorted(ats) or sum(p.kind == "l" for p in ps) > 1 or ps[-1].kind == "l":
            return False
        if any(p.kind == "l" and p.size not in LOCALS for p in ps):
            return False
        if sum(p.size.bit_length() - 1 for p in ps) + zz > budget[a]:
            return False
        for x in ats:
            if x in bound:
                return False
            bound[x] = a
        for p in ps:
            if p.kind == "t":
                if p.level in levels:
                    return False
                levels[p.level] = (a, p)
    if sorted(levels) != list(range(len(levels))) or len(levels) > MAX_LEVELS or any(x >= nbits for x in bound):
        return False
    for a, p in levels.values():
        if p.atoms:
            if list(p.atoms) != sorted(p.atoms) or p.size != 1 << len(p.atoms) or \
                    any(bound.get(x) in (None, a) for x in p.atoms):
                return False
        elif p.size not in CHUNKS:
            return False
    return True


# ----------------------------------------------------------------------------------------------- rewrites (closure)
def rewrites(g, op, T, nbits):
    """the tilings one distribution rewrite makes from T (canonical), within the bounds"""
    X, causal, _ = _axis_info(g, op)
    used = {x for _, ps, _ in T.chains for p in ps if p.kind == "m" for x in p.atoms}
    nlev = sum(p.kind == "t" for _, ps, _ in T.chains for p in ps)
    chains = {a: (list(ps), zz) for a, ps, zz in T.chains}
    out = []

    def put(a, seq, zz):
        new = dict(chains)
        new[a] = (seq, zz)
        out.append(canonical(Tiling(tuple((b, tuple(s), z) for b, (s, z) in new.items()))))

    for a in X:
        seq, zz = chains.get(a, ([], False))
        flat = [q for p in seq for q in ([Part("m", 2, (x,)) for x in p.atoms] if p.kind == "m" else [p])]
        for i in range(len(flat) + 1):
            for x in range(nbits):                                              # split
                if x not in used:
                    put(a, flat[:i] + [Part("m", 2, (x,))] + flat[i:], zz)
            if nlev < MAX_LEVELS:                                               # loop: chunk or rotation
                others = [x for x in used if x not in {y for p in flat if p.kind == "m" for y in p.atoms}]
                kinds = [Part("t", c, (), nlev) for c in CHUNKS]
                kinds += [Part("t", 1 << r, F, nlev) for r in range(1, len(others) + 1)
                          for F in itertools.combinations(sorted(others), r)]
                for p in kinds:
                    put(a, flat[:i] + [p] + flat[i:], zz)
            for s in LOCALS:                                                    # local
                put(a, flat[:i] + [Part("l", s)] + flat[i:], zz)
        if a in causal and seq and not zz:                                      # zigzag
            put(a, flat, True)
    return [x for x in out if in_space(g, op, x, nbits)]


def closure(g, op, nbits):
    """the op nodes reachable from the unsplit op by the rewrites (breadth first)"""
    seen = {Tiling()}
    todo = [Tiling()]
    while todo:
        nxt = []
        for T in todo:
            for x in rewrites(g, op, T, nbits):
                if x not in seen:
                    seen.add(x)
                    nxt.append(x)
        todo = nxt
    return seen


# ----------------------------------------------------------------------------------------------- collect / supply
def split_atoms(op, T, y):
    """the atoms that split a contract axis of output y (its partials differ across them)"""
    return sorted(x for a, ps, _ in T.chains if a in op.out_contract(y) for p in ps if p.kind == "m" for x in p.atoms)


def collect_modes(g, op, T, y, nbits, placements):
    """the collect nodes of output y of op node T: local; reduce to each of `placements` (value placements of y) when
    a contract axis of y is split over atoms; chain when a level rotates over exactly those atoms"""
    split = split_atoms(op, T, y)
    out = [("local",)]
    if split:
        out += [("reduce", P) for P in placements]
        out += [("chain", p.level, p.atoms) for _, ps, _ in T.chains for p in ps
                if p.kind == "t" and sorted(p.atoms) == split]
    return out


def tensor_axes(g, axes, rule_s=False):
    """(candidate axes, causal ones, binary budgets) of a tensor's leaf axes (rule_s: with its rule-S axes)"""
    X = tuple(a for a in axes if not g.axes[a].has("inner") and g.axes[a].size >= MIN_AXIS)
    budget = {a: twos(g.axes[a].size) for a in X}
    if rule_s:
        X, budget = _with_sums(X, budget, {a: b for a in axes for b in [_sum_budget(g, a)] if b is not None})
    return X, {a for a in X if g.axes[a].has("causal")}, budget


def count_placements(g, axes, nbits, locals_=LOCALS, rule_s=False):
    """|P(t)|: value placements of a tensor over its leaf axes (the grammar without time levels)"""
    return count_space(*tensor_axes(g, axes, rule_s), nbits, 0, locals_)


def count_streams(g, axes, nbits, levels=MAX_LEVELS, locals_=LOCALS, rule_s=False):
    """an upper bound on the stream (per-step need) classes of a tensor: tilings over its own leaf axes whose
    rotations may use any atom not bound to the rotated axis (a reader binds those atoms to axes the tensor lacks)"""
    return count_space(*tensor_axes(g, axes, rule_s), nbits, levels, locals_, relaxed=True)


# ----------------------------------------------------------------------------------------------- signatures
def sig_key(T, mesh):
    """the op's part of the structural signature (common/signature.py): per mesh dim the axes bound by its atoms, and
    the loops (axis, dims of the shift atoms) -- symbolic, before causal normalization"""
    dims = atoms(mesh)
    bind = tuple((u, frozenset(a for a, ps, _ in T.chains for p in ps if p.kind == "m"
                               for x in p.atoms if dims[x] == u)) for u, _ in mesh)
    loops = frozenset((a, frozenset(dims[x] for x in p.atoms)) for a, ps, _ in T.chains for p in ps if p.kind == "t")
    return bind, loops


def count_sigs(g, op, mesh, rule_s=False):
    """distinct signature parts of op over its op nodes: atom assignments x time specs (chains do not enter)"""
    X, _, _ = _axis_info(g, op, rule_s)
    nbits = len(atoms(mesh))
    dims = atoms(mesh)
    out = set()
    for sigma in itertools.product((None, *X), repeat=nbits):
        bind = tuple((u, frozenset(sigma[x] for x in range(nbits) if dims[x] == u and sigma[x] is not None))
                     for u, _ in mesh)
        for spec in _levels(X, sigma, nbits):
            loops = frozenset((a, frozenset(dims[x] for x in kd[1]) if kd[0] == "r" else frozenset())
                              for a, kd in spec)
            out.add((bind, loops))
    return len(out)
