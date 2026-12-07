"""The bounded space of IR D (NOTES.md section 4): the per-op types generated from the primitives, the counting formula
that `generate` is checked against, signature projections, objects to price and the MILP size.

Bounds.  The mesh as its F binary factors (F = 3 on every mesh of the study, W = 2^F devices).  A type of op o:
  sigma     every binary mesh factor -> a splittable axis of o (not inner) or replicate; per axis a layout: compact (an
            order of its factors, major first) or rank-aligned (the mesh's rank order, the digits of factors not on the
            axis free; offered when that leaves a free digit before a bound one);
  phases    0, 1 or 2 levels, each (axis, kind, position): kind = a chunk loop of size c in CHUNKS, or a rotation of size
            2^|S| skewed by a non-empty set S of mesh factors bound to other axes of o; position major (the phase factor
            first), minor (last; the first phase placed minor gets a free factor completing the axis to W blocks) or,
            for a rotation over a run of consecutive factors on a rank-aligned or factor-free axis, rank (in the run's
            slot of the rank order);
  zigzag    on a causal axis that carries a factor (mesh or phase);
  prefix    an unsplit key axis of a causal op reads the prefix its mask keeps, or everything;
legal when every axis's factor sizes (x2 with zigzag) multiply to a divisor of its size.  Free factors are normalized
(adjacent ones merged, trailing ones dropped) and duplicates removed.  The closed formula count_types counts the compact
layouts (generate(rank=False)); enum_count counts everything.  Nothing names an op, an axis or a shape: the primitives
are split / bind / skew / loop over the op's own axes.
"""
from __future__ import annotations

import itertools
import math
from collections import Counter
from functools import lru_cache

from proto.ir_study.common.cases import leaves
from proto.ir_study.ir_d.ir import Factor, Split, mesh_factors, normalize
from proto.ir_study.ir_d.lower import computed

CHUNKS = (2, 4)
LEVELS = 2
POSITIONS = ("major", "minor")
PHASES = ("p1", "p2")


def splittable(g, op, sums=False):
    """the axes a type of op may split: not inner.  sums: also a direct sum op does not contract whose components all
    split in two, split component by component (the extension of NOTES.md 11.3; counted by the formulas only, not
    generated)"""
    o = g.op_by_name(op)
    return tuple(a for a in o.iter_axes if not g.axes[a].has("inner")
                 or sums and g.axes[a].sum_of and a not in o.contract_axes and size(g, a) % 2 == 0)


def size(g, a):
    """the size the split must divide: a direct sum is split component by component, so the gcd of its components"""
    x = g.axes[a]
    return math.gcd(*(g.axes[p].size for p in x.sum_of)) if x.sum_of else x.size


def causal_key(g, op):
    sp = g.op_by_name(op).spec
    return sp.get("key_axis") if sp.get("causal") else None


# ----------------------------------------------------------------------------------------------- the generator
def _consecutive(F, S):
    i = sorted(F.index(f) for f in S)
    return i == list(range(i[0], i[0] + len(i)))


def _rank_list(F, mine, rot=None):
    """the axis cut in the mesh's rank order: each binary factor's digit bound (a factor of this axis), rotated (in
    the skew of the phase `rot`, one slot for the run) or free"""
    out = []
    for f in F:
        if f in mine:
            out.append(Factor(2, f))
        elif rot is not None and f in rot.skew:
            if rot not in out:
                out.append(rot)
        else:
            out.append(Factor(2, None))
    return out


def normal(fs):
    """adjacent free factors merged, trailing ones dropped (they do not change the blocks)"""
    out = []
    for f in fs:
        if f.on is None and out and out[-1].on is None:
            out[-1] = Factor(out[-1].size * f.size, None)
        else:
            out.append(f)
    while out and out[-1].on is None:
        out.pop()
    return tuple(out)


def _level_choices(axes, on, bound, chunks, F, rankable):
    for x in axes:
        pool = [f for f in bound if f not in on[x]]
        kinds = [(c, ()) for c in chunks] + [(2 ** k, S) for k in range(1, len(pool) + 1)
                                            for S in itertools.combinations(pool, k)]
        for size, skew in kinds:
            extra = ("rank",) if skew and x in rankable and _consecutive(F, skew) else ()
            for pos in POSITIONS + extra:
                yield x, size, skew, pos


def _place(base, on, cfg, F):
    """the factor lists of a phase configuration, or None when a rank-placed rotation is not the axis's first phase"""
    W = 2 ** len(F)
    lists = {a: list(fs) for a, fs in base.items()}
    for (x, size, skew, pos), name in zip(cfg, PHASES):
        f = Factor(size, name, skew)
        phased = any(y.on in PHASES for y in lists[x])
        if pos == "major":
            lists[x].insert(0, f)
        elif pos == "rank":
            if phased:
                return None
            lists[x] = _rank_list(F, on[x], f)
        else:
            blocks = math.prod(y.size for y in lists[x])
            if not phased and blocks < W:
                lists[x].append(Factor(W // blocks, None))
            lists[x].append(f)
    return lists


def generate(g, op, mesh, levels=LEVELS, chunks=CHUNKS, rank=True, sigmas=None):
    """every type of the bounded space of op (dict axis -> Split, phases named p1 / p2), each once.  rank=False: the
    compact layouts only (the closed formula count_types); sigmas: only these factor assignments"""
    axes, F = splittable(g, op), list(mesh_factors(mesh))
    key = causal_key(g, op)
    for sigma in sigmas or itertools.product((None, *axes), repeat=len(F)):
        seen = set()                    # the factor assignment is readable from a type: duplicates share it
        on = {a: [f for f, s in zip(F, sigma) if s == a] for a in axes}
        bound = [f for f, s in zip(F, sigma) if s is not None]
        lays = []
        for a in axes:
            opts = [("c", p) for p in itertools.permutations(on[a])]
            if rank and on[a] and any(y.on is None for y in normal(_rank_list(F, on[a]))):
                opts.append(("r", None))
            lays.append(opts)
        for lay in itertools.product(*lays):
            base = {a: tuple(Factor(2, f) for f in p) if m == "c" else tuple(_rank_list(F, on[a]))
                    for a, (m, p) in zip(axes, lay)}
            rankable = {a for a, (m, _) in zip(axes, lay) if rank and (m == "r" or not on[a])}
            choices = list(_level_choices(axes, on, bound, chunks, F, rankable))
            cfgs = [()] + [c for n in range(1, levels + 1) for c in itertools.product(choices, repeat=n)]
            for cfg in cfgs:
                lists = _place(base, on, cfg, F)
                if lists is None:
                    continue
                lists = {a: normal(fs) for a, fs in lists.items()}
                zz_axes = [a for a in axes if lists[a] and g.axes[a].has("causal")]
                for zz in itertools.product((False, True), repeat=len(zz_axes)):
                    zig = {a for a, z in zip(zz_axes, zz) if z}
                    if any(g.axes[a].size % (math.prod(f.size for f in fs) * (2 if a in zig else 1))
                           for a, fs in lists.items()):
                        continue
                    typ = {a: Split(fs, a in zig) for a, fs in lists.items() if fs}
                    for t in (typ, {**typ, key: Split((), prefix=True)}) if key in axes and key not in typ else (typ,):
                        k = frozenset(t.items())
                        if k not in seen:
                            seen.add(k)
                            yield t


def canonical(mesh, typ, phases):
    """a program's op type in the generator's terms: binary factors, free runs normalized, the loop's phases renamed
    p1 / p2 in level order"""
    ren = {n: p for (n, _), p in zip(phases, PHASES)}
    out = {}
    for a, s in normalize(mesh, typ).items():
        fs = normal(Factor(f.size, ren.get(f.on, f.on), f.skew) for f in s.factors)
        if fs or s.prefix:
            out[a] = Split(fs, s.zigzag, s.prefix)
    return out


def member(g, op, mesh, typ, phases=()):
    """typ (an op type of a program, inside a loop over `phases`) is in the generated space"""
    F = list(mesh_factors(mesh))
    t = canonical(mesh, typ, phases)
    sigma = tuple(next((a for a, s in t.items() for x in s.factors if x.on == f), None) for f in F)
    return frozenset(t.items()) in {frozenset(x.items()) for x in generate(g, op, mesh, sigmas=[sigma])}


_COUNTS = {}


def enum_count(g, op, levels=LEVELS):
    """|T_o| by enumeration (rank layouts included); the count depends on the axes' sizes and flags and on the number
    of binary mesh factors only, so it is taken on the flat mesh and cached per axis structure"""
    key = causal_key(g, op)
    shape = (tuple(sorted((g.axes[a].size, g.axes[a].has("causal"), a == key) for a in splittable(g, op))), levels)
    if shape not in _COUNTS:
        _COUNTS[shape] = sum(1 for _ in generate(g, op, (("u", 8),), levels))
    return _COUNTS[shape]


# ----------------------------------------------------------------------------------------------- the formula
def count_types(sizes, causal, nf, levels=LEVELS, chunks=CHUNKS, outside=False, key=None):
    """|T| of the compact layouts = sum over sigma (as factor counts j_x, r = F - sum j: F!/r! assignments with
    orders) x phase configurations x zigzag x prefix, every term under its divisibility indicator (NOTES.md 4.1).
    sizes: axis -> size; causal: the causal axes; outside: mesh factors left on replicate may be bound to axes outside
    `sizes` (a projection onto a tensor), so they may skew; key: an unsplit causal key axis doubles (prefix)."""
    axes = list(sizes)
    total = 0
    for js in _compositions(nf, len(axes)):
        r = nf - sum(js)
        j = dict(zip(axes, js))
        bound = nf - r
        opts = []
        for x in axes:
            pool = bound - j[x] + (r if outside else 0)
            kinds = [(c, 1) for c in chunks] + [(2 ** k, math.comb(pool, k)) for k in range(1, pool + 1)]
            opts += [(x, size, m, pos) for size, m in kinds for pos in POSITIONS]
        total += math.factorial(nf) // math.factorial(r) * _phase_count(sizes, causal, j, opts, levels, nf, key)
    return total


def _phase_count(sizes, causal, j, opts, levels, nf, key):
    total = 0
    for n in range(levels + 1):
        for cfg in itertools.product(opts, repeat=n):
            prod, phased = {a: 2 ** j[a] for a in sizes}, set()
            for x, size, _, pos in cfg:
                if pos == "minor" and x not in phased and j[x] < nf:
                    prod[x] *= 2 ** (nf - j[x])
                prod[x] *= size
                phased.add(x)
            zz_axes = [a for a in sizes if a in causal and (j[a] or a in phased)]
            m = math.prod(c[2] for c in cfg) * (2 if key in sizes and not j[key] and key not in phased else 1)
            for zz in itertools.product((False, True), repeat=len(zz_axes)):
                zig = {a for a, z in zip(zz_axes, zz) if z}
                if not any(sizes[a] % (prod[a] * (2 if a in zig else 1)) for a in sizes):
                    total += m
    return total


def _compositions(n, k):
    """(j_1..j_k) >= 0 with sum <= n"""
    for js in itertools.product(range(n + 1), repeat=k):
        if sum(js) <= n:
            yield js


def op_count(g, op, nf, levels=LEVELS, sums=False):
    axes = splittable(g, op, sums)
    return count_types({a: size(g, a) for a in axes}, {a for a in axes if g.axes[a].has("causal")}, nf, levels,
                       key=causal_key(g, op))


def tensor_count(g, op, t, nf, output=False, sums=False):
    """the distinct projections of op's types onto tensor t (an input under op's renames, or an output with its
    partial part: the contract axes of t): types over those axes of op, other factors free to skew if op has axes
    outside them"""
    o = g.op_by_name(op)
    ren = o.spec.get("rename", {}).get(t, {})
    mine = {ren.get(x, x) for x in leaves(g, t)} | (set(o.out_contract(t)) if output else set())
    axes = [a for a in splittable(g, op, sums) if a in mine]
    key = causal_key(g, op)
    return count_types({a: size(g, a) for a in axes}, {a for a in axes if g.axes[a].has("causal")}, nf,
                       outside=bool(set(splittable(g, op, sums)) - set(axes)), key=key if key in axes else None)


def resident_count(g, w, nf, sums=False):
    """placements a parameter (or a resident class) may start in: mesh factors only (no phase)"""
    axes = [a for a in leaves(g, w)
            if not g.axes[a].has("inner") or sums and g.axes[a].sum_of and size(g, a) % 2 == 0]
    return count_types({a: size(g, a) for a in axes}, set(), nf, levels=0)


# ----------------------------------------------------------------------------------------------- signatures
def op_signatures(g, op, mesh, levels=LEVELS):
    """the distinct per-op parts of common/signature.Signature the types of op can produce: per mesh dim the axes its
    factors bind, and the loops (axis, mesh dims of the skews of its phases).  A loop needs its smallest
    realization (size 2, major) to divide the axis."""
    axes, mf = splittable(g, op), mesh_factors(mesh)
    F, dims = list(mf), [u for u, _ in mesh]
    out = set()
    for sigma in itertools.product((None, *axes), repeat=len(F)):
        on = {a: [f for f, s in zip(F, sigma) if s == a] for a in axes}
        if any(g.axes[a].size % 2 ** len(on[a]) for a in axes):
            continue
        bind = tuple((u, frozenset(s for f, s in zip(F, sigma) if s and mf[f][0] == u)) for u in dims)
        bound = [f for f, s in zip(F, sigma) if s is not None]
        lv = set()
        for x in axes:
            if g.axes[x].size % (2 ** len(on[x]) * 2):
                continue
            pool = [f for f in bound if f not in on[x]]
            lv.add((x, frozenset()))
            lv |= {(x, frozenset(mf[f][0] for f in S)) for k in range(1, len(pool) + 1)
                   for S in itertools.combinations(pool, k)}
        for n in range(levels + 1):
            for cfg in itertools.product(sorted(lv, key=str), repeat=n):
                loops = {}
                for x, d in cfg:
                    loops[x] = loops.get(x, frozenset()) | d
                out.add((bind, frozenset(loops.items())))
    return out


def block_shapes(g, op, nf=3, levels=LEVELS, chunks=CHUNKS):
    """the distinct (per-axis block size, number of phases) of op's types: what a compute price is looked up by (a
    free factor takes every block, so it does not shrink the block; zigzag keeps its size)"""
    axes = splittable(g, op)
    out = set()
    for js in _compositions(nf, len(axes)):
        j = dict(zip(axes, js))
        if any(g.axes[a].size % 2 ** j[a] for a in axes):
            continue
        bound = sum(js)
        opts = {(x, c) for x in axes for c in chunks} | {(x, 2 ** k) for x in axes for k in range(1, bound - j[x] + 1)}
        for n in range(levels + 1):
            for cfg in itertools.product(sorted(opts), repeat=n):
                div = {a: 2 ** j[a] * math.prod(c for x, c in cfg if x == a) for a in axes}
                if not any(g.axes[a].size % div[a] for a in axes):
                    out.add((tuple(g.axes[a].size // div[a] for a in axes), math.prod(c for _, c in cfg)))
    return len(out)


# ----------------------------------------------------------------------------------------------- structure counts
@lru_cache(maxsize=None)
def interval_sets(n):
    """ways to choose disjoint (possibly adjacent) intervals of positions 1..n: T(i) = T(i-1) + sum_k T(k-1)"""
    T = [1]
    for i in range(1, n + 1):
        T.append(T[i - 1] + sum(T[:i]))
    return T[n]


def loop_structures(n):
    """level-1 loops = disjoint intervals of the canonical order; inside each, level-2 loops likewise"""
    T = [1]
    for i in range(1, n + 1):
        T.append(T[i - 1] + sum(T[k - 1] * interval_sets(i - k + 1) for k in range(1, i + 1)))
    return T[n]


def windows(n, cap=8):
    """kernel groupings: compositions of the canonical order into windows of <= cap ops, each window carried or not"""
    K = [1]
    for i in range(1, n + 1):
        K.append(sum(K[i - L] * (2 if L > 1 else 1) for L in range(1, min(cap, i) + 1)))
    return K[n]


def edges(case, ops, residents=()):
    """(producer or None, consumer, tensor) for every read of an op of `ops`: producers = the class's producers among
    `ops`; None = a boundary input or parameter, or the resident parameter of a class in `residents` (one more
    source of it)"""
    g, prods, out = case.g, {}, []
    for op in ops:
        for t in g.op_by_name(op).outputs:
            prods.setdefault(case.class_of[t], []).append((op, t))
    for op in ops:
        for t in dict.fromkeys(g.op_by_name(op).inputs):
            for p in prods.get(t, [None]) + ([None] if t in residents and t in prods else []):
                out.append((p, op, t))
    return out


def report(case, mesh, spec=False):
    """the numbers of NOTES.md sections 4-7 for one case and mesh.  G' ranges over the case's alternatives and, for a
    class with a resident parameter, the resident (placed in one of its resident types) instead of its producer.
    spec: G' fixed to the specification's cut (the ops case.choice computes; no alternative, no resident) -- the
    space without the e-graph's rewrites"""
    g, nf = case.g, len(mesh_factors(mesh))
    ops = computed(case, {}) if spec else case.ops
    residents = () if spec else {c for c in g.extraction.residents if c in case.alternatives}
    n, E = len(ops), edges(case, ops, residents)
    optional = set() if spec else {op for c, ps in case.alternatives.items() if len(ps) > 1 or c in residents
                                   for op in ps}
    T = {op: enum_count(g, op) for op in ops}
    T_compact = {op: op_count(g, op, nf) for op in ops}
    sig = {op: len(op_signatures(g, op, mesh)) for op in ops}
    lam_in = {(op, t): tensor_count(g, op, t, nf) for _, op, t in E}
    lam_out = {p: tensor_count(g, p[0], p[1], nf, output=True) for p, _, _ in E if p is not None}
    rho = {t: resident_count(g, t, nf) for _, _, t in E if t in case.params or t in residents}
    pairs = sum((lam_out[p] if p else rho.get(t, 1)) * lam_in[(op, t)] for p, op, t in E)
    loops, log = loop_structures(n), math.log10
    plan_terms = dict(types=sum(log(T[o] + (o in optional)) for o in ops), loops=log(loops),
                      fences=(n - 1) * log(2), residents=sum(log(r + (t in residents)) for t, r in rho.items()),
                      kernels=log(windows(n)), realizations=len(E) * log(3))
    intervals = n * (n + 1) // 2
    inside = sum(_containing(ops, p, op) for p, op, _ in E if p is not None)
    need = sum(lam_in.values())
    var = dict(x=sum(T.values()), need=need, y=pairs, v=2 * 3 * intervals, w=inside, t=n,
               use=len(optional) + len(residents))
    width = {(op, t): len([a for a in splittable(g, op) if a in _axes_of(g, op, t)]) for _, op, t in E}
    factored = dict(z=sum(nf * (len(splittable(g, o)) + 1) for o in ops),
                    y=sum(nf * (width[(op, t)] + 2) ** 2 for _, op, t in E))
    rows = dict(cover=n, reader=need, satisfy=need, source=pairs, level=2 * n, phase=2 * 3 * n, nest=3 * intervals,
                volume=inside + len(E), comp=n, comm=intervals)
    return dict(case=case.name, mesh=mesh, spec=spec, ops=n, optional=len(optional), residents=len(residents),
                edges=len(E), types=T, types_compact=T_compact, signatures=sig,
                log10_plans=sum(plan_terms.values()), plan_terms=plan_terms,
                log10_signatures=sum(log(sig[o] + (o in optional)) for o in ops) + log(loops),
                loop_structures=loops, need_types=need, transfer_pairs=pairs, intervals=intervals,
                price_shapes={o: block_shapes(g, o, nf) for o in ops}, factored=factored,
                vars=var, rows=rows, n_vars=sum(var.values()), n_rows=sum(rows.values()))


def sum_split_growth(case, nf=3):
    """the componentwise split of direct sums (NOTES.md 11.3) on the full space of report(): per op the compact type
    count without / with it (ops it changes), and without / with it the sum of compact type counts, the transfer pairs
    and the log10 of the type and resident terms of the plan count"""
    g = case.g
    residents = {c for c in g.extraction.residents if c in case.alternatives}
    E = edges(case, case.ops, residents)
    optional = {op for c, ps in case.alternatives.items() if len(ps) > 1 or c in residents for op in ps}
    out = {}
    for sums in (False, True):
        T = {op: op_count(g, op, nf, sums=sums) for op in case.ops}
        lam_in = {(op, t): tensor_count(g, op, t, nf, sums=sums) for _, op, t in E}
        lam_out = {p: tensor_count(g, p[0], p[1], nf, output=True, sums=sums) for p, _, _ in E if p is not None}
        rho = {t: resident_count(g, t, nf, sums) for _, _, t in E if t in case.params or t in residents}
        out[sums] = dict(types=T, total=sum(T.values()),
                         pairs=sum((lam_out[p] if p else rho.get(t, 1)) * lam_in[(op, t)] for p, op, t in E),
                         log10=sum(math.log10(T[o] + (o in optional)) for o in case.ops)
                         + sum(math.log10(r + (t in residents)) for t, r in rho.items()))
    changed = {o: (out[False]["types"][o], out[True]["types"][o]) for o in case.ops
               if out[False]["types"][o] != out[True]["types"][o]}
    return dict(case=case.name, changed=changed,
                **{k: (out[False][k], out[True][k]) for k in ("total", "pairs", "log10")})


def _axes_of(g, op, t):
    ren = g.op_by_name(op).spec.get("rename", {}).get(t, {})
    return {ren.get(x, x) for x in leaves(g, t)}


def _containing(ops, p, op):
    """intervals of the canonical order (`ops`) containing both ends of an edge"""
    i, j = sorted((ops.index(p[0]), ops.index(op)))
    return (i + 1) * (len(ops) - j)


def attention_signatures(case, mesh):
    g = case.g
    att = [o for o in case.ops if g.op_by_name(o).kind == "attention"]
    return Counter({o: len(op_signatures(g, o, mesh)) for o in att})


def main(out, names):
    """the substituted numbers at full size for the cases `names` x MESHES -- the whole space and the specification's
    G' alone -- and the growth of the direct-sum extension, as JSON to `out` and a table on stdout"""
    import json

    from proto.ir_study.common.cases import MESHES, case
    rows = []
    for name in names:
        cs = case(name, "full")
        for mesh in MESHES:
            att = attention_signatures(cs, mesh)
            for spec in (False, True):
                r = report(cs, mesh, spec)
                r.update(size="full", mesh=[list(d) for d in mesh], attention_signatures=dict(att))
                rows.append(r)
                print(f"{name} {str(mesh):22s} spec={spec!s:5s} ops={r['ops']:3d} edges={r['edges']:3d} "
                      f"types={sum(r['types'].values()):>10,d} compact={sum(r['types_compact'].values()):>10,d} "
                      f"shapes={sum(r['price_shapes'].values()):,d} factored z={r['factored']['z']} "
                      f"y={r['factored']['y']} log10plans={r['log10_plans']:.1f} "
                      f"terms={ {k: round(v, 1) for k, v in r['plan_terms'].items()} } "
                      f"log10sig={r['log10_signatures']:.1f} need={r['need_types']:,d} pairs={r['transfer_pairs']:.3e} "
                      f"vars={r['n_vars']:.3e} rows={r['n_rows']:.3e} attention_sigs={dict(att)}", flush=True)
        growth = sum_split_growth(cs)
        rows.append(dict(growth=growth))
        print(f"{name} direct-sum split: total compact types {growth['total']}, transfer pairs {growth['pairs']}, "
              f"log10 type+resident terms {growth['log10']}, changed ops {growth['changed']}", flush=True)
    with open(out, "w") as f:
        json.dump(rows, f, indent=1, default=str)


if __name__ == "__main__":
    import sys
    main(sys.argv[1], sys.argv[2:])
