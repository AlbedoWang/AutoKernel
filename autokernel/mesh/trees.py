"""Contraction trees of a Net (mesh/network.py) and the eps-Pareto choice among them (BRAINSTORM_egraph.md §3-4).

A tree joins disjoint factor subsets that share a label; a join sums the labels neither the rest of the network nor
the output carries.  A tree's cost-visible features, all to be minimized:
  flops      per step: a join of static subsets is precomputed (its class is a resident alternative, mesh/extract.py)
  bytes      the materialized intermediates: every non-leaf, non-static operand of a join
  launches   the per-step joins
  cut        the smallest operand of a join of two non-static operands -- the least a split of the work across
             devices exchanges (inf without such a join)
  unmatched  the joins of operands of different dtypes, which no library GEMM takes
An attention's softmax (a factor of the network of the attention's output, mesh/saturate.py) joins once, at the
attention, with a subset holding every factor that carries its key label; later joins add the other factors."""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from functools import cached_property

from autokernel.mesh.ir import DTYPE_BYTES

EPS = 1.1                     # eps-Pareto: a tree within EPS of a kept tree in every feature adds nothing
SAME = 1.01                   # features within 1% are the same
LEAF = (0, 0, 0, math.inf, 0)


@dataclass(frozen=True)
class Tree:
    ids: frozenset
    kids: tuple = ()          # () for a factor; the declared tree's joins may have more than two operands
    feats: tuple = LEAF
    static: bool = False

    def joins(self):
        return () if not self.kids else (self.ids, *(j for k in self.kids for j in k.joins()))


class Space:
    """the trees of one network: net, label sizes, static factors, the dtype of a factor subset (dtype(ids)), and per
    softmax factor the factors carrying its key label"""

    def __init__(self, net, size, static, dtype, softmax):
        self.net, self.size, self.static, self.dtype, self.softmax = net, size, static, dtype, softmax
        self._free = {}

    def free(self, ids):
        hit = self._free.get(ids)
        if hit is None:
            inside = {l for i in ids for l in self.net.factors[i].labels}
            outside = {l for i, f in enumerate(self.net.factors) if i not in ids for l in f.labels} | set(self.net.out)
            hit = self._free[ids] = inside & outside
        return hit

    def nbytes(self, ids):
        dtype = self.dtype(ids)
        return math.prod(self.size[l] for l in self.free(ids)) * (DTYPE_BYTES[dtype] if dtype else 4)

    @cached_property
    def full(self):
        return frozenset(range(len(self.net.factors)))

    def leaf(self, i):
        return Tree(frozenset((i,)), static=self.static[i])

    def join(self, kids):
        ids = frozenset().union(*(k.ids for k in kids))
        if all(k.static for k in kids):
            return Tree(ids, tuple(kids), LEAF, True)
        involved = set().union(*(self.free(k.ids) for k in kids))
        dynamic = [k for k in kids if not k.static]
        flops = sum(k.feats[0] for k in kids) + 2 * math.prod(self.size[l] for l in involved)
        nbytes = sum(k.feats[1] for k in kids) + sum(self.nbytes(k.ids) for k in dynamic if k.kids)
        launches = sum(k.feats[2] for k in kids) + 1
        cut = min([k.feats[3] for k in kids] + ([min(self.nbytes(k.ids) for k in dynamic)] if len(dynamic) > 1 else []))
        dtypes = {self.dtype(k.ids) for k in kids} - {None}
        unmatched = sum(k.feats[4] for k in kids) + (len(dtypes) > 1)
        return Tree(ids, tuple(kids), (flops, nbytes, launches, cut, unmatched))

    def joinable(self, a, b):
        if not self.free(a) & self.free(b):
            return False                  # an outer product
        for p, keys in self.softmax.items():
            if p not in a and p not in b:
                continue
            side, other = (a, b) if p in a else (b, a)
            if side == {p}:               # the attention: the softmax times every factor over its key axis
                if not keys <= other:
                    return False
            elif not keys <= side or keys & other:
                return False
        return True


def fronts(space):
    """subset -> its Pareto front of trees; the full set keeps every tree, for the choice (`choose`) to report"""
    n = len(space.net.factors)
    front = {}
    for size in range(1, n + 1):
        for ids in _subsets(n, size):
            if size == 1:
                front[ids] = [space.leaf(next(iter(ids)))]
                continue
            low = min(ids)
            trees = []
            for a in _subsets_of(ids):
                b = ids - a
                if low in a and b and front.get(a) and front.get(b) and space.joinable(a, b):
                    trees += [space.join((x, y)) for x in front[a] for y in front[b]]
            if trees and trees[0].static:
                trees = trees[:1]         # a static subset is precomputed once: any one tree
            front[ids] = trees if ids == space.full else _pareto(trees)
    return front


def lowerings(space, front, queries, keys):
    """an attention score term's trees: a query-side subset holding every query factor and a key-side subset
    holding every key factor, joined last over exactly one label"""
    out = []
    for a in _subsets_of(space.full):
        b = space.full - a
        if (queries <= a and keys <= b and front.get(a) and front.get(b)
                and len(space.free(a) & space.free(b) - set(space.net.out)) == 1):
            out += [space.join((x, y)) for x in front[a] for y in front[b]]
    return out


def declared(space, covers, ids=None):
    """the tree of the declared values (covers: (factor positions, class)) inside `ids`, or None when they do not
    nest"""
    ids = space.full if ids is None else ids
    sets = {c for c, _ in covers if c <= ids}

    def build(s):
        inner = [c for c in sets if c < s and not any(c < d < s for d in sets)]
        if any(x & y for i, x in enumerate(inner) for y in inner[i + 1:]):
            return None
        kids = [build(c) for c in sorted(inner, key=min)] + [space.leaf(i) for i in sorted(s - set().union(*inner))]
        if None in kids:
            return None
        return kids[0] if len(kids) == 1 else space.join(sorted(kids, key=lambda k: min(k.ids)))
    return build(ids)


def choose(trees, declared_tree):
    """the declared tree, then every tree no other tree dominates or equals within SAME, thinned so that no kept tree
    is within EPS of another kept tree in every feature -> (kept, removed: [(tree, reason, the tree that removed it)])"""
    pool = sorted(trees, key=lambda t: t.feats)
    if declared_tree is not None:
        pool = [declared_tree] + [t for t in pool if t.joins() != declared_tree.joins()]
    kept, removed = [], []
    for t in pool:
        if t is not declared_tree:
            reason = (next((("same", k) for k in kept if _same(k.feats, t.feats)), None)
                      or next((("dominated", o) for o in pool if _dominates(o.feats, t.feats)), None)
                      or next((("eps", k) for k in kept if all(x <= EPS * y for x, y in zip(k.feats, t.feats))), None))
            if reason is not None:
                removed.append((t, *reason))
                continue
        kept.append(t)
    return kept, removed


def _same(a, b):
    return all(x == y or max(x, y) <= SAME * min(x, y) for x, y in zip(a, b))


def _dominates(a, b):
    return a != b and all(x <= y for x, y in zip(a, b))


def _pareto(trees):
    kept = []
    for t in trees:
        if any(_same(k.feats, t.feats) or _dominates(k.feats, t.feats) for k in kept):
            continue
        kept = [k for k in kept if not _dominates(t.feats, k.feats)] + [t]
    return kept


def _subsets(n, size):
    return [frozenset(c) for c in itertools.combinations(range(n), size)]


def _subsets_of(ids):
    """every nonempty proper subset of ids, in a fixed order"""
    items = sorted(ids)
    return [frozenset(x for j, x in enumerate(items) if m >> j & 1) for m in range(1, (1 << len(items)) - 1)]
