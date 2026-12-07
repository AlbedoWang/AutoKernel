"""Contraction-network normal form of the multilinear values of the e-graph (mesh/saturate.py).

A multilinear value is a `Net`: the sum over its bound labels of the product of its factors -- reads of e-graph classes
-- times a constant.  A label names one axis of the network: a free label by the axis name of the scope that reads the
value, a bound label by a unique internal name that records the graph axis it stands for (`Labels.origin`).  A direct
sum (Concat) of Nets along one label is a `Sum`.  `canonical` identifies a Net up to the order of its factors and the
names of its labels, so commuted and reassociated spellings of one contraction are one value (BRAINSTORM_egraph.md §2,
§4.1)."""
from __future__ import annotations

import itertools
from dataclasses import dataclass


@dataclass(frozen=True)
class Factor:
    cls: str                  # an e-graph class, or an attention's softmax (mesh/saturate.py)
    labels: tuple             # its storage axes, in order, as network labels


@dataclass(frozen=True)
class Net:
    factors: tuple
    out: tuple                # the free labels, in the value's axis order
    scale: float = 1.0
    covers: tuple = ()        # (factor positions, class) of every declared value the Net contains


@dataclass(frozen=True)
class Sum:
    axis: str
    parts: tuple              # ((component label, offset, Net), ...)


class Labels:
    """Sizes and graph-axis origins of network labels; a graph axis is its own origin."""

    def __init__(self, axes):
        self.size = {a: ax.size for a, ax in axes.items() if not ax.parts}
        self.origin = {}
        self._count = 0

    def fresh(self, label):
        origin = self.origin.get(label, label)
        new = f"{origin}~{self._count}"
        self._count += 1
        self.size[new], self.origin[new] = self.size[label], origin
        return new

    def name(self, label):
        return self.origin.get(label, label)


def leaf(cls, labels):
    """the Net of one read of a class; None for a diagonal read (one label on two axes)"""
    labels = tuple(labels)
    return Net((Factor(cls, labels),), labels) if len(set(labels)) == len(labels) else None


def bound(net):
    return [l for l in dict.fromkeys(l for f in net.factors for l in f.labels) if l not in net.out]


def instantiate(net, mapping, labels):
    """another use of the value: its free labels renamed by `mapping`, its bound labels fresh"""
    ren = dict(mapping)
    ren.update((l, labels.fresh(l)) for l in bound(net))
    return Net(tuple(Factor(f.cls, tuple(ren[l] for l in f.labels)) for f in net.factors), tuple(ren[l] for l in net.out),
               net.scale, net.covers)


def product(a, b):
    shift = len(a.factors)
    return Net(a.factors + b.factors, tuple(dict.fromkeys(a.out + b.out)), a.scale * b.scale,
               a.covers + tuple((frozenset(i + shift for i in ids), c) for ids, c in b.covers))


def contract(net, label, labels):
    """the sum over `label`; None when the value does not carry it"""
    if label not in net.out:
        return None
    new = labels.fresh(label)
    return Net(tuple(Factor(f.cls, tuple(new if l == label else l for l in f.labels)) for f in net.factors),
               tuple(l for l in net.out if l != label), net.scale, net.covers)


def restrict(net, label, part, offset, restricted):
    """the value read at offset + i of `label` for i along `part` (part None: at the point `offset`, the label dropped):
    each factor carrying the label is read so (restricted(class, position, offset, part) -> its class, or None)"""
    factors = []
    for f in net.factors:
        if label not in f.labels:
            factors.append(f)
            continue
        position = f.labels.index(label)
        cls = restricted(f.cls, position, offset, part)
        if cls is None:
            return None
        factors.append(Factor(cls, f.labels[:position] + ((part,) if part is not None else ()) + f.labels[position + 1:]))
    out = tuple(part if l == label else l for l in net.out if part is not None or l != label)
    return Net(tuple(factors), out, net.scale, net.covers)


def sub(net, ids):
    """the Net of the factors `ids` alone: its free labels are the ones the other factors or the output carry"""
    inside = [net.factors[i] for i in sorted(ids)]
    outside = {l for i, f in enumerate(net.factors) if i not in ids for l in f.labels} | set(net.out)
    out = tuple(l for l in dict.fromkeys(l for f in inside for l in f.labels) if l in outside)
    return Net(tuple(inside), out, net.scale if len(ids) == len(net.factors) else 1.0)


def canonical(net, order, size):
    """(key, labels): the Net up to the order of its factors and the names of its labels -- the factors' classes in
    creation order (`order`), each with its axes numbered by first appearance, the free numbers, the sizes and the
    scale; the least such key over the orders of factors of one class.  labels[i] is the label numbered i."""
    ranked = sorted(range(len(net.factors)), key=lambda i: order[net.factors[i].cls])
    groups = [tuple(g) for _, g in itertools.groupby(ranked, key=lambda i: net.factors[i].cls)]
    best = None
    for perm in itertools.product(*(itertools.permutations(g) for g in groups)):
        ids = {}
        seq = tuple((net.factors[i].cls, tuple(ids.setdefault(l, len(ids)) for l in net.factors[i].labels))
                    for group in perm for i in group)
        key = (seq, tuple(sorted(ids[l] for l in net.out)), tuple(size[l] for l in ids), net.scale)
        if best is None or key < best[0]:
            best = key, tuple(ids)
    return best
