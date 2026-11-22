"""Contract derivation: for Reduce nodes folded together over ONE axis (a serial loop, a grid split or a device
split) -- which state fields exist, how a chunk updates them, how two partial states merge, how the final
values are recovered.  Rules (generic, none mentions attention):
  R0 independent monoid     operand references no live reduce            -> sum / max field
  R1 loop-invariant factor  a factor without the fold axis may reference live reduces: pulled out, applied
                            at finalize  (sum_a f x = f sum_a x)         -> "deferred row scale"
  R2 homomorphic rescale    a factor g(y - R), R a live independent max, g(u+v) = g(u) g(v)
                            -> field rescaled by g(m_old - m_new)         -> online softmax
Anything else is NOT derivable in one pass; a two-pass structure (the reduce in an earlier loop) is the
alternative the enumerator offers.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from autokernel.kernel.expr import (HOMOMORPHISMS, Binary, Const, Reduce, Unary, add_terms, axes_of, mul_chain, mul_factors,
                  refs)


class NotDerivable(Exception):
    pass


_NAMES = {}                                   # Reduce node id -> its structural accumulator name


class Acc:
    """accumulator field for one Reduce node over the contract axis"""

    def __init__(self, node, kind, operand, norm=None, g=None, coupled_factor=None, pulled=()):
        self.node = node                      # the Reduce
        self.kind = kind                      # 'sum' | 'max'
        self.operand = operand                # per-element operand actually folded (normalizer = live max)
        self.norm = norm                      # Acc of the live max it is coupled to
        self.g = g                            # homomorphism name (coupled only)
        self.coupled_factor = coupled_factor  # the g(y - R) factor
        self.pulled = list(pulled)            # loop-invariant factors applied at finalize (R1)

    @property
    def name(self):
        """stable across builds: a digest of the reduction's structure (node ids follow the process-wide expression
        counter, so names built from them made a kernel's spec -- and its fragment digest -- depend on history)"""
        key = _NAMES.get(self.node.id)
        if key is None:
            import hashlib
            from autokernel.kernel.expr import struct_key
            key = _NAMES[self.node.id] = "a" + hashlib.sha1(repr(struct_key(self.node)).encode()).hexdigest()[:10]
        return key

    def __repr__(self):
        s = f"<{self.name}:{self.kind}"
        if self.norm is not None:
            s += f" rescale~{self.norm.name} via {self.g}"
        if self.pulled:
            s += f" pulled={len(self.pulled)}"
        return s + ">"


class Contract:
    def __init__(self, axis, accs, known):
        self.axis = axis
        self.accs = accs
        self.known = set(known)
        self.by_node = {a.node.id: a for a in accs}

    def describe(self):
        return f"contract over '{self.axis}': " + ", ".join(map(repr, self.accs))

    @property
    def kinds(self):
        """('sum' | 'max' | 'coupled' [+ '+pulled']) per field, in order"""
        out = []
        for a in self.accs:
            k = "coupled" if a.norm is not None else a.kind
            if a.pulled:
                k += "+pulled"
            out.append(k)
        return tuple(out)


def shift_parts(f, live):
    """if f = g(y - R) with g a homomorphism and R a live max Reduce: (g name, y, R); else None.
    Accepts the raw form sub(y, R) and the canonical form add(y, neg(R)) (any term order)."""
    if not (isinstance(f, Unary) and f.fn in HOMOMORPHISMS):
        return None
    shifted = _subtract_max(f.x, live)
    return (f.fn, *shifted) if shifted is not None else None


def _subtract_max(x, live):
    """Read the score and normalizer from a raw or canonical max subtraction."""
    if isinstance(x, Binary) and x.op == "sub" and isinstance(x.b, Reduce) and x.b.id in live and x.b.op == "max":
        return x.a, x.b
    terms = add_terms(x)
    negs = [t for t in terms if isinstance(t, Unary) and t.fn == "neg" and isinstance(t.x, Reduce)
            and t.x.id in live and t.x.op == "max"]
    if len(negs) != 1:
        return None
    rest = [t for t in terms if t is not negs[0]]
    if not rest:
        return None
    y = rest[0] if len(rest) == 1 else _add_chain(rest)
    return y, negs[0].x


def _add_chain(ts):
    out = ts[0]
    for t in ts[1:]:
        out = Binary("add", out, t)
    return out


def derive_contract(reduces, axis, known=(), cache=None, stop=()):
    """reduces: Reduce nodes over `axis` folded together in one pass.  known: ids of reduces whose final
    values are available (earlier passes / kernels).  Raises NotDerivable."""
    cache = {} if cache is None else cache
    live = {r.id: r for r in reduces}
    for r in reduces:
        if r.axis != axis:
            raise ValueError("mixed axes in one contract")
    accs = {}
    order = sorted(reduces, key=lambda r: 0 if r.op == "max" else 1)      # independent maxes first
    for r in order:
        deps = refs(r.x, set(live) - {r.id})
        if not deps:
            accs[r.id] = Acc(r, r.op, r.x)
            continue
        if r.op != "sum":
            raise NotDerivable(f"coupled {r.op} over {axis}")
        coupled, pulled, rest = None, [], []
        for f in mul_factors(r.x, stop):
            fdeps = refs(f, set(live) - {r.id})
            if not fdeps:
                rest.append(f)
            elif axis not in axes_of(f, cache):
                pulled.append(f)                                            # R1
            else:
                sp = shift_parts(f, live)
                if sp is not None and coupled is None and not refs(sp[1], set(live)):
                    coupled = f                                             # R2
                else:
                    raise NotDerivable(f"factor {f} of {r} couples non-separably over {axis}")
        if coupled is not None:
            g, y, R = shift_parts(coupled, live)
            nrm = accs.get(R.id)
            if nrm is None or nrm.kind != "max" or nrm.norm is not None:
                raise NotDerivable("normalizer must be an independent max")
            accs[r.id] = Acc(r, "sum", mul_chain(rest + [coupled]) if rest else coupled,
                             norm=nrm, g=g, coupled_factor=coupled, pulled=pulled)
        else:
            if not rest:
                rest = [Const(1.0)]
            accs[r.id] = Acc(r, "sum", mul_chain(rest), pulled=pulled)
    return Contract(axis, [accs[r.id] for r in reduces], known)


# ----------------------------------------------------------------------------------------------- merge semantics
def hom(g):
    return {"exp": np.exp, "exp2": np.exp2}[g]


def fold_states(contract, states):
    """merge a list of partial states (dicts acc.name -> array of RAW per-chunk values: a chunk max, or a
    chunk sum evaluated with the chunk's own normalizer).  Returns the merged state (numpy)."""
    out = dict(states[0])
    for p in states[1:]:
        new = {}
        for a in contract.accs:
            if a.kind == "max" and a.norm is None:
                new[a.name] = np.maximum(out[a.name], p[a.name])
        for a in contract.accs:
            if a.kind == "sum":
                if a.norm is None:
                    new[a.name] = out[a.name] + p[a.name]
                else:
                    name = a.norm.name
                    sa = _safe_scale(a.g, out[name], new[name])
                    sb = _safe_scale(a.g, p[name], new[name])
                    new[a.name] = out[a.name] * sa + p[a.name] * sb
        out = new
    return out


def _safe_scale(g, m_old, m_new):
    """g(m_old - m_new) with -inf handled (fully masked rows): 0 where m_old is -inf"""
    with np.errstate(invalid="ignore", over="ignore"):
        d = m_old - m_new
        s = hom(g)(np.where(np.isneginf(m_old), -np.inf, d))
    return np.where(np.isneginf(m_old), 0.0, s)


def attach_g(contract):
    """Record the homomorphism used by the legacy max update attribute."""
    for a in contract.accs:
        if a.norm is not None:
            a.norm._g = a.g
    return contract


# ----------------------------------------------------------------------------------------------- stage structures
@dataclass
class Stage:
    axis: str
    top: list                        # Reduce nodes folded over `axis`
    inner_axis: str = None
    inner: list = field(default_factory=list)
    contract: Contract = None
    inner_contract: Contract = None

    def describe(self):
        s = f"loop {self.axis}:{[f'{r.op}{r.id}' for r in self.top]}"
        if self.inner:
            s += f" >inner {self.inner_axis}:{[f'{r.op}{r.id}' for r in self.inner]}"
        return s


def ordered_partitions(items):
    """all ordered set partitions of a list"""
    if not items:
        yield []
        return
    first, rest = items[0], items[1:]
    for p in ordered_partitions(rest):
        for i in range(len(p)):
            yield p[:i] + [[first] + p[i]] + p[i + 1:]
        for i in range(len(p) + 1):
            yield p[:i] + [[first]] + p[i:]


def stage_structures(reduces, roles, cache=None, leaves=()):
    """every legal grouping of the loop reduces into ordered stages (one axis per stage, inner reduces
    nested where forced), each with derivable contracts.  roles: axis -> 'serial' for looped axes."""
    cache = {} if cache is None else cache
    loop_red = [r for r in reduces if roles.get(r.axis) == "serial"]
    if not loop_red:
        yield []
        return
    rid = {r.id for r in loop_red}
    inner_of = {}
    for r in loop_red:
        for c in loop_red:
            if c.id != r.id and r.id in refs(c.x, rid - {c.id}) and c.axis != r.axis and c.axis in axes_of(r, cache):
                inner_of.setdefault(r.id, set()).add(c.id)
    top = [r for r in loop_red if r.id not in inner_of]
    inner = [r for r in loop_red if r.id in inner_of]
    for part in ordered_partitions(top):
        stages, ok = [], True
        for blk in part:
            axs = {r.axis for r in blk}
            if len(axs) != 1:
                ok = False
                break
            stages.append(Stage(axs.pop(), list(blk)))
        if not ok:
            continue
        for r in inner:
            cs = inner_of[r.id]
            homes = {i for i, s in enumerate(stages) if any(c.id in cs for c in s.top)}
            if len(homes) != 1:
                ok = False
                break
            s = stages[homes.pop()]
            if s.inner_axis not in (None, r.axis):
                ok = False
                break
            s.inner_axis = r.axis
            s.inner.append(r)
        if not ok:
            continue
        done = set()
        for s in stages:
            ids = {r.id for r in s.top}
            for r in s.top:
                for d in refs(r.x, rid - {r.id}):
                    if d in ids or d in done or any(d == q.id for q in s.inner):
                        continue
                    ok = False
            if not ok:
                break
            try:
                s.contract = attach_g(derive_contract(s.top, s.axis, known=done, cache=cache, stop=leaves))
                if s.inner:
                    s.inner_contract = attach_g(derive_contract(s.inner, s.inner_axis, known=done, cache=cache, stop=leaves))
            except NotDerivable:
                ok = False
                break
            done |= ids | {q.id for q in s.inner}
        if ok:
            yield stages
