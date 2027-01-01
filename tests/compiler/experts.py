"""Reference mappings for the compiler regression tests."""
from dataclasses import replace

from autokernel.compiler.ir.signature import signature
from tests.compiler import catalog as C
from tests.compiler import programs as P

ZIGZAG = ("agkv", "aglatent", "ring", "passq")
CHUNKS = {"asynctp": (2, 4), "domino": (2, 4)}
OUTSIDE = (P.heads_x_agkv, P.tp_x_sp, P.head_chunked_ulysses, P.cm_asynctp, P.ring_merged_qkv, P.column_split,
           P.split_kv)
PRECOMPUTED = ("tpsp" + C.ABSORB, "agkv" + C.ABSORB)


def knob_sets(name):
    """the knob sets of catalog family `name` beyond its catalog variants: the parts of a composition "a|m" (each
    part's kind after "fsdp+"; domino-layer: domino over the whole layer) -- chunks 2 and 4 when a part is asynctp /
    domino, each crossed with zigzag when a part is a ZIGZAG attention; one set for both parts, as catalog.generate and
    programs.program hand both parts the same knobs (a chunks value is the same in both)"""
    kinds = [p.rpartition("+")[2] for p in name.replace(C.ABSORB, "").split("|")]
    kinds = ["domino" if k == "domino-layer" else k for k in kinds]
    out = [{}]
    chunks = sorted({c for k in kinds if k in CHUNKS for c in CHUNKS[k]})
    if chunks:
        out = [dict(chunks=c) for c in chunks]
    if any(k in ZIGZAG for k in kinds):
        out += [dict(kn, zigzag=True) for kn in out]
    return out


def programs(cs, mesh):
    """[(label, knobs, make)] of every evaluation program on case cs and mesh"""
    out = []
    for name, variants in C.families(cs, mesh).items():
        knobs = [dict(v, **kn) for kn in knob_sets(name) for v in variants]
        out += [(name, kn, lambda name=name, kn=kn: P.program(cs, mesh, name, **kn)) for kn in knobs]
    out.append((C.MERCURY_HYBRID, {}, lambda: P.program(cs, mesh, C.MERCURY_HYBRID)))
    if C.absorbed(cs):
        absorbed = C.through(cs, C.absorbed(cs))
        out.append((C.MERCURY_HYBRID + C.ABSORB, {}, lambda: P.program(cs, mesh, C.MERCURY_HYBRID, choice=absorbed)))
        for name in PRECOMPUTED:
            for sharded in (False, True):
                out.append((name, dict(precomputed="heads-sharded" if sharded else "where read"),
                            lambda name=name, sharded=sharded: _precomputed(cs, mesh, name, absorbed, sharded)))
    out += [(f.__name__, {}, lambda f=f: f(cs, mesh)) for f in OUTSIDE]
    return out


def _precomputed(cs, mesh, name, absorbed, sharded):
    choice = P.precomputed(cs, absorbed)
    prog = P.program(cs, mesh, name, choice=choice)
    if not sharded:
        return prog
    products = sorted(n for c, n in choice.items() if n in cs.params and c in cs.g.extraction.residents)
    heads = P.over(mesh, C.roles(cs, choice).heads[0])
    return replace(prog, parameter_placement=tuple((n, heads) for n in products))


def catalog_keys(cs, mesh):
    """(family -> signature keys of the catalog generators' plans, families whose generator cannot build cs)"""
    keys, failed = {}, []
    for name, variants in C.families(cs, mesh).items():
        try:
            keys[name] = {signature(cs, C.generate(cs, mesh, name, **v)).key for v in variants}
        except ValueError:
            failed.append(name)
    return keys, failed
