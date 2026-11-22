"""The generators' read / write adapter table (codegen/adapters.py): every generated-kernel capability row of the search
(search/caps.py) is executed by some generator's adapter, every adapter the general engine is given is one it
implements, and the table reproduces the executability rules the providers had before it (no plan changes)."""
import inspect

from autokernel.codegen import adapters as A
from autokernel.search.caps import CAPS


def test_every_generated_capability_has_an_adapter():
    gen_modes = {c.mode for c in CAPS if c.impl == "gen"}
    covered = {m for row in A.GENERATORS.values() for m in row.adapters}
    assert gen_modes <= covered, gen_modes - covered
    sides = {c.mode: c.side for c in CAPS if c.impl == "gen"}
    for gen, row in A.GENERATORS.items():
        for m, (side, _) in row.adapters.items():
            assert {"in": A.READ, "out": A.WRITE}[sides[m]] == side, (gen, m)


def test_general_engine_implements_its_adapters():
    from autokernel.codegen import general
    src = inspect.getsource(general)
    for _, ad in A.GENERATORS["general"].adapters.values():
        assert f'"{ad}"' in src, ad


def _old_rules(gen, modes, a_operand=None):
    """the providers' executability conditions before the table (search/providers.py, 2026-11-20)"""
    if gen in ("attn", "skinny", "decode", "grouped"):
        return not modes
    if gen == "ew":
        return all(v in ("rread", "lamport", "mc", "mcrs", "mcst") for v in modes.values())
    if gen in ("gemm", "dual"):
        if not modes:
            return True
        if len(modes) != 1:
            return False
        (t, md), = modes.items()
        return md.startswith("stream:") and t == a_operand
    raise KeyError(gen)


def test_table_reproduces_the_old_rules():
    cases = [{}, {"X": "stream:2"}, {"W": "stream:1"}, {"X": "rread"}, {"X": "lamport"}, {"X": "mc"}, {"X": "mcrs"},
             {"Y": "mcst"}, {"X": "mcrs", "Y": "mcst"}, {"X": "stream:4", "Y": "push"}, {"Y": "push"},
             {"O": "rfold:L"}, {"X": "rread", "Z": "lamport"}]
    for gen in ("attn", "skinny", "decode", "grouped", "ew", "gemm", "dual"):
        for md in cases:
            assert (A.why_not(gen, md, {"A": "X"}) == "") == _old_rules(gen, md, "X"), (gen, md)


def test_reasons_name_the_missing_piece():
    assert "no adapter for boundary mode 'mc'" in A.why_not("gemm", {"X": "mc"})
    assert A.why_not("general", {"X": "mc"}) == ""          # the general engine's vector movers include multicast
    assert "operand A" in A.why_not("gemm", {"W": "stream:2"}, {"A": "X"})
    assert A.why_not("general", {"O": "rfold:L", "X": "stream:2", "Y": "push"}) == ""
