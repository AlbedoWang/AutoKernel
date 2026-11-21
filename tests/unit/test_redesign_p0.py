"""PLAN_redesign P0 regressions on existing workload graphs and recorded prices."""
import json
from pathlib import Path

from autokernel.kernel.api import PriceStore
from autokernel.kernel.expr import canon
from autokernel.kernel.lower_ops import lower
from autokernel.kernel.rewrite import enumerate_variants, kernel_distinct, roots_key
from tests.helpers import kernel_graphs as G


def test_general_family_survives_price_store_roundtrip(tmp_path):
    source = Path(__file__).resolve().parents[2] / "autokernel/data/prices/h100x8.jsonl"
    row = next(r for r in map(json.loads, source.read_text().splitlines())
               if isinstance(r.get("family"), list) and r["family"][:1] == ["general"] and r["status"] == "OK")
    family = "general:" + "".join(row["family"][1:])
    store = PriceStore(str(tmp_path / "prices.jsonl"))
    store.record_measurement(row["key"], family, row["pred"], row["meas"], detail=row["detail"])
    loaded = PriceStore(store.path)
    assert loaded.ratio(family) == store.ratio(family)
    assert loaded.ratio(family)[1] == 1
    # Existing plans and measurement files used a JSON list of individual hash characters.
    loaded.rows = [row]
    loaded.note_pred(row["key"], row["pred"])
    assert loaded.ratio(family) == store.ratio(family)


def test_reassociation_keeps_distinct_expressions():
    g = G.lora_graph(m=4, k=8, r=4, n=4)
    kg = lower(g, [o.name for o in g.ops], G.no_tiling(g))
    variants = enumerate_variants(kg.roots, depth=3, verify=False)
    expected = {roots_key(dict(zip(v.roots, canon(list(v.roots.values()))))) for v in variants}
    actual = {roots_key(dict(zip(v.roots, canon(list(v.roots.values()))))) for v in kernel_distinct(variants)}
    assert actual == expected
