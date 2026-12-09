"""Which implementations the new dispatch gives C5's attention ops (full size, h100x8): per attention op its dispatch
default, mla_dims, fa3_qv_fits, and capable_impls / leaf_key / measured rows at the whole-op block of every head extent
the nonregional enumeration lists (Blocks._tiling with both sequence axes whole, as Blocks._causal prices them), and
Blocks.leaf_impl's choice with the current tables.
usage (pro6000, README section 5 environment): python -P forms_dispatch.py"""
import json

from autokernel.price.leaf import measured_time
from autokernel.price.machine import load
from autokernel.runtime.dispatch import capable_impls, dispatch, fa3_qv_fits, library_op, mla_dims
from proto.ir_study.common.cases import case
from proto.ir_study.common.cost import Blocks

CALLS = "proto/ir_study/ir_c/results/search/h100_calib/attention/nonregional_calls.json"


def main():
    cs = case("C5", "full")
    m, tab = load("h100x8")
    bl = Blocks(cs, m, tab)
    g = cs.g
    calls = [c for c in json.load(open(CALLS))["calls"] if c["case"] == "C5"]
    for name in [n for n in cs.ops if g.op_by_name(n).kind == "attention"]:
        op = g.op_by_name(name)
        lop = library_op(g, op)
        print(f"{name}: inputs {len(lop.inputs)}, causal {bool(lop.spec.get('causal'))}, dispatch {dispatch(g, op)}, "
              f"mla_dims {mla_dims(g, lop)}, fa3_qv_fits {fa3_qv_fits(g, op)}, score_parts {lop.spec.get('score_parts')}")
        for c in sorted((c for c in calls if c["op"] == name), key=lambda c: dict(c["ext"])["q_b_proj_weight00"]):
            ext = dict(map(tuple, c["ext"]))
            skip = (op.spec["query_axis"], op.spec["key_axis"])
            gm, tiling = bl._tiling(op, ext, skip)
            impls = capable_impls(gm, op, tiling)
            rows = {i: measured_time(gm, op, tiling, m, None if k == 0 else i) for k, i in enumerate(impls)}
            print(f"  heads {ext['q_b_proj_weight00']:3d}: capable {impls}, measured rows (s) {rows}, "
                  f"leaf_impl {bl.leaf_impl(op, ext, skip)}, key = enumerated key: "
                  f"{c['key'] == __import__('autokernel.price.leaf', fromlist=['leaf_key']).leaf_key(gm, op, tiling)}")


if __name__ == "__main__":
    main()
