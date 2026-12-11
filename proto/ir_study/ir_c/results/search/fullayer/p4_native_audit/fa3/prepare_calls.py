"""FA3 step 3 (data preparation, nothing is run or timed): the calls files of the FA3 table rows.
From ATTN_CALLS (h100_anchor/attn_calls.py on C4 / C6, meshes 8 and 2x4: every distinct regional attention library
call S1 prices in those spaces) every call FlashAttention-3's plain call can run -- "fa3" in
runtime/dispatch.capable_impls on the call's block graph and tiling, built exactly as calib_micro.py attention builds
them (cost.Blocks._tiling with both sequence axes whole) -- written with "impl": "fa3":
  fa3_calls.json      every FA3-capable call (calib_micro.py attention times it, keyed piece_key(..., "fa3"))
  fa3_sample.json     random.seed(0), random.sample(fa3 calls, 160): the cost estimate before the full measurement
  cudnn_sample.json   the same 160 calls without "impl" (the dispatch default, cuDNN): the paired arm, same box, same
                      batch, against the table's rows of the same keys (drift) and FA3 (ratio)
Each list is ordered largest call first then round-robin friendly (calib_micro: call j on rank j mod 8).
usage (README section 5 environment): python -P prepare_calls.py ATTN_CALLS.json OUT_DIR"""
import json
import math
import os
import random
import sys
from collections import Counter

from autokernel.price.machine import load
from autokernel.runtime.dispatch import capable_impls
from proto.ir_study.common.cases import case
from proto.ir_study.common.cost import Blocks


def main(src, out):
    os.makedirs(out, exist_ok=True)
    calls = json.load(open(src))["calls"]
    m, tab = load("h100x8")
    blocks, fa3, why = {}, [], Counter()
    for c in calls:
        if c["case"] not in blocks:
            blocks[c["case"]] = Blocks(case(c["case"], "full"), m, tab)
        bl = blocks[c["case"]]
        g = bl.g
        op = g.op_by_name(c["op"])
        qa, ka = op.spec["query_axis"], op.spec["key_axis"]
        ext = {**{a: n for a, n in c["other"]}, qa: g.axes[qa].size, ka: g.axes[ka].size}
        gm, tiling = bl._tiling(op, ext, (qa, ka))
        impls = capable_impls(gm, op, tiling)
        why[(c["case"], impls)] += 1
        if "fa3" in impls[1:]:
            fa3.append(dict(c, impl="fa3"))
    work = lambda c: c["B"] * c["Hq"] * c["rows"] * c["keys"] * (c["Dqk"] + c["Dv"])          # noqa: E731
    fa3.sort(key=lambda c: -work(c))
    random.seed(0)
    sample = random.sample(fa3, min(160, len(fa3)))
    sample.sort(key=lambda c: -work(c))
    src_note = f"{os.path.basename(src)}; prepare_calls.py"
    json.dump(dict(source=src_note, calls=fa3), open(os.path.join(out, "fa3_calls.json"), "w"), indent=1)
    json.dump(dict(source=src_note + ", random.seed(0), random.sample(fa3 calls, 160)", calls=sample),
              open(os.path.join(out, "fa3_sample.json"), "w"), indent=1)
    json.dump(dict(source=src_note + ", fa3_sample.json without impl (the dispatch default)",
                   calls=[{k: v for k, v in c.items() if k != "impl"} for c in sample]),
              open(os.path.join(out, "cudnn_sample.json"), "w"), indent=1)
    print(f"calls {len(calls)}; capable_impls per case: {dict(why)}")
    by_case = dict(Counter(c["case"] for c in fa3))
    print(f"FA3-capable {len(fa3)} (by case {by_case}, diagonal {sum(c['diagonal'] for c in fa3)}); sample "
          f"{len(sample)} (by case {dict(Counter(c['case'] for c in sample))})")
    total, part = sum(map(work, fa3)), sum(map(work, sample))
    print(f"total work (B Hq rows keys (Dqk + Dv)): all {total:.4g}, sample {part:.4g} (ratio "
          f"{total / max(1, part):.1f}); calls ratio {len(fa3) / max(1, len(sample)):.1f}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
