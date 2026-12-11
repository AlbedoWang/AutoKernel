"""T0.1 front-end audit, CPU-only read-only check (no GPU): how price/leaf.op_model reads the attention / attention_bwd
ops of the traced TorchTitan training step (check_trace.py's trace, same --compat probe): per op the roles
runtime/dispatch.attention_roles assigns to the query operand's axes (batch / heads / ...), the local sizes, whether a
measured leaf row (price/leaf.measured_time) exists, and the whole-op replicated price (price/leaf.op_time).  Also the
FLOP count implied by the full head count (KV heads x query group) for comparison."""
import argparse
import json
import math
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flavor", required=True)
    ap.add_argument("--layers", type=int, required=True)
    ap.add_argument("--seq", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from check_trace import compat_model_config
    compat_model_config()
    from autokernel.mesh.ir import Tiling
    from autokernel.price.leaf import attn_table, measured_time, op_time
    from autokernel.price.machine import load
    from autokernel.runtime.dispatch import attention_roles, library_op
    from autokernel.workloads.registry import workload
    g, _ = workload(dict(kind="torch", model="llama_train", flavor=a.flavor, L=a.layers, seq=a.seq, mesh=[8]))
    m, tab = load("h100x8")
    tc = m.gpu.compute["tc"]
    rows = []
    for o in g.ops:
        if o.kind not in ("attention", "attention_bwd"):
            continue
        lop = library_op(g, o)
        til = Tiling("mesh", o.name, ())
        roles = attention_roles(g, lop, lop.inputs[0])
        q_axes = [x for ax in g.tensors[o.inputs[0]].axes for x in g.leaf_axes(ax)]
        sizes = {x: g.axes[x].size for x in q_axes}
        seq = g.axes[o.spec["query_axis"]].size
        dh = 128
        heads_all = math.prod(n for x, n in sizes.items() if x != o.spec["query_axis"]) // dh
        pair_flops = (6 * dh + 4 * dh) if o.kind == "attention_bwd" else 2 * (dh + dh)
        rows.append(dict(op=o.name, kind=o.kind, q_leaf_axes=sizes, roles=[str(r) for r in roles],
                         measured_row=measured_time(g, o, til, m) is not None,
                         attn_table_loaded=bool(attn_table("h100")),
                         op_time_us=op_time(g, o, til, m, tab) * 1e6,
                         heads_all=heads_all,
                         flop_time_all_heads_causal_us=pair_flops * seq * seq / 2 * heads_all / tc * 1e6))
        if len(rows) >= 4:
            break
    json.dump(dict(argv=sys.argv, tc=tc, rows=rows), open(a.out, "w"), indent=1, default=str)
    print(json.dumps(rows, indent=1, default=str))


if __name__ == "__main__":
    main()
