"""T1 implementation check (CPU), the user's hard check (a) for the GQA role fix R (runtime/dispatch._head_dims): on a
front end tracing a Llama-3-70B layer for training --
  hf     case("C8", "full") (llama_layer_train: HF LlamaDecoderLayer, q / k / v projections apart)
  titan  TorchTitan's 70B flavor, one layer (llama_train: titan_train.build; the fused per-KV-head QKV projection where
         the installed TorchTitan fuses it), made a case of part "train" by cases.case's own code over that graph
         (PROBE: cases._layer and cases.CASES are replaced in-process for the name "T70"; nothing else)
report, for every attention and attention_bwd op of the case:
  (1) the query roles (attention_roles: batch x head = the query heads, inner = the head dimension), whether the query
      group axis (the query's axes no K operand carries) is INNER, and the replicated op_time;
  (2) ir_c/space.splittable of the op (the axes a digit may split);
  (3) on 8 devices, the family splitting the KV-head axis (the head axis K carries) 8 ways: per device the block's S1
      compute price (cost.Blocks.compute) -- the same per device as the case's other front end when the roles agree;
  (4) ghost communication: every op of the case whose family can split the KV-head axis 8 ways (ir.check_family) gets
      that family; for every data edge (class t, producer p, reader c) between two such ops, price.pair of the two
      families -- whether t moves (Pair.moves) and its busy seconds.  No move is expected where both ends hold the
      same KV heads.
usage: python -P check_gqa.py hf|titan SEQ OUT.json"""
import json
import math
import sys
import time


def titan_case(seq):
    from autokernel.search.problem import structure
    from autokernel.workloads.registry import workload
    from proto.ir_study.common import cases
    g0, kw = workload(dict(kind="torch", model="llama_train", flavor="70B", L=1, seq=seq, mesh=[8]))
    g = structure(g0, kw["input_layouts"], kw["output_layouts"]).g
    cases._layer = lambda model, size: (g0, g, None)
    cases.CASES["T70"] = ("llama_train", "train")
    return cases.case("T70", "full")


def main():
    from autokernel.mesh.ir import Illegal, Mesh, Tiling
    from autokernel.price.leaf import op_time
    from autokernel.price.machine import load
    from autokernel.runtime.dispatch import _attention_axes, attention_roles, library_op
    from proto.ir_study.common.cases import case
    from proto.ir_study.common.cost import Blocks
    from proto.ir_study.ir_c.ir import Digit, Family, check_family, instantiate
    from proto.ir_study.ir_c.price import pair
    from proto.ir_study.ir_c.space import splittable
    front, seq, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    t0 = time.time()
    cs = case("C8", "full") if front == "hf" else titan_case(seq)
    g = cs.g
    m, tab = load("h100x8")
    blocks = Blocks(cs, m, tab)
    mesh = (("u", 8),)
    M = Mesh(mesh)
    size = lambda axes: math.prod(g.axes[a].size for a in axes)          # noqa: E731
    rec = dict(front=front, seq=seq, build_seconds=time.time() - t0, ops=len(cs.ops), attention={})
    kv = None
    for n in cs.ops:
        o = g.op_by_name(n)
        if o.kind not in ("attention", "attention_bwd"):
            continue
        lop = library_op(g, o)
        _, batch, head, seq_, inner = attention_roles(g, lop, lop.inputs[0])
        q, k = _attention_axes(g, lop, lop.inputs[0]), _attention_axes(g, lop, lop.inputs[1])
        group = [a for a in q if a not in k and a not in seq_]
        kv = next(a for a in batch + head if a in k)
        fam = Family(n, (Digit(kv, 8, "u"),))
        check_family(g, dict(mesh), fam)
        per_dev = sorted({round(blocks.compute(n, per[d][1]) * 1e6, 3) for _, per in instantiate(g, M, fam)
                          for d in per if per[d][1] is not None})
        rec["attention"][n] = dict(kind=o.kind, batch=batch, head=head, inner=inner,
                                   q_heads=size(batch) * size(head), head_dim=size(inner),
                                   group=[(a, g.axes[a].size, sorted(g.axes[a].flags)) for a in group],
                                   op_time_us=op_time(g, o, Tiling("mesh", n, ()), m, tab) * 1e6,
                                   splittable=splittable(g, o), kv_axis=kv, kv8_block_us_per_device=per_dev)
    fams = {}
    for n in cs.ops:
        if kv in g.op_by_name(n).iter_axes:
            try:
                f = Family(n, (Digit(kv, 8, "u"),))
                check_family(g, dict(mesh), f)
                fams[n] = f
            except Illegal:
                pass
    edges = []
    for c, fc in fams.items():
        for t in dict.fromkeys(g.op_by_name(c).inputs):
            p = cs.choice.get(t) or next((x for x in cs.alternatives.get(t, ()) if x in fams), None)
            if p not in fams:
                continue
            pr = pair(cs, mesh, t, blocks, fams[p], fc)
            edges.append(dict(t=t, producer=p, reader=c, moves=pr.moves,
                              busy_us={f"{e}{d}": round(s * 1e6, 3) for (e, d), s in pr.busy.items() if s}))
    rec.update(kv8_ops=len(fams), edges=len(edges), edges_with_moves=[e for e in edges if e["moves"]],
               seconds=time.time() - t0)
    json.dump(rec, open(out, "w"), indent=1, default=str)
    print(json.dumps({k: v for k, v in rec.items()}, indent=1, default=str)[:7000])


if __name__ == "__main__":
    main()
