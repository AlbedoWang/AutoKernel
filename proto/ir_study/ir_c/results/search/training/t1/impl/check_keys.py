"""T1 implementation check (CPU): the identity of existing graphs, run once on HEAD's source and once on the changed
source (PYTHONPATH picks which).  Per case of CASES (C4, C6 at full size; their traced layer and the extracted graph
the case solves) and per W4 workload of tests/unit/test_workloads_v2.py (LLAMA_V1): Graph.key() and the sha256 of a
canonical JSON dump of the graph (axes with sizes, parts, flags and sums; tensors with axes, dtype and role; inputs;
outputs; every op's name, kind, phase, inputs, outputs, iteration and contract axes and spec; definitions).  Also the
query roles and the replicated op_time of every attention op of the case (runtime/dispatch.attention_roles, fix R).
usage: python -P check_keys.py OUT.json"""
import hashlib
import json
import sys


def dump(g):
    body = dict(axes={a: [x.size, list(x.parts), sorted(x.flags), list(x.sum_of)] for a, x in sorted(g.axes.items())},
                tensors={t: [list(x.axes), x.dtype, x.role] for t, x in g.tensors.items()},
                inputs=list(g.inputs), outputs=list(g.outputs),
                ops=[[o.name, o.kind, o.phase, list(o.inputs), list(o.outputs), list(o.iter_axes), list(o.contract_axes),
                      repr(sorted(o.spec.items(), key=lambda kv: kv[0]))] for o in g.ops],
                definitions={t: repr(v) for t, v in sorted(g.definitions.items())})
    return hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()


def main():
    import math
    from autokernel.mesh.ir import Tiling
    from autokernel.price.leaf import op_time
    from autokernel.price.machine import load
    from autokernel.runtime.dispatch import attention_roles, library_op
    from autokernel.workloads.registry import model_workload, workload
    from proto.ir_study.common.cases import case
    m, tab = load("h100x8")
    out = {}
    for name in ("C4", "C6"):
        cs = case(name, "full")
        g = cs.g
        roles = []
        for n in cs.ops:
            o = g.op_by_name(n)
            if o.kind != "attention":
                continue
            lop = library_op(g, o)
            _, b, h, s, i = attention_roles(g, lop, lop.inputs[0])
            size = lambda axes: math.prod(g.axes[a].size for a in axes)          # noqa: E731
            roles.append([n, b, h, s, i, size(b) * size(h), op_time(g, o, Tiling("mesh", n, ()), m, tab)])
        out[name] = dict(traced_key=cs.traced.key(), traced_sha=dump(cs.traced), key=g.key(), sha=dump(g),
                         ops=list(cs.ops), outputs=list(cs.outputs), roles=roles)
    w4 = {"prefill_layer": dict(kind="torch", model="llama_prefill", L=1, batch=1, mesh=[8], ends={},
                                config=dict(max_position_embeddings=4096)),
          "decode_L2": dict(model_workload("llama_decode", 8), L=2)}
    for name, d in w4.items():
        g, _ = workload(d)
        out[f"W4_{name}"] = dict(key=g.key(), sha=dump(g))
    json.dump(out, open(sys.argv[1], "w"), indent=1, default=str)
    print(json.dumps({k: {q: v[q] for q in v if q in ("traced_key", "key", "traced_sha", "sha")} for k, v in out.items()},
                     indent=1))


if __name__ == "__main__":
    main()
