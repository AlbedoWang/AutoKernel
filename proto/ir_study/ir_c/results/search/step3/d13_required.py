"""Step 3 D, part 13: the required ops of price.optional_ops (D13: p required iff the case outputs cannot be derived
without p) per case, against
  - the brute force where it is small enough: every G' choice assignment (per class with two or more producer ops, one
    of them; per resident-parameter class, its producer op(s) or the resident), when their number is <= LIMIT; the
    intersection of lower.computed(case, choice) over the valid ones (every class the computed ops read is a case
    input, a weight, a chosen resident or the output of a computed op; every case output produced) must equal it;
  - D11's rule and D12's fixed point (copied below), for the record.
usage: python -P d13_required.py OUT.json LIMIT CASE...  (README section 5 environment)"""
import itertools
import json
import math
import sys

from proto.ir_study.common.cases import case
from proto.ir_study.ir_c.lower import computed
from proto.ir_study.ir_c.price import optional_ops


def d11_optional(cs):
    """D11's rule (price.py:192 of ddb3da1)"""
    base = set(computed(cs, cs.choice))
    return {op for op in cs.ops if op not in base or any(
        len(cs.alternatives.get(cs.class_of[t], ())) > 1 for t in cs.g.op_by_name(op).outputs)}


def d12_optional(cs):
    """D12's backward fixed point (price.optional_ops of 5cbf47b)"""
    res = {c for c, w in cs.g.extraction.residents.items() if w in cs.params}

    def sole(c):
        ps = cs.alternatives.get(c, ())
        return ps[0] if len(ps) == 1 and ps[0] in cs.ops else None
    todo, req = [sole(c) for c in cs.outputs], set()
    while todo:
        op = todo.pop()
        if op is None or op in req:
            continue
        req.add(op)
        todo += [sole(c) for c in cs.g.op_by_name(op).inputs if c not in res and c not in cs.inputs]
    return {op for op in cs.ops if op not in req}


def brute(cs, limit):
    res = {c: w for c, w in cs.g.extraction.residents.items() if w in cs.params}
    slots = {c: list(cs.alternatives.get(c, ())) + ([res[c]] if c in res else [])
             for c in set(cs.alternatives) | set(res)}
    slots = {c: v for c, v in slots.items() if len(v) > 1}
    n = math.prod(len(v) for v in slots.values())
    if n > limit:
        return n, None, None
    keys = sorted(slots)
    inter, valid = None, 0
    for pick in itertools.product(*(slots[c] for c in keys)):
        choice = {**cs.choice, **dict(zip(keys, pick))}
        ops = set(computed(cs, choice))
        made = {cs.class_of[t] for op in ops for t in cs.g.op_by_name(op).outputs}
        have = made | set(cs.inputs) | set(cs.params) | {c for c, w in res.items() if choice.get(c) == w}
        if not set(cs.outputs) <= made or any(not set(cs.g.op_by_name(op).inputs) <= have for op in ops):
            continue
        valid += 1
        inter = ops if inter is None else inter & ops
    return n, valid, inter


def main(out, limit, names):
    res_all = {}
    for name in names:
        cs = case(name, "full")
        opt = optional_ops(cs)
        req = [op for op in cs.ops if op not in opt]
        n, valid, inter = brute(cs, limit)
        same = None if inter is None else set(req) == inter
        d11, d12 = d11_optional(cs), d12_optional(cs)
        row = dict(ops=len(cs.ops), optional=sorted(opt, key=cs.ops.index), required=req, choices=n,
                   brute_force=inter is not None, valid_choices=valid, brute_equal=same,
                   brute_required=sorted(inter, key=cs.ops.index) if inter is not None else None,
                   d11_optional=sorted(d11, key=cs.ops.index), d12_optional=sorted(d12, key=cs.ops.index),
                   equal_d11=opt == d11, vs_d11=dict(newly_optional=sorted(opt - d11, key=cs.ops.index),
                                                     newly_required=sorted(d11 - opt, key=cs.ops.index)))
        res_all[name] = row
        print(f"{name}: {len(cs.ops)} ops; optional {len(opt)}, required {len(req)}; G' choice assignments {n}"
              + (f" -> brute force over them: {valid} valid, intersection == required: {same}" if inter is not None
                 else f" > {limit}: no brute force"), flush=True)
        print(f"  optional: {row['optional']}")
        print(f"  required: {req}")
        print(f"  vs D11's rule ({len(d11)} optional): equal {opt == d11}; newly optional "
              f"{row['vs_d11']['newly_optional']}; newly required {row['vs_d11']['newly_required']}")
        print(f"  vs D12's fixed point: {len(d12)} optional; D12-optional now required: "
              f"{sorted(d12 - opt, key=cs.ops.index)}", flush=True)
    json.dump(res_all, open(out, "w"), indent=1)
    if any(r["brute_equal"] is False for r in res_all.values()):
        sys.exit(1)


if __name__ == "__main__":
    main(sys.argv[1], int(float(sys.argv[2])), sys.argv[3:])
