"""Step 3 D, part 12 (resident alternatives, a report): per case, every class of `res` (g.extraction residents whose
weight is a case parameter -- the classes price.optional_ops does not propagate through), its producer op(s), and
whether each is optional under price.optional_ops; for a required one, the path that reached it in the fixed point
(the same propagation as optional_ops, with parent links), which must not pass a class of `res`.  For C5 also: each
expert's resident choices (the classes it reads as a resident weight instead of computing) and whether its producer op
is in the expert's computed set.
usage: python -P d12_residents.py OUT.json CASE...  (README section 5 environment)"""
import json
import sys

from proto.ir_study.common.cases import MESHES, case
from proto.ir_study.ir_c import experts as E
from proto.ir_study.ir_c.lower import computed
from proto.ir_study.ir_c.price import optional_ops


def paths(cs, res):
    """op -> the chain [(output class, op), (input class, op), ...] by which the fixed point reached it"""
    def sole(c):
        ps = cs.alternatives.get(c, ())
        return ps[0] if len(ps) == 1 and ps[0] in cs.ops else None
    via = {}
    todo = [(sole(c), c, None) for c in cs.outputs]
    while todo:
        op, c, parent = todo.pop()
        if op is None or op in via:
            continue
        via[op] = (c, parent)
        todo += [(sole(t), t, op) for t in cs.g.op_by_name(op).inputs if t not in res and t not in cs.inputs]

    def chain(op):
        out = []
        while op is not None:
            c, parent = via[op]
            out.append((c, op))
            op = parent
        return out[::-1]
    return {op: chain(op) for op in via}


def main(out, names):
    res_all = {}
    for name in names:
        cs = case(name, "full")
        res = {c: w for c, w in cs.g.extraction.residents.items() if w in cs.params}
        opt, req = optional_ops(cs), paths(cs, set(res))
        rows = []
        for c, w in res.items():
            prods = list(cs.alternatives.get(c, ()))
            row = dict(cls=c, weight=w, producers=[dict(op=p, optional=p in opt, path=req.get(p),
                                                        path_through_res=any(x in res for x, _ in req.get(p, [])))
                                                   for p in prods])
            rows.append(row)
            print(f"{name}: {c} (resident {w}): producers "
                  + ", ".join(f"{p['op']} {'optional' if p['optional'] else 'REQUIRED via ' + str(p['path'])}"
                              for p in row["producers"]), flush=True)
        experts = []
        if name == "C5":
            for label, knobs, make in E.programs(cs, MESHES[0]):
                try:
                    prog = make()
                except (ValueError, IndexError) as e:
                    continue
                choice = {**cs.choice, **dict(prog.choice)}
                ops = set(computed(cs, choice))
                reads = {c: dict(weight=w, producers_computed=[p for p in cs.alternatives.get(c, ()) if p in ops])
                         for c, w in res.items() if choice.get(c) == w}
                experts.append(dict(program=f"{label} {knobs}", resident_reads=reads))
                print(f"  {label} {knobs}: reads as residents {list(reads) or '-'}; their producers computed: "
                      f"{[p for r in reads.values() for p in r['producers_computed']] or '-'}", flush=True)
        res_all[name] = dict(res=rows, experts=experts)
    json.dump(res_all, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
