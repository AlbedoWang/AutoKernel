"""Step 3 D, part 9 (premise check, nothing changed), second table: d9_premise.py's pairs (adjacent in case.ops, no
data edge) split by whether b depends on a through a chain of data edges in the case graph (a is an ancestor of b: the
lowering's step placement then puts b's first task after a's first, and after a's last when a has one slot), next to
the interleave / reorder counts per (multi[a], multi[b]).  Nothing priced: reads d9_premise.py's JSON and the case.
usage: python -P d9_premise_dag.py PREMISE_JSON  (README section 5 environment)"""
import json
import sys
from collections import Counter, defaultdict

from proto.ir_study.common.cases import case


def ancestors(cs):
    g = cs.g
    writer = {cs.class_of.get(o, o): op for op in cs.ops for o in g.op_by_name(op).outputs}
    parents = {op: {writer[cs.class_of.get(t, t)] for t in g.op_by_name(op).inputs
                    if cs.class_of.get(t, t) in writer} for op in cs.ops}
    anc = {}
    for op in cs.ops:                               # case.ops is topological
        anc[op] = set(parents[op]).union(*(anc[p] for p in parents[op] if p in anc))
    return anc


def main(path):
    cs = case("C2", "full")
    anc = ancestors(cs)
    recs = json.load(open(path))["pairs"]
    table = defaultdict(Counter)
    for r in recs:
        dep = r["a"] in anc[r["b"]]
        key = (dep, int(r["multi_a"]), int(r["multi_b"]))
        table[key]["pairs"] += 1
        table[key]["interleave"] += bool(r["interleave"])
        table[key]["reorder"] += bool(r["reorder"])
    print("| b depends on a | multi[a], multi[b] | pairs | interleave | reorder |\n|---|---|---|---|---|")
    for k in sorted(table):
        v = table[k]
        print(f"| {'yes' if k[0] else 'no'} | {k[1]}, {k[2]} | {v['pairs']} | {v['interleave']} | {v['reorder']} |")
    dep_cases = [r for r in recs if r["a"] in anc[r["b"]] and (r["interleave"] or r["reorder"])]
    print(f"\ninterleave / reorder with b depending on a: {len(dep_cases)}")
    for r in dep_cases[:20]:
        print(f"  {r['program']}: {r['a']} -> {r['b']}, multi {int(r['multi_a'])},{int(r['multi_b'])}; interleave "
              f"{r['interleave'][:1]}, reorder {r['reorder'][:1]}")
    pairs = sorted({(r["a"], r["b"]) for r in recs if r["a"] not in anc[r["b"]]})
    print(f"\nadjacent pairs without a dependence path (any program): {len(pairs)}: {pairs}")


if __name__ == "__main__":
    main(sys.argv[1])
