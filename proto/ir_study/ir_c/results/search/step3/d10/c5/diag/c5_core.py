# scratch (D10 C5 diagnosis): the fusion candidate graph of the C5 factored space and the 2-core parts that
# milp._forest_sets enumerates; stops the build right there
import sys
from collections import defaultdict
from autokernel.price.machine import load
from proto.ir_study.common.cases import case
from proto.ir_study.ir_c import milp
from proto.ir_study.ir_c.factored import FMILP, FSpace


class Stop(Exception):
    pass


def report(edges):
    adj = defaultdict(set)
    for e in edges:
        adj[e[1]].add(e[2])
        adj[e[2]].add(e[1])
    core = set(adj)
    while True:
        drop = {v for v in core if len(adj[v] & core) < 2}
        if not drop:
            break
        core -= drop
    print(f"candidate fusion edges {len(edges)} over {len(adj)} ops; 2-core {len(core)} ops")
    seen = set()
    for v in sorted(core):
        if v in seen:
            continue
        part, todo = set(), [v]
        while todo:
            u = todo.pop()
            if u not in part:
                part.add(u)
                todo.extend(adj[u] & core)
        seen |= part
        inside = sorted((e[1], e[2], e[0]) for e in edges if e[1] in part and e[2] in part)
        print(f"part of {len(part)} ops, {len(inside)} edges: {sorted(part)}")
        for e in inside:
            print(f"  {e[0]} -> {e[1]} ({e[2]})")
    raise Stop


milp._forest_sets = report
cs = case(sys.argv[2], "full")
m, tab = load("h100x8")
fs = FSpace.load(sys.argv[1], cs, m, tab)
try:
    FMILP(fs, threads=8)
except Stop:
    pass
