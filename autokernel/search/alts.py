"""Graph-level alternatives: a region of the graph has several equivalent op sub-graphs
(Alt: same boundary tensors, any internal ops -- e.g. MLA as written vs with the weight absorption).  The joint MILP
picks one alternative per region (sum_a alt[a] = 1; every op of the chosen alternative covered by one candidate).
With one region (or a few), that MILP decomposes exactly: for a fixed choice of alternatives the rest of the problem
is the ordinary one on the spliced graph, so its optimum is the minimum over the alternatives' optima -- solved here
by enumerating the combinations (each solved by the usual pipeline), the joint choice recorded with every
alternative's objective."""
from __future__ import annotations

import itertools
from dataclasses import dataclass


@dataclass(frozen=True)
class Alt:
    region: str                     # which group of ops it replaces
    name: str                       # this alternative (e.g. asw | abs)


def choose(regions: dict, solve):
    """regions: {region: [Alt]}; solve({region: Alt}) -> (objective, payload) or None (infeasible).  Returns
    (best choice, its payload, [(choice, objective)]) -- the exact optimum of the alternatives MILP over these regions"""
    keys = sorted(regions)
    rows, best = [], None
    for combo in itertools.product(*(regions[k] for k in keys)):
        choice = dict(zip(keys, combo))
        r = solve(choice)
        if r is None:
            rows.append((choice, None))
            continue
        obj, payload = r
        rows.append((choice, obj))
        if best is None or obj < best[1]:
            best = (choice, obj, payload)
    if best is None:
        return None, None, rows
    return best[0], best[2], rows
