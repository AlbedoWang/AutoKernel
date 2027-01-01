"""Weight starts of a Block IR program: where every weight it reads starts (BlockProgram.parameter_placement), chosen among the 1/N
placements by coordinate descent on S1 -- one routine shared by the expert baseline (results/search/step3/
b_baseline.py) and Stage 2 (lns.py, M4_WeightCoord).

  candidates  per weight, space.param_options (the 1/N rule, NOTES_search.md section 12: 1/N of the weight on every
              device, one digit per mesh dim on a non-inner axis), exactly the set b_baseline enumerated
              exhaustively before (its legacy path);
  weights     the weights the program's lowering places (lower.place_params): the model weights its computed ops
              read, then the resident weights its G' takes for a class a computed op reads (program_weights);
  aligned init  per weight the candidate with the fewest one-sided gather bytes: summed over the devices, the bytes
              of what the device fetches of the weight directly over all its readers under the program's families
              (lower._Lowering.need: the hull of the readers' blocks, the box lowering places a weight at when the
              program lists no start for it) outside the candidate's block on that device (lower.place_params' box);
              ties to the lower candidate index.  No pricing model: boxes and common/cost.nbytes only;
  order       by the case.ops position of the weight's first reader under G' (a computed op reading the class lowering
              places it under), ties by name;
  descent     per weight in that order, every other candidate with the rest fixed, priced by the full S1 makespan
              (common/cost.price of lower.lower); the cheapest is taken when it improves strictly on the current one
              by more than REL relative, ties among the others to the lower index; a tie with the current keeps it.
              Passes until one changes nothing.  S1 memoized by the placement (one candidate index per weight); a
              placement whose lowering or pricing raises (Illegal, ValueError, IndexError) prices as infinity, its
              error in the trace.
The result is a local optimum of S1 under single-weight moves; nothing is claimed for moves of two weights at once."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

from autokernel.mesh.ir import Illegal
from autokernel.compiler.ir.geometry import intersect, make_box
from autokernel.compiler.cost import nbytes, price
from autokernel.compiler.ir.block import blocks as digit_blocks
from autokernel.compiler.ir.block import values
from autokernel.compiler.lower import _Lowering, computed, lower
from autokernel.compiler.search.space import param_options

REL = 1e-9


def program_weights(cs, prog):
    """the weights the program's lowering places (lower.place_params): model weights its computed ops read, and the
    resident weights its G' takes for a class some computed op reads"""
    choice = {**cs.choice, **dict(prog.graph_selection)}
    read = {t for op in computed(cs, choice) for t in cs.g.op_by_name(op).inputs}
    out = [w for w in cs.params if w in read]
    out += [n for c, n in choice.items() if n in cs.params and c in read and n not in out]
    return out


def placed_as(cs, prog, w):
    """the class lowering places weight w under: w itself, or the class whose G' choice is the resident w"""
    choice = {**cs.choice, **dict(prog.graph_selection)}
    return next((c for c, n in choice.items() if n == w and c != w), w)


def gather_bytes(cs, mesh, prog, weights, options):
    """{weight: [one-sided gather bytes of each candidate]}: summed over the devices, the bytes of the device's direct
    need of the weight (lower._Lowering.need) outside the candidate's block on it"""
    L, g = _Lowering(cs, mesh, prog, "weights"), cs.g
    out = {}
    for w in weights:
        t = placed_as(cs, prog, w)
        row = []
        for digits in options[w]:
            total = 0
            for dev in L.b.devices:
                need = L.need(t, dev)
                if need is None:
                    continue
                held = make_box(g, digit_blocks(g, digits, values(L.mesh, digits, dev)))
                inside = intersect(g, need, held)
                total += nbytes(g, t, need) - (nbytes(g, t, inside) if inside is not None else 0)
            row.append(total)
        out[w] = row
    return out


def reader_order(cs, prog, weights):
    """weights by the case.ops position of their first reader under G', ties by name"""
    choice = {**cs.choice, **dict(prog.graph_selection)}
    ops = computed(cs, choice)
    pos = {op: cs.ops.index(op) for op in ops}

    def first(w):
        t = placed_as(cs, prog, w)
        return min((pos[op] for op in ops if t in cs.g.op_by_name(op).inputs), default=math.inf)
    return sorted(weights, key=lambda w: (first(w), w))


@dataclass(frozen=True)
class WeightCoord:
    params: tuple               # ((weight, digits), ...) the final starts, in the descent order
    s1: float                   # S1 makespan of the final starts
    breakdown: dict             # S1's breakdown of the final starts
    init_params: tuple          # the aligned init
    init_s1: float
    init_gather: dict           # weight -> gather bytes of each candidate (the init takes the argmin)
    order: tuple                # the weights in descent order
    options: dict               # weight -> number of candidates
    passes: int                 # passes run, the last one changing nothing
    evaluations: int            # distinct S1 evaluations (memo misses), the init's included
    trace: tuple                # per step: pass, weight, candidate S1s, the taken index, S1 before / after


def weight_coord_descent(cs, mesh, prog, m, tab, blocks):
    """the coordinate-descent weight starts of `prog` (its params replaced) on case cs and mesh; S1 on machine m,
    table tab and Blocks blocks (the caller's: its memo shared)"""
    mesh = tuple(tuple(d) for d in mesh)
    weights = program_weights(cs, prog)
    options = {w: param_options(cs.g, w, mesh) for w in weights}
    order = tuple(reader_order(cs, prog, weights))
    gb = gather_bytes(cs, mesh, prog, order, options)
    memo, errors = {}, {}

    def s1(idx):
        if idx not in memo:
            params = tuple((w, options[w][i]) for w, i in zip(order, idx))
            try:
                r = price(cs, lower(cs, mesh, replace(prog, parameter_placement=params)), m, tab, blocks)
                memo[idx] = (r.makespan, r.breakdown)
            except (Illegal, ValueError, IndexError) as ex:
                memo[idx] = (math.inf, None)
                errors[idx] = f"{type(ex).__name__}: {ex}"[:200]
        return memo[idx][0]

    cur = tuple(min(range(len(options[w])), key=lambda i: (gb[w][i], i)) for w in order)
    init, init_s1 = cur, s1(cur)
    trace, passes, changed = [], 0, True
    while changed:
        passes += 1
        changed = False
        for j, w in enumerate(order):
            before = s1(cur)
            tried = {i: s1(cur[:j] + (i,) + cur[j + 1:]) for i in range(len(options[w]))}
            best = min((i for i in tried if i != cur[j]), key=lambda i: (tried[i], i), default=None)
            take = best is not None and (before == math.inf and tried[best] < math.inf
                                         or before - tried[best] > REL * before)
            if take:
                cur = cur[:j] + (best,) + cur[j + 1:]
                changed = True
            trace.append(dict(pass_=passes, weight=w, s1=[tried[i] for i in range(len(options[w]))],
                              errors={i: errors[cur[:j] + (i,) + cur[j + 1:]] for i in tried
                                      if cur[:j] + (i,) + cur[j + 1:] in errors},
                              taken=cur[j], before=before, after=s1(cur)))
    return WeightCoord(params=tuple((w, options[w][i]) for w, i in zip(order, cur)), s1=s1(cur),
                       breakdown=memo[cur][1], init_params=tuple((w, options[w][i]) for w, i in zip(order, init)),
                       init_s1=init_s1, init_gather=gb, order=order, options={w: len(options[w]) for w in order},
                       passes=passes, evaluations=len(memo), trace=tuple(trace))
