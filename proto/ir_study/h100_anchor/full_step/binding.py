"""Check a decoder template against the actual joint graph, before any GPU execution."""
import gzip
import pickle
from collections import Counter
from itertools import permutations
from dataclasses import replace

from autokernel.kernel.expr import subst_axes
from autokernel.search.repeated import _bind, _canonical
from autokernel.workloads.llama_torch import LAYERS
from proto.ir_study.common.cases import _classes, leaves
from structure import s, g

with gzip.open("case.pkl.gz") as f:
    case = pickle.load(f)
a, b = case.g, s.g
ca, cb = case.class_of, _classes(b)[0]
internal = set(ca.values())
run, = s.fold.runs
assert run.count == LAYERS


def ports(gr, names):
    return tuple((gr.tensors[t].dtype, tuple(gr.axes[d].size for d in leaves(gr, t))) for t in names)


def shape(gr, op):
    return op.phase, op.kind, sorted(ports(gr,op.inputs)), ports(gr,op.outputs)


def bind(ops):
    remaining = {o.name:o for o in ops if o.phase != "opt"}
    produced = {cb[t] for o in remaining.values() for t in o.outputs}
    names, reverse, axes, inv, matches = {}, {}, {}, {}, {}
    for name in case.ops:
        op = a.op_by_name(name)
        for other in remaining.values():
            if shape(a,op) != shape(b,other):
                continue
            mapping, back = names.copy(), reverse.copy()
            if not all(_bind(mapping, back, ca[x], cb[y]) for x,y in zip(op.outputs, other.outputs, strict=True)):
                continue
            for targets in permutations(other.inputs):
                if ports(a,op.inputs) != ports(b,targets):
                    continue
                if any((x in internal) != (y in produced) or (x in case.params) != (y in params)
                       for x,y in zip(op.inputs,targets)):
                    continue
                m, rev, ax, ia = mapping.copy(), back.copy(), axes.copy(), inv.copy()
                if not all(_bind(m,rev,x,y) for x,y in zip(op.inputs,targets)):
                    continue
                if not all(_bind(ax,ia,i,j) for x,y in zip(op.inputs+op.outputs,targets+other.outputs)
                           for i,j in zip(leaves(a, x), leaves(b, y), strict=True)):
                    continue
                # Rename virtual axes too, including a key index read from a query-indexed tensor.
                if not all(_bind(ax, ia, op.spec.get("rename", {}).get(x, {}).get(i, i),
                                 other.spec.get("rename", {}).get(y, {}).get(j, j))
                           for x, y in zip(op.inputs, targets)
                           for i, j in zip(leaves(a, x), leaves(b, y), strict=True)):
                    continue
                if {ax.get(d,d) for d in op.iter_axes} != set(other.iter_axes):
                    continue
                if any(_canonical(subst_axes(op.roots[x],ax),m,{}) != _canonical(other.roots[y],{},{})
                       for x,y in zip(op.outputs,other.outputs)):
                    continue
                names, reverse, axes, inv = m, rev, ax, ia
                break
            else:
                continue
            matches[name] = other.name
            del remaining[other.name]
            break
        else:
            raise ValueError((op.name, op.inputs, [o.name for o in remaining.values() if shape(b,o)==shape(a,op)]))
    assert not remaining
    updates = {o.inputs[0]:o.inputs[1] for o in ops if o.phase=="opt"}
    assert updates == {names[w]:names[dw] for dw,w in case.paired.items()}
    for t, val in case.traced.meta["torch"]["consts"].items():
        if t in names and not val.equal(g.meta["torch"]["consts"][names[t]]):
            raise ValueError(("unequal bound constant", t))
    return names, axes, matches

updates = [o for o in b.ops if o.phase=="opt"]
params = {o.inputs[0] for o in updates}
assert len(updates) == len(params)
bindings, substitutions = [], []
for i in range(run.count):
    ops = [b.op_by_name(s.seq[j]) for j in run.segments(i)]
    m, axes, matches = bind(ops)
    substitutions.append((axes, matches))
    print("matched", i, Counter(o.phase for o in ops), *(m[t] for t in ("X0","X1","dX1","dX0")))
    bindings.append(m)
for left, right in zip(bindings[1:], bindings):
    assert left["X1"] == right["X0"] and right["dX0"] == left["dX1"]
weights = {m[t] for m in bindings for t in case.params}
assert len(weights) == run.count * len(case.params)
print("matching",len(bindings),"layers",len(weights),"updated layer weights", sorted(params-weights))

def instantiate(index, program):
    """Use the actual tensors, expressions and optimizer pairings of one full-graph occurrence."""
    t = bindings[index]
    axes, ops = substitutions[index]

    def digits(ds):
        return tuple(replace(d, axis=axes[d.axis]) for d in ds)

    def choice(items):
        return tuple((t[k], ops[v] if v in ops else t[v]) for k,v in items)

    names = tuple(ops[n] for n in case.ops)
    inputs = tuple(t[x] for x in case.inputs)
    outputs = tuple(t[x] for x in case.outputs)
    layer = replace(case, g=b, traced=g, ops=names, inputs=inputs, outputs=outputs,
                    class_of={o:cb[o] for n in names for o in b.op_by_name(n).outputs},
                    choice=dict(choice(case.choice.items())),
                    alternatives={t[k]:tuple(ops[v] for v in vs) for k,vs in case.alternatives.items()},
                    paired={t[k]:t[w] for k,w in case.paired.items()},
                    params=tuple(t[w] for w in case.params), sharded=axes[case.sharded],
                    traced_names={})
    families = tuple(replace(f, op=ops[f.op], splits=digits(f.splits),
                             routing=tuple((t[x], route) for x,route in f.routing)) for f in program.mappings)
    bound = replace(program, mappings=families, graph_selection=choice(program.graph_selection),
                    parameter_placement=tuple((t[w],digits(ds)) for w,ds in program.parameter_placement),
                    fences=tuple(ops[n] for n in program.fences))
    return layer, bound
