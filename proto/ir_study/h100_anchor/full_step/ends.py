"""Map the graph between and outside the repeated regions using their real cut tensors."""
from collections import defaultdict
from dataclasses import replace
import json

from autokernel.compiler.artifacts import plan_json, program_json
from autokernel.compiler.pipeline import compile_exterior
from autokernel.compiler.search.coarsen import coarsen
from autokernel.compiler.search.spatial import SpatialSpace
from autokernel.compiler.topology import remote
from autokernel.price.machine import load
from autokernel.compiler.physical.layout import Replay
from proto.ir_study.common.cases import Case
from binding import b, cb, case, g, s, updates, weights


class _Exterior(Case):
    def io(self, mesh, starts=None):
        # CP owns contiguous sequence blocks. Ranks within the TP group share one input block.
        ins, outs = super().io(mesh, starts)
        if not remote(range(self.g.mesh.world)):
            replicated, _ = Case.io(replace(self, sharded=None), mesh)
            for t in self.g.inputs:
                if t in ins:
                    ins[t] = replicated[t]
            return ins, outs
        cp, tp = mesh
        blocks, _ = Case.io(self, (cp,))
        for t in ("tok", "labels"):
            ins[t] = [(r * tp[1] + j, box) for r, box in blocks[t] for j in range(tp[1])]
        return ins, outs


# Evaluate the subgraph that depends only on immutable buffers at initialization.
immutable = set(b.params) - {o.inputs[0] for o in updates}
initial, dynamic = [], []
for i, n in enumerate(s.seq):
    op = b.op_by_name(n)
    if s.fold.place(i) or op.phase == "opt":
        continue
    if set(op.inputs) <= immutable:
        initial.append(n)
        immutable.update(cb[y] for y in op.outputs)
    else:
        dynamic.append(n)
ops = tuple(dynamic)
print("immutable", initial)
ports = {t:cb[t] for n in ops for t in b.op_by_name(n).outputs}
writers = defaultdict(list)
for n in ops:
    for t in b.op_by_name(n).outputs:
        writers[cb[t]].append(n)
read = dict.fromkeys(t for n in ops for t in b.op_by_name(n).inputs)
consumed = {t for i,n in enumerate(s.seq) if s.fold.place(i) for t in b.op_by_name(n).inputs}
pairing = {o.inputs[1]:o.inputs[0] for o in updates if o.inputs[0] not in weights}
ins = tuple(t for t in read if t not in writers and t not in pairing.values())
outs = tuple(t for t in writers if t in consumed or t in b.outputs or t in pairing)
part = _Exterior(case.name,case.size,g,b,ops,{c:tuple(v) for c,v in writers.items()},
                 {c:v[0] for c,v in writers.items() if len(v)==1},ports,
                 ins,outs,tuple(pairing.values()),{},case.model,case.sharded,pairing)
print("exterior", len(ops), ins, outs, pairing,flush=True)


def search():
    m, tab = load("h100x8")
    best, candidates = compile_exterior(SpatialSpace(coarsen(part), g.mesh.dims, m, tab))
    for i, candidate in enumerate(candidates):
        dump(candidate.program, candidate.run.plan, f"option{i}.json")
    winner = candidates[best]
    dump(winner.program, winner.run.plan, "ends.json")


def dump(program,plan,path):
    Replay(part,plan)
    for grad,w in pairing.items():
        if plan.outputs[grad]!=plan.inputs[w]:
            raise ValueError(("update not colocated",w))
    with open(path,"x") as f:
        json.dump(dict(program=program_json(program),plan=plan_json(plan)),f)
    print("PASS exterior",len(plan.tasks),"tasks")


if __name__=="__main__":
    search()
