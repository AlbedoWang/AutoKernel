"""Map the graph between and outside the repeated regions using their real cut tensors."""
from collections import defaultdict
from dataclasses import replace
import json

from autokernel.price.machine import load
from proto.ir_study.common.cases import Case, SEARCH_MESHES
from proto.ir_study.h100_anchor.execute import Replay
from proto.ir_study.h100_anchor.plans import plan_json, program_json
from proto.ir_study.ir_c.coarsen import coarsen, _reduction_partitions
from proto.ir_study.ir_c.lower import lower
from proto.ir_study.ir_c.spatial import SpatialSpace
from proto.ir_study.ir_c.spatial_milp import MacroView, static_spmd
from binding import b, cb, case, g, s, updates, weights


class _Exterior(Case):
    def io(self, mesh, starts=None):
        # CP owns contiguous sequence blocks. Ranks within the TP group share one input block.
        ins, outs = super().io(mesh, starts)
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
    m,tab=load("h100x8")
    mesh=SEARCH_MESHES["2x8"]
    candidates=[]
    for cg in _reduction_partitions(coarsen(part)):
        space=SpatialSpace(cg,mesh,m,tab)
        print(space.counts(),flush=True)
        row=static_spmd(MacroView(space,prune=True),limit=120)["free"]
        candidates.append((row,space))
    best=min(range(len(candidates)),key=lambda i:candidates[i][0]["objective"])
    print("selected",best,"objectives",[row["objective"] for row,_ in candidates],flush=True)
    for i,(row,space) in enumerate(candidates):
        dump(mesh,row,space,f"option{i}.json")
    dump(mesh,*candidates[best],"ends.json")


def dump(mesh,row,space,path):
    params=tuple((w,space.placements[w][i]) for w,i in row["z"].items())
    program=replace(row["program"],params=params)
    plan=lower(part,mesh,program)
    Replay(part,plan)
    for grad,w in pairing.items():
        if plan.outputs[grad]!=plan.inputs[w]:
            raise ValueError(("update not colocated",w))
    with open(path,"x") as f:
        json.dump(dict(program=program_json(program),plan=plan_json(plan)),f)
    print("PASS exterior",len(plan.tasks),"tasks")


if __name__=="__main__":
    search()
