"""Map the graph between and outside the repeated regions using their real cut tensors."""
from collections import defaultdict
from dataclasses import replace
import json
import time

from autokernel.mesh.ir import Illegal
from autokernel.compiler.cost import Blocks, price

from autokernel.price.machine import load
from proto.ir_study.common.cases import Case
from autokernel.compiler.topology import remote
from autokernel.runtime.layout import Replay
from autokernel.compiler.artifacts import plan_json, program_json
from autokernel.compiler.search.coarsen import coarsen, _reduction_partitions
from autokernel.compiler.lower import lower
from autokernel.compiler.search.spatial import SpatialSpace
from autokernel.compiler.search.spatial_milp import MacroView, SpatialMILP, skeleton_programs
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
    m,tab=load("h100x8")
    mesh=g.mesh.dims
    candidates=[]
    for cg in _reduction_partitions(coarsen(part)):
        space=SpatialSpace(cg,mesh,m,tab)
        print(space.counts(),flush=True)
        view=MacroView(space,prune=True)
        solver=SpatialMILP(view,8,additive=True,default_gprime=False,zigzag=False)
        ext=replace(part,paired={})
        blocks=Blocks(ext,m,tab)
        deadline=time.monotonic()+120
        while (remaining:=deadline-time.monotonic()) > 0:
            row=solver.run(remaining)
            if row is None:
                break
            _,program=skeleton_programs(view,row["sel"],row["mat"])
            params=tuple((w,space.placements[w][i]) for w,i in row["z"].items())
            program=replace(program,parameter_placement=params)
            try:
                plan=lower(part,mesh,program)
                price(ext,plan,m,tab,blocks)
            except Illegal as err:
                print("infeasible joint movement",err,flush=True)
                solver.cut(row["sel"])
                continue
            candidates.append((row,program,plan))
            print("legal exterior",row,flush=True)
            break
    if not candidates:
        raise Illegal("no executable exterior in the search budget")
    best=min(range(len(candidates)),key=lambda i:candidates[i][0]["objective"])
    print("selected",best,"objectives",[row["objective"] for row,_,_ in candidates],flush=True)
    for i,(_,program,plan) in enumerate(candidates):
        dump(program,plan,f"option{i}.json")
    dump(*candidates[best][1:],"ends.json")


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
