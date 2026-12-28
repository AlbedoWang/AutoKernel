"""Exercise the repository e-graph and repeated-subgraph path on the complete step."""
import gzip
import pickle
from collections import Counter
from autokernel.mesh.ir import Layout, R, S
from autokernel.search.problem import structure
from autokernel.workloads.titan_train import io_layouts
from proto.ir_study.common.cases import SEQ
from proto.ir_study.common.topology import remote

with gzip.open("full_graph.pkl.gz") as f:
    g = pickle.load(f)
print('inputs',g.inputs,'outputs',g.outputs)
print('first attention pair')
for kind in ('attention','attention_bwd'):
    op = next(o for o in g.ops if o.kind == kind)
    print(op.name,op.inputs,op.outputs,op.spec)
mesh = g.mesh.dims
inputs, outputs = io_layouts(g, mesh)
if remote(range(g.mesh.world)):
    for t in ("tok", "labels"):
        inputs[t] = Layout(t, "mesh", ((mesh[0][0], S(SEQ)), (mesh[1][0], R)))
s = structure(g, inputs, outputs)
print("structure", len(s.seq),len(s.windows),len(s.groups),s.secs, 'notes',s.notes)
print("runs",[(r.count,r.parts,r.rep,r.owners) for r in s.fold.runs] if s.fold else [])
if s.clusters:
    print("repeated regions", Counter((len(group),sum(k in s.clusters.roles for k in group[0])) for group in s.clusters.region_maps))
