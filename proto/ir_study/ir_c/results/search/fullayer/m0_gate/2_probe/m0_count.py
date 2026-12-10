# M0: the b_baseline job count on a case / mesh (b_baseline.main's enumeration: programs that lower, the 1/N start
# combinations of their weights), without pricing; sys.argv[1:] = case mesh
import itertools
import sys
from proto.ir_study.common.cases import MESH_NAMES, case, full_layer_gate
from proto.ir_study.ir_c import experts as E
from proto.ir_study.ir_c import space as SP
from proto.ir_study.ir_c.lower import lower
sys.path.insert(0, "proto/ir_study/ir_c/results/search/step3")
import b_baseline as B
name, mesh = full_layer_gate(sys.argv[1]), MESH_NAMES[sys.argv[2]]
cs = case(name, "full")
total = 0
for label, knobs, make in E.programs(cs, mesh):
    try:
        prog = make()
        lower(cs, mesh, prog)
    except Exception as ex:
        print(f"{label} {knobs}: not applicable ({type(ex).__name__})")
        continue
    ws = B.weights(cs, prog)
    n = [len(SP.param_options(cs.g, w, mesh)) for w in ws]
    k = 1
    for x in n:
        k *= x
    total += k
    print(f"{label} {knobs}: weights {len(ws)}, options {n}, combinations {k}")
print(f"total plans to price: {total}")
