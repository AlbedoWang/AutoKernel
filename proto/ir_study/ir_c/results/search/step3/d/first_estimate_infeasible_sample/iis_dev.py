import random
from autokernel.price.machine import load
from proto.ir_study.common.cases import MESHES, case
from proto.ir_study.common.cost import Blocks
from proto.ir_study.ir_c.factored import FMILP, FSpace
cs = case("C2", "full"); m, tab = load("h100x8"); blocks = Blocks(cs, m, tab)
fs = FSpace(cs, MESHES[0], m, tab, blocks=blocks, sample=0.02, rng=random.Random(0))
mi = FMILP(fs, threads=8)
mi.m.Params.OutputFlag = 0
mi.m.optimize()
print("status", mi.m.Status)
mi.m.computeIIS()
for c in mi.m.getConstrs():
    if c.IISConstr:
        row = mi.m.getRow(c)
        print("IIS", c.ConstrName, c.Sense, c.RHS, [(row.getVar(k).VarName, row.getCoeff(k)) for k in range(min(row.size(), 8))])
for v in mi.m.getVars():
    if v.IISLB or v.IISUB:
        print("IIS bound", v.VarName, v.LB, v.UB, v.IISLB, v.IISUB)
