# scratch (D11): what a gurobipy bound read returns between a bound change and the next update / optimize
import gurobipy as gp
m = gp.Model()
m.Params.OutputFlag = 0
x = m.addVar(lb=0, ub=1, name="x")
m.update()
x.LB = 1
print("after x.LB = 1, before update: x.LB reads", x.LB)
m.optimize()
print("after optimize: x.LB reads", x.LB)
x.LB = 0
print("after x.LB = 0 (restore), before update: x.LB reads", x.LB)
m.update()
print("after update: x.LB reads", x.LB, "; gurobipy", gp.gurobi.version())
