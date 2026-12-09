# scratch (D10 C5 diagnosis): kind, fn and tensors of the ops in the fusion candidate graph's 2-core parts
from proto.ir_study.common.cases import case
g = case("C5", "full").g
names = ([f"elementwise{i}" for i in (0, 1, 3, 4, 5, 6, 20, 21)] + ["rowwise2"]
         + [f"elementwise{i}" for i in range(34, 53) if i not in (49, 51)]
         + ["N_f3ac7fc419b0bed7", "N_1705ab9181c38fe6", "N_32bde52c5310b992", "N_9d65473e956e3366", "N_ff0c413e3c8cba84"])
for n in names:
    o = g.op_by_name(n)
    print(n, o.kind, o.spec.get("fn", "expr" if "expr" in o.spec else ""), list(o.inputs), list(o.outputs))
