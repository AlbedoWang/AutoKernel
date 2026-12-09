# scratch (D11 C5 diagnosis): the ops the MILP requires (not in FSpace.optional: in the default choice's computed set and
# no output class with two producers) against the ops each C5 expert computes under its own choice
from proto.ir_study.common.cases import MESHES, case
from proto.ir_study.ir_c import experts as E
from proto.ir_study.ir_c.lower import computed

cs = case("C5", "full")
g = cs.g
base = set(computed(cs, cs.choice))
optional = {op for op in cs.ops if op not in base or any(
    len(cs.alternatives.get(cs.class_of[t], ())) > 1 for t in g.op_by_name(op).outputs)}
required = [op for op in cs.ops if op not in optional]
print(f"C5: {len(cs.ops)} ops, {len(optional)} optional, {len(required)} required")
print("classes with two or more producers:", {c: ps for c, ps in cs.alternatives.items() if len(ps) > 1})
print("residents:", g.extraction.residents)
for label, knobs, make in E.programs(cs, MESHES[0]):
    try:
        prog = make()
    except Exception as e:
        print(f"{label} {knobs}: not applicable ({type(e).__name__})")
        continue
    choice = {**cs.choice, **dict(prog.choice)}
    ops = set(computed(cs, choice))
    missing = [op for op in required if op not in ops]
    print(f"{label} {knobs}: computes {len(ops)} ops; required by the MILP but not computed: {missing}")
for op in ("elementwise48",):
    o = g.op_by_name(op)
    readers = [r for r in cs.ops if any(cs.class_of.get(t, t) == cs.class_of[o.outputs[0]] or t == o.outputs[0]
                                        for t in g.op_by_name(r).inputs)]
    print(op, o.spec.get("fn"), list(o.inputs), "->", list(o.outputs), "class", cs.class_of[o.outputs[0]],
          "producers of the class", cs.alternatives.get(cs.class_of[o.outputs[0]]), "readers", readers)
