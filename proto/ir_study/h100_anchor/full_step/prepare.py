import gzip, json, pickle
from dataclasses import replace
from autokernel.compiler.cost import price,Blocks
from autokernel.compiler.physical.plan import PhysicalPlan
from autokernel.compiler.physical.repeated import RepeatedPlan
from autokernel.compiler.artifacts import load,plan_from,report_json
from autokernel.price.machine import load as machine
from binding import case,b,bindings,weights,cb,g
from ends import part

m,tab=machine('h100x8')
p,s,_=load("full8.json")
ex=RepeatedPlan(case,p,s,Blocks(case,m,tab),0,case.g.mesh.world)
print('layer',ex.L.size,flush=True)
print('keys',case.inputs,case.paired,case.traced.meta["torch"]["sources"])
print('external sources', {t:v for t,v in g.meta["torch"]["sources"].items() if t not in weights})
print('cuts',[(k,bindings[0][k],bindings[-1][k]) for k in ('X0','X1','dX0','dX1')])
print('ext',part.inputs,part.outputs)
for n in part.ops:
    o=b.op_by_name(n)
    print(n,o.phase,o.kind,o.inputs,tuple(cb[t] for t in o.outputs),o.spec.get('fn'))
end=plan_from(json.load(open("ends.json"))["plan"])
for w,d in part.paired.items():
    assert end.inputs[d]==end.outputs[w]
# The external cuts are between three separate sections connected through the decoder.
# Stack drives those edges, not the single-layer injected dX1 release rule.
ext=replace(part,paired={})
blocks=Blocks(ext,m,tab)
rep=report_json(price(ext,end,m,tab,blocks))
ee=PhysicalPlan(ext,end,rep,blocks,0,case.g.mesh.world)
print('exterior size',ee.L.size,flush=True)
from proto.ir_study.common.cases import Case
with gzip.open("exterior.pkl.gz","wb") as f:
    pickle.dump((Case(**vars(ext)),end,rep,bindings),f)
