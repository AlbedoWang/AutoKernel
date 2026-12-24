import gzip
import pickle
import time
from proto.ir_study.common.cases import case

start = time.monotonic()
cs = case("C8","full")
print(cs.model, len(cs.ops), len(cs.params), len(cs.paired), cs.outputs)
for p in cs.params:
    print(p, cs.g.tensors[p], p in cs.paired.values())
if len(cs.paired) != 14 or len(set(cs.params) - set(cs.g.extraction.residents.values())) != 23:
    raise ValueError("LoRA parameter count")
with gzip.open("case.pkl.gz","xb") as f:
    pickle.dump(cs, f, protocol=5)
print("trace_s",time.monotonic()-start)
