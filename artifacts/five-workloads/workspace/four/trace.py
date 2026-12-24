import gzip
import pickle
from proto.ir_study.common.cases import case
with gzip.open("case.pkl.gz","xb") as f:
    cs=case("C8","full")
    print(cs.model,len(cs.ops),len(cs.paired),cs.params)
    pickle.dump(cs,f,protocol=5)
