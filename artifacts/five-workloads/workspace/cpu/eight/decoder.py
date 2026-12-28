import gzip
import hashlib
import json
import pickle
import time
from pathlib import Path

from autokernel.workloads.llama_torch import LAYERS
from proto.ir_study.common.cases import MESH_NAMES
from proto.ir_study.h100_anchor.e2e import (case, CONFIGS, BATCH, load,
    coarsen, SpatialSpace, plans, _check, paths)

def search():
    start = time.monotonic()
    cs = case("C8", "full")
    mesh = MESH_NAMES["8"]
    print(cs.model, BATCH[cs.model], CONFIGS[cs.model]["full"], mesh, LAYERS)
    ex = cs.g.extraction
    print("e-graph ops", len(cs.ops), "alternative classes", sum(len(v)>1 for v in cs.alternatives.values()), "residents",len(ex.residents))
    for path in [Path(paths.machine_json("h100x8")), Path(paths.subgroup_table("h100x8")),
                 *sorted(Path(paths.table("h100", "leaf_measured")).parent.glob("*.jsonl"))]:
        print(hashlib.sha256(path.read_bytes()).hexdigest(), path)
    with gzip.open("case.pkl.gz", "xb") as f:
        pickle.dump(cs, f, protocol=5)
    plan = plans._training_plan(SpatialSpace(coarsen(cs), mesh, *load("h100x8")), LAYERS, "winner")
    pending = Path("pending.json")
    pending.write_text(json.dumps(plan))
    _check(pending, cs, mesh)
    pending.rename("full8.json")
    print("decoder build_to_freeze_s", time.monotonic()-start)

if __name__ == "__main__":
    search()
