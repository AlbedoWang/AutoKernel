import gzip
import hashlib
import json
import pickle
import time
from pathlib import Path

LAYERS = 4
from proto.ir_study.h100_anchor.e2e import (case, MESH_NAMES, CONFIGS, BATCH, load,
    coarsen, SpatialSpace, plans, _check, paths)

def search():
    start = time.monotonic()
    with gzip.open("case.pkl.gz") as f:
        cs = pickle.load(f)
    mesh = MESH_NAMES["8"]
    print(cs.model, BATCH[cs.model], CONFIGS[cs.model]["full"], mesh, LAYERS)
    ex = cs.g.extraction
    print("e-graph ops", len(cs.ops), "alternative classes", sum(len(v)>1 for v in cs.alternatives.values()), "residents",len(ex.residents))
    for path in [Path(paths.machine_json("h100x8")), Path(paths.subgroup_table("h100x8")),
                 *sorted(Path(paths.table("h100", "leaf_measured")).parent.glob("*.jsonl"))]:
        print(hashlib.sha256(path.read_bytes()).hexdigest(), path)
    plan = plans._training_plan(SpatialSpace(coarsen(cs), mesh, *load("h100x8")), LAYERS, "winner")
    pending = Path("pending.json")
    pending.write_text(json.dumps(plan))
    _check(pending, cs, mesh)
    pending.rename("winner.json")
    print("decoder build_to_freeze_s", time.monotonic()-start)

if __name__ == "__main__":
    search()
