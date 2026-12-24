"""Enumerate FA3 library calls directly from the full joint graph."""
import gzip
import json
import pickle
from pathlib import Path

from autokernel.mesh.ir import Mesh
from autokernel.runtime.dispatch import dispatch
from autokernel.price.machine import load
from autokernel.price.leaf import leaf_key
from proto.ir_study.common.cases import MESHES
from proto.ir_study.common.builders import ivs
from proto.ir_study.common.cost import Blocks, piece_key
from proto.ir_study.h100_anchor.attn_calls import call_of
from proto.ir_study.ir_c.coarsen import coarsen, member_family
from proto.ir_study.ir_c.ir import Family, instantiate
from proto.ir_study.ir_c.space import _rotations
from proto.ir_study.ir_c.spatial import macro_digits

with gzip.open("case.pkl.gz") as f:
    cs = pickle.load(f)
cg, g, dims = coarsen(cs), cs.g, MESHES[0]
bl = Blocks(cs, *load("h100x8"))
calls = {"attention": {}, "leaf": {}}
table = Path("src/autokernel/data/tables/h100/leaf_measured.jsonl")
have = {json.loads(s).get("key") for s in table.open() if s.startswith("{")}
for macro in cg.macros:
    for name in macro.ops:
        op = g.op_by_name(name)
        if op.kind not in ("attention", "attention_bwd"):
            continue
        q, k = op.spec["query_axis"], op.spec["key_axis"]
        families = [member_family(cg, macro, Family(macro.name, d))[name]
                    for d in macro_digits(cg, macro, dims)]
        families.extend(Family(name, d) for d in _rotations(g, op, dims))
        base = dict(case="C8", op=name, impl="fa3")
        for fam in families:
            for _, slot in instantiate(g, Mesh(dims), fam):
                for _, region in slot.values():
                    if region is None:
                        continue
                    ext = {a: sum(b-l for l,b in ivs(g,region,a)) for a in op.iter_axes}
                    ext.update({a: g.axes[a].size for a in (q, k)})
                    gm, tiling = bl._tiling(op, ext, (q, k))
                    if op.kind == "attention_bwd":
                        key = leaf_key(gm, op, tiling, "fa3")
                        calls["leaf"][key] = dict(base, ext=sorted(ext.items()), key=key)
                    else:
                        for shape, other, _ in call_of(g, op, region, dispatch(g, op) == "flash"):
                            n, kk, diag = shape[-3:]
                            key = piece_key(gm, op, tiling, n, kk, diag, "fa3")
                            calls["attention"][key] = dict(base, other=other, rows=n, keys=kk, diagonal=diag, key=key)
for p, rows in calls.items():
    missing = [r for key,r in rows.items() if key not in have]
    print(p, len(rows), "missing", len(missing))
    Path(p+"_calls.json").write_text(json.dumps({"calls": missing}, indent=1))
