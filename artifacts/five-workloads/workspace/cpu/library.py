import json
import sys
from pathlib import Path

need = {r["key"] for k in ("leaf", "attention") for r in json.loads(Path(k+"_calls.json").read_text())["calls"]}
table = Path("src/autokernel/data/tables/h100/leaf_measured.jsonl")
pending = {}
for arg in sys.argv[1:]:
    print(arg)
    with open(arg) as f:
        for line in f:
            if not line.startswith("{"): continue
            row = json.loads(line)
            key = row.get("key")
            if key in need:
                if row.get("impl") != "fa3" or row.get("us",0) <= 0: raise ValueError(key)
                pending[key] = line
                need.remove(key)
print(len(pending),"FA3 measurements available",len(need),"still needed")
if need: raise ValueError(need)
with table.open("a") as f, open("library.jsonl", "x") as out:
    for line in pending.values():
        f.write(line)
        out.write(line)
