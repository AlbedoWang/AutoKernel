"""D8 Fix 2, first version (a pair entered the CE start rows only when every reader option of its need class needed
the whole box): for the ulysses start, its pairs with CE, how many reader options share each need class and how many
of them are whole-first (no loop entry for the class).  usage: python -P whole_check.py PICKLE BUILD_JSON"""
import json, sys
from autokernel.price.machine import load
from proto.ir_study.common.cases import case
from proto.ir_study.ir_c.factored import FSpace
from proto.ir_study.ir_c.price import CONTRACT
sys.path.insert(0, "proto/ir_study/ir_c/results/search/step3")
import d8_reprice as R
cs = case("C2", "full"); m, tab = load("h100x8")
fs = FSpace.load(sys.argv[1], cs, m, tab)
st = json.load(open(sys.argv[2]))["starts"]["ulysses {}"]
keys = R.selected(fs, st["x"], st["z"])
for (t, i, j) in sorted(keys, key=str):
    users = fs.need[t][j]
    if users[0][0] == CONTRACT:
        continue
    pr = fs.pairs[t, i, j]
    c = min(pr.busy.get(("copy", d), 0.0) for d in range(8)) * 1e6
    if c <= 0:
        continue
    whole = [not fs.options[cc][r].loops.get(t) for _, cc, r in users]
    sel = [(cc, r) for _, cc, r in users if st["x"].get(cc) == r]
    print(t[:28], "c", round(c, 1), "users", len(users), "whole", sum(whole), "selected reader whole", [not fs.options[cc][r].loops.get(t) for cc, r in sel], "readers", sorted({cc for _, cc, _ in users}))
