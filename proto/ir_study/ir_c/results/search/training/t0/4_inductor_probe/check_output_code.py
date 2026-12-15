"""T0.4 acceptance (c) for the I4 arms: in a TORCH_LOGS="output_code" log of probe.py (all ranks), every collective
Inductor emitted is a _c10d_functional op on the arm's 4-rank / 8-rank / 2-rank subgroups, and no eager c10d
collective appears in the generated code.  Reads rank 0's lines ("[rank0]:" prefix).  Reports, per functional op, the
group names it carries (with the ranks of each name from the probe row's "groups"), and every line of generated code
that calls an eager collective (torch.distributed.* / torch.ops.c10d.*).
usage: python3 check_output_code.py LOG ROW_JSONL TAG"""
import json
import re
import sys
from collections import Counter


def main(log, rows, tag):
    row = [r for r in map(json.loads, open(rows)) if r.get("tag") == tag][-1]
    names = {g["name"]: f"{k} {g['ranks']}" for k, g in (row.get("groups") or {}).items()}
    func, eager = Counter(), []
    pat = re.compile(r"torch\.ops\._c10d_functional\.(\w+)\.default\((.*)\)")
    for line in open(log, errors="replace"):
        if not line.startswith("[rank0]"):
            continue
        m = pat.search(line)
        if m:
            grp = re.findall(r"'([^']*)'", m.group(2))
            func[(m.group(1), grp[-1] if grp else None)] += 1
        elif re.search(r"torch\.distributed\.(all_gather|reduce_scatter|all_reduce|all_to_all|broadcast)|"
                       r"torch\.ops\.c10d\.", line):
            eager.append(line.strip()[:300])
    out = dict(tag=tag, groups=row.get("groups"),
               functional=[dict(op=op, group=g, group_ranks=names.get(g, "not a probe group"), count=n)
                           for (op, g), n in sorted(func.items())],
               eager_c10d_lines=eager,
               verdict="PASS" if func and not eager and all(g in names for op, g in func if op != "wait_tensor")
               else "FAIL")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4])
