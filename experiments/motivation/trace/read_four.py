"""Inspect a previously frozen C8 plan and kernel types near each attention backward."""
import csv
import json
import sqlite3
from collections import Counter
from pathlib import Path

root = Path.cwd()
db = sqlite3.connect((root / 'gpu/trace/training/replay.sqlite').as_uri() + '?mode=ro', uri=True)
plan = json.loads((root / 'training/full/winner.json').read_text())
nodes = plan['s1']['nodes']
print("choice",plan['program']['choice'])
queues = []
for d in range(8):
    queues.append([(i,n["name"].split()[1]) for i,n in sorted(enumerate(nodes),key=lambda t:t[1]["order"])
                   if n["kind"] == "compute" and n["name"].endswith("@" + str(d))])
# Smallest rank-independent set that contains the entire projection and is contiguous
# in each compute-only sequence. Does not test the legality of fusing this set.
group = {"einsum79"}
while True:
    new = group.copy()
    for q in queues:
        idx = [i for i,(_,op) in enumerate(q) if op in group]
        new.update(op for _,op in q[min(idx):max(idx)+1])
    if new == group:
        break
    print("also required", sorted(new - group))
    group = new

with open("queue.csv","w",newline="") as out, open("gemms.csv","w",newline="") as raw:
    w, g = csv.writer(out), csv.writer(raw)
    w.writerow(("rank","id","name","order","deps","task"))
    g.writerow(("rank","backward_index","kernel_index","start_ns","end_ns","stream","name","grid"))
    for d,q in enumerate(queues):
        for i,op in q:
            n = nodes[i]
            w.writerow((d,i,op,n['order'],n['deps'],[plan["plan"]["tasks"][k] for k in n['tasks']]))
        print(d, "plan", " ".join(str(i)+"="+op.split("+")[0] for i,op in q if op in group))
        rows = db.execute("""
            select start,end,streamId,s.value, gridX,gridY,gridZ from CUPTI_ACTIVITY_KIND_KERNEL k
            join StringIds s on s.id=k.demangledName where deviceId=? order by start
        """,(d,)).fetchall()
        fa = [k for k,r in enumerate(rows) if "FlashAttnBwdSm90<" in r[3]]
        patterns = Counter()
        for ix,k in enumerate(fa):
            pre = [p for p in range(k) if "nvjet_" in rows[p][3]][-6:]
            post = next(p for p in range(k+1,len(rows)) if "nvjet_" in rows[p][3])
            for p in pre + [k,post]:
                a,b,s,f,*grid = rows[p]
                g.writerow((d,ix,p,a,b,s,f,grid))
            patterns[tuple((rows[p][3][-3:],rows[p][4:]) for p in pre+[post])] += 1
        for pat,count in patterns.items():
            print(d,count," ".join(f"{x}/{y}" for x,y in pat[:-1]),"FA",pat[-1])
db.close()
