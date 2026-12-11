"""P2P / local memcpy bytes by phase (before / during / after attention) in the iteration why.py lists."""
import json, sqlite3, sys
sys.path.insert(0, ".")
from nsys_split import bucket
bj, db = sys.argv[1:3]
b = json.load(open(bj)); d = b["critical_device"]; lo, hi = b["devices"][str(d)]["chosen"]
c = sqlite3.connect(db); s = {i: v for i, v in c.execute("select id, value from StringIds")}
att = [(a, e) for a, e, n in c.execute("select start, end, demangledName from CUPTI_ACTIVITY_KIND_KERNEL "
       "where deviceId = ? and start < ? and end > ?", (d, hi, lo)) if bucket(s.get(n, "?")) == "attention"]
a0, a1 = min(a for a, _ in att), max(e for _, e in att)
out = {}
for a, e, k, nb in c.execute("select start, end, copyKind, bytes from CUPTI_ACTIVITY_KIND_MEMCPY "
                             "where deviceId = ? and start >= ? and start < ?", (d, lo, hi)):
    ph = "pre" if a < a0 else ("post" if a >= a1 else "during")
    key = (ph, "p2p" if k == 10 else "local")
    n, by = out.get(key, (0, 0)); out[key] = (n + 1, by + nb)
for (ph, kd), (n, by) in sorted(out.items()):
    print(f"{ph:6s} {kd:5s} copies {n:3d}  {by / 2**20:9.1f} MiB")
