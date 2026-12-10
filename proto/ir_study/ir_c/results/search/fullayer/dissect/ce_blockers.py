"""Dissection, step 5 (post-processing of ce_order.py's JSON, nothing priced): per case, the first copy into d* of the
class whose launch waits longest without the #1's fence (C4 2x4: E_000010, k_proj's input; C6 2x4: E_000022), its
data-ready time, start and queueing, and what ran on d*'s copy engine between its ready time and its start, per class
(copies, us of that wait, the first one's Node.order), with and without the fence.
usage: python3 ce_blockers.py OUT_DIR   (OUT_DIR holding ce_order_<case>.json)"""
import json
import sys

CLASSES = (("C4_2x4", "E_000010_e962e10dd9"), ("C6_2x4", "E_000022_dc899db26a"))


def main(d):
    for c, cls in CLASSES:
        r = json.load(open(f"{d}/ce_order_{c}.json"))
        print(f"== {c}: the copies of {cls} into d* and what ran on d*'s copy engine between its data-ready time and "
              f"its start")
        for lab, x in r.items():
            cps = x["copies"]
            mine = [cp for cp in cps if cp["moves"] == cls]
            print(f"  {lab} (S1 {x['s1_ms']:.3f} ms, d* {x['critical']}): {len(mine)} copies of {cls}; first: ready "
                  f"{mine[0]['ready_us']:.1f} us, start {mine[0]['start_us']:.1f}, queued {mine[0]['queued_us']:.1f}, "
                  f"order {mine[0]['order']}")
            lo, hi = mine[0]["ready_us"], mine[0]["start_us"]
            agg = {}
            for cp in cps:
                if cp["start_us"] < hi and cp["finish_us"] > lo and cp["moves"] != cls:
                    a = agg.setdefault(cp["moves"], [0, 0.0, cp["order"]])
                    a[0] += 1
                    a[1] += min(cp["finish_us"], hi) - max(cp["start_us"], lo)
            for k, (n, us, o) in sorted(agg.items(), key=lambda kv: -kv[1][1]):
                print(f"      ahead in the FIFO: {k}: {n} copies, {us:.1f} us of the wait (first order {o})")


if __name__ == "__main__":
    main(sys.argv[1])
