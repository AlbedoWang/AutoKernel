"""Critical-path view of a chrome trace (tools/profile_plan.py --graph --trace): per CUDA stream the busy time, and
the idle gaps of the busiest compute stream with what the other streams run meanwhile.
usage: python -m autokernel.tools.trace_gaps trace.json [--steps 3] [--min_gap_us 20]"""
import argparse
import collections
import json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--min_gap_us", type=float, default=20.0)
    args = ap.parse_args()
    ev = [e for e in json.load(open(args.trace))["traceEvents"] if e.get("ph") == "X" and e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
    by = collections.defaultdict(list)
    for e in ev:
        by[e["args"].get("stream", e.get("tid"))].append((e["ts"], e["ts"] + e["dur"], e["name"]))
    t0 = min(a for v in by.values() for a, _, _ in v)
    t1 = max(b for v in by.values() for _, b, _ in v)
    print(f"span {(t1 - t0) / args.steps:.1f} us per step")
    busy = {}
    for st, v in by.items():
        v.sort()
        busy[st] = sum(b - a for a, b, _ in v) / args.steps
        names = collections.Counter(n[:40] for _, _, n in v)
        print(f"stream {st}: busy {busy[st]:.1f} us/step, {len(v) // args.steps} kernels/step; top: {names.most_common(3)}")
    main_st = max(busy, key=lambda k: busy[k])
    v = by[main_st]
    print(f"\nidle gaps >= {args.min_gap_us} us on stream {main_st} (first step):")
    step_end = t0 + (t1 - t0) / args.steps
    for (a0, b0, n0), (a1, b1, n1) in zip(v, v[1:]):
        if a1 > step_end:
            break
        gap = a1 - b0
        if gap >= args.min_gap_us:
            other = collections.Counter()
            for st, w in by.items():
                if st == main_st:
                    continue
                for a, b, n in w:
                    ov = min(b, a1) - max(a, b0)
                    if ov > 0:
                        other[n[:50]] += ov
            print(f"  +{b0 - t0:8.1f} gap {gap:7.1f} us  after {n0[:45]:45s} before {n1[:45]:45s} | others: {other.most_common(2)}")


if __name__ == "__main__":
    main()
