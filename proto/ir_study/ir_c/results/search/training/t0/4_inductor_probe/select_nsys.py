"""T0.4 batch: the nsys arm list from the S=16384 timing rows (user decision 2026-12-11): I1, I2, I4a, and N1_cp8 with
the faster prefetch (explicit / implicit) by median step time; I4b and N1_tp8 too only if their medians differ by more
than 5%.  Prints the reasons to stderr and the ARM:PREFETCH list to stdout.
usage: python3 select_nsys.py probe_results.jsonl SEQ"""
import json
import sys


def main(rows, seq):
    ms = {r["tag"]: r["timing"]["ms"] for r in map(json.loads, open(rows))
          if r.get("action") == "time" and r.get("seq") == int(seq) and "timing" in r}
    arms = ["I1:explicit", "I2:explicit", "I4a:explicit"]
    e, i = ms.get("N1_cp8_explicit"), ms.get("N1_cp8_implicit")
    pf = "explicit" if i is None or (e is not None and e <= i) else "implicit"
    arms.append(f"N1_cp8:{pf}")
    print(f"N1_cp8 explicit {e} ms, implicit {i} ms -> nsys {pf}", file=sys.stderr)
    a, b = ms.get("I4b"), ms.get("N1_tp8")
    if a and b and abs(a - b) / min(a, b) > 0.05:
        arms += ["I4b:explicit", "N1_tp8:implicit"]
    print(f"I4b {a} ms, N1_tp8 {b} ms -> " + ("differ > 5%: nsys both" if len(arms) > 4 else "within 5% (or missing): "
                                               "no nsys"), file=sys.stderr)
    print(" ".join(arms))


if __name__ == "__main__":
    main(*sys.argv[1:3])
