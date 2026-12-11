"""T0.3 aggregate view of alpha_table.jsonl + clocks.csv (summarize_alpha.py's per-row clocks): per (collective,
group size, MiB) over the 21 GEMM shapes, and per GEMM shape over the 20 collective configs, the median / min / max of
the rows' median alpha_gemm and alpha_comm; the rows with alpha_gemm < 1 and the SM clock of their GEMM phases (solo
vs concurrent), and the correlation of alpha_gemm with the concurrent / solo SM clock ratio.
usage: python3 aggregate_alpha.py DIR   (writes DIR/aggregate.log)"""
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import summarize_alpha as S  # noqa: E402


def corr(x, y):
    mx, my = statistics.mean(x), statistics.mean(y)
    sx = sum((a - mx) ** 2 for a in x) ** 0.5
    sy = sum((b - my) ** 2 for b in y) ** 0.5
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy) if sx and sy else float("nan")


def main(d):
    rows = [json.loads(x) for x in open(os.path.join(d, "alpha_table.jsonl"))]
    # the clock attribution of summarize_alpha.py (a phase window shorter than the 200 ms sampling has no sample)
    import bisect
    import csv
    samples = []
    for r in csv.reader(open(os.path.join(d, "clocks.csv"))):
        try:
            samples.append((S.parse_ts(r[0]), int(r[1]), S.num(r[2]), S.num(r[3])))
        except (ValueError, IndexError):
            pass
    samples.sort()
    ts = [s[0] for s in samples]
    import datetime
    for r in rows:
        r["mhz"], r["watts"] = {}, {}
        for ph in S.PHASES:
            a, b = (datetime.datetime.fromisoformat(x).timestamp() for x in r["windows_utc"][ph])
            w = samples[bisect.bisect_left(ts, a):bisect.bisect_right(ts, b)]
            r["mhz"][ph] = statistics.median(s[2] for s in w) if w else None
            r["watts"][ph] = statistics.median(s[3] for s in w) if w else None
    out = []
    say = out.append
    say("per collective config over the 21 GEMM shapes (median of the rows' median alpha; min-max):")
    say("| comm_op | group | MiB | alpha_gemm | alpha_comm |")
    say("|---|---|---|---|---|")
    keys = sorted({(r["comm_op"], r["group_size"], r["comm_MiB"]) for r in rows}, key=lambda k: (k[0], -k[1], k[2]))
    for k in keys:
        g = [r["alpha_gemm"]["median"] for r in rows if (r["comm_op"], r["group_size"], r["comm_MiB"]) == k]
        c = [r["alpha_comm"]["median"] for r in rows if (r["comm_op"], r["group_size"], r["comm_MiB"]) == k]
        say(f"| {k[0]} | {k[1]} | {k[2]} | {statistics.median(g):.3f} ({min(g):.3f}-{max(g):.3f}) | "
            f"{statistics.median(c):.3f} ({min(c):.3f}-{max(c):.3f}) |")
    say("\nper GEMM shape over the 20 collective configs:")
    say("| GEMM MxNxK | solo ms (median) | alpha_gemm | alpha_comm |")
    say("|---|---|---|---|")
    for sh in sorted({tuple(r["gemm"]) for r in rows}):
        rs = [r for r in rows if tuple(r["gemm"]) == sh]
        g = [r["alpha_gemm"]["median"] for r in rs]
        c = [r["alpha_comm"]["median"] for r in rs]
        say(f"| {'x'.join(map(str, sh))} | {statistics.median(r['t_gemm_solo_ms']['median'] for r in rs):.3f} | "
            f"{statistics.median(g):.3f} ({min(g):.3f}-{max(g):.3f}) | {statistics.median(c):.3f} "
            f"({min(c):.3f}-{max(c):.3f}) |")
    below = [r for r in rows if r["alpha_gemm"]["median"] < 1]
    both = [r for r in below if r["mhz"]["gemm_solo"] and r["mhz"]["gemm_conc"]]
    say(f"\nrows with alpha_gemm < 1: {len(below)} of {len(rows)}; of them with clock samples in both GEMM phases "
        f"{len(both)}: median SM clock gemm solo / gemm conc "
        f"{statistics.median(r['mhz']['gemm_solo'] for r in both):.0f} / "
        f"{statistics.median(r['mhz']['gemm_conc'] for r in both):.0f} MHz" if both else
        f"\nrows with alpha_gemm < 1: {len(below)} (no clock samples in both phases)")
    pairs = [(r["alpha_gemm"]["median"], r["mhz"]["gemm_conc"] / r["mhz"]["gemm_solo"]) for r in rows
             if r["mhz"]["gemm_solo"] and r["mhz"]["gemm_conc"]]
    say(f"correlation of alpha_gemm with SM clock ratio gemm conc / solo over {len(pairs)} rows: "
        f"{corr([a for a, _ in pairs], [b for _, b in pairs]):+.3f}; median clock ratio "
        f"{statistics.median(b for _, b in pairs):.3f}")
    for key, unit in (("watts", "power (W)"), ("mhz", "SM clock (MHz)")):
        med = {ph: round(statistics.median(r[key][ph] for r in rows if r[key][ph])) for ph in S.PHASES}
        cnt = {ph: sum(1 for r in rows if r[key][ph]) for ph in S.PHASES}
        say(f"median {unit} per phase: {json.dumps(med)} (rows with samples {json.dumps(cnt)})")
    text = "\n".join(out)
    open(os.path.join(d, "aggregate.log"), "w").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main(sys.argv[1])
