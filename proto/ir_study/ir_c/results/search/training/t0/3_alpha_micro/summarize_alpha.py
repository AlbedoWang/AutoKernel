"""T0.3 summary: alpha_table.jsonl (bench_alpha.py) with clocks.csv (nvidia-smi --query-gpu=timestamp,index,clocks.sm,
power.draw,temperature.gpu --format=csv -lms 200, all 8 GPUs, during the whole timing).
Per row = per (comm_op, group_size, comm MiB, GEMM shape): alpha_gemm and alpha_comm (median, p10-p90 over the 7
trials), the solo / concurrent times, and the median SM clock (all GPUs) in each phase window (gemm solo, comm solo,
gemm conc, comm conc, from the row's UTC windows), max power, max temperature.
Clock drift flags:
  phase drift  a phase whose median SM clock is below 0.90 x the median of that phase type over the whole run
  run trend    the median SM clock of the first and the last 10% of rows per phase type (thermal drift over time)
Also: errors (rows with "error"), retries of the steady-state check, collective result checks.
usage: python3 summarize_alpha.py DIR   (DIR: alpha_table.jsonl, clocks.csv); writes DIR/summary.log"""
import bisect
import csv
import datetime
import json
import os
import statistics
import sys

PHASES = ("gemm_solo", "comm_solo", "gemm_conc", "comm_conc")


def parse_ts(s):
    s = s.strip()
    for fmt in ("%Y/%m/%d %H:%M:%S.%f", "%Y/%m/%d %H:%M:%S"):
        try:
            return datetime.datetime.strptime(s, fmt).replace(tzinfo=datetime.timezone.utc).timestamp()
        except ValueError:
            pass
    raise ValueError(s)


def num(s):
    return float(s.strip().split()[0])


def main(d):
    rows = [json.loads(x) for x in open(os.path.join(d, "alpha_table.jsonl"))]
    samples = []
    with open(os.path.join(d, "clocks.csv")) as f:
        for r in csv.reader(f):
            if not r or r[0].startswith("timestamp"):
                continue
            try:
                samples.append((parse_ts(r[0]), int(r[1]), num(r[2]), num(r[3]), num(r[4])))
            except (ValueError, IndexError):
                continue
    samples.sort()
    ts = [s[0] for s in samples]

    def window(a, b):
        lo, hi = bisect.bisect_left(ts, a), bisect.bisect_right(ts, b)
        return samples[lo:hi]
    out = []
    say = out.append
    errors = [r for r in rows if "error" in r]
    ok_rows = [r for r in rows if "alpha_gemm" in r]
    for r in ok_rows:
        r["clock"] = {}
        for ph in PHASES:
            a, b = (datetime.datetime.fromisoformat(x).timestamp() for x in r["windows_utc"][ph])
            w = window(a, b)
            r["clock"][ph] = dict(sm_mhz=statistics.median(s[2] for s in w) if w else None, samples=len(w),
                                  power_max=max((s[3] for s in w), default=None),
                                  temp_max=max((s[4] for s in w), default=None))
    phase_med = {ph: statistics.median(r["clock"][ph]["sm_mhz"] for r in ok_rows if r["clock"][ph]["sm_mhz"])
                 for ph in PHASES} if ok_rows else {}
    say(f"rows {len(rows)}: ok {len(ok_rows)}, errors {len(errors)}; collective result checks failed "
        f"{sum(not r.get('comm_result_ok', True) for r in ok_rows)}; steady-state retries "
        f"{sum(r['retries']['gemm_conc'] + r['retries']['comm_conc'] for r in ok_rows)}")
    say(f"clock samples {len(samples)} over {len({s[1] for s in samples})} GPUs; run-wide median SM clock per phase "
        f"(MHz): {json.dumps({k: round(v) for k, v in phase_med.items()})}")
    n10 = max(1, len(ok_rows) // 10)
    for ph in PHASES:
        first = [r["clock"][ph]["sm_mhz"] for r in ok_rows[:n10] if r["clock"][ph]["sm_mhz"]]
        last = [r["clock"][ph]["sm_mhz"] for r in ok_rows[-n10:] if r["clock"][ph]["sm_mhz"]]
        if first and last:
            a, b = statistics.median(first), statistics.median(last)
            say(f"run trend {ph}: first 10% rows {a:.0f} MHz, last 10% {b:.0f} MHz ({(b / a - 1) * 100:+.1f}%)")
    flagged = [(r, ph) for r in ok_rows for ph in PHASES
               if r["clock"][ph]["sm_mhz"] and r["clock"][ph]["sm_mhz"] < 0.9 * phase_med[ph]]
    say(f"phase drift flags (phase median SM clock < 0.90 x the run-wide median of that phase): {len(flagged)}")
    for r, ph in flagged[:20]:
        say(f"  {r['comm_op']} g{r['group_size']} {r['comm_MiB']} MiB x {r['gemm']}: {ph} "
            f"{r['clock'][ph]['sm_mhz']:.0f} MHz")
    say(f"max power {max((s[3] for s in samples), default=0):.0f} W, max temperature "
        f"{max((s[4] for s in samples), default=0):.0f} C")
    say("\n| comm_op | group | comm MiB | GEMM MxNxK | alpha_gemm median (p10-p90) | alpha_comm median (p10-p90) | "
        "t_gemm solo / conc ms | t_comm solo / conc ms | SM MHz gemm solo / conc / comm solo / conc |")
    say("|---|---|---|---|---|---|---|---|---|")
    for r in sorted(ok_rows, key=lambda r: (r["comm_op"], -r["group_size"], r["comm_MiB"], r["gemm"])):
        ag, ac = r["alpha_gemm"], r["alpha_comm"]
        ck = r["clock"]
        say(f"| {r['comm_op']} | {r['group_size']} | {r['comm_MiB']} | {'x'.join(map(str, r['gemm']))} | "
            f"{ag['median']:.3f} ({ag['p10']:.3f}-{ag['p90']:.3f}) | "
            f"{ac['median']:.3f} ({ac['p10']:.3f}-{ac['p90']:.3f}) | "
            f"{r['t_gemm_solo_ms']['median']:.3f} / {r['t_gemm_conc_ms']['median']:.3f} | "
            f"{r['t_comm_solo_ms']['median']:.3f} / {r['t_comm_conc_ms']['median']:.3f} | "
            + " / ".join(f"{ck[ph]['sm_mhz']:.0f}" if ck[ph]['sm_mhz'] else "-" for ph in
                         ("gemm_solo", "gemm_conc", "comm_solo", "comm_conc")) + " |")
    for r in errors:
        say(f"ERROR {r.get('comm_op')} g{r.get('group_size')} {r.get('comm_MiB')} {r.get('gemm')}: {r['error']}")
    text = "\n".join(out)
    open(os.path.join(d, "summary.log"), "w").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main(sys.argv[1])
