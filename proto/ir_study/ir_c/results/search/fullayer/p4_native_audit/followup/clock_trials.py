"""Follow-up E, per trial: in each C6 run's window (marks.txt), the last contiguous stretch of 100-ms samples in which
the mean power over the 8 GPUs exceeds 400 W, the longest such stretch, is taken as the timing phase (3 warm replays + 7
trials x 20 replays, the run's longest sustained load; harness.time_graph does not stamp its trials, so the stretch is cut into 7 equal
slices in trial order -- an approximation); per slice the mean SM clock over the 8 GPUs and the share of samples
with SW power cap, next to the trial's time (samples_ms, in trial order).
usage: python3 clock_trials.py box/out"""
import csv
import datetime
import json
import os
import statistics
import sys


def main(d):
    marks, open_ = {}, {}
    for line in open(os.path.join(d, "marks.txt")):
        t, what, name = line.split()
        if what == "start":
            open_[name] = float(t)
        else:
            marks[name] = (open_.pop(name), float(t))
    ticks, cur = [], []                      # nvidia-smi writes one line per GPU (index 0..7) per sampling tick
    with open(os.path.join(d, "clocks_C6.csv")) as f:
        rd = csv.reader(f)
        next(rd)
        for row in rd:
            if len(row) < 7:
                continue
            ts = datetime.datetime.strptime(row[0].strip(), "%Y/%m/%d %H:%M:%S.%f").replace(
                tzinfo=datetime.timezone.utc).timestamp()
            if int(row[1]) == 0 and cur:
                ticks.append((cur[0][0], [x[1:] for x in cur]))
                cur = []
            cur.append((ts, float(row[2].split()[0]), float(row[4].split()[0]), int(row[6].strip(), 16)))
    ticks = [(t, v) for t, v in ticks if len(v) == 8]
    trials = {}
    for r in [json.loads(x) for x in open(os.path.join(d, "ours.jsonl"))]:
        trials["ours_" + r["plan"].replace("_2x4_", "_").replace("_fused.json", "")] = r["samples_ms"]
    for r in [json.loads(x) for x in open(os.path.join(d, "natives.jsonl"))]:
        n = ("titan_" + r["case"] + "_" + r["baseline"].split("_", 1)[1] + "_" + r["attn"]) if "titan" in r["baseline"] \
            else f"ulysses_{r['case']}_{r['weights']}_{r['backend']}"
        trials[n] = r["timing"]["samples_ms"]
    for name, (t0, t1) in marks.items():
        if "_C6_" not in name or name not in trials:
            continue
        w = [(t, v) for t, v in ticks if t0 <= t <= t1]
        hot = [statistics.mean(p for _, p, _ in v) > 400 for _, v in w]
        runs, i = [], 0
        while i < len(hot):
            if hot[i]:
                j = i
                while j + 1 < len(hot) and hot[j + 1]:
                    j += 1
                runs.append((j - i + 1, i, j))
                i = j + 1
            else:
                i += 1
        if not runs:
            continue
        _, start, end = max(runs)
        seg = w[start:end + 1]
        n = len(seg)
        print(f"\n{name}: timing stretch {n * 0.1:.1f} s ({n} ticks); trial ms in order {[round(x, 2) for x in trials[name]]}")
        for k in range(7):
            sl = seg[k * n // 7:(k + 1) * n // 7]
            sm = statistics.mean(c for _, v in sl for c, _, _ in v)
            cap = sum(1 for _, v in sl for _, _, r in v if r & 0x4) / max(1, 8 * len(sl))
            print(f"  slice {k}: trial {trials[name][k]:.2f} ms | mean SM {sm:.0f} MHz | SW power cap {cap:.0%}")


if __name__ == "__main__":
    main(sys.argv[1])
