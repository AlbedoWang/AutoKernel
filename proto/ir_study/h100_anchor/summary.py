"""H100 anchor calibration: the tables of NOTES.md from the result files (nothing measured or priced here).
usage: python -m proto.ir_study.h100_anchor.summary RESULTS_DIR   (results/search/h100_anchor: plans/, timing/timing.jsonl,
       nsys/*_split.json, micro/micro.json)"""
from __future__ import annotations

import glob
import json
import os
import sys


def ranks(xs):
    """average ranks (1 = smallest)"""
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    out = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            out[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return out


def spearman(a, b):
    ra, rb = ranks(a), ranks(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    return cov / (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5


def main(res):
    plans = {}
    for p in sorted(glob.glob(os.path.join(res, "plans", "*.json"))):
        d = json.load(open(p))
        plans[d["label"]] = d
    meas = {}
    for line in open(os.path.join(res, "timing", "timing.jsonl")):
        r = json.loads(line)
        meas[r["label"]] = r
    labels = sorted(plans)
    print("## 1. Makespan: S1 vs measured (CUDA-graph replays; median of 7 trials of 20 replays, slowest rank)\n")
    print("| plan | name | S1 ms | measured ms [min, max] | measured - empty iteration | measured / S1 | S1 rank | "
          "measured rank | rel. error vs fp32 reference (eager / graph) |\n|" + "---|" * 9)
    s1 = [plans[k]["s1"]["makespan"] * 1e3 for k in labels]
    ms = [meas[k]["ms"] for k in labels]
    r1, rm = ranks(s1), ranks(ms)
    for k, a, b, x, y in zip(labels, s1, ms, r1, rm):
        r = meas[k]
        print(f"| {k} | {plans[k]['name']} | {a:.3f} | {b:.3f} [{r['p10']:.3f}, {r['p90']:.3f}] | "
              f"{b - r['empty']['ms']:.3f} | {b / a:.2f} | {x:.0f} | {y:.0f} | {r['rel_err_eager']:.2e} / "
              f"{r['rel_err_graph']:.2e} |")
    print(f"\nSpearman(measured, S1) over {len(labels)} plans: {spearman(ms, s1):.3f}")
    print(f"measured order: {' < '.join(k for k in sorted(labels, key=lambda k: meas[k]['ms']))}")
    print(f"S1 order:       {' < '.join(k for k in sorted(labels, key=lambda k: plans[k]['s1']['makespan']))}")
    print(f"empty iteration (flag reset + barrier): {min(meas[k]['empty']['ms'] for k in labels) * 1e3:.1f} - "
          f"{max(meas[k]['empty']['ms'] for k in labels) * 1e3:.1f} us")
    # ---- components
    print("\n## 2. Components on S1's critical device (ms)\n")
    print("| plan | dev | S1: compute / merge / NCCL / idle (wait comm, wait dev) / CE / launches | graph replay: wall = "
          "SM busy (GEMM / attention / other / merge / NCCL) + local memcpy + idle (incl. barrier) / CE busy "
          "(overlapping SM) |\n|---|---|---|---|")
    for k in labels:
        f = os.path.join(res, "nsys", f"{k}_{plans[k]['name']}_split.json")
        if not os.path.exists(f):
            continue
        sp = json.load(open(f))
        d = str(sp["s1_critical"])
        b, g = sp["s1_breakdown"], sp["graph"][d]
        print(f"| {k} | {d} | {b['compute'] * 1e3:.3f} / {b['merge'] * 1e3:.3f} / {b['nccl'] * 1e3:.3f} / "
              f"{b['idle'] * 1e3:.3f} ({b['wait_comm'] * 1e3:.3f}, {b['wait_devices'] * 1e3:.3f}) / {b['ce'] * 1e3:.3f} / "
              f"{b['kernels']} | {g['wall']:.3f} = {g['sm_busy']:.3f} ({g['gemm']:.3f} / {g['attention']:.3f} / "
              f"{g['other']:.3f} / {g['merge']:.3f} / {g['nccl']:.3f}) + {g['local_copies']:.3f} + {g['idle']:.3f} "
              f"(barrier {g['barrier']:.3f}) / {g['ce_busy']:.3f} ({g['ce_overlap_sm']:.3f}) |")
    print("\n## 3. Per node class, eager iteration with an NVTX range per S1 node, S1's critical device (ms): "
          "S1 / measured GPU time\n")
    classes = sorted({c for k in labels for f in [os.path.join(res, "nsys", f"{k}_{plans[k]['name']}_split.json")]
                      if os.path.exists(f) for c in json.load(open(f))["eager"].get(str(json.load(open(f))["s1_critical"]), {})})
    print("| plan | " + " | ".join(classes) + " |\n|" + "---|" * (len(classes) + 1))
    for k in labels:
        f = os.path.join(res, "nsys", f"{k}_{plans[k]['name']}_split.json")
        if not os.path.exists(f):
            continue
        sp = json.load(open(f))
        e = sp["eager"].get(str(sp["s1_critical"]), {})
        cells = [f"{e[c]['s1'] * 1e3:.3f} / {e[c]['gpu'] * 1e3:.3f}" if c in e else "-" for c in classes]
        print(f"| {k} | " + " | ".join(cells) + " |")
    print("\n(nccl: the eager kernel time includes waiting for the other ranks; use section 2's graph-replay NCCL)")
    mf = os.path.join(res, "micro", "micro.json")
    if not os.path.exists(mf):
        return
    mi = json.load(open(mf))
    print("\n## 4. Attention blocks (ms): the harness's leaf / bare cuDNN pieces / FA3 pieces / S1 block / S1 pieces\n")
    print("| plan | dev | q / kv heads | pieces (rows, keys, diagonal) | partial | leaf | cuDNN | FA3 | S1 block | "
          "S1 pieces | leaf / S1 |\n|" + "---|" * 11)
    for r in mi["attention"]:
        fa3 = sum(x for x in r["fa3_pieces_ms"] if isinstance(x, float))
        print(f"| {r['plan']} | {r['device']} | {r['q_heads']} / {r['kv_heads']} | "
              f"{', '.join(f'{a}x{b}' + (' diag' if c else '') for a, b, c in r['pieces'])} | "
              f"{r['partial']} | {r['leaf_ms']:.3f} | {sum(r['cudnn_pieces_ms']):.3f} | {fa3:.3f} | "
              f"{r['s1_block_ms']:.3f} | {sum(r['s1_pieces_ms']):.3f} | {r['leaf_ms'] / r['s1_block_ms']:.2f} |")
    print("\n## 5. CE move groups, all receivers at once (us): S1 / staggered (the harness) / plan order / "
          "contiguous same bytes\n")
    print("| plan | step | tensor | pattern | moves | bytes per move | CE ops / 2-D per rank (max) | S1 | staggered | "
          "plan order | contiguous | staggered / S1 |\n|" + "---|" * 12)
    for r in mi["ce_groups"]:
        print(f"| {r['plan']} | {r['step']} | {r['tensor'][:20]} | {r['kind']} | {r['moves']} | "
              f"{'/'.join(str(b >> 10) + 'K' for b in r['bytes_per_move'])} | {max(r['ce_ops_per_rank'])} / "
              f"{max(r['ce_2d_ops_per_rank'])} | {r['s1_ce_ms'] * 1e3:.1f} | {r['measured_ms'] * 1e3:.1f} | "
              f"{r['plan_order_ms'] * 1e3:.1f} | {r['contiguous_same_bytes_ms'] * 1e3:.1f} | "
              f"{r['measured_ms'] / r['s1_ce_ms']:.2f} |")
    print("\n## 6. NCCL at the plans' message sizes (us): measured / S1 table (transfer.mover_time; rotation: "
          "steps.piece_time)\n")
    print("| collective | bytes | measured | S1 table | measured / table | timer |\n|---|---|---|---|---|---|")
    for r in mi["nccl"]:
        print(f"| {r['kind']} | {r['bytes']} | {r['measured_ms'] * 1e3:.1f} | {r['s1_table_ms'] * 1e3:.1f} | "
              f"{r['measured_ms'] / r['s1_table_ms']:.2f} | {r['timer']} |")
    c = mi["concurrency"]
    print("\n## 7. Concurrency (GEMM 4096 x 4096 x 4096 bf16 on the compute stream)\n")
    print(f"GEMM alone {c['gemm_ms'] * 1e3:.1f} us")
    for k in ("nccl_all_to_all", "ce_pulls"):
        x = c[k]
        print(f"- {k}: alone {x['solo_ms'] * 1e3:.1f} us; GEMM slowed x{x['gemm_slowdown']:.3f}, {k} slowed "
              f"x{x['interferer_slowdown']:.3f}; S1's convention: {x['s1_convention']}")


if __name__ == "__main__":
    main(sys.argv[1])
