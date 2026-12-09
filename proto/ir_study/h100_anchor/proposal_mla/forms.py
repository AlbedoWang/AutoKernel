"""Evidence for PROPOSAL_mla_leaf.md (stdlib only; reads repository files, times nothing, runs no GPU code).

  1. the 32 `impl:sdpa_math_parts` rows of autokernel/data/tables/h100/leaf_measured.jsonl: per key, the operand roles
     read off the key (price/leaf.leaf_key: inputs in library_op order = part-1 query, part-1 key, value, then the
     score_parts pairs), the form (part-1 key / value with or without the query head axes), widths, head extent h
  2. the C5 calls of nonregional_calls.json (the full IR C space enumeration of the score-part ops) against those keys
  3. per form and h: causal FLOPs of one full-sequence call (2 x visible pairs x h x (d1 + d2 + dv)), the math-path
     row's achieved rate; the cuDNN rows of the naive attention at the same sequence length for comparison
  4. library constraints evaluated at the C5 shapes, each a formula quoted from the cited source:
     FlashInfer FA MLA work items (v0.7.6 _fa_common._fa_plan_work_count), FlashMLA dense-decode workspace
     (ba89a34 csrc/api/dense_decode.cpp), the math path's key chunk (runtime/lib.attention_chunked)
  5. the harness protocol's calls per row (calib_micro.reps_for / probes.common.gtime) and a theoretical wall time
usage (repository root): python3 -I proto/ir_study/h100_anchor/proposal_mla/forms.py"""
import json
import math
import os
import subprocess
from collections import Counter, defaultdict

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 4))
TABLE = os.path.join(ROOT, "autokernel/data/tables/h100/leaf_measured.jsonl")
CALIB = os.path.join(ROOT, "proto/ir_study/ir_c/results/search/h100_calib/attention")
MACHINE = os.path.join(ROOT, "autokernel/data/machines/h100x8.json")
S = 32768                          # C5 full: s = s_k = 32768 (every key below)


def header():
    git = lambda *a: subprocess.run(["git", "-C", ROOT, *a], capture_output=True, text=True).stdout.strip()  # noqa: E731
    print("git HEAD:", git("rev-parse", "HEAD"))
    print("git status --short:", git("status", "--short") or "(clean)")
    print()


def operands(key):
    """[(shape, dtype, axes)] of the key's inputs (price/leaf.leaf_key: kind|fn|causal|input...|form...|impl...)"""
    parts = key.split("|")
    out = []
    for p in parts[3:]:
        if p.startswith(("form:", "impl:", "q:", "regions:", "full_kv:", "view:")) or p.count(":") != 2:
            break
        shape, dtype, axes = p.split(":")
        out.append((tuple(map(int, shape.split("x"))), dtype, tuple(axes.split(","))))
    return parts, out


def roles(ops):
    """the key's operands by role: the query axis is "s" (proto/ir_study/common/cases.py SEQ, the prefill sequence
    axis); the contracted axis of a part = its query's last (stored innermost) axis; the head axes = the part-1
    query's remaining axes"""
    (q1, _, a_q1), (k1, _, a_k1), (v, _, a_v), (q2, _, a_q2), (k2, _, a_k2) = ops
    seq_q = ["s"]
    heads = [a for a in a_q1[:-1] if a not in seq_q]
    size = lambda shape, axes, a: shape[axes.index(a)]              # noqa: E731
    h = math.prod(size(q1, a_q1, a) for a in heads)
    return dict(h=h, d1=q1[-1], d2=q2[-1], dv=v[-1],
                k1_heads=set(heads) <= set(a_k1), v_heads=set(heads) <= set(a_v), k2_heads=set(heads) <= set(a_k2),
                v_is_k1=ops[1] == ops[2], seq_q=seq_q, heads=heads)


FORMS = {(False, False): "A score latent+rope / value latent (= key part 1)",
         (False, True): "B score latent+rope / value per-head",
         (True, False): "C score per-head nope+rope / value latent",
         (True, True): "D score per-head nope+rope / value per-head (split naive)"}


def flops(r):
    pairs = S * (S + 1) // 2                                       # causal, s = s_k
    return 2 * pairs * r["h"] * (r["d1"] + r["d2"] + r["dv"])


def fa_work_count(q_lens, kv_lens, num_heads, num_sm, causal):
    """flashinfer v0.7.6 flashinfer/mla/_batch_mla/_backends/_fa_common.py:258-324 (_fa_plan_work_count), the
    native scheduler.cuh MLAPlan mirror; returns (unsplit tiles, work items with KV splits)"""
    cluster = 2 if sum(q_lens) * num_heads // len(q_lens) > 64 else 1
    clusters = num_sm // cluster
    tile = 64 * cluster
    tiles = [(q * num_heads + tile - 1) // tile for q in q_lens]
    if sum(tiles) > 16384:
        return sum(tiles), None                                   # rejected before the split count (:278)
    eff = []
    for q, kv, count in zip(q_lens, kv_lens, tiles):
        for i in range(count):
            eff.append(max(min(kv - q + ((i + 1) * tile + num_heads - 1) // num_heads, kv), 0)
                       if causal and i + 1 != count else kv)
    avg = max((sum(eff) + clusters - 1) // clusters, 1)
    limit = 32 if avg <= 8 else 64 if avg <= 16 else 128 if avg <= 32 else 192 if avg <= 64 else (avg + 255) // 256 * 256
    return sum(tiles), sum(max(1, (kv + limit - 1) // limit) for kv in eff)


def main():
    header()
    rows = [json.loads(ln) for ln in open(TABLE) if ln.startswith("{")]
    math_rows = {r["key"]: r for r in rows if r.get("impl") == "sdpa_math_parts"}
    print(f"[1] leaf_measured.jsonl: {len(rows)} rows, impl counts {dict(Counter(r.get('impl') for r in rows))}")
    meas = json.load(open(os.path.join(CALIB, "nonregional_c5.json")))
    op_of = {r["key"]: r["op"] for r in meas["rows"]}
    info = {}
    for key in math_rows:
        parts, ops = operands(key)
        r = roles(ops)
        r.update(op=op_of.get(key), form=FORMS[(r["k1_heads"], r["v_heads"])], us=math_rows[key]["us"],
                 form_tag=next(p for p in parts if p.startswith("form:")))
        info[key] = r
    by_form = defaultdict(list)
    for key, r in info.items():
        by_form[(r["form"], r["op"])].append(r)
    for (form, op), rs in sorted(by_form.items()):
        r0 = rs[0]
        print(f"  {op}  {form}")
        print(f"    part-1 width d1={r0['d1']} (key part 1 has heads: {r0['k1_heads']}), part-2 width d2={r0['d2']} "
              f"(key part 2 has heads: {r0['k2_heads']}), value width dv={r0['dv']} (value has heads: {r0['v_heads']}, "
              f"value is key part 1: {r0['v_is_k1']}); query axis {r0['seq_q']}, head axes {r0['heads']}; {r0['form_tag']}")
        print(f"    head extents h: {sorted(r['h'] for r in rs)}")
    uniq = {(r["op"], r["h"]) for r in info.values()}
    print(f"  distinct (op, h): {len(uniq)}; per op {dict(Counter(op for op, _ in uniq))}")
    ex = ("attention||True|32768x128x512:bf16:s,q_b_proj_weight00,_att_kv_a_layernorm_weight0|32768x512:bf16:s_k,"
          "_att_kv_a_layernorm_weight0|32768x128x128:bf16:s_k,q_b_proj_weight00,kv_b_proj_weight01c1|128x32768x64:bf16:"
          "q_b_proj_weight00,s,cat21|32768x64:bf16:s_k,cat21|form:[[3, 4]]:None:softmax|impl:sdpa_math_parts")
    print(f"  the task's example key -> {info[ex]['op']}: {info[ex]['form']}, h={info[ex]['h']}")

    print("\n[2] nonregional_calls.json (C5 calls of the full enumeration)")
    calls = json.load(open(os.path.join(CALIB, "nonregional_calls.json")))
    c5 = [c for c in calls["calls"] if c["case"] == "C5"]
    done, total = sum(calls["chunks_done"].values()), sum(calls["chunks"].values())
    print(f"  sample={calls['sample']} chunks done {done} of {total}; C5 calls {len(c5)}, distinct keys "
          f"{len({c['key'] for c in c5})}; equal to the 32 math-path keys: {set(c['key'] for c in c5) == set(math_rows)}")
    ops_ = Counter()
    for c in c5:
        ops_[c["op"]] += c["blocks"]
    print(f"  blocks per op: {dict(ops_)}")

    print("\n[3] FLOPs of one full-sequence causal call (s = s_k = 32768) and the math path's achieved rate")
    tc = json.load(open(MACHINE))["gpu"]["compute"]["tc"]
    print(f"  h100x8.json gpu.compute.tc = {tc / 1e12:.1f} TFLOP/s")
    for (form, op), rs in sorted(by_form.items()):
        for r in sorted(rs, key=lambda r: r["h"]):
            f = flops(r)
            print(f"  {op} h={r['h']:3d}: {f / 1e12:8.2f} TFLOP, math path {r['us'] / 1e3:10.1f} ms "
                  f"-> {f / (r['us'] * 1e-6) / 1e12:6.2f} TFLOP/s")
    print("  cuDNN rows of the naive attention (attention53: d_qk 192, d_v 128) at s = s_k = 32768, causal:")
    naive = {}
    for r in rows:
        if not r["key"].startswith("attention||True|"):
            continue
        parts, ops = operands(r["key"])
        if (len(ops) == 3 and r.get("impl", "cudnn") == "cudnn"
                and ops[0][0][-1] == 192 and ops[2][0][-1] == 128
                and S in ops[0][0] and S in ops[1][0] and len(parts) == 6):
            h = next(n for n in ops[0][0][:-1] if n != S)
            pairs = S * (S + 1) // 2
            fl = 2 * pairs * h * (192 + 128)
            naive[h] = (r["us"], fl / (r["us"] * 1e-6))
            print(f"    h={h:3d}: {r['us'] / 1e3:8.3f} ms, {fl / 1e12:6.2f} TFLOP -> {fl / (r['us'] * 1e-6) / 1e12:6.1f} "
                  f"TFLOP/s ({r['key'][:90]}...)")

    print("\n[4a] FlashInfer BatchMLAPagedAttentionWrapper fa3/fa2 plan capacity (v0.7.6 _fa_common.py:255-324, "
          "scheduler.cuh:1799), form A, causal, q_len = kv_len = 32768, H100 SMs from h100x8.json")
    sms = json.load(open(MACHINE))["gpu"]["sms"]
    for h in (1, 2, 4, 8, 16, 32, 64, 128):
        tiles, items = fa_work_count([S], [S], h, sms, True)
        n = 1
        while True:                                               # query chunks c: q [c S/n, (c+1) S/n), keys [0, (c+1) S/n)
            per = [fa_work_count([S // n], [(c + 1) * S // n], h, sms, True) for c in range(n)]
            if all(i is not None and i <= 16384 for _, i in per):
                break
            n *= 2
        print(f"  h={h:3d}: one call: tiles {tiles}, work items {items} ({'ok' if items and items <= 16384 else 'REJECTED'}); "
              f"query chunks needed: {n} (work items per chunk {[i for _, i in per]})")

    print("\n[4b] FlashMLA dense decode at ba89a34 (csrc/api/dense_decode.cpp:58-76, 88, 162-164), form A, s_q = 32768")
    for h in (1, 2, 4, 8, 16, 32, 64, 128):
        q_seq = S * h                                             # q_seq_per_hk with h_k = 1
        parts_ = max(sms // 1 // math.ceil(q_seq / 64), 1)        # num_sm_parts
        print(f"  h={h:3d}: q [1, S, h, 576] concat copy {S * h * 576 * 2 / 2**30:6.2f} GiB; kcache [S/64, 64, 1, 576] "
              f"{S * 576 * 2 / 2**20:5.1f} MiB; out_accum fp32 [(1 + {parts_}), 1, S*h, 512] "
              f"{(1 + parts_) * q_seq * 512 * 4 / 2**30:6.2f} GiB")

    print("\n[4c] math path key chunk (runtime/lib.py:952-957: fp32, chunk = max(64, min(4096, 2^30 // (4 B H S 4))))")
    for h in (1, 8, 32, 128):
        chunk = int(max(64, min(4096, (1 << 30) // max(1, 4 * 1 * h * S * 4))))
        print(f"  h={h:3d}: {chunk} keys per chunk -> {math.ceil(S / chunk)} chunks")

    print("\n[4d] form A operand bytes at s = 32768 (bf16), no copies under FA3 qv (strided views)")
    for h in (1, 16, 128):
        b = dict(q_lat=S * h * 512, c_kv=S * 512, q_pe=S * h * 64, k_pe=S * 64, out=S * h * 512)
        print(f"  h={h:3d}: " + ", ".join(f"{k} {2 * v / 2**20:.1f} MiB" for k, v in b.items()))

    print("\n[5] harness protocol per row (calib_micro.py:63-72 reps_for, :169-178 leaf; probes/common.py:28-54 gtime)")
    print("  calls per row with t > 2 ms: first call 1 + reps_for 2 + 5 samples x gtime(reps=1, trials=1) "
          "(2 warm-up + 1 replay after capture + 1 timed replay) = 23")
    for key, r in sorted(info.items(), key=lambda kv: -kv[1]["us"])[:3]:
        w = next(x for x in meas["rows"] if x["key"] == key)["wall_s"]
        print(f"  check on a math-path row ({r['op']} h={r['h']}): wall {sum(w.values()):.1f} s / call {r['us'] / 1e6:.2f} s "
              f"= {sum(w.values()) / (r['us'] / 1e6):.1f} calls")
    print("  theoretical form-A call time at the naive cuDNN row's achieved rate for the same h (an assumption, not a "
          "measurement):")
    est = {}
    for r in sorted((r for r in info.values() if r["form"].startswith("A")), key=lambda r: -r["h"]):
        if r["h"] in naive:
            est[r["h"]] = flops(r) / naive[r["h"]][1]
            print(f"    h={r['h']:3d}: {est[r['h']] * 1e3:8.1f} ms (math path {r['us'] / 1e3:10.1f} ms)")
    rate128 = naive[128][1]
    for h in (8, 4, 2, 1):
        if h not in est:
            r = next(x for x in info.values() if x["form"].startswith("A") and x["h"] == h)
            est[h] = flops(r) / rate128
            print(f"    h={h:3d}: {est[h] * 1e3:8.1f} ms (no naive row at this h: the h=128 rate)")
    order = sorted(est, reverse=True)
    ranks = defaultdict(float)
    for j, h in enumerate(order):
        ranks[j % 8] += 23 * est[h]
    print(f"  per impl, 8 rows over 8 ranks (call j -> rank j mod 8, largest first): max rank {max(ranks.values()):.1f} s, "
          f"sum {sum(ranks.values()):.1f} s of GPU time")


if __name__ == "__main__":
    main()
