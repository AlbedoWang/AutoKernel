"""M0c step 2 comparison: the strict expert baselines of M0c (OUT_DIR: 2_baseline, 3_fence of m0c_run.sh) against M0b
(fullayer/m0b_baseline, commit 385dc5b), per case x mesh.
  strict      as m0b_summary.py: a program's final S1 (fenced, coordinate-descent starts), or its fence-free S1 when the
              fence check (top 5) found that one faster; ranks by strict S1
  same entry  M0b's (label, knobs) with the chunks a label with an asynctp / domino part now lists: {} -> chunks 2
              (the generators' default; m0c_variants.py checks the two build the same Program)
  reported    the leader of each; every new entry ranked (zigzag / chunks 4 marked) with its base entry (zigzag off,
              chunks 2); every common entry: M0b rank -> M0c rank, final S1 difference, strict S1 difference; whether
              the common entries keep their relative order
usage: python3 m0c_compare.py M0B_DIR M0C_DIR"""
import json
import os
import sys

CASES = [("C4", "2x4"), ("C4", "8"), ("C6", "2x4"), ("C6", "8")]


def strict(d, t):
    b = json.load(open(os.path.join(d, "2_baseline", f"b_baseline_{t}.json")))
    f = json.load(open(os.path.join(d, "3_fence", f"fence_{t}.json")))
    fence = {(r["program"], json.dumps(r["knobs"], sort_keys=True)): r for r in f["rows"]}
    out = {}
    for p in b["programs"]:
        if "best" not in p:
            continue
        k = (p["program"], json.dumps(p["knobs"], sort_keys=True))
        fr = fence.get(k)
        s = fr["strict_s1"] if fr is not None and fr["strict_fence"] == "no" else p["best"]["makespan"]
        out[k] = dict(final=p["best"]["makespan"] * 1e3, strict=s * 1e3, fence_checked=fr is not None)
    rank = {k: i for i, k in enumerate(sorted(out, key=lambda k: (out[k]["strict"], k)), 1)}
    for k in out:
        out[k]["rank"] = rank[k]
    return out


def chunked(label):
    parts = [p.rpartition("+")[2] for p in label.replace("[absorb]", "").split("|")]
    return any(p in ("asynctp", "domino", "domino-layer") for p in parts)


def same_entry(k):
    label, kn = k
    knobs = json.loads(kn)
    if chunked(label) and "chunks" not in knobs:
        knobs = dict(knobs, chunks=2)
    return label, json.dumps(knobs, sort_keys=True)


def base_of(k):
    label, kn = k
    knobs = {a: b for a, b in json.loads(kn).items() if a != "zigzag"}
    if "chunks" in knobs:
        knobs["chunks"] = 2
    return label, json.dumps(knobs, sort_keys=True)


def name(k):
    return f"{k[0]} {k[1] if k[1] != '{}' else ''}".strip()


def main(old_dir, new_dir):
    res = {}
    for cs, ms in CASES:
        t = f"{cs}_{ms}"
        old = {same_entry(k): v for k, v in strict(old_dir, t).items()}
        new = strict(new_dir, t)
        common = [k for k in old if k in new]
        added = sorted((k for k in new if k not in old), key=lambda k: new[k]["rank"])
        lost = [k for k in old if k not in new]
        lead_o = min(old, key=lambda k: old[k]["rank"])
        lead_n = min(new, key=lambda k: new[k]["rank"])
        d_final = max(abs(new[k]["final"] - old[k]["final"]) for k in common)
        d_strict = [(k, new[k]["strict"] - old[k]["strict"]) for k in common if new[k]["strict"] != old[k]["strict"]]
        order_o = sorted(common, key=lambda k: old[k]["rank"])
        order_n = sorted(common, key=lambda k: new[k]["rank"])
        print(f"\n### {cs} {ms}: M0b {len(old)} entries, M0c {len(new)}; common {len(common)}, new {len(added)}, "
              f"M0b entries missing in M0c {len(lost)} {lost}")
        print(f"leader: M0b {name(lead_o)} {old[lead_o]['strict']:.3f} ms; M0c {name(lead_n)} "
              f"{new[lead_n]['strict']:.3f} ms; new entry leads: {lead_n in added}")
        print(f"common entries: max |final S1 diff| {d_final:.3e} ms; strict S1 changed on {len(d_strict)} "
              f"{[(name(k), round(x, 6)) for k, x in d_strict]}; relative order kept: {order_o == order_n}")
        print("new entries by M0c rank (zz = zigzag, c4 = chunks 4), base = same entry with zigzag off / chunks 2:")
        for k in added:
            kn = json.loads(k[1])
            tag = "+".join(x for x, on in (("zz", kn.get("zigzag")), ("c4", kn.get("chunks") == 4)) if on) or "c2"
            b = base_of(k)
            bs = f"{new[b]['strict']:.3f} (rank {new[b]['rank']})" if b in new and b != k else "-"
            print(f"    {new[k]['rank']:4d} {name(k)} [{tag}]: {new[k]['strict']:.3f} ms; base {bs}")
        print("common entries, M0b rank -> M0c rank (strict S1 ms):")
        for k in order_n:
            print(f"    {old[k]['rank']:4d} -> {new[k]['rank']:4d}  {name(k)}  {old[k]['strict']:.3f} -> "
                  f"{new[k]['strict']:.3f}")
        res[t] = dict(old_leader=name(lead_o), new_leader=name(lead_n), new_leads=lead_n in added,
                      common=len(common), added=[dict(entry=name(k), **new[k]) for k in added],
                      max_final_diff_ms=d_final, strict_changed=[(name(k), x) for k, x in d_strict],
                      order_kept=order_o == order_n,
                      ranks=[dict(entry=name(k), m0b=old[k]["rank"], m0c=new[k]["rank"], m0b_strict=old[k]["strict"],
                                  m0c_strict=new[k]["strict"]) for k in order_n])
    json.dump(res, open(os.path.join(new_dir, "5_summary", "compare_m0b.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
