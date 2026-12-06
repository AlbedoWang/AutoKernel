"""Per-op table, case totals and the log10 plan-count bounds of space_count.py JSONs.

Bounds (README §4 item 4; each plan maps injectively to a tuple of per-op / per-resident / per-edge choices):
  L_cand  = sum_o log10(K_o + [o optional])          per-op candidates (an e-graph alternative may be unused)
  L_win   = sum_o log10(K_o + W_o + [o optional])     W_o: candidates of the multi-op windows covering o
  L_res   = sum_w log10(|rho_w| + [w optional])       resident layouts of the parameters the case reads (a derived
                                                      resident of the e-graph may be absent)
  L_edge  = sum_e log10 Rmax_e                        realizations of the transfer on edge e = (tensor, op) (largest
                                                      over its legal source / destination pairs)
  L_sig   = sum_o log10(sig_o + [o optional])         structural signatures (Dist, chunks, movers, routes, impls dropped)
usage: summarize.py COUNT_JSON..."""
import json
import math
import sys


def lg(x):
    return math.log10(x) if x > 0 else 0.0


def table(d, ops_table=True):
    rows = d["op_rows"]
    print(f"== mesh {d['mesh']}  S {d['S']}  ops traced {d['ops_traced']} extracted {d['ops_extracted']}  "
          f"windows {d['windows']} (fused from anchor {d['fused_windows']})  H {d['H']}")
    if ops_table:
        print(f"{'op':24s} {'kind':11s} opt dots maps ser/legal frags  lib edge serial pairs kappas cands win sigs")
        for n, r in rows.items():
            if r["kind"] == "window":
                continue
            print(f"{n:24s} {r['kind'] or '-':11s} {int(r['optional']):3d} {r['n_dots']:4d} {r['maps']:4d} "
                  f"{r['serial_tilings']:3d}/{r['serial_legal']:<5d}{r['lib_frags']:5d} {r['lib']:4d} {r['edge']:4d} "
                  f"{r['serial']:6d} {r['pairs']:5d} {r['kappas']:6d} {r['cands']:5d} {r.get('window_cands', 0):4d} "
                  f"{r['signatures']:4d}")
    wins = [r for r in rows.values() if r["kind"] == "window"]
    if wins:
        print(f"multi-op windows {len(wins)}: pairs {sum(r['pairs'] for r in wins)} kappas {sum(r['kappas'] for r in wins)}")
    keys = ("maps", "serial_tilings", "serial_legal", "lib", "edge", "serial", "kappas")
    print("totals:", {k: sum(r.get(k, 0) for r in rows.values()) for k in keys},
          "cands", sum(r["cands"] for r in rows.values()))
    for case, names in d["cases"].items():
        ops = [rows[n] for n in names]
        edges = {e: x for e, x in d["edges_" + case].items() if rows[e.split("->")[1]]["kind"] != "window"}
        params = {w for x in edges.values() for w in x["params"]}
        optional = set(d["optional_residents"])
        L = dict(cand=sum(lg(r["cands"] + r["optional"]) for r in ops),
                 win=sum(lg(r["cands"] + r.get("window_cands", 0) + r["optional"]) for r in ops),
                 res=sum(lg(d["residents"][w] + (w in optional)) for w in params),
                 edge=sum(lg(x["rmax"]) for x in edges.values()),
                 sig=sum(lg(r["signatures"] + r["optional"]) for r in ops))
        empty = [r["op"] for r in ops if not r["cands"]]
        print(f"{case}: {d['cases_totals'][case]}  edges {len(edges)} (legal pairs {sum(x['legal'] for x in edges.values())}"
              f" of {sum(x['dst'] * x['src'] for x in edges.values())})  log10: "
              + "  ".join(f"{k} {v:.1f}" for k, v in L.items())
              + f"  plans <= 10^{L['win'] + L['res'] + L['edge']:.1f}  signatures <= 10^{L['sig']:.1f}"
              + (f"  ops without candidates {empty}" if empty else ""))


if __name__ == "__main__":
    for path in [a for a in sys.argv[1:] if a != "--totals"]:
        table(json.load(open(path)), ops_table="--totals" not in sys.argv)
