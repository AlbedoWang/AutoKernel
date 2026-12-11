"""T0.2 summary of one batch directory (box_t02.sh): build.log (commit, flags, seconds, .so sha256, install), the
numeric gate check_fa3_bwd.json (per point: lib vs ref by FA3's rule for out / dQ / dK / dV, lse by |d| <= 1e-3 +
1e-3 |ref|), and the fa3_qv regression (fa3_qv_check_summary.log against the summary before this build,
p4_native_audit/fa3/box/out/install/check_after_summary.log: same 20 verdicts and identical numbers).
Writes OUT/check_summary.log (stdout too) and OUT/fa3_bwd_support.json.  usage: python3 summarize.py OUT_DIR"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BEFORE = os.path.join(HERE, "..", "..", "..", "fullayer", "p4_native_audit", "fa3", "box", "out", "install",
                      "check_after_summary.log")


def build_info(path):
    txt = open(path).read() if os.path.exists(path) else ""
    get = lambda k: (re.search(rf"^{re.escape(k)} (.*)$", txt, re.M) or [None, None])[1]  # noqa: E731
    return dict(commit=get("FA3_COMMIT"), flags=get("FA3_BUILD[full]_FLAGS"), seconds=get("FA3_BUILD[full]_SECONDS"),
                exit=get("FA3_BUILD[full]_EXIT"), so_in_wheel=get("FA3_SO_IN_WHEEL"), wheel=get("FA3_WHEEL"),
                result=get("BUILD_RESULT"),
                installed=re.findall(r"^(ak_env|titan_env) after: (\S+)", txt, re.M),
                backups=re.findall(r"^backup (\S+): (.*)$", txt, re.M))


def table_rows(path):
    return [ln for ln in open(path).read().splitlines() if ln.startswith("| ") and not ln.startswith("| s ")] \
        if os.path.exists(path) else []


def main(d):
    out = []
    say = out.append
    b = build_info(os.path.join(d, "build.log"))
    say(f"build: {json.dumps(b)}")
    gate = json.load(open(os.path.join(d, "check_fa3_bwd.json")))
    rows = gate["rows"]
    say(f"gate meta: {json.dumps(gate['meta'])}")
    say("\n| kind | D_qk/D_v | Hq/Hkv | S | reference | out | lse | dQ | dK | dV | pass | FA3 fwd+bwd ms |")
    say("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        if "checks" not in r:
            say(f"| {r['kind']} | {r['d']}/{r['dv']} | {r['hq']}/{r['hkv']} | {r['s']} | - | FAILED: "
                f"{r.get('fa3_error') or r.get('error')} | alternatives {r.get('alternatives')} |")
            continue
        c = r["checks"]
        cell = lambda n: (f"{c[n]['max_abs']:.2e} <= {c[n]['bound']:.2e}" if "bound" in c[n]  # noqa: E731
                          else f"{c[n]['max_abs']:.2e}") + ("" if c[n]["ok"] else " FAIL")
        say(f"| {r['kind']} | {r['d']}/{r['dv']} | {r['hq']}/{r['hkv']} | {r['s']} | {r['reference']} | "
            + " | ".join(cell(n) for n in ("out", "lse", "dq", "dk", "dv"))
            + f" | {r['ok']} | {r['fa3_fwd_bwd_ms']:.3f} |")
    req = [r for r in rows if r["kind"].startswith("required")]
    probe = [r for r in rows if r["kind"].startswith("probe")]
    probe_yes = bool(probe) and all(r.get("ok") for r in probe)
    alt = {f"{r['hq']}/{r['hkv']}/{r['s']}": r["alternatives"] for r in probe if "alternatives" in r}
    now, before = table_rows(os.path.join(d, "fa3_qv_check_summary.log")), table_rows(BEFORE)
    qv_ok = sum(ln.rstrip(" |").endswith("True") for ln in now)
    say(f"\nfa3_qv regression: {qv_ok} / {len(now)} verdicts ok; identical to the summary before this build "
        f"({os.path.relpath(BEFORE, HERE)}): {now == before} ({len(before)} rows there)")
    say(f"required (hdim 128) points: {sum(r.get('ok', False) for r in req)} / {len(req)} pass")
    say(f"(192, 128) backward on FA3: {'Yes' if probe_yes else 'No'} ({sum(r.get('ok', False) for r in probe)} / "
        f"{len(probe)} probe points pass){'; alternatives: ' + json.dumps(alt) if alt else ''}")
    support = dict(build=b, gate_meta=gate["meta"],
                   required=dict(points=len(req), passed=sum(r.get("ok", False) for r in req)),
                   mla_192_128_backward=dict(verdict="Yes" if probe_yes else "No", points=len(probe),
                                             passed=sum(r.get("ok", False) for r in probe), alternatives=alt or None),
                   fa3_qv_regression=dict(verdicts=len(now), ok=qv_ok, identical_to_before=now == before),
                   acceptance=dict(required_all_pass=all(r.get("ok") for r in req), fa3_qv_20_of_20=qv_ok == 20,
                                   mla_verdict_explicit=True))
    json.dump(support, open(os.path.join(d, "fa3_bwd_support.json"), "w"), indent=1)
    text = "\n".join(out)
    open(os.path.join(d, "check_summary.log"), "w").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main(sys.argv[1])
