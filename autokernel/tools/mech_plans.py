"""Fixture plans that exercise one mechanism each (PLAN_next M3-M6 GPU acceptance), solved on the CPU and checked to
contain their mechanism; tests/gpu/test_mechanisms.py runs every one through the executor's gates on the GPUs (G5: every
task against the fp32 reference; G3: delay-injected replays), the step-program ones once more with AK_STEP_EXEC=1.

  name           mechanism (search/caps.py row, step program or library leaf)                workload
  mc_oneshot     NVLink multicast reduce-load of a partial (one-shot all-reduce in the norm)   C3 M8
  mc_twoshot     {add, norm} window: multicast reduce-scatter in + multicast store out        C3 M2048
  lamport        one-shot Lamport exchange read in the consumer                                C3 M8, multicast off
  rread          the consumer reads every rank's partial (peer_sum)                            C3 M128, multicast off
  stream_gen     generated GEMM waiting on streamed all-gather chunks (staged)                 C1
  push_gen       generated GEMM pushing its row blocks to their owners (progress)              C2
  stream_lib     library GEMM per row chunk of a streamed all-gather (host step program)      C1, library kernels
  push_lib       library GEMM per row chunk, pushed by the copy engine (host step program)    C2, library kernels
  rfold          split-KV attention partial folded in the O projection (peer_axis, lse)        Llama-3 8B decode layer
  ring           ring attention (serial step program)                                          C5 S32768
  var_{softcap,sigmoid,diff}_{prefill,decode}   attention variants: library leaf / ring / generated decode kernel
  mla_abs        absorbed MLA through the FlashInfer MLA leaf                                  MLA B32 N8192
  model_{prefill,train}   a 2-layer model with embedding / lm_head / cross-entropy ends (periodic solve)
usage: python -m autokernel.tools.mech_plans [--out tests/fixtures/plans/mech] [--only a,b] [--jobs 4]"""
import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("AK_MACHINE", "h100x8")      # the fixtures' machine: its libraries decide the leaves (runtime/dispatch.py)

C3 = lambda M: ["--workload", "single", "--case", "C3", "--shape", json.dumps(dict(M=M, H=8192))]              # noqa: E731
C1 = ["--workload", "single", "--case", "C1", "--shape", json.dumps(dict(M=4096, K=8192, N=14336))]
C2 = ["--workload", "single", "--case", "C2", "--shape", json.dumps(dict(M=4096, K=14336, N=8192))]
FULL = ["--space", "full", "--gen", "exec", "--windows", "convex", "--mesh", "8", "--time_limit", "120"]
LIB = ["--space", "full", "--gen", "none", "--mesh", "8", "--time_limit", "120"]
L8B_DECODE = ["--workload", "llama_decode", "--L", "1", "--llama",
              json.dumps(dict(B=8, N=8192, e=4096, h=32, kv=8, d=128, f=14336))]
SMALL = dict(B=8, S=256, e=512, h=8, d=64, f=1024, kv=4)

# name -> (tool, arguments, features the plan must have: any one of each tuple)
FIXTURES = {
    "mc_oneshot": ("solve", C3(8) + FULL + ["--prefer_mode", "mc"], [("mode:mc",)]),
    "mc_twoshot": ("solve", C3(2048) + FULL + ["--prefer_mode", "mcrs,mcst"], [("mode:mcrs",), ("mode:mcst",)]),
    "lamport": ("solve", C3(8) + FULL + ["--off", "mc,mcrs,mcst", "--prefer_mode", "lamport"], [("mode:lamport",)]),
    "rread": ("solve", C3(128) + FULL + ["--off", "mc,mcrs,mcst,lamport", "--prefer_mode", "rread"], [("mode:rread",)]),
    "stream_gen": ("solve", C1 + FULL + ["--prefer_mode", "stream"], [("mode:stream",)]),
    "push_gen": ("solve", C2 + FULL + ["--prefer_mode", "push"], [("mode:push",)]),
    "stream_lib": ("solve", C1 + LIB + ["--prefer_mode", "slib"], [("real:fused_consumer:stream_lib", "mode:slib")]),
    "push_lib": ("solve", C2 + LIB + ["--prefer_mode", "plib"], [("real:fused_producer:push_lib", "mode:plib")]),
    "rfold": ("solve", L8B_DECODE + FULL + ["--prefer_mode", "rfold"], [("mode:rfold",)]),
    "ring": ("solve", ["--workload", "single", "--case", "C5", "--shape", json.dumps(dict(S=32768, H=32, D=128))] + LIB,
             [("serial",)]),
    # MLA is written once (workloads/mla.py); the absorbed form is the extraction's choice, checked by its leaf
    "mla_abs": ("solve", ["--workload", "mla", "--shape", json.dumps(dict(B=32, N=8192))] + LIB,
                [("leaf:flashinfer_mla",)]),
    # (the ends and the stitched model are the mechanism here: library kernels keep the 2 x 25 + 10 part solves short)
    "model_prefill": ("solve_model", ["--model", "llama", "--layers", "2", "--vocab", "32000", "--llama", json.dumps(SMALL),
                                      "--space", "full", "--gen", "none", "--mesh", "8", "--time_limit", "60"],
                      [("op:embed",), ("op:lmhead",)]),
    "model_train": ("solve_model", ["--model", "llama", "--layers", "2", "--vocab", "32000", "--train", "--llama", json.dumps(SMALL),
                                    "--space", "full", "--gen", "none", "--mesh", "8", "--time_limit", "60"],
                    [("op:dembed_Emb",), ("op:dlse_logits",)]),
}
for _k in ("softcap", "sigmoid", "diff"):
    FIXTURES[f"var_{_k}_prefill"] = ("solve", ["--workload", "variant", "--shape", json.dumps(dict(variant=_k, mode="prefill", S=32768))]
                                     + FULL, [("op:attn", "op:attn1")])
    FIXTURES[f"var_{_k}_decode"] = ("solve", ["--workload", "variant", "--shape", json.dumps(dict(variant=_k, mode="decode", B=8, N=32768))]
                                    + FULL, [("op:attn", "op:attn1")])
STEP_PROGRAMS = ("stream_lib", "push_lib", "ring", "var_softcap_prefill", "var_sigmoid_prefill", "var_diff_prefill")


def features(d):
    """what a plan contains: absorbed boundary modes, realization kinds, serial ops, library leaf implementations, ops"""
    from autokernel.codegen.adapters import kind
    from autokernel.runtime.dispatch import leaf_dispatch
    from autokernel.search.export import plan_from_json
    from autokernel.workloads.registry import workload
    f = set()
    for k in d.get("kernels", []):
        f |= {f"mode:{kind(v)}" for v in (k.get("modes") or {}).values() if v}
    f |= {f"real:{v['kind']}" for v in d.get("real", {}).values()}
    if any(t.get("serial") for t in d["tilings"].values()):
        f.add("serial")
    g, _ = workload(d["workload"])
    asg = plan_from_json(d)
    covered = {o for k in d.get("kernels", []) for o in k["ops"]}
    for op in g.ops:
        f.add(f"op:{op.name}")
        if op.name in asg.tilings and op.name not in covered and op.kind in ("attention", "attention_bwd"):
            f.add(f"leaf:{leaf_dispatch(g, op, asg.tilings[op.name])}")
    return f


def lowers(d):
    from autokernel.mesh.schedule import apply_recompute
    from autokernel.runtime.lower import lower
    from autokernel.search.export import plan_from_json
    from autokernel.workloads.registry import workload
    g, _ = workload(d["workload"])
    asg = plan_from_json(d)
    g, asg = apply_recompute(g, asg)
    asg.kernels = d.get("kernels", [])
    return len(lower(g, asg, pred_us=d.get("pred_us", 0.0), meta=dict(workload=d["workload"])).tasks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                                                  "tests", "fixtures", "plans", "mech"))
    ap.add_argument("--only", default="")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--prices", default="")
    ap.add_argument("--mesh", default="8", help="the fixtures' mesh (e.g. 2 with AK_MACHINE=h200x2: the same mechanisms on a "
                    "2-GPU NVLink box; multicast needs NVSwitch and fails there)")
    args = ap.parse_args()
    from autokernel.paths import prices
    pr = args.prices or prices(os.environ.get("AK_MACHINE", "h100x8"))
    pr = pr if os.path.exists(pr) else ""                  # (no measured store for this machine: analytic prices)
    os.makedirs(args.out, exist_ok=True)
    names = [n for n in FIXTURES if not args.only or n in args.only.split(",")]
    env = dict(os.environ, PYTHONHASHSEED="0", AK_MACHINE=os.environ.get("AK_MACHINE", "h100x8"))

    def solve(n):
        tool, a, _ = FIXTURES[n]
        a = [args.mesh if x == "8" and i and a[i - 1] == "--mesh" else x for i, x in enumerate(a)]
        out = os.path.join(args.out, f"{n}.json")
        if not os.path.exists(out):
            r = subprocess.run([sys.executable, "-W", "ignore", "-m", f"autokernel.tools.{tool}"] + a
                               + (["--prices", pr] if pr else []) + ["--out", out],
                               capture_output=True, text=True, env=env)
            if not os.path.exists(out):
                return n, f"SOLVE FAIL {r.stderr[-300:]}"
        return n, None
    with ThreadPoolExecutor(args.jobs) as ex:
        fails = dict(ex.map(solve, names))
    ip = os.path.join(args.out, "index.json")
    index = json.load(open(ip)) if os.path.exists(ip) else {}      # (--only: the other fixtures' entries stay)
    for n in names:
        out = os.path.join(args.out, f"{n}.json")
        if fails.get(n):
            print(f"{n:22s} {fails[n]}", flush=True)
            continue
        d = json.load(open(out))
        f = features(d)
        missing = [alts for alts in FIXTURES[n][2] if not any(a in f for a in alts)]
        try:
            nt = lowers(d)
        except Exception as e:  # noqa: BLE001
            nt = f"LOWER FAIL {type(e).__name__}: {str(e)[:160]}"
        ok = not missing and isinstance(nt, int)
        index[n] = dict(plan=f"{n}.json", ok=ok, step_program=n in STEP_PROGRAMS, tasks=nt, pred_us=d.get("pred_us"),
                        missing=[list(m) for m in missing], features=sorted(x for x in f if not x.startswith("op:")))
        print(f"{n:22s} {'OK  ' if ok else 'MISS'} tasks {nt}  pred {d.get('pred_us', 0):10.1f} us  "
              f"{sorted(x for x in f if not x.startswith('op:'))[:8]}{'  missing ' + str(missing) if missing else ''}", flush=True)
    json.dump(index, open(ip, "w"), indent=1)


if __name__ == "__main__":
    main()
