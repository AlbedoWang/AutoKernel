"""The shapes file of the M0 GEMM batch (calib_micro.py gemm SHAPES.json): every (N, K) mlp_gemm_calls.json lists to
measure (legacy group, classes b and c), with the M values of calib_micro.GEMM_MS the legacy table lacks for it (class c:
all eleven; class b: those its sweep misses).  Data preparation only (stdlib).
usage (repository root): python3 -I proto/ir_study/ir_c/results/search/fullayer/m0_gemm/box/gemm_shapes.py"""
import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 8))
HERE = os.path.dirname(os.path.abspath(__file__))
GEMM_MS = (16, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768)      # calib_micro.GEMM_MS


def main():
    todo = json.load(open(os.path.join(HERE, "..", "mlp_gemm_calls.json")))["to_measure"]
    have = set()
    for line in open(os.path.join(ROOT, "autokernel/data/tables/h100/leaf_tables.jsonl")):
        if line.startswith("{"):
            r = json.loads(line)
            if r.get("probe") == "gemm" and "graph_ms" in r and r.get("b_layout") is None \
                    and r.get("weight_residency", "rotation") == "rotation" and r.get("dtype", "bf16") == "bf16":
                have.add((r["M"], r["N"], r["K"]))
    shapes = [dict(N=n, K=k, M=[m for m in GEMM_MS if (m, n, k) not in have]) for n, k in todo]
    shapes = [s for s in shapes if s["M"]]
    json.dump(dict(source="mlp_gemm_calls.json to_measure; M: GEMM_MS minus the legacy rows present", shapes=shapes),
              open(os.path.join(HERE, "shapes.json"), "w"), indent=1)
    partial = [(s["N"], s["K"], s["M"]) for s in shapes if len(s["M"]) < len(GEMM_MS)]
    print(f"shapes.json: {len(shapes)} (N, K), {sum(len(s['M']) for s in shapes)} jobs; with fewer than all M: {partial}")


if __name__ == "__main__":
    main()
