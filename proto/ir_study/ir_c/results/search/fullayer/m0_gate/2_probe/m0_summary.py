# M0: per expert of gemm_own_{C4,C6}_2x4.json (m0_gemm.py, own placement, current table): S1 and its breakdown (ms),
# the roofline pieces and the einsum blocks by status, fastest first; the stream blocks' ops and shapes;
# sys.argv[1:] = the JSONs
import json
import sys
from collections import Counter
for path in sys.argv[1:]:
    d = json.load(open(path))
    ex = sorted(d["experts"].items(), key=lambda kv: kv[1]["s1_ms"])
    print(f"\n### {d['case']} {d['mesh']}: {len(ex)} experts (own placement, fused), not applicable "
          f"{list(d['not_applicable'])}\n")
    print("| rank | expert | S1 ms | compute | merge | NCCL | CE | wait comm | wait devices | launches | roofline "
          "pieces | einsum blocks by status |\n|" + "---|" * 12)
    for i, (k, x) in enumerate(ex, 1):
        b = x["breakdown"]
        print(f"| {i} | {k} | {x['s1_ms']:.3f} | {b['compute']:.3f} | {b['merge']:.3f} | {b['nccl']:.3f} | "
              f"{b['ce']:.3f} | {b['wait_comm']:.3f} | {b['wait_devices']:.3f} | {b['kernels']} | "
              f"{x['roofline_pieces']} | {x['gemm_status']} |")
    tot = Counter(g["status"] for _, x in ex for g in x["gemm_blocks"])
    print(f"\nall experts: einsum blocks by status {dict(tot)}; roofline pieces {sum(x['roofline_pieces'] for _, x in ex)}")
    st = Counter((g["op"], tuple(sorted(g["ext"].items()))) for _, x in ex for g in x["gemm_blocks"]
                 if g["status"] == "stream")
    for (op, ext), n in sorted(st.items()):
        print(f"stream: {op} {dict(ext)} ({n} expert blocks)")
