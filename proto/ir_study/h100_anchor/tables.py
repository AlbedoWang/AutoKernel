"""H100 calibration: the calib_micro.py results as rows of the h100 tables (autokernel/data/tables/h100/), in their
existing schemas, except peer_ce_2d.jsonl (new, approved; schema in its header):
  leaf_measured.jsonl  attention piece calls: {"probe": "leaf", "key": common/cost.piece_key, "us": per call, ...}
  leaf_tables.jsonl    GEMM rows of the legacy schema (no b_layout): {"probe": "gemm", "lib": "cublas", "M", "N", "K",
                       "graph_ms", "tflops", ...} at the (N, K) the table lacked
  peer_ce_2d.jsonl     {"probe": "peer_ce_2d", "row_bytes" (0: contiguous), "bytes", "us", ...}
A row whose key the table already holds is not added (the earlier measurement stays).
usage: python -m proto.ir_study.h100_anchor.tables ATTENTION.json GEMM.json CE2D.json"""
from __future__ import annotations

import json
import os
import sys

from autokernel import paths

PEER_CE_HEADER = """\
# peer_ce_2d: copy-engine copies into one H100 of the 8x H100 SXM box (NVSwitch, NV18) from a peer's buffer, read by
# proto/ir_study/common/cost.py (peer_ce_2d, ce_time) for every CE move of a plan.  One row per (row_bytes, bytes):
#   row_bytes  0: one contiguous copy (torch copy_ of a peer's symmetric view = cudaMemcpyAsync);
#              else one cuMemcpy2DAsync of bytes / row_bytes rows of row_bytes each at a pitch of 4 x row_bytes
#   bytes      bytes of the copy (4 KiB .. 64 MiB, powers of two; strided rows only from 2 x row_bytes)
#   us         per copy: every rank pulls 7 copies back to back, one from each other rank, staggered (rank r from
#              r+1, ..., r+7, mod 8), on one stream in one CUDA graph after a barrier kernel; (replay - barrier alone)
#              / 7, slowest rank, median of 5 trials of 5 replays (samples_us: the 5 trials)
# Source: proto/ir_study/h100_anchor/calib_micro.py ce2d; raw results and log: proto/ir_study/ir_c/results/search/
# h100_calib/ce/ce2d.{json,log}.  A library mover (copy engine), timed standalone: no plan is timed for it.
"""


def _keys(path, field):
    out = set()
    if os.path.exists(path):
        for ln in open(path):
            if ln.startswith("{"):
                r = json.loads(ln)
                out.add(field(r))
    return out


def main(att, gemm, ce):
    host = "h100"
    meas = paths.table(host, "leaf_measured")
    have = _keys(meas, lambda r: r.get("key"))
    rows = [r for r in json.load(open(att))["rows"] if "us" in r and r["key"] not in have]
    with open(meas, "a") as f:
        for r in rows:
            f.write(json.dumps(dict(probe="leaf", key=r["key"], us=r["us"], samples_us=r["samples_us"], impl=r["impl"],
                                    reps=r["reps"], source="h100_anchor/calib_micro.py attention (results/search/"
                                    "h100_calib/attention/attention.json)")) + "\n")
    print(f"leaf_measured: +{len(rows)} attention rows")
    lt = paths.table(host, "leaf_tables")
    have = _keys(lt, lambda r: (r.get("probe"), r.get("b_layout"), r.get("weight_residency", "rotation"), r.get("M"),
                                r.get("N"), r.get("K")))
    rows = [r for r in json.load(open(gemm))["rows"]["table"]
            if ("gemm", None, "rotation", r["M"], r["N"], r["K"]) not in have]
    with open(lt, "a") as f:
        for r in rows:
            f.write(json.dumps(dict(probe="gemm", lib="cublas", M=r["M"], N=r["N"], K=r["K"], graph_ms=r["graph_ms"],
                                    tflops=r["tflops"], source="h100_anchor/calib_micro.py gemm (results/search/"
                                    "h100_calib/gemm/gemm.json)")) + "\n")
    print(f"leaf_tables: +{len(rows)} GEMM rows")
    pc = paths.table(host, "peer_ce_2d")
    rows = json.load(open(ce))["rows"]
    with open(pc, "w") as f:
        f.write(PEER_CE_HEADER)
        for r in sorted(rows, key=lambda r: (r["row_bytes"], r["bytes"])):
            f.write(json.dumps({k: r[k] for k in ("probe", "row_bytes", "bytes", "us", "samples_us", "pitch_bytes",
                                                  "ops", "pattern")}) + "\n")
    print(f"peer_ce_2d: {len(rows)} rows")


if __name__ == "__main__":
    main(*sys.argv[1:4])
