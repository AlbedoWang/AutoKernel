"""H100 calibration: the calib_micro.py results as rows of the h100 tables (autokernel/data/tables/h100/), in their
existing schemas, except peer_ce_2d.jsonl (new, approved; schema in its header):
  leaf_measured.jsonl  attention piece calls: {"probe": "leaf", "key": common/cost.piece_key, "us": per call, ...}
  leaf_tables.jsonl    GEMM rows of the legacy schema (no b_layout): {"probe": "gemm", "lib": "cublas", "M", "N", "K",
                       "graph_ms", "tflops", ...} at the (N, K) the table lacked
  peer_ce_2d.jsonl     {"probe": "peer_ce_2d", "row_bytes" (0: contiguous), "bytes", "us", ...}
A row whose key the table already holds is not added (the earlier measurement stays).
Mode `staging`: the attention rows of a calib_micro output in the leaf_measured.jsonl row format into a separate file
(one row per key: the first measurement of a key; calls that raised are listed, not written), not into the table.
Mode `gemm`: the GEMM rows of a calib_micro gemm output only, appended to leaf_tables.jsonl as the main mode appends them.
usage: python -m proto.ir_study.h100_anchor.tables ATTENTION.json GEMM.json CE2D.json
       python -m proto.ir_study.h100_anchor.tables staging ATTENTION.json OUT.jsonl
       python -m proto.ir_study.h100_anchor.tables gemm GEMM.json"""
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
    append_gemm(gemm, "results/search/h100_calib/gemm/gemm.json")
    pc = paths.table(host, "peer_ce_2d")
    rows = json.load(open(ce))["rows"]
    with open(pc, "w") as f:
        f.write(PEER_CE_HEADER)
        for r in sorted(rows, key=lambda r: (r["row_bytes"], r["bytes"])):
            f.write(json.dumps({k: r[k] for k in ("probe", "row_bytes", "bytes", "us", "samples_us", "pitch_bytes",
                                                  "ops", "pattern")}) + "\n")
    print(f"peer_ce_2d: {len(rows)} rows")


def append_gemm(gemm, source):
    """the measured GEMM rows of a calib_micro gemm output the legacy group of leaf_tables.jsonl lacks, appended"""
    lt = paths.table("h100", "leaf_tables")
    have = _keys(lt, lambda r: (r.get("probe"), r.get("b_layout"), r.get("weight_residency", "rotation"), r.get("M"),
                                r.get("N"), r.get("K")))
    rows = [r for r in json.load(open(gemm))["rows"]["table"]
            if "graph_ms" in r and ("gemm", None, "rotation", r["M"], r["N"], r["K"]) not in have]
    with open(lt, "a") as f:
        for r in rows:
            f.write(json.dumps(dict(probe="gemm", lib="cublas", M=r["M"], N=r["N"], K=r["K"], graph_ms=r["graph_ms"],
                                    tflops=r["tflops"], source=f"h100_anchor/calib_micro.py gemm ({source})")) + "\n")
    print(f"leaf_tables: +{len(rows)} GEMM rows")


def staging(att, out):
    d = json.load(open(att))
    rows, seen, errors = d["rows"], set(), []
    with open(out, "w") as f:
        for r in rows:
            if "us" not in r:
                errors.append(r)
                continue
            if r["key"] in seen:
                continue
            seen.add(r["key"])
            f.write(json.dumps(dict(probe="leaf", key=r["key"], us=r["us"], samples_us=r["samples_us"], impl=r["impl"],
                                    reps=r["reps"], source=f"h100_anchor/calib_micro.py {d['part']} ({att})")) + "\n")
    print(f"{out}: {len(seen)} rows from {len(rows)} calls; {len(errors)} calls raised")
    for r in errors[:20]:                           # (an attention-part call has B ... diagonal, a leaf call op / ext)
        what = [r[k] for k in ("op", "ext", "impl", "B", "Hq", "Hkv", "Dqk", "Dv", "rows", "keys", "diagonal") if k in r]
        print(f"  {r['case']} {what}: {r['error'][:200]}")


if __name__ == "__main__":
    if sys.argv[1] == "staging":
        staging(*sys.argv[2:4])
    elif sys.argv[1] == "gemm":
        append_gemm(sys.argv[2], sys.argv[2])
    else:
        main(*sys.argv[1:4])
