#!/bin/bash
# Machine-profile microbenchmarks: every machine parameter the cost model reads that is not a library-kernel table
# comes from one of these probes, re-runnable on the machine itself (no autokernel imports).
#   bash run.sh <out dir> <probe>...      writes <out dir>/<probe>.jsonl (rows), .stderr and .command (line 1: date,
#                                         host, settings, run.sh invocation = hw_probe.py's source note; line 2: the
#                                         expanded command)
#   python hw_probe.py <out dir> <seed machine json> <out dir>/fragment.json > <out dir>/fit_report.json
# probes (exact commands below):
#   hbm_sweep                         python hbm_sweep.py
#   link_sweep sync_lat contention    python -m torch.distributed.run --standalone --nproc_per_node=$NPROC <probe>.py
#   event_probe mma_ring cp_async     $NVCC -O3 -std=c++17 -arch=$ARCH -shared -Xcompiler -fPIC <probe>.cu
#                                     -o <out dir>/<probe>.so; python <probe>.py <out dir>/<probe>.so
# env: PY (python with torch + triton), NPROC (ranks of the multi-GPU probes; default 8, the machine's world: pairwise
# probes pair rank 2k with 2k+1, NCCL tables span every rank), NVCC, ARCH (default sm_90),
# QUICK=1 (reduced sweeps of hbm_sweep / link_sweep / sync_lat / contention), EXTRA (extra probe args, e.g. nccl_only).
set -u
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$1" || exit 1
out=$(cd "$1" && pwd)
shift
PY=${PY:-python}
NVCC=${NVCC:-nvcc}
ARCH=${ARCH:-sm_90}
NPROC=${NPROC:-8}
args=(${QUICK:+quick} ${EXTRA:-})
for p in "$@"; do
  build=()
  case $p in
    hbm_sweep) cmd=("$PY" "$here/hbm_sweep.py" "${args[@]}") ;;
    link_sweep|sync_lat|contention)
      cmd=("$PY" -m torch.distributed.run --standalone --nproc_per_node="$NPROC" "$here/$p.py" "${args[@]}") ;;
    event_probe|mma_ring|cp_async)
      build=("$NVCC" -O3 -std=c++17 -arch="$ARCH" -shared -Xcompiler -fPIC "$here/$p.cu" -o "$out/$p.so")
      "${build[@]}" || exit 1
      build+=("&&")
      cmd=("$PY" "$here/$p.py" "$out/$p.so") ;;
    *) echo "unknown probe $p" >&2; exit 2 ;;
  esac
  echo "$(date -u +%FT%TZ) $(hostname) NPROC=$NPROC ARCH=$ARCH QUICK=${QUICK:-} EXTRA=${EXTRA:-}:" \
    "bash autokernel/probes/run.sh <out dir> $p" > "$out/$p.command"
  echo "${build[*]} ${cmd[*]}" >> "$out/$p.command"
  echo "== $p $(date -u +%FT%TZ)"
  "${cmd[@]}" > "$out/$p.jsonl" 2> "$out/$p.stderr"
  rc=$?
  echo "$p rc=$rc rows=$(grep -c '^{' "$out/$p.jsonl")"
  [ "$rc" = 0 ] || exit "$rc"
done
