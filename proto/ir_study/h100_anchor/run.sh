#!/bin/bash
# usage: proto/ir_study/h100_anchor/run.sh LOG COMMAND...   (from the repository root)
# Writes LOG's header -- date, host, the worktree version recorded before the sync (git HEAD, status, diff stat:
# $AK_VERSION_FILE, default results/search/h100_anchor/version.txt), the sha256 of the files the anchor runs use as found
# on this machine, the environment, Python / torch / NCCL versions, the command -- then runs the command with its output
# appended to LOG.
set -o pipefail
log=$1
shift
ver=${AK_VERSION_FILE:-proto/ir_study/ir_c/results/search/h100_anchor/version.txt}
{
  echo "date: $(date -u +%FT%TZ)"
  echo "host: $(hostname)"
  echo "--- version (local worktree, recorded before the sync):"
  cat $ver
  echo "--- sha256 on this machine:"
  sha256sum proto/ir_study/h100_anchor/*.py proto/ir_study/h100_anchor/run.sh \
    proto/ir_study/common/{cost,plan,builders,cases,catalog}.py proto/ir_study/ir_c/{lower,ir,programs,space}.py \
    autokernel/runtime/{lib,merge,sync,symm,harness,dispatch,nccl_env}.py autokernel/price/{leaf,transfer,steps,serial}.py \
    autokernel/data/machines/h100x8.json autokernel/data/subgroups/h100x8.jsonl autokernel/data/tables/h100/*.jsonl \
    autokernel/price/{leaf_tables,hw,machine}.py
  echo "--- env:"
  env | grep -E '^(PYTHONPATH|PYTHONHASHSEED|PYTHONDONTWRITEBYTECODE|AK_MACHINE|CUDA_VISIBLE_DEVICES|NCCL_[A-Z_]*|OMP_NUM_THREADS|LD_LIBRARY_PATH)=' | sort
  echo "python: $(command -v python) $(python -c 'import sys; print(sys.version.split()[0])' 2>/dev/null)"
  python -c 'import torch; print("torch", torch.__version__, "cuda", torch.version.cuda, "cudnn", torch.backends.cudnn.version(), "nccl", torch.cuda.nccl.version() if torch.cuda.is_available() else "-")' 2>/dev/null
  nvidia-smi --query-gpu=index,name,driver_version,clocks.max.sm,memory.used,utilization.gpu --format=csv,noheader 2>/dev/null
  echo "--- command: $*"
  echo "---"
} > "$log"
"$@" 2>&1 | tee -a "$log"
