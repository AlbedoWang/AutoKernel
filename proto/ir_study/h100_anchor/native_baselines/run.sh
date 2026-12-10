#!/bin/bash
# P3 numeric gates on the H100 box (no timing).  usage: bash run.sh STEP...   STEP = export | ulysses | titan
# Every command runs under the shared GPU lock with a header (date, host, env, versions, sha256 of the code it reads,
# the command) and its exit code; exports go to $DATA, records and logs to $OUT.
set -u
unset LD_LIBRARY_PATH
export PYTHONHASHSEED=0 AK_MACHINE=h100x8 PYTHONDONTWRITEBYTECODE=1
AK=$HOME/ak
HERE=$AK/proto/ir_study/h100_anchor/native_baselines
DATA=$HOME/p3_data
OUT=$HERE/out
mkdir -p $DATA $OUT

run() {     # run LOG ENV_PY ARGS...: the header, then ARGS under the GPU lock (cwd $AK, PYTHONPATH $AK)
  local log=$1 py=$2; shift 2
  {
    echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)  host: $(hostname)"
    echo "python: $py ($($py -c 'import sys, torch; print(sys.version.split()[0], "torch", torch.__version__, "cuda", torch.version.cuda, "cudnn", torch.backends.cudnn.version(), "nccl", torch.cuda.nccl.version())'))"
    $py -c 'import importlib.metadata as m
for d in ("deepspeed", "transformers", "flash_attn_3", "torchtitan", "triton"):
    try: print(" ", d, m.version(d))
    except m.PackageNotFoundError: print(" ", d, "not installed")'
    echo "torchtitan commit: $(git -C $HOME/torchtitan log -1 --format='%H %cd' 2>/dev/null)"
    echo "sha256 of the code read:"
    (cd $AK && sha256sum proto/ir_study/h100_anchor/native_baselines/*.py proto/ir_study/common/cases.py \
      autokernel/runtime/harness.py autokernel/runtime/lib.py autokernel/workloads/registry.py \
      autokernel/workloads/llama_torch.py autokernel/workloads/deepseek_torch.py | sed 's/^/  /')
    echo "env: PYTHONHASHSEED=$PYTHONHASHSEED AK_MACHINE=$AK_MACHINE LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-unset} NCCL_*: $(env | grep '^NCCL_' | tr '\n' ' ')"
    echo "command: $*"
    echo "----"
  } > $log
  (cd $AK && PYTHONPATH=$AK flock $HOME/.gpu.lock "$@") >> $log 2>&1
  echo "exit: $?" >> $log
}

for step in "$@"; do
  case $step in
    export)
      for c in C4 C6; do for s in 1024 32768; do
        run $OUT/export_${c}_${s}.log $HOME/ak_env/bin/python timeout 3600 $HOME/ak_env/bin/python -m \
          proto.ir_study.h100_anchor.native_baselines.export $DATA/${c}_${s}.pt --case $c --seq $s
      done; done ;;
    ulysses)
      for c in C4 C6; do for s in 1024 32768; do for w in replicated fsdp; do for b in cudnn default; do
        run $OUT/ulysses_${c}_${s}_${w}_${b}.log $HOME/ds_env/bin/python timeout 2400 $HOME/ds_env/bin/torchrun \
          --nproc_per_node=8 $HERE/ulysses.py $OUT/ulysses.jsonl $DATA/${c}_${s}.pt --weights $w --backend $b
      done; done; done; done ;;
    titan)
      # flex: the construction check (FA3 not installed in titan_env); varlen at S=1024 records the FA3 requirement
      for c in C4 C6; do for s in 1024 32768; do for m in tp_sp async_tp; do for a in flex; do
        run $OUT/titan_${c}_${s}_${m}_${a}.log $HOME/titan_env/bin/python timeout 2400 $HOME/titan_env/bin/torchrun \
          --nproc_per_node=8 $HERE/titan.py $OUT/titan.jsonl $DATA/${c}_${s}.pt --mode $m --attn $a
      done; done; done; done
      for c in C4 C6; do for a in varlen_cudnn varlen_default; do
        run $OUT/titan_${c}_1024_tp_sp_${a}.log $HOME/titan_env/bin/python timeout 2400 $HOME/titan_env/bin/torchrun \
          --nproc_per_node=8 $HERE/titan.py $OUT/titan.jsonl $DATA/${c}_1024.pt --mode tp_sp --attn $a
      done; done ;;
    *) echo "unknown step $step"; exit 1 ;;
  esac
done
echo done > $OUT/DONE_$(echo "$@" | tr ' ' '_')
