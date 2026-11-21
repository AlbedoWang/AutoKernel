#!/bin/bash
# Best-existing-kernels baseline sweep for the Llama-3 whole-model decode / prefill plans (EVAL_SPEC §6 tier 3;
# autokernel/baselines/llama_tp.py): plans x all-reduce implementations, one process each; the baseline number is the
# best OK row per workload.  The first configuration of each (model, mode) also checks against plain torch kernels.
#   flock ~/.gpu.lock bash ~/ak/scripts/llama_tp_sweep.sh [out.jsonl]
unset LD_LIBRARY_PATH
export PATH=$HOME/ak_env/bin:$PATH PYTHONPATH=$HOME/ak PYTHONHASHSEED=0
OUT=${1:-$HOME/gpu7/bl_llama_tp.jsonl}
LOG=${OUT%.jsonl}.log
cd ~/ak
run() {   # run <args...>
  echo "== $* $(date +%T)" >> $LOG
  timeout 1800 torchrun --master_port 29740 --nproc_per_node=8 -m autokernel.baselines.llama_tp "$@" --out $OUT >> $LOG 2>&1
  echo "rc $?" >> $LOG
}
for m in "8b 8" "70b 128"; do
  set -- $m
  first=--check
  for plan in tp tp_kvseq; do
    for ar in nccl oneshot twoshot multimem; do
      run --model $1 --mode decode --batch $2 --ctx 8192 --plan $plan --ar $ar $first
      first=
    done
  done
done
first=--check
for ar in nccl oneshot twoshot multimem; do
  run --model 8b --mode prefill --batch 8 --seq 1024 --plan tp --ar $ar $first
  first=
done
echo "LLAMA_TP_SWEEP DONE $(date +%T)" >> $LOG
