#!/bin/bash
# Second GPU batch (PLAN_next §14, after the first box was reclaimed by AWS on 2026-11-20).  Run on a box set up with
# scripts/box_setup.sh, the repo rsynced to ~/ak, and the round-1/2 loop plans rsynced to ~/g5_plans/ (G5 step).
# Every step: own log in $OUT, a timeout, a result line in $OUT/summary.txt; the whole batch holds the box's GPU lock
# (tools/loop_remote.py takes the same lock, so loop measurements never overlap).
#   flock ~/.gpu.lock bash ~/ak/scripts/gpu_batch2.sh [step ...]      (default: all)
unset LD_LIBRARY_PATH
export PATH=$HOME/ak_env/bin:$HOME/.local/bin:$PATH AK_MACHINE=${AK_MACHINE:-h100x8} AK_CUTLASS=${AK_CUTLASS:-$HOME/cutlass/include} \
       PYTHONHASHSEED=0 PYTHONPATH=$HOME/ak
OUT=${OUT:-$HOME/gpu7}
mkdir -p $OUT
cd ~/ak
M=plans/h100x8/models_lib
T8="torchrun --master_port 29720 --nproc_per_node=8"
run() {                      # run <name> <timeout s> <cmd...>
  local name=$1 to=$2; shift 2
  echo "== $name $(date +%T)" >> $OUT/summary.txt
  timeout $to "$@" > $OUT/$name.log 2>&1
  local rc=$?
  echo "   rc $rc  $(grep -E 'PASS|FAIL|passed|failed|checked|status' $OUT/$name.log | tail -2 | tr '\n' ' ' | cut -c1-240)" >> $OUT/summary.txt
}
steps=${*:-mech drift timed ops g5}
for s in $steps; do
  case $s in
    # the shared serial-op working memory (serial_exec.Scratch) on the 19 mechanism fixtures: G5 + G3
    mech)  run mech 7200 python -m tests.gpu.test_mechanisms --soak 50 --out $OUT/mech.jsonl ;;
    # whole-model G5 with the bf16-drift gate (fp32 reference when it fits on rank 0 next to the plan)
    drift) for n in l8b_decode_model_B8_N8192 l8b_prefill_model_T8192; do
             run drift_$n 2400 $T8 -m autokernel.tools.run --plan $M/$n.json --out $OUT/models_drift.jsonl
           done ;;
    # graph-replay time of every whole-model plan (no single-GPU reference: check_ops covers correctness)
    timed) for n in l8b_decode_model_B8_N8192 l8b_prefill_model_T8192 dsv2lite_decode_abs_B32_N32768 \
                    dsv2lite_decode_asw_B32_N32768 l70b_decode_model_B128_N8192 l8b_train_model_T8192 \
                    qwen3moe_train_model_M16384_memcap; do
             run timed_$n 2400 $T8 -m autokernel.tools.run --ref none --plan $M/$n.json --out $OUT/models_timed.jsonl
           done ;;
    # op-by-op G5 (ops + transfers, per-op bf16-drift gate) of the plans too large for a single-GPU reference
    ops)   for n in l70b_decode_model_B128_N8192 qwen3moe_train_model_M16384_memcap l8b_train_model_T8192 \
                    dsv2lite_decode_asw_B32_N32768 dsv2lite_decode_abs_B32_N32768 l8b_decode_model_B8_N8192; do
             run ops_$n 3600 $T8 -m autokernel.tools.check_ops --plan $M/$n.json --out $OUT/ops.jsonl
           done ;;
    # G5 + G3 of the measurement loop's current plans
    g5)    for p in $HOME/g5_plans/*.json; do
             run g5_$(basename $p .json) 1800 $T8 -m autokernel.tools.run --soak 50 --plan $p --out $OUT/g5.jsonl
           done ;;
  esac
done
echo "BATCH2 DONE $(date +%T)" >> $OUT/summary.txt
