#!/bin/bash
# First GPU batch (PLAN_next §14): the GPU tests, the library-leaf G1, the multicast mover tables, the mechanism fixtures
# (G5 + G3, step programs again under AK_STEP_EXEC=1).  Every step: own log in ~/gpu1/, a timeout, a result line in
# ~/gpu1/summary.txt.  Run from anywhere: bash ~/ak/scripts/gpu_batch1.sh [step ...]  (default: all)
unset LD_LIBRARY_PATH
export PATH=$HOME/ak_env/bin:$HOME/.local/bin:$PATH AK_MACHINE=${AK_MACHINE:-h100x8} AK_CUTLASS=${AK_CUTLASS:-$HOME/cutlass/include} \
       PYTHONHASHSEED=0 TORCHRUN=$HOME/ak_env/bin/torchrun
OUT=${OUT:-$HOME/gpu1}
mkdir -p $OUT
cd ~/ak
run() {                      # run <name> <timeout s> <cmd...>
  local name=$1 to=$2; shift 2
  echo "== $name $(date +%T)" >> $OUT/summary.txt
  timeout $to "$@" > $OUT/$name.log 2>&1
  local rc=$?
  echo "   rc $rc  $(grep -E 'PASS|FAIL|passed|failed|bad|ok ' $OUT/$name.log | tail -2 | tr '\n' ' ' | cut -c1-200)" >> $OUT/summary.txt
}
T8="$TORCHRUN --nproc_per_node=8"
steps=${*:-leaves engine program_gpu xfer_nd xfer_lse serial_nd serial_nd_bf16 program_comm ring_inkernel bindings movers mechanisms}
for s in $steps; do
  case $s in
    leaves)          run leaves 1800 python -m tests.gpu.test_attention_leaves ;;
    engine)          run engine 1800 python -m tests.gpu.test_engine ;;
    program_gpu)     run program_gpu 2400 python -m tests.gpu.test_program_gpu --soak 200 ;;
    xfer_nd)         run xfer_nd 1800 $T8 -m tests.gpu.test_xfer_nd ;;
    xfer_lse)        run xfer_lse 1800 $T8 -m tests.gpu.test_xfer_lse ;;
    serial_nd)       run serial_nd 3600 $T8 -m tests.gpu.test_serial_nd ;;
    serial_nd_bf16)  run serial_nd_bf16 3600 $T8 -m tests.gpu.test_serial_nd --bf16 ;;
    program_comm)    run program_comm 2400 $T8 -m tests.gpu.test_program_comm --soak 100 ;;
    ring_inkernel)   run ring_inkernel 2400 $T8 -m tests.gpu.test_ring_inkernel --soak 100 ;;
    bindings)        run bindings 2400 $T8 -m tests.gpu.test_bindings --soak 50 ;;
    movers)          run movers 1800 $T8 -m autokernel.tools.profile_movers --mover mc --write ;;
    mechanisms)      run mechanisms 14400 python -m tests.gpu.test_mechanisms --soak 200 --out $OUT/mech.jsonl ;;
  esac
done
echo "BATCH1 DONE $(date +%T)" >> $OUT/summary.txt
