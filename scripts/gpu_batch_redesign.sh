#!/bin/bash
# PLAN_redesign GPU batch on the 8xH100 box (run from ~/ak by box_run.sh; $OUT = this batch's result directory).
# Every executor / transfer / binding GPU test of tests/gpu, one at a time, each with a timeout; one STATUS line each.
T=${T:-2400}
PY=$HOME/ak_env/bin/python
TR=$HOME/ak_env/bin/torchrun
run() {
  local name=$1; shift
  echo "== $name: $*"
  timeout $T "$@" > $OUT/$name.log 2>&1
  echo "STATUS $name rc=$?"
  tail -5 $OUT/$name.log
}
run test_engine            env CUDA_VISIBLE_DEVICES=0 $PY -m tests.gpu.test_engine
run test_program_gpu       env CUDA_VISIBLE_DEVICES=0 $PY -m tests.gpu.test_program_gpu --soak 200
run test_bindings          $TR --nproc_per_node=8 -m tests.gpu.test_bindings --soak 50
run test_lower_transfers   $TR --nproc_per_node=8 -m tests.gpu.test_lower_transfers
run test_xfer_nd           $TR --nproc_per_node=8 -m tests.gpu.test_xfer_nd
run test_xfer_lse          $TR --nproc_per_node=8 -m tests.gpu.test_xfer_lse
run test_push_outputs      $TR --nproc_per_node=8 -m tests.gpu.test_push_outputs
run test_program_comm      $TR --nproc_per_node=8 -m tests.gpu.test_program_comm --soak 100
run test_ring_inkernel     $TR --nproc_per_node=8 -m tests.gpu.test_ring_inkernel --soak 100
run test_serial_nd         $TR --nproc_per_node=8 -m tests.gpu.test_serial_nd
echo BATCH_DONE
