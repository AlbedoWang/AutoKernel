#!/bin/bash
# PLAN_redesign GPU batch 2 (box_run.sh; $OUT): reruns after the compile / test fixes, and MLA G5 on solved arms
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
run test_engine      env CUDA_VISIBLE_DEVICES=0 $PY -m tests.gpu.test_engine
run test_serial_nd   $TR --nproc_per_node=8 -m tests.gpu.test_serial_nd
mkdir -p $OUT/mla && cp $HOME/redesign/mla_g5/*.json $OUT/mla/
run mla_g5           $TR --nproc_per_node=8 -m tests.gpu.test_mla_extraction --out $OUT/mla
echo BATCH_DONE
