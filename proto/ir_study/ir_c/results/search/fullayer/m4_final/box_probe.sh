#!/bin/bash
# box (from ~/ak_m4, under nohup flock ~/.gpu.lock): nccl_probe.py with the default NCCL environment, then with
# NCCL_NVLS_ENABLE=0; logs with run.sh's header into ~/m4_out/nccl_probe
O=$HOME/m4_out/nccl_probe
mkdir -p $O
date -u +LOCK_ACQUIRED_%FT%TZ >> $O/lock.txt
unset LD_LIBRARY_PATH
export PATH=$HOME/ak_env/bin:$PATH PYTHONHASHSEED=0 AK_MACHINE=h100x8 AK_VERSION_FILE=proto/ir_study/ir_c/results/search/fullayer/m4_final/box/version.txt
PYTHONPATH=$PWD proto/ir_study/h100_anchor/run.sh $O/default.log timeout 600 torchrun --nproc_per_node=8 \
  proto/ir_study/ir_c/results/search/fullayer/m4_final/nccl_probe.py
echo "exit: $?" >> $O/default.log
NCCL_NVLS_ENABLE=0 PYTHONPATH=$PWD proto/ir_study/h100_anchor/run.sh $O/nvls_off.log timeout 600 torchrun --nproc_per_node=8 \
  proto/ir_study/ir_c/results/search/fullayer/m4_final/nccl_probe.py
echo "exit: $?" >> $O/nvls_off.log
date -u +BATCH_END_%FT%TZ >> $O/lock.txt
date -u +%FT%TZ > $O/DONE
