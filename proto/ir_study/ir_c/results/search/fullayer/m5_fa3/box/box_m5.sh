#!/bin/bash
# M5, ONE GPU batch on the 8xH100 box (same 8 GPUs, NVLS on: no NCCL_NVLS_ENABLE), from ~/ak_m5 (the worktree at HEAD
# 6bb7fc2: leaf table with the FA3 rows; ak_env holds TorchTitan's FA3 binary), launched by run_box.sh under nohup flock
# ~/.gpu.lock.  Every log with h100_anchor/run.sh's header.
#   1 ours     C4 / C6 2x4, per plan one torchrun of execute.py on its unfused and fused records (the numeric gate: the
#              same fp32 reference, fused error, fused - unfused), --rotary the S=32768 export, timing --replays 20
#              --trials 7 (CUDA graph, 3 warm, slowest rank): new #1 (m5 a_searched_1), the M3 #1 under the new table
#              (p4_native_audit/fa3/plans_new search_1: FA3 where cheaper), the new expert best (m5 c_expert_best),
#              static SPMD (m5 b_static_spmd_default); every record written by twostage/export_plans.records
#   2 natives  TorchTitan TP+SP / AsyncTP --attn varlen_default (FA3 on C6, cuDNN on C4) and DeepSpeed-Ulysses fsdp (1/N)
#              / replicated --backend default, S=32768, --action time, NCCL as execute.py sets it
#   3 nsys     C6 only: new #1 (execute.py --profile --no-check --rotary) vs TorchTitan AsyncTP varlen_default
#              (--action profile), nsys profile -t cuda,nvtx --cuda-graph-trace=node, sqlite export, then
#              h100_anchor/nsys_split.py buckets (the closed buckets of ead924e; unchanged to 6bb7fc2)
# usage (box): bash box_m5.sh OUT_DIR
set -u
O=$1; mkdir -p $O
R=proto/ir_study/ir_c/results/search/fullayer
NB=proto/ir_study/h100_anchor/native_baselines
D=$HOME/p3_data
date -u +LOCK_ACQUIRED_%FT%TZ >> $O/lock.txt
unset LD_LIBRARY_PATH
export PYTHONHASHSEED=0 AK_MACHINE=h100x8 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD
EXEC_NCCL="NCCL_GRAPH_REGISTER=0 NCCL_GRAPH_MIXING_SUPPORT=0"
{ sha256sum autokernel/data/tables/h100/leaf_measured.jsonl; wc -l autokernel/data/tables/h100/leaf_measured.jsonl
  $HOME/ak_env/bin/python -c 'import hashlib, os, flash_attn_interface as f; so = os.path.join(os.path.dirname(f.__file__), "flash_attn_3", "_C.abi3.so"); print("ak_env FA3", hashlib.sha256(open(so, "rb").read()).hexdigest())'
  $HOME/titan_env/bin/python -c 'import hashlib, os, flash_attn_interface as f; so = os.path.join(os.path.dirname(f.__file__), "flash_attn_3", "_C.abi3.so"); print("titan_env FA3", hashlib.sha256(open(so, "rb").read()).hexdigest())'
} > $O/tables.txt 2>&1
envrun() {  # envrun ENV LOG COMMAND...
  local e=$1 log=$2; shift 2
  PATH=$HOME/$e/bin:$PATH proto/ir_study/h100_anchor/run.sh $log "$@" > /dev/null; echo "exit: $?" >> $log
}
# 1 ours
for c in C4 C6; do
  M=$R/m5_fa3/${c}_2x4
  for pair in "new_1 $M/${c}_2x4_a_searched_1" "m3_1_fa3 $R/p4_native_audit/fa3/plans_new/${c}_2x4_search_1" \
              "new_expert_best $M/${c}_2x4_c_expert_best" "static_spmd $M/${c}_2x4_b_static_spmd_default"; do
    set -- $pair
    envrun ak_env $O/ours_${c}_$1.log timeout 5400 torchrun --nproc_per_node=8 -m proto.ir_study.h100_anchor.execute \
      $O/ours.jsonl $2_unfused.json $2_fused.json --rotary $D/${c}_32768.pt
  done
done
# 2 natives
for c in C4 C6; do
  for m in tp_sp async_tp; do
    envrun titan_env $O/titan_${c}_${m}.log env $EXEC_NCCL timeout 2400 torchrun --nproc_per_node=8 \
      $NB/titan.py $O/natives.jsonl $D/${c}_32768.pt --mode $m --attn varlen_default --action time
  done
  for w in fsdp replicated; do
    envrun ds_env $O/ulysses_${c}_${w}.log env $EXEC_NCCL timeout 2400 torchrun --nproc_per_node=8 \
      $NB/ulysses.py $O/natives.jsonl $D/${c}_32768.pt --weights $w --backend default --action time
  done
done
# 3 nsys (C6): new #1 vs TorchTitan AsyncTP
nsys_one() {  # nsys_one ENV NAME COMMAND...
  local e=$1 n=$2; shift 2
  local cudnn=$($HOME/$e/bin/python -c 'import nvidia.cudnn, os; print(os.path.join(list(nvidia.cudnn.__path__)[0], "lib"))')
  PATH=$HOME/$e/bin:$PATH LD_LIBRARY_PATH=$cudnn proto/ir_study/h100_anchor/run.sh $O/nsys_$n.log env $EXEC_NCCL \
    timeout 3600 nsys profile -t cuda,nvtx --cuda-graph-trace=node --capture-range=cudaProfilerApi \
    --capture-range-end=stop -o $O/nsys_$n "$@" > /dev/null
  echo "exit: $?" >> $O/nsys_$n.log
  nsys export --type sqlite -o $O/nsys_$n.sqlite $O/nsys_$n.nsys-rep >> $O/nsys_$n.log 2>&1
  $HOME/ak_env/bin/python -m proto.ir_study.h100_anchor.nsys_split buckets $O/nsys_$n.sqlite $O/buckets_$n.json \
    > $O/buckets_$n.txt 2>&1
  echo "exit: $?" >> $O/buckets_$n.txt
}
nsys_one ak_env ours_C6_new_1 torchrun --nproc_per_node=8 -m proto.ir_study.h100_anchor.execute \
  $O/profile_runs.jsonl $R/m5_fa3/C6_2x4/C6_2x4_a_searched_1_fused.json --profile --no-check --rotary $D/C6_32768.pt
nsys_one titan_env titan_C6_async_tp torchrun --nproc_per_node=8 $NB/titan.py $O/profile_runs.jsonl \
  $D/C6_32768.pt --mode async_tp --attn varlen_default --action profile
sha256sum proto/ir_study/h100_anchor/nsys_split.py >> $O/tables.txt
date -u +BATCH_END_%FT%TZ >> $O/lock.txt
date -u +%FT%TZ > $O/DONE
