#!/bin/bash
# P4 follow-up, one GPU batch on the 8xH100 box, from ~/ak_p4f (the worktree rsynced without .git), launched by
# run_followup.sh under nohup flock ~/.gpu.lock; NVLS on (no NCCL_NVLS_ENABLE anywhere).  Every command's log starts
# with h100_anchor/run.sh's header.  Steps:
#   0 records     ak_env's flash_attn_3 (version, sha256 of its extension) and the S=32768 exports' sha256; nvidia-smi -q
#                 -d CLOCK,PERFORMANCE,POWER (again at the end)
#   1 C4 timing   ours (execute.py, one torchrun per FUSED plan, --rotary the export): tpsp|tpsp, tpsp|sp, ulysses|sp,
#                 ulysses|sp with weights where read (replicated), Search #1; natives (gate.measure, NCCL as execute.py
#                 sets it): TorchTitan TP+SP / AsyncTP x varlen_cudnn / varlen_default, DeepSpeed-Ulysses fsdp /
#                 replicated x cudnn
#   2 C6 timing   the same (TorchTitan varlen_default only: cuDNN varlen n/a), with nvidia-smi sampling every 100 ms
#                 and a start / end mark per run
#   3 micro       follow-up D / F library calls (micro.py) on GPU 0
#   4 nsys        tpsp|tpsp vs TorchTitan TP+SP (C4 cudnn, C6 default) and ulysses|sp replicated vs DeepSpeed-Ulysses
#                 replicated cudnn, both cases; sqlite export; h100_anchor/nsys_split buckets
# usage (box): bash box_followup.sh   (env: AK_VERSION_FILE)
set -u
O=$HOME/p4f_out
R=proto/ir_study/ir_c/results/search/fullayer
FU=$R/p4_native_audit/followup
NB=proto/ir_study/h100_anchor/native_baselines
D=$HOME/p3_data
mkdir -p $O
date -u +LOCK_ACQUIRED_%FT%TZ >> $O/lock.txt
unset LD_LIBRARY_PATH
export PYTHONHASHSEED=0 AK_MACHINE=h100x8 PYTHONPATH=$PWD PYTHONDONTWRITEBYTECODE=1
EXEC_NCCL="NCCL_GRAPH_REGISTER=0 NCCL_GRAPH_MIXING_SUPPORT=0"
SP=$HOME/ak_env/lib/python3.12/site-packages

records() {  # records TAG: ak_env's FA3 and the clocks
  { echo "== $1 $(date -u +%FT%TZ)"
    $HOME/ak_env/bin/python -c 'import importlib.metadata as m; print("ak_env flash_attn_3", m.version("flash_attn_3"))'
    sha256sum $SP/flash_attn_3/_C.abi3.so $SP/flash_attn_interface.py
    sha256sum $D/C4_32768.pt $D/C6_32768.pt
  } >> $O/records.txt 2>&1
  nvidia-smi -q -d CLOCK,PERFORMANCE,POWER > $O/nvidia_smi_q_$1.txt 2>&1
}
plan() {  # plan CASE NAME: the fused plan file
  for d in $R/p2_fused/plans $R/p4_native_audit/plans $FU/plans; do
    [ -f $d/$1_2x4_$2_fused.json ] && { echo $d/$1_2x4_$2_fused.json; return; }
  done
}
envrun() {  # envrun ENV LOG COMMAND...: h100_anchor/run.sh with ENV's python first on PATH, marks, the exit code appended
  local e=$1 log=$2; shift 2
  echo "$(date +%s.%N) start $(basename $log .log)" >> $O/marks.txt
  PATH=$HOME/$e/bin:$PATH proto/ir_study/h100_anchor/run.sh $log "$@" > /dev/null
  echo "exit: $?" >> $log
  echo "$(date +%s.%N) end $(basename $log .log)" >> $O/marks.txt
}
timing() {  # timing CASE: ours, then the natives
  local c=$1
  for k in tpsp_tpsp tpsp_sp ulysses_sp ulysses_sp_replicated search_1; do
    envrun ak_env $O/ours_${c}_$k.log timeout 5400 torchrun --nproc_per_node=8 -m proto.ir_study.h100_anchor.execute \
      $O/ours.jsonl $(plan $c $k) --rotary $D/${c}_32768.pt
  done
  attns="varlen_default"; [ $c = C4 ] && attns="varlen_cudnn varlen_default"
  for m in tp_sp async_tp; do for a in $attns; do
    envrun titan_env $O/titan_${c}_${m}_$a.log env $EXEC_NCCL timeout 2400 torchrun --nproc_per_node=8 $NB/titan.py \
      $O/natives.jsonl $D/${c}_32768.pt --mode $m --attn $a --action time
  done; done
  for w in fsdp replicated; do
    envrun ds_env $O/ulysses_${c}_${w}_cudnn.log env $EXEC_NCCL timeout 2400 torchrun --nproc_per_node=8 $NB/ulysses.py \
      $O/natives.jsonl $D/${c}_32768.pt --weights $w --backend cudnn --action time
  done
}
nsys_one() {  # nsys_one ENV NAME COMMAND...: profile, sqlite export, four-bucket split
  local e=$1 n=$2; shift 2
  local cudnn=$($HOME/$e/bin/python -c 'import nvidia.cudnn, os; print(os.path.join(list(nvidia.cudnn.__path__)[0], "lib"))')
  PATH=$HOME/$e/bin:$PATH LD_LIBRARY_PATH=$cudnn proto/ir_study/h100_anchor/run.sh $O/nsys_$n.log env $EXEC_NCCL \
    timeout 3600 nsys profile -t cuda,nvtx --cuda-graph-trace=node --capture-range=cudaProfilerApi \
    --capture-range-end=stop -o $O/nsys_$n "$@" > /dev/null
  echo "exit: $?" >> $O/nsys_$n.log
  nsys export --type sqlite -o $O/nsys_$n.sqlite $O/nsys_$n.nsys-rep >> $O/nsys_$n.log 2>&1
  $HOME/ak_env/bin/python -m proto.ir_study.h100_anchor.nsys_split buckets $O/nsys_$n.sqlite $O/buckets_$n.json \
    > $O/buckets_$n.txt 2>&1
}

records start
timing C4
nvidia-smi --query-gpu=timestamp,index,clocks.sm,clocks.mem,power.draw,temperature.gpu,clocks_event_reasons.active \
  --format=csv -lms 100 > $O/clocks_C6.csv 2>&1 &
SMI=$!
timing C6
kill $SMI
envrun ak_env $O/micro.log env CUDA_VISIBLE_DEVICES=0 timeout 1800 python $FU/micro.py $O/micro.json \
  $(plan C6 ulysses_sp)
for c in C4 C6; do
  nsys_one ak_env ours_${c}_tpsp_tpsp torchrun --nproc_per_node=8 -m proto.ir_study.h100_anchor.execute \
    $O/profile_runs.jsonl $(plan $c tpsp_tpsp) --profile --no-check --rotary $D/${c}_32768.pt
  a=varlen_cudnn; [ $c = C6 ] && a=varlen_default
  nsys_one titan_env titan_${c}_tp_sp_$a torchrun --nproc_per_node=8 $NB/titan.py $O/profile_runs.jsonl \
    $D/${c}_32768.pt --mode tp_sp --attn $a --action profile
  nsys_one ak_env ours_${c}_ulysses_sp_replicated torchrun --nproc_per_node=8 -m proto.ir_study.h100_anchor.execute \
    $O/profile_runs.jsonl $(plan $c ulysses_sp_replicated) --profile --no-check --rotary $D/${c}_32768.pt
  nsys_one ds_env ulysses_${c}_replicated_cudnn torchrun --nproc_per_node=8 $NB/ulysses.py $O/profile_runs.jsonl \
    $D/${c}_32768.pt --weights replicated --backend cudnn --action profile
done
records end
date -u +BATCH_END_%FT%TZ >> $O/lock.txt
date -u +%FT%TZ > $O/DONE
