#!/bin/bash
# P4 (native-baseline audit), one GPU batch on the 8xH100 box, from ~/ak_p4 (the worktree rsynced without .git), launched
# by run_p4.sh under nohup flock ~/.gpu.lock; NVLS on (no NCCL_NVLS_ENABLE anywhere).  Every command's log starts with
# h100_anchor/run.sh's header.  Steps:
#   1 export      native_baselines/export.py, C4 / C6 x S 1024 / 32768 (seeded X0 + weights, the upstream rotary tables,
#                 the fp32 reference; now with cos / sin for execute.py --rotary) -> ~/p3_data
#   2 gates       TorchTitan varlen at S=1024 (FA3 in titan_env): TP+SP / AsyncTP x varlen_cudnn / varlen_default
#   3 ours        execute.py, one torchrun per FUSED plan (Search #1, ulysses|sp, tpsp|sp, static SPMD), --rotary the
#                 S=32768 export, timing protocol --replays 20 --trials 7 (CUDA graph, 3 warm)
#   4 natives     S=32768 gate + timing (gate.measure: the same protocol), twice: NCCL as execute.py sets it
#                 (configure_nccl: NCCL_GRAPH_REGISTER=0 NCCL_GRAPH_MIXING_SUPPORT=0; the environment of the tax) and
#                 NCCL defaults; TorchTitan TP+SP / AsyncTP x varlen_cudnn (C4; C6's is n/a) / varlen_default (FA3);
#                 DeepSpeed-Ulysses fsdp / replicated x cudnn / default
#   5 nsys        nsys profile -t cuda,nvtx --cuda-graph-trace=node of the three pairs per case (execute.py --profile;
#                 the natives' --action profile, NCCL as execute.py), sqlite export, nsys_split buckets
# usage (box): bash box_p4.sh   (env: AK_VERSION_FILE)
set -u
O=$HOME/p4_out
R=proto/ir_study/ir_c/results/search/fullayer
NB=proto/ir_study/h100_anchor/native_baselines
D=$HOME/p3_data
mkdir -p $O $D
date -u +LOCK_ACQUIRED_%FT%TZ >> $O/lock.txt
unset LD_LIBRARY_PATH
export PYTHONHASHSEED=0 AK_MACHINE=h100x8 PYTHONPATH=$PWD PYTHONDONTWRITEBYTECODE=1
EXEC_NCCL="NCCL_GRAPH_REGISTER=0 NCCL_GRAPH_MIXING_SUPPORT=0"
PLANS_C4="$R/p2_fused/plans/C4_2x4_search_1_fused.json $R/p2_fused/plans/C4_2x4_ulysses_sp_fused.json
          $R/p2_fused/plans/C4_2x4_tpsp_sp_fused.json $R/p2_fused/plans/C4_2x4_static_spmd_default_fused.json"
PLANS_C6="$R/p2_fused/plans/C6_2x4_search_1_fused.json $R/p4_native_audit/plans/C6_2x4_ulysses_sp_fused.json
          $R/p2_fused/plans/C6_2x4_tpsp_sp_fused.json $R/p2_fused/plans/C6_2x4_static_spmd_default_fused.json"

envrun() {  # envrun ENV LOG COMMAND...: h100_anchor/run.sh with ENV's python first on PATH, the exit code appended
  local e=$1 log=$2; shift 2
  PATH=$HOME/$e/bin:$PATH proto/ir_study/h100_anchor/run.sh $log "$@" > /dev/null
  echo "exit: $?" >> $log
}

natives() {  # natives TAG S [NCCL assignments...]: every native configuration of both cases at S
  local tag=$1 s=$2; shift 2
  for c in C4 C6; do
    for m in tp_sp async_tp; do
      attns="varlen_default"; [ $c = C4 ] && attns="varlen_cudnn varlen_default"
      for a in $attns; do
        envrun titan_env $O/${tag}_titan_${c}_${m}_${a}.log env "$@" timeout 2400 torchrun --nproc_per_node=8 \
          $NB/titan.py $O/${tag}.jsonl $D/${c}_$s.pt --mode $m --attn $a --action time
      done
    done
    for w in fsdp replicated; do for b in cudnn default; do
      envrun ds_env $O/${tag}_ulysses_${c}_${w}_${b}.log env "$@" timeout 2400 torchrun --nproc_per_node=8 \
        $NB/ulysses.py $O/${tag}.jsonl $D/${c}_$s.pt --weights $w --backend $b --action time
    done; done
  done
}

# 1 export
for c in C4 C6; do for s in 1024 32768; do
  envrun ak_env $O/export_${c}_$s.log timeout 3600 python -m proto.ir_study.h100_anchor.native_baselines.export \
    $D/${c}_$s.pt --case $c --seq $s
done; done
# 2 TorchTitan varlen gates at S=1024 (C6 varlen_cudnn: the n/a evidence)
for c in C4 C6; do for m in tp_sp async_tp; do for a in varlen_cudnn varlen_default; do
  envrun titan_env $O/gate1024_titan_${c}_${m}_${a}.log timeout 2400 torchrun --nproc_per_node=8 $NB/titan.py \
    $O/gate1024.jsonl $D/${c}_1024.pt --mode $m --attn $a
done; done; done
# 3 ours: execute.py fused plans at S=32768 with the export's rotary tables
for c in C4 C6; do
  plans=PLANS_$c
  for p in ${!plans}; do
    envrun ak_env $O/ours_$(basename $p .json).log timeout 5400 torchrun --nproc_per_node=8 \
      -m proto.ir_study.h100_anchor.execute $O/ours.jsonl $p --rotary $D/${c}_32768.pt
  done
done
# 4 natives at S=32768: NCCL as execute.py sets it, then NCCL defaults
natives time_execnccl 32768 $EXEC_NCCL
natives time_defaultnccl 32768
# 5 nsys: pairs (1) ulysses|sp vs DeepSpeed-Ulysses fsdp cudnn, (2) tpsp|sp vs TorchTitan TP+SP cudnn (C6: varlen
#   default, cuDNN varlen n/a), (3) Search #1 vs the fastest native configuration of the case (time_execnccl.jsonl)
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
fastest() {  # fastest CASE: "titan MODE ATTN" or "ulysses WEIGHTS BACKEND" of the case's fastest native (median ms)
  $HOME/ak_env/bin/python - "$1" $O/time_execnccl.jsonl <<'PY'
import json, sys
rows = [json.loads(x) for x in open(sys.argv[2]) if json.loads(x)["case"] == sys.argv[1]]
r = min((x for x in rows if "timing" in x), key=lambda x: x["timing"]["ms"])
print("titan", r["baseline"].split("_", 1)[1], r["attn"]) if r["baseline"].startswith("torchtitan") else \
    print("ulysses", r["weights"], r["backend"])
PY
}
for c in C4 C6; do
  for k in ulysses_sp tpsp_sp search_1; do
    p=$R/p2_fused/plans/${c}_2x4_${k}_fused.json
    [ -f $p ] || p=$R/p4_native_audit/plans/${c}_2x4_${k}_fused.json
    nsys_one ak_env ours_${c}_$k torchrun --nproc_per_node=8 -m proto.ir_study.h100_anchor.execute \
      $O/profile_runs.jsonl $p --profile --no-check --rotary $D/${c}_32768.pt
  done
  nsys_one ds_env ulysses_${c}_fsdp_cudnn torchrun --nproc_per_node=8 $NB/ulysses.py $O/profile_runs.jsonl \
    $D/${c}_32768.pt --weights fsdp --backend cudnn --action profile
  a=varlen_cudnn; [ $c = C6 ] && a=varlen_default
  nsys_one titan_env titan_${c}_tp_sp_$a torchrun --nproc_per_node=8 $NB/titan.py $O/profile_runs.jsonl \
    $D/${c}_32768.pt --mode tp_sp --attn $a --action profile
  set -- $(fastest $c); echo "fastest native $c: $*" >> $O/fastest.txt
  if [ $1 = titan ]; then
    [ -f $O/nsys_titan_${c}_$2_$3.sqlite ] || nsys_one titan_env titan_${c}_$2_$3 torchrun --nproc_per_node=8 \
      $NB/titan.py $O/profile_runs.jsonl $D/${c}_32768.pt --mode $2 --attn $3 --action profile
  else
    [ -f $O/nsys_ulysses_${c}_$2_$3.sqlite ] || nsys_one ds_env ulysses_${c}_$2_$3 torchrun --nproc_per_node=8 \
      $NB/ulysses.py $O/profile_runs.jsonl $D/${c}_32768.pt --weights $2 --backend $3 --action profile
  fi
done
date -u +BATCH_END_%FT%TZ >> $O/lock.txt
date -u +%FT%TZ > $O/DONE
