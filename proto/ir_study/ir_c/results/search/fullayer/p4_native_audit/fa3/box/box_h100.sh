#!/bin/bash
# FA3 step 5, ONE GPU batch on the 8xH100 box (same 8 GPUs, NVLS on: no NCCL_NVLS_ENABLE anywhere), from ~/ak_fa3 (the
# worktree rsynced by run_fa3.sh, under nohup flock ~/.gpu.lock).  Two copies of the same code, differing only in the
# leaf table autokernel/data/tables/h100/leaf_measured.jsonl (each log's run.sh header has its sha256):
#   ~/ak_fa3_cudnn  the repository's table (no FA3 rows): every attention block at the dispatch default, cuDNN
#   ~/ak_fa3        + the staged FA3 rows (rows/fa3_rows.jsonl): S1's / the executor's attention implementation is
#                   the cheaper of cuDNN and FA3 per block (cost.Blocks.attention_impl)
# Steps (every log with h100_anchor/run.sh's header; ak_env holds TorchTitan's FA3 binary, install_fa3.sh):
#   1 ours     per plan (C4 / C6 2x4: Search #1, tpsp|sp, tpsp|tpsp, ulysses|sp, cm_asynctp, static SPMD) two torchruns,
#              each execute.py on the plan's unfused and fused records (one process: the fused row has the fused -
#              unfused output difference), --rotary the S=32768 export (as P4), timing --replays 20 --trials 7 (CUDA
#              graph, 3 warm, slowest rank); first the cuDNN arm (plans_old/, ~/ak_fa3_cudnn), then the FA3 arm
#              (plans_new/, ~/ak_fa3)
#   2 natives  TorchTitan TP+SP / AsyncTP --attn varlen_default (its default: FA3 on C6, cuDNN on C4 -- P4) and
#              DeepSpeed-Ulysses fsdp (1/N) / replicated --backend default, S=32768, --action time, NCCL as execute.py
#              sets it (NCCL_GRAPH_REGISTER=0 NCCL_GRAPH_MIXING_SUPPORT=0, P4's tax setting)
#   3 nsys     C6 Search #1, FA3 arm (execute.py --profile --no-check --rotary) and TorchTitan AsyncTP varlen_default
#              (--action profile), nsys profile -t cuda,nvtx --cuda-graph-trace=node, sqlite export, attn_kernels.py
# usage (box): bash box_h100.sh OUT_DIR [smoke]   (smoke: step 1's FA3 arm on C4 / C6 Search #1 only -- a development
#              check before the batch, not part of it)
set -u
O=$1; SMOKE=${2:-}; mkdir -p $O
R=proto/ir_study/ir_c/results/search/fullayer/p4_native_audit/fa3
NB=proto/ir_study/h100_anchor/native_baselines
D=$HOME/p3_data
NEW=$HOME/ak_fa3; OLD=$HOME/ak_fa3_cudnn
T=autokernel/data/tables/h100/leaf_measured.jsonl
date -u +LOCK_ACQUIRED_%FT%TZ >> $O/lock.txt
unset LD_LIBRARY_PATH
export PYTHONHASHSEED=0 AK_MACHINE=h100x8 PYTHONDONTWRITEBYTECODE=1
EXEC_NCCL="NCCL_GRAPH_REGISTER=0 NCCL_GRAPH_MIXING_SUPPORT=0"
cd $NEW
rsync -a --delete $NEW/ $OLD/
cat $R/rows/fa3_rows.jsonl >> $NEW/$T
{ sha256sum $OLD/$T $NEW/$T; wc -l $OLD/$T $NEW/$T
  echo "rows keyed |impl:fa3: old $(grep -c '|impl:fa3"' $OLD/$T) new $(grep -c '|impl:fa3"' $NEW/$T)"
  $HOME/ak_env/bin/python -c 'import flash_attn_config as c, hashlib, os, flash_attn_interface as f; so = os.path.join(os.path.dirname(f.__file__), "flash_attn_3", "_C.abi3.so"); print("ak_env FA3", hashlib.sha256(open(so, "rb").read()).hexdigest(), c.CONFIG["build_flags"])'
  $HOME/titan_env/bin/python -c 'import hashlib, os, flash_attn_interface as f; so = os.path.join(os.path.dirname(f.__file__), "flash_attn_3", "_C.abi3.so"); print("titan_env FA3", hashlib.sha256(open(so, "rb").read()).hexdigest())'
} > $O/tables.txt 2>&1

envrun() {  # envrun DIR ENV LOG COMMAND...: h100_anchor/run.sh from DIR with ENV's python first on PATH, exit appended
  local dir=$1 e=$2 log=$3; shift 3
  (cd $dir && PATH=$HOME/$e/bin:$PATH PYTHONPATH=$dir proto/ir_study/h100_anchor/run.sh $log "$@" > /dev/null; echo "exit: $?" >> $log)
}
# 1 ours
KS="search_1 tpsp_sp tpsp_tpsp ulysses_sp cm_asynctp static_spmd_default"; [ -n "$SMOKE" ] && KS=search_1
for c in C4 C6; do for k in $KS; do
  n=${c}_2x4_$k
  [ -n "$SMOKE" ] || envrun $OLD ak_env $O/cudnn_$n.log timeout 5400 torchrun --nproc_per_node=8 \
    -m proto.ir_study.h100_anchor.execute $O/cudnn.jsonl $R/plans_old/${n}_unfused.json $R/plans_old/${n}_fused.json \
    --rotary $D/${c}_32768.pt
  envrun $NEW ak_env $O/fa3_$n.log timeout 5400 torchrun --nproc_per_node=8 -m proto.ir_study.h100_anchor.execute \
    $O/fa3.jsonl $R/plans_new/${n}_unfused.json $R/plans_new/${n}_fused.json --rotary $D/${c}_32768.pt
done; done
if [ -n "$SMOKE" ]; then date -u +BATCH_END_%FT%TZ >> $O/lock.txt; date -u +%FT%TZ > $O/DONE; exit 0; fi
# 2 natives
for c in C4 C6; do
  for m in tp_sp async_tp; do
    envrun $NEW titan_env $O/titan_${c}_${m}.log env $EXEC_NCCL timeout 2400 torchrun --nproc_per_node=8 \
      $NB/titan.py $O/natives.jsonl $D/${c}_32768.pt --mode $m --attn varlen_default --action time
  done
  for w in fsdp replicated; do
    envrun $NEW ds_env $O/ulysses_${c}_${w}.log env $EXEC_NCCL timeout 2400 torchrun --nproc_per_node=8 \
      $NB/ulysses.py $O/natives.jsonl $D/${c}_32768.pt --weights $w --backend default --action time
  done
done
# 3 nsys: C6 Search #1 (FA3 arm) vs TorchTitan AsyncTP varlen_default
nsys_one() {  # nsys_one ENV NAME COMMAND...
  local e=$1 n=$2; shift 2
  local cudnn=$($HOME/$e/bin/python -c 'import nvidia.cudnn, os; print(os.path.join(list(nvidia.cudnn.__path__)[0], "lib"))')
  (cd $NEW && PATH=$HOME/$e/bin:$PATH PYTHONPATH=$NEW LD_LIBRARY_PATH=$cudnn proto/ir_study/h100_anchor/run.sh \
    $O/nsys_$n.log env $EXEC_NCCL timeout 3600 nsys profile -t cuda,nvtx --cuda-graph-trace=node \
    --capture-range=cudaProfilerApi --capture-range-end=stop -o $O/nsys_$n "$@" > /dev/null; echo "exit: $?" >> $O/nsys_$n.log)
  nsys export --type sqlite -o $O/nsys_$n.sqlite $O/nsys_$n.nsys-rep >> $O/nsys_$n.log 2>&1
  (cd $NEW && PYTHONPATH=$NEW $HOME/ak_env/bin/python $R/attn_kernels.py $O/nsys_$n.sqlite $O/attn_$n.json > $O/attn_$n.txt 2>&1)
}
nsys_one ak_env ours_C6_search_1_fa3 torchrun --nproc_per_node=8 -m proto.ir_study.h100_anchor.execute \
  $O/profile_runs.jsonl $R/plans_new/C6_2x4_search_1_fused.json --profile --no-check --rotary $D/C6_32768.pt
nsys_one titan_env titan_C6_async_tp torchrun --nproc_per_node=8 $NB/titan.py $O/profile_runs.jsonl \
  $D/C6_32768.pt --mode async_tp --attn varlen_default --action profile
date -u +BATCH_END_%FT%TZ >> $O/lock.txt
date -u +%FT%TZ > $O/DONE
