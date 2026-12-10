#!/bin/bash
# One P1 / P2 GPU batch on the 8xH100 box, from ~/ak_p2 (the worktree rsynced without .git), launched by run_p2.sh under
# nohup flock ~/.gpu.lock; NCCL defaults (NVLS on: no NCCL_NVLS_ENABLE); logs with h100_anchor/run.sh's header.
# usage (box): bash box_p2.sh BATCH MODE ITEM ...
#   MODE pair     ITEM = UNFUSED.json,FUSED.json: one torchrun of h100_anchor/execute.py on both plans (one arena, the
#                 unfused first; the fused row also has the fused - unfused output difference), default timing protocol
#                 (--replays 20 --trials 7), correctness against the single-GPU fp32 reference
#   MODE codelog  ITEM = UNFUSED.json,FUSED.json: as pair, with TORCH_LOGS=output_code and every rank's stdout / stderr
#                 in its own file (torchrun --log-dir ranks_<name> --redirects 3 --tee 1): Inductor's generated code
#   MODE nsys     ITEM = PLAN.json: execute.py --profile --no-check under nsys profile -t cuda,nvtx
#                 --cuda-graph-trace=node (capture range: 2 eager iterations with an NVTX range per S1 node, then 5
#                 graph replays), sqlite export; LD_LIBRARY_PATH = the env's nvidia/cudnn/lib under nsys only
#                 (h100_anchor/NOTES.md, Environment)
set -u
BATCH=$1; MODE=$2; shift 2
O=$HOME/p2_out/$BATCH
R=proto/ir_study/ir_c/results/search/fullayer/p2_fused
mkdir -p $O
date -u +LOCK_ACQUIRED_%FT%TZ >> $O/lock.txt
unset LD_LIBRARY_PATH
export PATH=$HOME/ak_env/bin:$PATH PYTHONHASHSEED=0 AK_MACHINE=h100x8 AK_VERSION_FILE=${AK_VERSION_FILE:-$R/box/version.txt}
python -c 'import torch, triton, transformers; print("torch", torch.__version__, "cuda", torch.version.cuda, "triton", triton.__version__, "transformers", transformers.__version__, "nccl", torch.cuda.nccl.version())' > $O/versions.txt 2>&1
nvidia-smi >> $O/versions.txt 2>&1
for item in "$@"; do
  if [ $MODE = nsys ]; then
    n=$(basename $item .json)
    CUDNN=$(python -c 'import nvidia.cudnn, os; print(os.path.join(list(nvidia.cudnn.__path__)[0], "lib"))')
    LD_LIBRARY_PATH=$CUDNN proto/ir_study/h100_anchor/run.sh $O/$n.nsys.log timeout 3600 nsys profile -t cuda,nvtx \
      --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop -o $O/$n torchrun \
      --nproc_per_node=8 -m proto.ir_study.h100_anchor.execute $O/profile_runs.jsonl $item --profile --no-check
    echo "exit: $?" >> $O/$n.nsys.log
    nsys export --type sqlite -o $O/$n.sqlite $O/$n.nsys-rep >> $O/$n.nsys.log 2>&1
    continue
  fi
  u=${item%,*}; f=${item#*,}
  n=$(basename $f _fused.json)
  if [ $MODE = codelog ]; then
    proto/ir_study/h100_anchor/run.sh $O/$n.log timeout 5400 env TORCH_LOGS=output_code torchrun \
      --log-dir $O/ranks_$n --redirects 3 --tee 1 --nproc_per_node=8 -m proto.ir_study.h100_anchor.execute \
      $O/timing.jsonl $u $f
  else
    proto/ir_study/h100_anchor/run.sh $O/$n.log timeout 5400 torchrun --nproc_per_node=8 \
      -m proto.ir_study.h100_anchor.execute $O/timing.jsonl $u $f
  fi
  echo "exit: $?" >> $O/$n.log
  nvidia-smi --query-gpu=index,memory.used --format=csv,noheader >> $O/$n.log
done
date -u +BATCH_END_%FT%TZ >> $O/lock.txt
date -u +%FT%TZ > $O/DONE
