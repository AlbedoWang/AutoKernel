#!/bin/bash
# P4 smoke test (scratch): the new code paths once each, small: export C4 S=1024 (with cos/sin), execute.py --rotary on
# the C4 search_1 fused plan at S=32768 needs the 32768 export -> use the existing one? no: re-export C4 32768 too;
# titan C4 S=1024 varlen_cudnn --action time; nsys of titan C4 1024 profile + buckets; nsys of execute C4 search_1.
set -u
cd ~/ak_p4
unset LD_LIBRARY_PATH
export PYTHONHASHSEED=0 AK_MACHINE=h100x8 PYTHONPATH=$PWD PYTHONDONTWRITEBYTECODE=1
O=$HOME/p4_smoke; mkdir -p $O; D=$HOME/p3_data
NB=proto/ir_study/h100_anchor/native_baselines
R=proto/ir_study/ir_c/results/search/fullayer
for s in 1024 32768; do PATH=$HOME/ak_env/bin:$PATH timeout 1800 python -m proto.ir_study.h100_anchor.native_baselines.export $D/C4_$s.pt --case C4 --seq $s > $O/export_C4_$s.log 2>&1; echo "export $s exit $?"; done
PATH=$HOME/titan_env/bin:$PATH timeout 1800 env NCCL_GRAPH_REGISTER=0 NCCL_GRAPH_MIXING_SUPPORT=0 torchrun --nproc_per_node=8 $NB/titan.py $O/t.jsonl $D/C4_1024.pt --mode async_tp --attn varlen_cudnn --action time > $O/titan_time.log 2>&1; echo "titan time exit $?"
PATH=$HOME/ak_env/bin:$PATH timeout 3600 torchrun --nproc_per_node=8 -m proto.ir_study.h100_anchor.execute $O/ours.jsonl $R/p2_fused/plans/C4_2x4_search_1_fused.json --rotary $D/C4_32768.pt > $O/ours.log 2>&1; echo "ours exit $?"
CUDNN=$($HOME/titan_env/bin/python -c 'import nvidia.cudnn, os; print(os.path.join(list(nvidia.cudnn.__path__)[0], "lib"))')
PATH=$HOME/titan_env/bin:$PATH LD_LIBRARY_PATH=$CUDNN timeout 1800 env NCCL_GRAPH_REGISTER=0 NCCL_GRAPH_MIXING_SUPPORT=0 nsys profile -t cuda,nvtx --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop -o $O/nsys_titan --force-overwrite true torchrun --nproc_per_node=8 $NB/titan.py $O/p.jsonl $D/C4_1024.pt --mode async_tp --attn varlen_cudnn --action profile > $O/nsys_titan.log 2>&1; echo "nsys titan exit $?"
nsys export --type sqlite -o $O/nsys_titan.sqlite --force-overwrite true $O/nsys_titan.nsys-rep >> $O/nsys_titan.log 2>&1
$HOME/ak_env/bin/python -m proto.ir_study.h100_anchor.nsys_split buckets $O/nsys_titan.sqlite $O/buckets_titan.json > $O/buckets_titan.txt 2>&1; echo "buckets titan exit $?"
CUDNN=$($HOME/ak_env/bin/python -c 'import nvidia.cudnn, os; print(os.path.join(list(nvidia.cudnn.__path__)[0], "lib"))')
PATH=$HOME/ak_env/bin:$PATH LD_LIBRARY_PATH=$CUDNN timeout 3600 nsys profile -t cuda,nvtx --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop -o $O/nsys_ours --force-overwrite true torchrun --nproc_per_node=8 -m proto.ir_study.h100_anchor.execute $O/pr.jsonl $R/p2_fused/plans/C4_2x4_search_1_fused.json --profile --no-check --rotary $D/C4_32768.pt > $O/nsys_ours.log 2>&1; echo "nsys ours exit $?"
nsys export --type sqlite -o $O/nsys_ours.sqlite --force-overwrite true $O/nsys_ours.nsys-rep >> $O/nsys_ours.log 2>&1
$HOME/ak_env/bin/python -m proto.ir_study.h100_anchor.nsys_split buckets $O/nsys_ours.sqlite $O/buckets_ours.json > $O/buckets_ours.txt 2>&1; echo "buckets ours exit $?"
echo done > $O/DONE
