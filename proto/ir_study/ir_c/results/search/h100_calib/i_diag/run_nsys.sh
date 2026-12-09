#!/bin/bash
# i_diag: nsys of plans i and d (the CE-first JSONs of realization_retime/plans, the timing13 realizations) in the
# anchor's profile mode (2 eager iterations with NVTX per S1 node + 5 graph replays), sqlite export, nsys_split and
# idle_trace on S1's critical device.  Run from the repo root on the 8xH100 box.
set -u
unset LD_LIBRARY_PATH
export PATH=$HOME/ak_env/bin:$PATH PYTHONHASHSEED=0 AK_MACHINE=h100x8
export AK_VERSION_FILE=proto/ir_study/ir_c/results/search/h100_calib/version.txt
C=proto/ir_study/ir_c/results/search/h100_calib
O=$C/i_diag
P=$C/realization_retime/plans
CUDNN=$HOME/ak_env/lib/python3.12/site-packages/nvidia/cudnn/lib
rm -f $O/profile_runs.jsonl
for p in i_passq_zigzag d_ulysses; do
  LD_LIBRARY_PATH=$CUDNN bash proto/ir_study/h100_anchor/run.sh $O/$p.log nsys profile -t cuda,nvtx \
    --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop -f true -o $O/$p \
    torchrun --nproc_per_node=8 -m proto.ir_study.h100_anchor.execute $O/profile_runs.jsonl $P/$p.json --profile --no-check
  nsys export --type sqlite -f true -o $O/$p.sqlite $O/$p.nsys-rep > $O/${p}_export.log 2>&1
  bash proto/ir_study/h100_anchor/run.sh $O/${p}_split.log python -m proto.ir_study.h100_anchor.nsys_split \
    $O/$p.sqlite $P/$p.json $O/${p}_split.json
done
bash proto/ir_study/h100_anchor/run.sh $O/i_passq_zigzag_idle3.log python -m proto.ir_study.h100_anchor.idle_trace \
  $O/i_passq_zigzag.sqlite $P/i_passq_zigzag.json 3 $O/i_passq_zigzag_idle3.json 2
bash proto/ir_study/h100_anchor/run.sh $O/d_ulysses_idle0.log python -m proto.ir_study.h100_anchor.idle_trace \
  $O/d_ulysses.sqlite $P/d_ulysses.json 0 $O/d_ulysses_idle0.json 2
