#!/bin/bash
# sync the worktree (code + step3 evidence scripts) to the pro6000 step3 source
cd /Users/wangkaijian/YK-Group/Projects/AutoKernel/ir-c-search
rsync -a --delete --exclude .git --exclude __pycache__ --exclude 'proto/ir_study/*/results' ./ pro6000:aksolve/ir-c-search/step3/source/
ssh pro6000 'mkdir -p ~/aksolve/ir-c-search/step3/source/proto/ir_study/ir_c/results/search/step3'
if ls proto/ir_study/ir_c/results/search/step3/*.py >/dev/null 2>&1; then
  rsync -a proto/ir_study/ir_c/results/search/step3/*.py pro6000:aksolve/ir-c-search/step3/source/proto/ir_study/ir_c/results/search/step3/
fi
ssh pro6000 'mkdir -p ~/aksolve/ir-c-search/step3/source/proto/ir_study/ir_c/results/search/fullayer'
if ls proto/ir_study/ir_c/results/search/fullayer/*.py >/dev/null 2>&1; then
  rsync -a proto/ir_study/ir_c/results/search/fullayer/*.py pro6000:aksolve/ir-c-search/step3/source/proto/ir_study/ir_c/results/search/fullayer/
fi
