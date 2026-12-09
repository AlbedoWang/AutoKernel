#!/bin/bash
# the realization task's validation runs, in sequence (pro6000)
H=~/aksolve/ir-c-search/step3/scratch/header_r.sh
O=~/aksolve/ir-c-search/step3/final/realization
PY="/home/kaijian/ak_solve_env/bin/python -P"
mkdir -p $O
A=proto/ir_study/ir_c/results/search/h100_anchor/plans
C=proto/ir_study/ir_c/results/search/h100_calib
SEVEN="$A/a_d3_winner.json $A/b_cp3c_k_rope_after_a2a.json $A/c_head_chunked_ulysses.json $A/d_ulysses.json $A/e_agkv_zigzag.json $A/f_ring_zigzag.json $A/g_mercury.json"
FOUR="$C/heldout/plans/i_passq_zigzag.json $C/heldout/plans/j_tpsp.json $C/heldout/plans/k_asynctp_chunks4.json $C/heldout/plans/l_d4_winner.json"
cd ~/aksolve/ir-c-search/step3/source
$H $O/reprice_anchor.log timeout 1800 $PY -m proto.ir_study.h100_anchor.reprice $O/reprice_anchor.json $C/timing_v2/timing.jsonl $SEVEN
$H $O/reprice_heldout.log timeout 1800 $PY -m proto.ir_study.h100_anchor.reprice $O/reprice_heldout.json $C/heldout/timing/timing.jsonl $FOUR
$H $O/summary.log timeout 1800 $PY proto/ir_study/ir_c/results/search/step3/realization/summary.py $O/summary.json $C/timing_v2/timing.jsonl $C/heldout/timing/timing.jsonl $SEVEN $FOUR
$H $O/test_cost.log timeout 3000 $PY -m pytest -q -p no:cacheprovider -rA proto/ir_study/common/test_cost.py
cd ~/aksolve/ir-c-search/step3/base_e4a478a
$H $O/test_cost_e4a478a.log timeout 3000 $PY -m pytest -q -p no:cacheprovider -rA proto/ir_study/common/test_cost.py
cd ~/aksolve/ir-c-search/step3/source
$H $O/t3.log timeout 3000 $PY -m pytest -v -s -p no:cacheprovider proto/ir_study/ir_c/test_search.py
$H $O/c_experts.log timeout 3000 $PY proto/ir_study/ir_c/results/search/step3/c_experts.py $O/c_experts.json
echo done > $O/DONE
