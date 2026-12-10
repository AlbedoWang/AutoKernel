#!/bin/bash
# M3 dev final runs (pro6000, from ~/aksolve/ir-c-search-m3/source): the Stage 2 tests (C4 small), the C4 2x4 full
# smoke (4 non-expert seeds, beam 12, budget 60 s, 16 processes), a C4 2x4 small dev run (4 seeds, beam 4, budget 120 s,
# 8 processes); one after the other
D=proto/ir_study/ir_c/results/search/fullayer/m3/dev
O=~/aksolve/ir-c-search-m3/out/dev
PY="/home/kaijian/ak_solve_env/bin/python -P"
bash $D/header.sh $O/test_stage2.log timeout 1800 $PY -m pytest -q -p no:cacheprovider --durations=0 proto/ir_study/ir_c/test_twostage_stage2.py
bash $D/header.sh $O/smoke_C4_full_2x4.log timeout 1800 $PY $D/m3_dev.py $O/smoke_C4_full_2x4.json --case C4 --mesh 2x4 --size full --seeds 4 --beam 12 --budget 60 --procs 16 --seed 0
bash $D/header.sh $O/dev_C4_small_2x4.log timeout 1800 $PY $D/m3_dev.py $O/dev_C4_small_2x4.json --case C4 --mesh 2x4 --size small --seeds 4 --beam 4 --budget 120 --procs 8 --seed 0
date -u +%FT%TZ > $O/DONE_final
