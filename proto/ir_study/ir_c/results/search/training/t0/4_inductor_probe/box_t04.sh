#!/bin/bash
# T0.4 Inductor probe on the 8xH100 box, from ~/ak_t04 (git archive HEAD + this directory), one phase per call under
# flock ~/.gpu.lock; NVLS on (NCCL defaults: no NCCL_* set by us).  Every phase starts with the NVLS gate
# (training/t0/nvls_gate.sh = fullayer/p0/nvls_probe.py; UNHEALTHY -> stop) and records the FA3 .so hash of titan_env.
# Every command's log has h100_anchor/run.sh's header.  Arms are ARM:PREFETCH (prefetch only matters for N1 with FSDP).
#   gate   ref.py at S=1024 once (one GPU, fp32, flex attention), then probe.py --action gate at S=1024 for $ARMS,
#          TORCH_LOGS=graph_breaks (I4 arms: graph_breaks,output_code, then check_output_code.py)
#   batch  one lock: timing of every arm at S=16384 (clocks.csv at 200 ms throughout, marks.txt brackets), then the
#          nsys arms select_nsys.py picks from those timings (I1, I2, I4a, the faster N1_cp8 prefetch; I4b and N1_tp8
#          only if they differ by > 5%), or $NSYS_ARMS: probe.py --action profile under nsys (clocks on; the run also
#          dumps the memory snapshots after the captured steps), nsys_overlap.py, weights_alive.py on rank 0's snapshot
# usage (box): bash box_t04.sh PHASE   (env ARMS / NSYS_ARMS override the arm lists)
set -u
PHASE=$1
O=$HOME/t04_out
T=proto/ir_study/ir_c/results/search/training/t0
H=$T/4_inductor_probe
ALL=${ARMS:-"I1:explicit I1d:explicit I2:explicit I4a:explicit I4b:explicit N1_cp8:explicit N1_cp8:implicit
     N1_cp2tp4:explicit N1_cp2tp4:implicit N1_tp8:implicit N1_tp8_async:implicit"}
mkdir -p $O
unset LD_LIBRARY_PATH
export PYTHONHASHSEED=0 PYTHONPATH=$PWD:$PWD/$H PYTHONDONTWRITEBYTECODE=1
{ echo "phase $PHASE lock acquired $(date -u +%FT%TZ)"
  echo "fa3 so sha256: $(sha256sum $HOME/titan_env/lib/python3.12/site-packages/flash_attn_3/_C.abi3.so)"
  echo "snapshot: $(cat AK_VERSION 2>/dev/null)"; echo "arms: $(echo $ALL)"
} >> $O/batch_header.txt
run() {  # run LOG COMMAND...: titan_env first on PATH, run.sh's header, exit code appended
  local log=$1; shift
  PATH=$HOME/titan_env/bin:$PATH proto/ir_study/h100_anchor/run.sh $log "$@" > /dev/null
  echo "exit: $?" >> $log
}
clocks_on() { nvidia-smi --query-gpu=timestamp,index,clocks.sm,power.draw,temperature.gpu --format=csv -lms 200 \
  >> $O/clocks.csv 2>&1 & echo $! > $O/clocks.pid; }
clocks_off() { kill $(cat $O/clocks.pid) 2>/dev/null; }
mark() { echo "$(date +%s.%N) $*" >> $O/marks.txt; }
bash $T/nvls_gate.sh $O/nvls_$PHASE || { echo "NVLS UNHEALTHY before $PHASE: stop" > $O/STOPPED; exit 1; }
case $PHASE in
gate)
  [ -f $O/ref_1024.pt ] || run $O/ref_1024.log env CUDA_VISIBLE_DEVICES=0 timeout 1800 torchrun --nproc_per_node=1 \
    $H/ref.py $O/ref_1024.pt --seq 1024
  grep -q "^exit: 0" $O/ref_1024.log || { echo "reference failed: stop" > $O/STOPPED; exit 1; }
  for ap in $ALL; do arm=${ap%%:*}; pf=${ap##*:}; logs=graph_breaks
    case $arm in I4*) logs=graph_breaks,output_code;; esac
    run $O/gate_${arm}_${pf}_1024.log env TORCH_LOGS=$logs timeout 3600 torchrun --nproc_per_node=8 \
      $H/probe.py $O/probe_results.jsonl --arm $arm --prefetch $pf --seq 1024 --action gate --reference $O/ref_1024.pt
    case $arm in I4*) $HOME/ak_env/bin/python $H/check_output_code.py $O/gate_${arm}_${pf}_1024.log \
      $O/probe_results.jsonl $arm > $O/output_code_check_$arm.json 2>&1;; esac
  done ;;
batch)
  clocks_on
  for ap in $ALL; do arm=${ap%%:*}; pf=${ap##*:}
    mark start time_${arm}_${pf}_16384
    run $O/time_${arm}_${pf}_16384.log env TORCH_LOGS=graph_breaks timeout 3600 torchrun --nproc_per_node=8 \
      $H/probe.py $O/probe_results.jsonl --arm $arm --prefetch $pf --seq 16384 --action time
    mark end time_${arm}_${pf}_16384
  done
  clocks_off
  NSYS=${NSYS_ARMS:-$($HOME/ak_env/bin/python $H/select_nsys.py $O/probe_results.jsonl 16384 2>> $O/batch_header.txt)}
  echo "nsys arms: $NSYS" >> $O/batch_header.txt
  for ap in $NSYS; do arm=${ap%%:*}; pf=${ap##*:}; t=${arm}_${pf}_16384
    case $arm in N1*) tag=${arm}_${pf};; *) tag=$arm;; esac
    clocks_on
    mark start nsys_$t
    PATH=$HOME/titan_env/bin:$PATH proto/ir_study/h100_anchor/run.sh $O/nsys_$t.log timeout 3600 nsys profile \
      -t cuda,nvtx --capture-range=cudaProfilerApi --capture-range-end=stop -o $O/nsys_$t torchrun \
      --nproc_per_node=8 $H/probe.py $O/probe_results.jsonl --arm $arm --prefetch $pf --seq 16384 --action profile \
      > /dev/null
    echo "exit: $?" >> $O/nsys_$t.log
    mark end nsys_$t
    clocks_off
    nsys export --type sqlite -o $O/nsys_$t.sqlite $O/nsys_$t.nsys-rep >> $O/nsys_$t.log 2>&1
    echo "== $t" >> $O/nsys_overlap_summary.log
    $HOME/ak_env/bin/python $H/nsys_overlap.py $O/nsys_$t.sqlite $O/overlap_$t.json >> $O/nsys_overlap_summary.log 2>&1
    grep "\"tag\": \"$tag\"" $O/probe_results.jsonl | grep "\"action\": \"profile\"" | tail -1 > $O/memsnap_row_$t.json
    echo "== $t" >> $O/weights_alive.log
    $HOME/ak_env/bin/python $H/weights_alive.py $O/memsnap_${tag}_16384_rank0.pickle $O/memsnap_row_$t.json \
      >> $O/weights_alive.log 2>&1
  done ;;
esac
grep -h -i "graph break" $O/gate_*.log $O/time_*.log > $O/graph_breaks.log 2>/dev/null
echo "phase $PHASE end $(date -u +%FT%TZ)" >> $O/batch_header.txt
date -u +%FT%TZ > $O/DONE_$PHASE
