#!/bin/bash
# TorchTitan baseline sweep (EVAL_SPEC §6, tier 3): the configurations TorchTitan offers for our two training models,
# one process each (autokernel/baselines/titan_bench.py); the baseline number is the best OK row per workload.
# Env: ~/bl/env_titan (torch 2.15.0 + torchtitan 0.4.0; varlen attention needs FA3 with backward in that env).
# TITAN_ATTN=flex|flex_flash|varlen sets the default attention backend.  Run under the box's GPU lock:
#   [TITAN_ATTN=flex] flock ~/.gpu.lock bash ~/ak/scripts/titan_sweep.sh [out.jsonl]
unset LD_LIBRARY_PATH
export PATH=$HOME/bl/env_titan/bin:$PATH PYTHONPATH=$HOME/ak PYTHONHASHSEED=0
OUT=${1:-$HOME/gpu7/bl_titan.jsonl}
LOG=${OUT%.jsonl}.log
cd ~/ak
run() {   # run <model> <batch> <seq> <knobs json>
  echo "== $1 B$2 S$3 $4 $(date +%T)" >> $LOG
  timeout 1800 torchrun --master_port 29730 --nproc_per_node=8 -m autokernel.baselines.titan_bench --model $1 --batch $2 \
    --seq $3 --knobs "$4" --out $OUT >> $LOG 2>&1
  echo "rc $?" >> $LOG
}
# Llama-3 8B, B 8 x S 1024 (l8b_train_model_T8192): FSDP, TP (sync / async) x FSDP
[ -n "$TITAN_ONLY_QWEN" ] || for kn in '{"remat": "none"}' '{}' '{"tp": 2}' '{"tp": 2, "remat": "none"}' '{"tp": 2, "async_tp": true}' \
          '{"tp": 2, "remat": "none", "async_tp": true}' '{"tp": 4, "async_tp": true}' '{"tp": 4, "remat": "none", "async_tp": true}' \
          '{"tp": 8, "async_tp": true}' '{"tp": 8, "remat": "none", "async_tp": true}' '{"tp": 4}'; do
  run llama3_8b 8 1024 "$kn"
done
# Qwen3-30B-A3B (MHA as our W3), one sequence of 16384 (qwen3moe_train_model_M16384): CP / TP with EP.  No CUDA graphs:
# TorchTitan's EP token dispatcher (AllToAllTokenDispatcher._sync_token_count_exchange) copies the token splits to the
# host, which graph capture rejects; its graph-capturable dispatchers need DeepEP (inference only) or HybridEP
for kn in '{"cp": 8, "ep": 8, "remat": "full"}' '{"cp": 8, "ep": 8}' '{"cp": 8, "ep": 8, "attn": "flex", "cp_style": "allgather", "remat": "full"}' \
          '{"tp": 8, "ep": 8, "remat": "full"}' '{"cp": 4, "tp": 2, "ep": 8, "remat": "full"}' '{"cp": 2, "tp": 4, "ep": 8, "remat": "full"}' \
          '{"cp": 8, "ep": 8, "remat": "none"}'; do
  run qwen3_30b_a3b 1 16384 "${kn%\}}, \"cuda_graphs\": false}"
done
echo "TITAN_SWEEP DONE $(date +%T)" >> $LOG
