#!/usr/bin/env bash
# Run in the environment containing vLLM and AutoKernel's GPU dependencies.
# bash scripts/llama_decode_pair.sh PLAN CHECKPOINT OUTPUT_DIR [SAMPLES]
# SAMPLES=0 validates both complete decode steps without timing.
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="$repo"
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
plan="${1:?expected a full Llama decode plan}"
checkpoint="${2:?expected a vLLM model or local checkpoint}"
out="${3:?expected an output directory}"
samples="${4:-7}"
mkdir -p "$out"
read -r batch context world < <(python - "$plan" <<'PY'
import json
import sys

with open(sys.argv[1]) as f:
    workload = json.load(f)["workload"]
if workload.get("kind") != "torch" or workload.get("model") != "llama_decode" or not workload["ends"].get("tail"):
    raise ValueError("expected the whole traced Llama decode workload ending at the final hidden state")
from autokernel.workloads.llama_torch import CONFIG
world, = workload["mesh"]
print(workload["batch"], dict(CONFIG, **(workload.get("config") or {}))["max_position_embeddings"], world)
PY
)
exec 9>"$HOME/.gpu.lock"
flock 9
run=(python -m torch.distributed.run --standalone --nproc-per-node "$world" -m autokernel.tools.bench_llama_decode)
"${run[@]}" auto --plan "$plan" --out "$out/autokernel.json" --iters 20 --samples "$samples" >"$out/autokernel.log" 2>&1
"${run[@]}" vllm --model "$checkpoint" --load-format safetensors --dtype bfloat16 --kv-cache-dtype auto \
    --tensor-parallel-size "$world" --case "decode=${batch}*1@${context}" --kv-len-jitter 0 --kv-init zeros \
    --max-model-len "$context" --seed 0 --iters 20 --samples "$samples" --exclude-drafter \
    --attention-backend FLASH_ATTN --output-json "$out/vllm.json" >"$out/vllm.log" 2>&1
python - "$out" "$samples" <<'PY'
import json
import sys
from pathlib import Path

root, trials = Path(sys.argv[1]), int(sys.argv[2])
a, b = [json.loads((root / f"{arm}.json").read_text()) for arm in ("autokernel", "vllm")]
for key in ("shape", "history", "boundary", "hidden_shape", "dtype", "torch", "cuda", "gpus", "timer_sha256"):
    if a[key] != b[key]:
        raise ValueError(f"benchmark mismatch in {key}: {a[key]} versus {b[key]}")
for arm in (a, b):
    timing = arm["timing"]
    if (trials == 0 and timing is not None) or (trials and (
        timing is None or (timing["trials"], timing["n_replays"], len(timing["samples_ms"])) != (trials, 20, trials)
    )):
        raise ValueError(f"{arm['implementation']} used a different timing protocol")
print(json.dumps({"autokernel": a, "vllm": b}, indent=2))
PY
