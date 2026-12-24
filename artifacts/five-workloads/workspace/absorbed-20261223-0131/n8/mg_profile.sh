set -ex
source env.sh
export PYTHONPATH="$root/absorbed-20261223-0131/extra:$PYTHONPATH"
export CUDA_DEVICE_MAX_CONNECTIONS=1
if [[ "$1" == decode ]]; then
    limits=(--micro-batch-size 8 --inference-dynamic-batching-max-tokens 65536 --inference-dynamic-batching-max-requests 8)
else
    limits=(--micro-batch-size 1 --inference-dynamic-batching-max-tokens 8192 --inference-dynamic-batching-max-requests 8 --enable-chunked-prefill)
fi
mode=$1
shift
dir=$(cd "$(dirname "$0")" && pwd)
sha256sum "$dir/mg_profile.py" "$dir/mg_profile.sh"
mkdir "$dir/profile-$mode"
nsys profile -t cuda,nvtx --cuda-graph-trace=node --capture-range=cudaProfilerApi --capture-range-end=stop --sample=none -o "$dir/profile-$mode/replay" python -m torch.distributed.run --standalone --nproc_per_node=8 "$dir/mg_profile.py" \
    --bf16 --tensor-model-parallel-size 8 --transformer-impl transformer_engine \
    --tokenizer-type NullTokenizer --vocab-size 129280 --make-vocab-size-divisible-by 32 \
    --num-layers 1 --hidden-size 7168 --ffn-hidden-size 18432 --num-attention-heads 128 \
    --kv-channels 128 --position-embedding-type rope --rope-type rope --rotary-base 10000 --no-rope-fusion \
    --max-position-embeddings 131072 --seq-length 131072 --inference-max-seq-length 131072 \
    --normalization RMSNorm --norm-epsilon 1e-6 --swiglu --disable-bias-linear \
    --untie-embeddings-and-output-weights --multi-latent-attention --qk-layernorm \
    --q-lora-rank 1536 --kv-lora-rank 512 --qk-head-dim 128 --qk-pos-emb-head-dim 64 --v-head-dim 128 \
    --attention-dropout 0 --hidden-dropout 0 --inference-rng-tracker --inference-dynamic-batching \
    --cache-mla-latents --inference-dynamic-batching-block-size 64 "${limits[@]}" "$@"
nsys export --type sqlite -o "$dir/profile-$mode/replay.sqlite" "$dir/profile-$mode/replay.nsys-rep"
