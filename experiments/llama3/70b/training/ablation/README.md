# Llama 3 70B training ablations on one 8-GPU node

Use the four-block training example (C8, batch 1, 16,384 tokens). Time forward and backward, including input and weight gradients. The example excludes the vocabulary head, loss and optimizer. The [experiment instructions](../../../../README.md) describe the environments and GPU inputs.

## Freeze on CPU

Set `root` to a new absolute directory outside the checkout. Run from the repository root. Keep the original freeze immutable.

~~~bash
set -euo pipefail
exp=$(realpath experiments)
w=$exp/llama3/70b/training
mkdir -p "$root/auto"
(cd "$root/auto" && bash "$w/search.sh" 8)
(cd "$root/auto" && sha256sum --quiet -c inputs.sha256 frozen.sha256)
export PYTHONPATH="$root/auto/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
for source in ap tt; do
    python "$w/ablation/fixed.py" "$root/auto/search/case.pkl.gz" "$root/$source" "$source"
done
python "$w/ablation/sequence.py" "$root/auto/search" "$root/stages"
~~~

The two fixed layouts describe the original C8 AP and TT strategies. For AP, verify the independent placement before comparison. Attention projections operate on sequence shards and use all-to-all to change to head shards. MLP projections use TP8. TT uses TP8 with sequence parallelism, CP1 and AsyncTP. Reject mismatched source plans. The AP and TT controls never enter automatic search.

Stage each control in a separate clean directory with the same checkout, case and measured operator tables. Set `placement` to the matching AP placement JSON. In the same CPU shell run

~~~bash
stage_control() {
    local dst=$root/runs/$1 plan=$2
    mkdir "$dst"
    (cd "$dst" && bash -c 'source "$1"' "$w/search.sh" "$exp/common.sh")
    diff -qr "$root/auto/src" "$dst/src"
    mkdir "$dst/search"
    cp "$root/auto/search/case.pkl.gz" "$plan" "$dst/search/"
    if [[ $1 == reference ]]; then cp "$placement" "$dst/search/placement.json"; fi
    (cd "$dst" && sha256sum search/* >frozen.sha256 && sha256sum --quiet -c inputs.sha256 frozen.sha256)
}
mkdir "$root/runs"
stage_control reference "$root/auto/search/winner.json"
for source in ap tt; do
    for kind in plain optimized; do
        stage_control "${source}_$kind" "$root/$source/$kind/winner.json"
    done
done
for stage in spatial fusion copies joint temporal; do
    stage_control "$stage" "$root/stages/$stage/winner.json"
done
~~~

## Replay on the GPU host

Stage `runs/`, the same experiment tree and the standard inputs on a single idle machine. Set `w` to its training directory. For each row and engine, execute `(cd "$run" && bash "$w/eval.sh" "$engine")` once with the default FA3 backward. Keep all arms on the same GPUs.

| Run directory | Engine | Meaning |
|---|---|---|
| reference | ap_fixed, tt, ak | Native AP with its original compiler, native TT, fresh AK selection |
| ap_plain | ap_replay | AP logical order before bucketing, with backward parameter gathers and one combined Gate/Up input gradient scatter |
| tt_plain | tt_replay | AK graph with TT's packed AsyncTP projection functions and AK's other operations |
| ap_plain, tt_plain | serial | Same fixed spatial program, one AK operation at a time using standard collectives |
| ap_optimized, tt_optimized | ak | Same spatial layout, normal AK lowering, fusion, transfer choice, scheduling and prefetch |
| spatial | late | AK spatial layout, whole projections, separate operations, collectives where available |
| fusion | late | Restore pointwise fusion |
| copies | late | Restore copy engines and local merges |
| copies | ak | Restore normal next-layer prefetch positions |
| temporal | ak | Restore temporal tiles with the default queue order |
| reference | ak | Reuse the automatic measurement for the selected queue order |
| joint | ak | Extra whole-projection control with its own queue optimization |

Use `serial` versus `ak` on the same source layout to measure the bundle of AK optimizations. The source-specific replays preserve different parts of the original lowering. TT calls its own AsyncTP functions and AP's compiler can further bucket the logical transfers. Neither guarantees identical kernels to native execution. The sequence fixes the selected spatial decisions and measures conditional differences in this order.

Retain the exit codes, `samples_ms`, input hashes, per-rank timings and numerical checks. The extra output-ready marks and rank-zero profiler replay in this experimental branch run after the primary timer. Report these separately.
