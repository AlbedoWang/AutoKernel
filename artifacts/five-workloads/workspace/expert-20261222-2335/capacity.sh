set -eu
cd "$(dirname "$0")/.."
sub=expert-20261222-2335
# Entire real request including generated tokens and one shared dummy page.
size=$(python3 - <<'PY'
from math import ceil
pages=max(8*ceil((8191+2)/64),ceil((65536+512+1)/64))+1
print(pages*64*(512+64)*2/1024**3)
PY
)
run_mla_capacity() {
    local batch=$1 mode=$2 stem=$3
    local script=mg.sh
    local options=()
    if [[ "$stem" == reload- ]]; then
        script=mg_reload.sh
        options=(--mla-down-proj-fusion)
    fi
    bash queue.sh "ex2-$batch-sized-$stem$mode" bash "$sub/$script" "$mode" --no-gradient-accumulation-fusion --inference-dynamic-batching-buffer-size-gb "$size" "${options[@]}"
}
for mode in decode chunk; do
    run_mla_capacity A "$mode" ""
    run_mla_capacity A "$mode" reload-
done
for mode in chunk decode; do
    run_mla_capacity B "$mode" reload-
    run_mla_capacity B "$mode" ""
done
