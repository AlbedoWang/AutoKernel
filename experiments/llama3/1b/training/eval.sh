#!/usr/bin/env bash
# Run the original one-way series on a prepared 1B or 3B workspace.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
case "$(basename "$(dirname "$here")")" in
    1b) n=2 ;;
    3b) n=4 ;;
    *) exit 2 ;;
esac
study=scale16-20261223-0448
model=$study/n$n
test "$(cat "$model/eight/run.exit")" = 0
test ! -e "$model/eight/placement.json"
test ! -e "$model/weights.pt"
sha256sum --quiet -c source.sha256
(cd "$model/eight" && sha256sum --quiet -c frozen.sha256)
bash "$study/inputs.sh" "$n" >"logs/inputs-$n.log" 2>&1
(cd "$model" && sha256sum --quiet -c expected.sha256)
status=0
for mode in tp async; do
    bash queue.sh "s16-$n-A-$mode" bash "$model/tt.sh" "eight_$mode" tt_time || status=1
done
for arm in ap ak; do
    bash queue.sh "s16-$n-A-$arm" bash "$study/execute.sh" "$n" benchmark "$arm" || status=1
done
for arm in ak ap; do
    [[ $(cat "logs/s16-$n-A-$arm.exit") == 0 ]] || continue
    if bash queue.sh "s16-$n-check-$arm" bash "$study/execute.sh" "$n" verify "$arm"; then
        if [[ $arm == ak ]]; then
            bash queue.sh "s16-$n-ref-ak" bash "$study/execute.sh" "$n" reference ak || status=1
        fi
    else
        status=1
    fi
done
exit "$status"
