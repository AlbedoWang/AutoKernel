set -euo pipefail
cd "$(dirname "$0")"
test "$(cat train04/inspect.exit)" = 0
python3 input-audit.py
for arm in tp async; do
    python3 flash-gate.py flash-$arm-trace >flash-$arm-check.log
done
(cd train04; sha256sum --check frozen.sha256)
bash post.sh train04 gpu4 full4
date -u
bash both.sh gpu4 fourthverify run-eight.sh full4 ak verify 29686
bash check-refs.sh fourthverify gpu4 fourthref full4
bash matched-sequence.sh fourthref full4 29687
bash read-fourth.sh
date -u
bash both.sh trace tracefourth trace-eight.sh full4 29687 fourth-trace
bash collect-profile.sh tracefourth fourth-trace
python3 flash-gate.py fourth-trace >fourth-trace-check.log
sed s/full-trace/fourth-trace/g trace-stats/report.py | python3 >fourth-trace-summary.log
sed s/full-trace/fourth-trace/g trace-stats/grouped.py | python3 >fourth-kernels.md
full=(A-ak A-tp A-async B-async B-tp B-ak)
bash matched-sequence.sh tracefourth full4 29688 "${full[@]}"
bash fetch.sh
python3 matched-summary.py full4 "${full[@]}" >matched-full4.md 2>matched-full4-loss.log
