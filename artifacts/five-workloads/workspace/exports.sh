set -ux
source env.sh
set +e
python -u rotary.py >logs/rotary.log 2>&1
echo $? >logs/rotary.exit
for task in decode chunk; do
    if [[ "$task" == decode ]]; then seq=8192; else seq=66048; fi
    mkdir -p "$task"
    PYTHONPATH="$root/$task/src:$PYTHONPATH" python -u -m proto.ir_study.h100_anchor.native_baselines.export "$task/rotary.pt" --case C7 --seq "$seq" >"logs/$task-export.log" 2>&1
    echo $? >"logs/$task-export.exit"
done
