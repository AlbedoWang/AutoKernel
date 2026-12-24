set -eux
source ./env.sh lora/src
cd "$root/lora"
trap 'echo $? > run.exit; date -u +%s.%N' EXIT
date -u +%s.%N
"$py" calls.py
"$py" ../library.py src/autokernel/data/tables/h100/leaf_measured.jsonl
"$py" -u solve.py
