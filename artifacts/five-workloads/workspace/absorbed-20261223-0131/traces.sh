set -eux
source env.sh
base="$root/absorbed-20261223-0131"
for n in 2 4;do
 for x in lora four;do
  (
   cd "$base/n$n/$x"
   date -u +%s.%N
   export PYTHONPATH="$PWD/metered:$PYTHONPATH" CUDA_VISIBLE_DEVICES=""
   python trace.py
   sha256sum case.pkl.gz >trace.sha256
   date -u +%s.%N
  ) > "$base/n$n/$x/trace.log" 2>&1 &
 done
done
wait
