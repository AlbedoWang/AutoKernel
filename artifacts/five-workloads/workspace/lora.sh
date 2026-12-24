set -ex
source env.sh
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=12 PYTHONPATH="$root/lora/src:$PYTHONPATH"
cd lora
date -u +%s.%N
python -u trace.py
date -u +%s.%N
