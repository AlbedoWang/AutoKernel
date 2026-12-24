set -eux
source env.sh
n=$1
x=$2
engine=$3
t=$4
cd "$root/absorbed-20261223-0131/n$n/$x"
export CUDA_VISIBLE_DEVICES=$(seq -s, 0 $((n-1))) PYTHONPATH="$PWD:$PWD/metered:$PYTHONPATH"
mkdir "$engine-$t"
sha256sum rotary.pt cache.pt
if [[ $engine == ak ]];then
 sha256sum winner.json
 python -m torch.distributed.run --standalone --nproc_per_node=$n -m proto.ir_study.h100_anchor.execute "$engine-$t/results.jsonl" winner.json --rotary rotary.pt --trials 7 --replays 20
else
 prog=$engine
 if [[ $t == B ]];then prog=${engine}_b;fi
 sha256sum "$prog.py"
 python -m torch.distributed.run --standalone --nproc_per_node=$n "$prog.py" "$engine-$t"
fi
