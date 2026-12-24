set -ex
source env.sh
cd "$1"
test -s rotary.pt
export PYTHONPATH="$PWD/metered:$PYTHONPATH"
mkdir "$2"
sha256sum winner.json rotary.pt
if [[ $2 == ap* ]]; then
    python -u ../cache.py
    python -m torch.distributed.run --standalone --nproc_per_node=8 ap_run.py "$2"
else
    python -m torch.distributed.run --standalone --nproc_per_node=8 -m proto.ir_study.h100_anchor.execute "$2/results.jsonl" winner.json --rotary rotary.pt --trials 7 --replays 20
fi
