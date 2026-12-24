set -eu
source ./env.sh eight/src
cd "$root/eight"
exec > run.log 2>&1
trap 'echo $? > run.exit; date -u' EXIT
set -x
date -u
start=$(date +%s.%N)
"$py" -u search_decoder.py >decoder.log 2>&1 &
pid=$!
"$py" -u full_graph.py >full-graph.log 2>&1
wait "$pid"
"$py" -u ends.py >ends.log 2>&1
"$py" -u compose.py >compose.log 2>&1
"$py" -u prepare.py >prepare.log 2>&1
sha256sum full8.json case.pkl.gz full_graph.pkl.gz ends.json training-plan.json.gz exterior.pkl.gz >frozen.sha256
"$py" -c "import time;print('build_to_freeze_s',time.time()-$start)"
