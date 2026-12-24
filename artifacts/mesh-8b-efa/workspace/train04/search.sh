set -eo pipefail
cd "$(dirname "$0")/.."
source ./cpu.sh
cd train04
date -u +%s.%N >start.txt
date -u
sha256sum ../source4/proto/ir_study/common/efa.jsonl *.py search.sh >source.sha256
python -u full_graph.py >full-graph.log 2>&1 &
graph=$!
flock ../solver.lock python -u decoder.py >decoder.log 2>&1
date -u +%s.%N >decoder-frozen.txt
wait "$graph"
sha256sum full8.json case.pkl.gz full_graph.pkl.gz >decoder.sha256
date -u
