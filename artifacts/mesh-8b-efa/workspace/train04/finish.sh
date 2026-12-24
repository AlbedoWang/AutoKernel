set -eo pipefail
cd "$(dirname "$0")/.."
source ./cpu.sh
cd train04
sha256sum ../source4/proto/ir_study/common/efa.jsonl *.py search.sh finish.sh >final-source.sha256
sha256sum --check decoder.sha256
date -u
flock ../solver.lock python -u ends.py >ends.log 2>&1
date -u
python -u compose.py >compose.log 2>&1
# The archived decoder and exterior solves preceded the replay correction.
patch -s --batch --forward --fuzz=0 -p1 -d ../source4 < replay.patch
python -u prepare.py >prepare.log 2>&1
sha256sum full8.json case.pkl.gz full_graph.pkl.gz ends.json training-plan.json.gz exterior.pkl.gz >frozen.sha256
date -u +%s.%N >end.txt
python -c "print('build_to_freeze_s',float(open('end.txt').read())-float(open('start.txt').read()))"
