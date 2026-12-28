#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../../../common.sh"
cp "$workload"/driver/*.py .
python -u decoder.py >decoder.log 2>&1
python -u full_graph.py >full-graph.log 2>&1
python -u ends.py >ends.log 2>&1
python -u compose.py >compose.log 2>&1
python -u prepare.py >prepare.log 2>&1
sha256sum full8.json case.pkl.gz full_graph.pkl.gz ends.json training-plan.json.gz exterior.pkl.gz >frozen.sha256
