#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../../../common.sh"
python -u -m proto.ir_study.h100_anchor.e2e search --case C7 --mesh 8 --search-only
sha256sum search/winner.json >frozen.sha256
