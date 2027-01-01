#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../../../common.sh"
python -u -m examples.e2e search --case deepseek_v3_decode --mesh 8 --search-only
sha256sum search/winner.json >frozen.sha256
