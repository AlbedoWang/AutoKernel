#!/usr/bin/env bash
set -euo pipefail
(( $# <= 1 )) || { echo "Usage: bash search.sh [2|4|8|16]" >&2; exit 2; }
case ${1-8} in
    2|4|8) mesh=${1-8} ;;
    16) mesh=2x8 ;;
    *) echo "Usage: bash search.sh [2|4|8|16]" >&2; exit 2 ;;
esac
source "$(dirname "$0")/../../../common.sh"
python -u -m examples.e2e search --case deepseek_v3_decode --mesh "$mesh" --search-only
sha256sum search/winner.json >frozen.sha256
