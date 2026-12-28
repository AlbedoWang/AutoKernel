#!/usr/bin/env bash
set -euo pipefail
(( $# <= 1 )) || exit 2
case ${1:-8} in
    2|4|8) mesh=${1:-8} ;;
    16) mesh=2x8 ;;
    *) echo 'Expected 2, 4, 8 or 16 GPUs' >&2; exit 2 ;;
esac
source "$(dirname "$0")/../../../common.sh"
python -u -m proto.ir_study.h100_anchor.e2e search --case C8 --mesh "$mesh" --search-only
sha256sum search/{winner.json,case.pkl.gz} >frozen.sha256
