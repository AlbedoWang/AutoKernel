set -eo pipefail
cd "$(dirname "$0")/.."
trap 'printf "%s\n" "$?" >train04/inspect.exit.tmp && mv train04/inspect.exit.tmp train04/inspect.exit' EXIT
source ./cpu.sh
date -u
(
 cd train04
 sha256sum --check frozen.sha256
 python -u placements.py >placements.log 2>&1
)
bash train04/pricing.sh > train04/pricing.log 2>&1
date -u
