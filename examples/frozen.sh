# Validate the freeze before allocating output directories or launching workers.
set -euo pipefail
workload=$(cd "$(dirname "$0")" && pwd -P)
examples_dir=$(cd "$workload/../../.." && pwd -P)
run=$PWD
test "$(cat run.exit)" = 0
sha256sum --quiet -c inputs.sha256 frozen.sha256
test "$(cat workload)" = "${workload#"$examples_dir/"}"
(cd "$examples_dir" && sha256sum --quiet -c "$run/drivers.sha256")
