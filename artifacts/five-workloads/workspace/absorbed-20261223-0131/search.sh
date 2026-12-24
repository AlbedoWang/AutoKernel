set -eu
n=$1
x=$2
cd n$n
root=$PWD
date -u +%s.%N
trap 'echo $? > "$root/$x/search.exit"; date -u +%s.%N' EXIT
if [[ $x == eight ]]; then bash run8.sh;exit;fi
source ./env.sh "$x/metered"
case $x in
 decode|chunk) "$py" -u -m proto.ir_study.h100_anchor.e2e "$root/$x/search" --case C7 --mesh "$n" --search-only;;
 four|lora) cd ..; "$py" -u solve.py;;
esac
