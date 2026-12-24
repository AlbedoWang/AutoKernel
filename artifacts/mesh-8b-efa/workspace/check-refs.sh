set -euo pipefail
host=ak-efa0
while true; do
  status=$(ssh "$host" "cd ak-8b-run; if test -e $1.exit; then cat $1.exit; else echo running; fi")
  case "$status" in
    running) sleep 8;;
    0) break;;
    *) echo "verification failed $status";exit 1;;
  esac
done
date -u
bash lonode.sh "$2" "$3" "refs.sh $4"
