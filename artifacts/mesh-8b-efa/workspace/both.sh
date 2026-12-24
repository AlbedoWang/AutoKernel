set -euo pipefail
ips=(ak-efa0 ak-efa1)
base=ak-8b-run
for rank in 0 1;do
 (
 host=${ips[rank]}
 if test "$1" != "-";then
 rsync -az --stats -e "ssh" "$1"/ "$host:$base/" >"logs/$2-$rank.rsync"
 fi
 ssh "$host" "cd $base && test ! -e $2.log && (nohup bash -c 'bash $3 $rank ${*:4} >$2.log 2>&1; echo \$? >$2.exit' >$2.boot 2>&1 </dev/null & echo \$!)"
 ) &
 pids+=($!)
done
for pid in "${pids[@]}";do wait "$pid";done
