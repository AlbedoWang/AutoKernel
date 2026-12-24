set -eu
host=ak-efa0
rsync -az -e "ssh" "$1"/ "$host":ak-8b-run/
ssh "$host" "cd ak-8b-run && test ! -e $2.log && (nohup bash -c 'bash $3 >$2.log 2>&1; echo \$? >$2.exit' >$2.boot 2>&1 </dev/null & echo \$!)"
