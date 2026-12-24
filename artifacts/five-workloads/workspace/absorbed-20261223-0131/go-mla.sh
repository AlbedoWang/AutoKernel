set -ux
dir=absorbed-20261223-0131
for n in 2 4;do
 for x in decode chunk;do
  for f in rotary.pt cache.pt; do ln -s "$PWD/$x/$f" "$dir/n$n/$x/$f";done
 done
done
for t in A B;do
 for n in 2 4;do
  for x in decode chunk;do
   engines="ak sdpa fa3"
   if [[ $t == B ]];then engines="fa3 sdpa ak";fi
   for e in $engines;do
    if [[ $t == B && $(cat logs/ab$n-A-$x-$e.exit) != 0 ]];then continue;fi
    if [[ $e == ak && ! -s $dir/n$n/$x/winner.json ]];then continue;fi
    bash queue.sh ab$n-$t-$x-$e bash "$dir/mla.sh" $n $x $e $t || true
   done
  done
 done
done
