set -ux
dir=absorbed-20261223-0131
for n in 2 4;do
 for f in tt-raw c8-rotary.pt;do ln -s "$PWD/$f" "$dir/n$n/$f";done
done
for t in A B;do
 for n in 2 4;do
  for x in four lora;do
   engines="ak ap"
   if [[ $t == B ]];then engines="ap ak";fi
   for e in $engines;do
    if [[ $t == B && $(cat logs/ab$n-A-$x-$e.exit) != 0 ]];then continue;fi
    bash queue.sh ab$n-$t-$x-$e bash "$dir/four.sh" $n $x $e $t || true
   done
  done
 done
done
