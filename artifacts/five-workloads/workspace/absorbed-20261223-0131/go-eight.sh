set -ux
dir=absorbed-20261223-0131
for n in 4 2;do
 for f in weights.pt tokens.pt rotary.pt;do ln -s "$PWD/eight/$f" "$dir/n$n/$f";done
done
for t in A verify reference B;do
 for n in 4 2;do
  engines="ak ap"
  case $t in
   A) operation=benchmark;;
   B) operation=benchmark; engines="ap ak";;
   reference) operation=reference; engines="ak";;
   verify) operation=verify;;
  esac
  for e in $engines;do
   if [[ $t != A && $(cat logs/ab$n-A-eight-$e.exit) != 0 ]];then continue;fi
   if [[ $t == reference && $(cat logs/ab$n-verify-eight-ak.exit) != 0 ]];then continue;fi
   bash queue.sh ab$n-$t-eight-$e bash "$dir/eight.sh" $n $operation $e || true
  done
 done
done
