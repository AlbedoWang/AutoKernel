set -ux
dir=absorbed-20261223-0131
for n in 2 4;do ln -s "$PWD/expert-20261222-2335/weights" "$dir/n$n/weights";done
for t in A B;do
 for cfg in four_tp lora_tp four_async eight_tp eight_async four_cp2 four_cp8;do
  for n in 4 2 8;do
   if [[ $n == 8 && $cfg != lora_tp || $n == 2 && $cfg == four_cp2 ]];then continue;fi
   if [[ $t == B && $(cat logs/ab$n-A-tt-$cfg.exit) != 0 ]];then continue;fi
   case $cfg in
    eight*) mod=tt_time;;
    lora*) mod=tt_lora;;
    *) mod=tt_events;;
   esac
   bash queue.sh ab$n-$t-tt-$cfg bash $dir/n$n/tt.sh $cfg $mod || true
  done
 done
done
