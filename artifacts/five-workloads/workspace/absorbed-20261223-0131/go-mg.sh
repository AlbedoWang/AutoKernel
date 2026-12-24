set -ux
dir=absorbed-20261223-0131
opts=(--no-gradient-accumulation-fusion --inference-dynamic-batching-buffer-size-gb 0.0709991455078125)
for n in 4 2; do
 bash queue.sh ab$n-mg-save bash $dir/n$n/mg_save.sh decode "${opts[@]}" || echo "save $n failed"
done
for t in A B;do
 for n in 4 2;do
  for mode in decode chunk;do
   routes="rep fuse"
   if [[ $t == B ]];then routes="fuse rep";fi
   for route in $routes;do
    script=mg.sh
    extra=()
    if [[ $route == fuse ]];then
      [[ $(cat logs/ab$n-mg-save.exit) == 0 ]] || continue
      script=mg_reload.sh
      extra=(--mla-down-proj-fusion)
    fi
    if [[ $t == B && $(cat logs/ab$n-A-mg-$mode-$route.exit) != 0 ]];then continue;fi
    bash queue.sh ab$n-$t-mg-$mode-$route bash $dir/n$n/$script $mode "${opts[@]}" "${extra[@]}" || echo "$n $mode $route failed"
   done
  done
 done
done
