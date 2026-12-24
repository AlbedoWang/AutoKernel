set -ex
dir=absorbed-20261223-0131/n8
ln -s ../../expert-20261222-2335/mcore-state "$dir/mcore-state"
opts=(decode --no-gradient-accumulation-fusion --inference-dynamic-batching-buffer-size-gb 0.0709991455078125)
for t in A A-fuse B-fuse B profile;do
  case $t in
    *fuse) bash queue.sh ab8-$t-decode bash $dir/mg_reload.sh "${opts[@]}" --mla-down-proj-fusion || true;;
    profile) bash queue.sh ab8-$t-decode bash $dir/mg_profile.sh "${opts[@]}" || true;;
    *) bash queue.sh ab8-$t-decode bash $dir/mg.sh "${opts[@]}" || true;;
  esac
done
