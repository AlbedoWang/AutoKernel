#!/bin/bash
# FA3 step 1 (coordinator 2026-12-10): the SAME FlashAttention-3 binary as TorchTitan's into ak_env.  titan_env's
# flash_attn_3 (c3d14b2, ~/flash-attention-titan: ak_env's build flags less VARLEN / HDIM192 / HDIMDIFF192, forward only;
# native_baselines/install_fa3_titan.sh, env/fa3_titan.txt) was built by uv into a wheel whose unpacked copy is uv's
# cache archive ARCH (titan_env's install log: fa3_titan_build.log "Failed to reflink .../archive-v0/2kjVmg8UttaWLxFL").
# No rebuild: that archive, checked byte-equal to titan_env's installed files, is zipped back into its wheel and
# installed into ak_env (uv pip install --no-deps --reinstall).  Before: ak_env's flash_attn_3 copied to ROLLBACK (files
# and a wheel of them) -- restore with: uv pip install --python ~/ak_env/bin/python --no-deps --reinstall ROLLBACK/*.whl
# Around it, from the repository copy in $PWD (unchanged HEAD code): calib_micro.py leaf --check on the fa3_qv check
# calls (mla_leaf/calls/check_calls.json; 10 calls x whole / regional = 20 verdicts) before and after, each summarized
# by mla_leaf/box/summary.py.  Run under flock ~/.gpu.lock (another agent's batches use ak_env).
# usage (box, repo copy root): bash install_fa3.sh OUT_DIR
set -u
O=$1; mkdir -p $O
unset LD_LIBRARY_PATH
export PATH=$HOME/ak_env/bin:$PATH PYTHONHASHSEED=0 AK_MACHINE=h100x8 PYTHONDONTWRITEBYTECODE=1
SP=$HOME/ak_env/lib/python3.12/site-packages
TSP=$HOME/titan_env/lib/python3.12/site-packages
ARCH=$HOME/.cache/uv/archive-v0/2kjVmg8UttaWLxFL
ROLLBACK=$HOME/fa3_rollback/ak_env_before_titan_fa3
WHL=$HOME/fa3_wheels/titan/flash_attn_3-3.0.1-cp310-abi3-linux_x86_64.whl
RL=proto/ir_study/ir_c/results/search/h100_calib/mla_leaf
UV=$HOME/.local/bin/uv
date -u +LOCK_ACQUIRED_%FT%TZ >> $O/lock.txt
check() {  # check TAG: the fa3_qv numerics check with the ak_env installed now
  proto/ir_study/h100_anchor/run.sh $O/check_$1.log timeout 1800 torchrun --nproc_per_node=8 \
    -m proto.ir_study.h100_anchor.calib_micro leaf $O/check_$1.json $RL/calls/check_calls.json --check > /dev/null
  echo "exit: $?" >> $O/check_$1.log
  mkdir -p $O/sum_$1/check && cp $O/check_$1.json $O/sum_$1/check/check.json
  python3 -I $RL/box/summary.py $O/sum_$1 check > $O/check_$1_summary.log 2>&1; echo "summary exit: $?" >> $O/check_$1_summary.log
}
fa3info() {  # fa3info TAG: what ak_env imports (outside any FA3 source tree)
  (cd $HOME && python -c 'import flash_attn_interface as f, flash_attn_config as c, importlib.metadata as m, hashlib, os
so = os.path.join(os.path.dirname(f.__file__), "flash_attn_3", "_C.abi3.so")
print("interface", f.__file__, "version", m.version("flash_attn_3"))
print("_C.abi3.so", so, hashlib.sha256(open(so, "rb").read()).hexdigest(), os.path.getsize(so))
print("build_flags", c.CONFIG["build_flags"])') > $O/fa3_$1.txt 2>&1
}
fa3info before
check before
{
  echo "date: $(date -u +%FT%TZ)"
  echo "== titan_env install (the source of the binary)"; cat $TSP/flash_attn_3-3.0.1.dist-info/direct_url.json; echo
  echo "== sha256 titan_env installed files vs uv archive"
  for f in flash_attn_3/_C.abi3.so flash_attn_3/__init__.py flash_attn_3/flash_attn_config.py flash_attn_3/flash_attn_interface.py flash_attn_config.py flash_attn_interface.py; do
    a=$(sha256sum $TSP/$f | cut -d' ' -f1); b=$(sha256sum $ARCH/$f | cut -d' ' -f1)
    echo "$f titan $a archive $b $([ $a = $b ] && echo EQUAL || echo DIFFERENT)"
  done
  echo "== rollback copy of ak_env's flash_attn_3 -> $ROLLBACK"
  rm -rf $ROLLBACK && mkdir -p $ROLLBACK
  cp -a $SP/flash_attn_3 $SP/flash_attn_3-3.0.1.dist-info $SP/flash_attn_config.py $SP/flash_attn_interface.py $ROLLBACK/
  python - $SP $ROLLBACK <<'PY'
import os, sys, zipfile
sp, rb = sys.argv[1:3]
whl = os.path.join(rb, "flash_attn_3-3.0.1-cp310-abi3-linux_x86_64.whl")
with zipfile.ZipFile(whl, "w", zipfile.ZIP_DEFLATED) as z:
    for top in ("flash_attn_3", "flash_attn_3-3.0.1.dist-info", "flash_attn_config.py", "flash_attn_interface.py"):
        p = os.path.join(sp, top)
        files = [p] if os.path.isfile(p) else [os.path.join(d, f) for d, _, fs in os.walk(p) for f in fs if "__pycache__" not in d]
        for f in sorted(files):
            z.write(f, os.path.relpath(f, sp))
print("rollback wheel", whl)
PY
  sha256sum $ROLLBACK/flash_attn_3/_C.abi3.so $ROLLBACK/*.whl
  echo "== the titan wheel from the uv archive -> $WHL"
  mkdir -p $(dirname $WHL)
  python - $ARCH $WHL <<'PY'
import os, sys, zipfile
arch, whl = sys.argv[1:3]
with zipfile.ZipFile(whl, "w", zipfile.ZIP_DEFLATED) as z:
    for d, _, fs in os.walk(arch):
        for f in sorted(fs):
            z.write(os.path.join(d, f), os.path.relpath(os.path.join(d, f), arch))
print("wheel", whl, sorted(zipfile.ZipFile(whl).namelist()))
PY
  sha256sum $WHL
  echo "== install"
  cd $HOME && $UV pip install --python $HOME/ak_env/bin/python --no-deps --reinstall $WHL; echo "uv exit $?"
  sha256sum $SP/flash_attn_3/_C.abi3.so $TSP/flash_attn_3/_C.abi3.so
} > $O/install.log 2>&1
cd - > /dev/null
fa3info after
check after
date -u +BATCH_END_%FT%TZ >> $O/lock.txt
date -u +%FT%TZ > $O/DONE
