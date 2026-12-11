#!/bin/bash
# T0.2 step 1-2 (box, under flock ~/.gpu.lock; CPU-heavy build kept off anyone's timing): FlashAttention-3 with
# backward, same commit c3d14b2, in its own build copy ~/flash-attention-bwd (cp -a of ~/flash-attention, the
# box_setup clone at c3d14b2; ~/flash-attention and ~/flash-attention-titan untouched).
#   flags: TorchTitan's set (native_baselines/install_fa3_titan.sh) less ONLY BACKWARD -- disabled: FP16 FP8 SM80
#          HDIM96 HDIM256 LOCAL PAGEDKV SPLIT APPENDKV CLUSTER; built: BACKWARD, HDIM64, HDIM128, HDIM192, HDIMDIFF64,
#          HDIMDIFF192, VARLEN (softcap as before)
#   1  back up ak_env's and titan_env's flash_attn_3 (files + a wheel of them) to ~/fa3_rollback/<env>_before_fa3_bwd/
#      with rollback.txt (one command each)
#   2  pip wheel --no-build-isolation --no-deps of hopper/ with ak_env's python (torch 2.15.0+cu132, the same in
#      titan_env) -> ~/fa3_wheels/bwd/; on failure the full log is kept and ONE split build follows (BACKWARD +
#      HDIM128 on, HDIM192 / HDIMDIFF192 off) -> ~/fa3_wheels/bwd_split/, NOT installed (it would drop the forward
#      (192, 128) kernels the leaf table prices), and the step stops (exit 2)
#   3  the full build's wheel installed into ak_env and titan_env (uv pip install --no-deps --reinstall); the
#      installed _C.abi3.so sha256 checked against the wheel's in both
# Log: OUT/build.log (FA3_COMMIT, FA3_FLAGS, FA3_BUILD_SECONDS, wheel / .so sha256, install), OUT/fa3_build_full.log
# (the pip build output), OUT/fa3_build_split.log if the split build ran.  usage (box): bash build_fa3_bwd.sh OUT_DIR
set -u
O=$1; mkdir -p $O
unset LD_LIBRARY_PATH
UV=$HOME/.local/bin/uv
SRC=$HOME/flash-attention-bwd
PY=$HOME/ak_env/bin/python
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda} PATH=$HOME/ak_env/bin:$HOME/.local/bin:$PATH MAX_JOBS=${MAX_JOBS:-96}
so_of() { $1 -c 'import hashlib, os, flash_attn_interface as f; so = os.path.join(os.path.dirname(f.__file__), "flash_attn_3", "_C.abi3.so"); print(hashlib.sha256(open(so, "rb").read()).hexdigest(), so)'; }
backup() {  # backup ENV: files + wheel into ~/fa3_rollback/ENV_before_fa3_bwd
  local e=$1 sp=$HOME/$1/lib/python3.12/site-packages rb=$HOME/fa3_rollback/$1_before_fa3_bwd
  rm -rf $rb && mkdir -p $rb
  cp -a $sp/flash_attn_3 $sp/flash_attn_3-3.0.1.dist-info $sp/flash_attn_config.py $sp/flash_attn_interface.py $rb/
  $PY - $sp $rb <<'PY'
import os, sys, zipfile
sp, rb = sys.argv[1:3]
whl = os.path.join(rb, "flash_attn_3-3.0.1-cp310-abi3-linux_x86_64.whl")
with zipfile.ZipFile(whl, "w", zipfile.ZIP_DEFLATED) as z:
    for top in ("flash_attn_3", "flash_attn_3-3.0.1.dist-info", "flash_attn_config.py", "flash_attn_interface.py"):
        p = os.path.join(sp, top)
        files = [p] if os.path.isfile(p) else [os.path.join(d, f) for d, _, fs in os.walk(p) for f in fs if "__pycache__" not in d]
        for f in sorted(files):
            z.write(f, os.path.relpath(f, sp))
PY
  echo "$UV pip install --python $HOME/$e/bin/python --no-deps --reinstall $rb/flash_attn_3-3.0.1-cp310-abi3-linux_x86_64.whl" > $rb/rollback.txt
  echo "backup $e: $(sha256sum $rb/flash_attn_3/_C.abi3.so | cut -d' ' -f1) _C.abi3.so; wheel $(sha256sum $rb/*.whl | cut -d' ' -f1); rollback: $(cat $rb/rollback.txt)"
}
build() {  # build TAG WHEEL_DIR EXTRA_DISABLES...
  local tag=$1 wd=$2; shift 2
  cd $SRC/hopper && rm -rf build *.egg-info
  for f in FP16 FP8 SM80 HDIM96 HDIM256 LOCAL PAGEDKV SPLIT APPENDKV CLUSTER "$@"; do export FLASH_ATTENTION_DISABLE_$f=TRUE; done
  echo "FA3_BUILD[$tag]_FLAGS $(env | grep FLASH_ATTENTION_DISABLE | sort | tr '\n' ' ')"
  rm -rf $wd && mkdir -p $wd
  t0=$(date +%s); echo "FA3_BUILD[$tag]_START $(date -u +%FT%TZ)"
  $PY -m pip wheel --no-build-isolation --no-deps -v -w $wd . > $O/fa3_build_$tag.log 2>&1; rc=$?
  echo "FA3_BUILD[$tag]_EXIT $rc"; echo "FA3_BUILD[$tag]_SECONDS $(( $(date +%s) - t0 ))"
  for f in FP16 FP8 SM80 HDIM96 HDIM256 LOCAL PAGEDKV SPLIT APPENDKV CLUSTER "$@"; do unset FLASH_ATTENTION_DISABLE_$f; done
  cd $HOME
  return $rc
}
{
  echo "date: $(date -u +%FT%TZ)"; echo "host: $(hostname)"; nvcc --version 2>/dev/null | tail -2
  echo "== 1 backups"; backup ak_env; backup titan_env
  echo "ak_env before: $(so_of $HOME/ak_env/bin/python)"; echo "titan_env before: $(so_of $HOME/titan_env/bin/python)"
  echo "== 2 build"
  [ -d $SRC ] || cp -a $HOME/flash-attention $SRC
  echo "FA3_COMMIT $(git -C $SRC log -1 --format='%H %cd')"; echo "FA3_SRC_STATUS $(git -C $SRC status --short | tr '\n' ' ')"
  echo "FA3_SRC $SRC (cp -a of ~/flash-attention); submodule $(git -C $SRC submodule status | tr '\n' ' ')"
  if build full $HOME/fa3_wheels/bwd; then
    W=$(ls $HOME/fa3_wheels/bwd/flash_attn_3-*.whl)
    echo "FA3_WHEEL $W $(sha256sum $W | cut -d' ' -f1)"
    $PY - $W <<'PY'
import hashlib, sys, zipfile
z = zipfile.ZipFile(sys.argv[1])
so = z.read("flash_attn_3/_C.abi3.so")
print("FA3_SO_IN_WHEEL", hashlib.sha256(so).hexdigest(), len(so), "bytes")
print("FA3_WHEEL_CONFIG", [l for l in z.read("flash_attn_config.py").decode().splitlines() if "CONFIG" in l][0])
PY
    echo "== 3 install"
    for e in ak_env titan_env; do
      (cd $HOME && $UV pip install --python $HOME/$e/bin/python --no-deps --reinstall $W); echo "uv exit $?"
      echo "$e after: $(so_of $HOME/$e/bin/python)"
      (cd $HOME && $HOME/$e/bin/python -c 'import flash_attn_config as c; print("BACKWARD disabled:", c.CONFIG["build_flags"]["FLASHATTENTION_DISABLE_BACKWARD"], "HDIM192 disabled:", c.CONFIG["build_flags"]["FLASHATTENTION_DISABLE_HDIM192"], "HDIMDIFF192 disabled:", c.CONFIG["build_flags"]["FLASH_ATTENTION_DISABLE_HDIMDIFF192"])')
    done
    echo "BUILD_RESULT full_ok_installed"
  else
    echo "full build FAILED; last 60 lines of its log:"; tail -60 $O/fa3_build_full.log
    if build split $HOME/fa3_wheels/bwd_split HDIM192 HDIMDIFF192; then echo "BUILD_RESULT full_failed_split_ok_not_installed"
    else echo "BUILD_RESULT full_failed_split_failed"; fi
    exit 2
  fi
} > $O/build.log 2>&1
