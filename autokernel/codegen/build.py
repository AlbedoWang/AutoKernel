"""Compile generated CUDA sources into shared libraries: nvcc -arch=sm_90a, CUTLASS 3.x / 4.x
headers, the AutoKernel device runtime; cached by sha1(source, flags, nvcc version).  Loaded with ctypes (no
Python.h / torch ABI), so a kernel library is independent of the torch build."""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import shutil
import subprocess
import time

from autokernel.codegen.locations import RT
VERSION = "autokernel-1"            # part of every build cache key


def nvcc():
    for c in (os.environ.get("CUDA_HOME", "") + "/bin/nvcc", "/home/kaijian/cuda-12.8/bin/nvcc", shutil.which("nvcc") or ""):
        if c and os.path.exists(c):
            return c
    raise FileNotFoundError("nvcc not found (set CUDA_HOME)")


def find_cutlass():
    for c in (os.environ.get("AK_CUTLASS", ""), os.path.expanduser("~/baselines/mirage/deps/cutlass/include"),
              os.path.expanduser("~/.cache/autokernel/cutlass/include")):
        if c and os.path.exists(os.path.join(c, "cutlass", "version.h")):
            return c
    return None


def cache_dir():
    d = os.environ.get("AK_CACHE", os.path.expanduser("~/.cache/autokernel"))
    os.makedirs(d, exist_ok=True)
    return d


def _nvcc_version(nv):
    return subprocess.run([nv, "--version"], capture_output=True, text=True).stdout.strip().splitlines()[-1]


def compile_so(src_path, extra=(), name=None, cutlass=False):
    """returns the path of the compiled .so (cached).  Raises RuntimeError with nvcc's output on failure."""
    nv = nvcc()
    src = open(src_path).read()
    flags = ["-std=c++17", "-O3", "-DNDEBUG", "-arch=sm_90a", "--expt-relaxed-constexpr", "--expt-extended-lambda", "-Xptxas=-v",
             "-Xcompiler=-fPIC", "-Xcompiler=-fvisibility=hidden", "-shared", "-lcuda", f"-I{RT}",
             f"-I{os.path.dirname(os.path.abspath(src_path))}"]
    if cutlass:
        cl = find_cutlass()
        if cl is None:
            raise FileNotFoundError("CUTLASS headers not found (AK_CUTLASS)")
        flags += [f"-I{cl}", f"-I{os.path.join(os.path.dirname(cl), 'tools', 'util', 'include')}"]
    flags += list(extra)
    flags += os.environ.get("AK_NVCC_EXTRA", "").split()        # debugging builds (e.g. -DAK_SPIN_DEBUG): own cache keys
    rt_src = "".join(open(os.path.join(RT, f)).read() for f in sorted(os.listdir(RT)) if f.endswith((".cuh", ".h")))
    # headers of the extra include dirs (codegen/skel/*.cuh): an edited skeleton must not reuse a stale binary
    for d in [x[2:] for x in extra if x.startswith("-I")]:
        if os.path.isdir(d):
            rt_src += "".join(open(os.path.join(d, f)).read() for f in sorted(os.listdir(d)) if f.endswith((".cuh", ".h")))
    key = hashlib.sha1((VERSION + src + rt_src + " ".join(flags) + _nvcc_version(nv)).encode()).hexdigest()[:16]
    base = os.path.join(cache_dir(), (name or os.path.splitext(os.path.basename(src_path))[0]) + "_" + key)
    so = base + ".so"
    if os.path.exists(so):
        return so
    t0 = time.time()
    import threading
    tmp = f"{so}.{os.getpid()}.{threading.get_ident()}.tmp"     # ranks / compile threads may build the same key at once
    r = subprocess.run([nv, src_path, "-o", tmp] + flags, capture_output=True, text=True)
    meta = dict(src=src_path, flags=flags, secs=time.time() - t0, rc=r.returncode, stderr=r.stderr[-4000:])
    json.dump(meta, open(base + ".json", "w"), indent=1)
    if r.returncode != 0:
        raise RuntimeError(f"nvcc failed ({src_path}):\n{r.stderr[-4000:]}")
    if os.path.exists(so):                            # another builder of the same key finished first
        os.remove(tmp)
    else:
        os.replace(tmp, so)
    meta["resources"] = _ptxas_resources(r.stderr)
    meta["stderr"] = ""                                 # the ptxas report is kept parsed only
    json.dump(meta, open(base + ".json", "w"), indent=1)
    return so


def _ptxas_resources(text):
    """per kernel function from `ptxas -v`: registers, spill stores / loads, stack frame bytes"""
    import re
    out, fn = {}, None
    for ln in text.splitlines():
        m = re.search(r"Compiling entry function '([^']+)'", ln) or re.search(r"Function properties for (\S+)", ln)
        if m:
            fn = m.group(1)
            out.setdefault(fn, {})
        if fn is None:
            continue
        m = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", ln)
        if m:
            out[fn].update(stack=int(m.group(1)), spill_st=int(m.group(2)), spill_ld=int(m.group(3)))
        m = re.search(r"Used (\d+) registers", ln)
        if m:
            out[fn]["reg"] = int(m.group(1))
    return out


def resources(so):
    """per kernel function resource usage recorded when `so` was compiled (ptxas -v); None if not recorded"""
    try:
        return json.load(open(so[: -len(".so")] + ".json")).get("resources")
    except (OSError, ValueError):
        return None


def load(src_path, **kw):
    return ctypes.CDLL(compile_so(src_path, **kw))
