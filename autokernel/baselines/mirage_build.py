"""Build and launch Mirage µGraph kernels (the MirageProvider's kernels: search/mirage.py).

The µGraph structures are the ones Mirage's search found for these ops (norm_linear, gated_mlp, lora, attention K1);
the shape knobs (grid / for-loop range; Hopper: warp groups x pipeline stages) come from the tuned rows the provider
reads.  Numerics are Mirage's: bf16 graphs with bf16 smem accumulators, RMS without eps, softmax without max
subtraction.

Isolation: graph construction + transpile + nvcc run in a CPU-only subprocess (this file run as a script with
`_worker <specs.json>`; Mirage C++ asserts abort that process only); the calling process only dlopens the cached .so.
Cache: $AK_MIRAGE_CACHE (default ~/.cache/ak_mirage): <sha>.so / <sha>.json.
Env: AK_MIRAGE_ROOT (mirage source dir), AK_MIRAGE_SITE (site-packages with z3), AK_MIRAGE_NVCC, AK_MIRAGE_JOBS,
AK_MIRAGE_WORKER_PY (the worker's interpreter: Mirage's own environment)."""
import concurrent.futures as cf
import hashlib
import json
import os
import shutil
import subprocess
import sys
import sysconfig
import time


VERSION = "bl_mirage-5"

HOME = os.path.expanduser("~")

CACHE = os.environ.get("AK_MIRAGE_CACHE", os.path.join(HOME, ".cache", "ak_mirage"))

_ROOTS = [os.environ.get("AK_MIRAGE_ROOT", ""), f"{HOME}/baselines/mirage", f"{HOME}/baselines/mirage_src"]

_SITES = [os.environ.get("AK_MIRAGE_SITE", ""), f"{HOME}/baselines/mpk_env/lib/python3.12/site-packages",
          f"{HOME}/baselines/mirage_new/lib/python3.12/site-packages",
          f"{HOME}/baselines/mirage_env/lib/python3.12/site-packages"]

def _import_mirage():
    try:
        import mirage  # noqa: F401
        return sys.modules["mirage"]
    except ImportError:
        pass
    try:
        import z3  # noqa: F401
    except ImportError:
        import importlib.util
        for sp in _SITES:
            init = os.path.join(sp, "z3", "__init__.py") if sp else ""
            if init and os.path.exists(init):
                spec = importlib.util.spec_from_file_location(
                    "z3", init, submodule_search_locations=[os.path.dirname(init)])
                mod = importlib.util.module_from_spec(spec)
                sys.modules["z3"] = mod
                spec.loader.exec_module(mod)
                break
    for r in _ROOTS:
        if r and os.path.exists(os.path.join(r, "python", "mirage", "__init__.py")):
            sys.path.append(os.path.join(r, "python"))
            break
    import mirage
    return mirage

def _py_include():
    scheme = sysconfig.get_default_scheme() if hasattr(sysconfig, "get_default_scheme") else "posix_prefix"
    return sysconfig.get_paths(scheme="posix_prefix" if scheme == "posix_local" else scheme)["include"]

def _worker_python():
    """Interpreter for the compile worker: Mirage's own env (has graphviz/z3/...); the .so is
    built against the *harness* interpreter's Python.h (AK_MIRAGE_PYINC), same 3.12 ABI."""
    for p in (os.environ.get("AK_MIRAGE_WORKER_PY", ""), f"{HOME}/baselines/mpk_env/bin/python",
              f"{HOME}/baselines/mirage_new/bin/python", f"{HOME}/baselines/mirage_env/bin/python"):
        if p and os.path.exists(p):
            return p
    return sys.executable

def _nvcc():
    cands = [os.environ.get("AK_MIRAGE_NVCC", "")]
    if os.environ.get("CUDA_HOME"):
        cands.append(os.path.join(os.environ["CUDA_HOME"], "bin", "nvcc"))
    cands += [shutil.which("nvcc") or "", f"{HOME}/cuda-12.8/bin/nvcc", "/usr/local/cuda-12.8/bin/nvcc",
              "/usr/local/cuda/bin/nvcc"]
    for c in cands:
        if c and os.path.exists(c):
            return c
    raise RuntimeError("nvcc not found (set AK_MIRAGE_NVCC)")

def _arch(cc):
    """(default Mirage transpiler target_cc, nvcc arch flags) for the device cc."""
    if cc == 90:
        return 90, ["-arch=sm_90a", "-gencode=arch=compute_90a,code=sm_90a"]
    if cc == 100:
        return 100, ["-arch=sm_100a", "-gencode=arch=compute_100a,code=sm_100a"]
    if cc >= 110:     # consumer Blackwell (sm_120): Mirage's Hopper/B200 paths need wgmma/tcgen05
        return 86, [f"-gencode=arch=compute_{cc},code=sm_{cc}"]
    return cc, [f"-gencode=arch=compute_{cc},code=sm_{cc}"]

def _new_graph(mi):
    return mi.KNGraph(mi.core.CyKNGraph(disable_fingerprint=True))

def _dt(mi, s):
    return {"bf16": mi.bfloat16, "fp16": mi.float16}[s]

def _ax(cond, v):
    return v if cond else -1

def _bd(p):
    """Block dim: 128 threads (Ampere path); Hopper path requires (producer + consumer warp
    groups) x 128 threads whenever forloop_range > 1 (transpiler_tb_hopper.cc config check)."""
    return (128 * p.get("nwg", 1) if p.get("tcc", p["cc"]) >= 90 else 128, 1, 1)

def _g_attn_k1(mi, p):
    """Mirage GQA K1. Q (BH,M,D), K as (BH,D,n), V (BH,n,E); grid (BH,S,Z)."""
    BH, M, D, E, n, S, T, Z = (p[k] for k in ("BH", "M", "D", "E", "n", "S", "T", "Z"))
    dt = _dt(mi, p["dtype"])
    g = _new_graph(mi)
    Q = g.new_input(dims=(BH, M, D), strides=tuple(p["qstr"]), dtype=dt)
    K = g.new_input(dims=(BH, D, n), strides=tuple(p["kstr"]), dtype=dt)
    V = g.new_input(dims=(BH, n, E), strides=tuple(p["vstr"]), dtype=dt)
    tb = mi.new_threadblock_graph(grid_dim=(BH, S, Z), block_dim=_bd(p),
                                  forloop_range=n // (S * T), reduction_dimx=E)
    bQ = tb.new_input(dtensor=Q, input_map=(0, -1, _ax(Z > 1, 1)), forloop_dim=-1)
    bK = tb.new_input(dtensor=K, input_map=(0, _ax(S > 1, 2), -1), forloop_dim=2)
    bV = tb.new_input(dtensor=V, input_map=(0, _ax(S > 1, 1), -1), forloop_dim=1)
    # softmax scale: "q" = mul_scalar on the Q tile; "none" = caller passes pre-scaled Q.
    # ("s" = mul_scalar on the scores is silently DROPPED by Mirage 0.2.4's matmul-epilogue
    #  fusion, which only fuses exp -> wrong results; kept for reference only.)
    sc = p.get("sc", "q")
    if sc == "q":
        bQ = tb.mul_scalar(bQ, p["scale"])
    bA = tb.matmul(bQ, bK)
    if sc == "s":
        bA = tb.mul_scalar(bA, p["scale"])
    bE = tb.exp(bA)
    bS = tb.matmul(bE, bV)
    o1 = tb.forloop_accum(bS)
    # ΣE: reduced in K1 ("sum": paper Fig. GQA graph) or kept per column ("nored": the
    # graph Mirage's search saved for GQA bs1/bs8), summed in K2
    o2 = tb.forloop_accum(bE, "sum" if p.get("es", "sum") == "sum" else None)
    omap = (0, _ax(S > 1, 2), _ax(Z > 1, 1))
    tb.new_output(stensor=o1, output_map=omap)
    tb.new_output(stensor=o2, output_map=omap)
    O = g.customized([Q, K, V], tb)
    g.mark_output(O[0])
    g.mark_output(O[1])
    return g, [tuple(p["qstr"]), tuple(p["kstr"]), tuple(p["vstr"])]

def _mm_maps(M, N, BM, BN):
    gx, gy = N // BN, M // BM
    return gx, gy, (-1, _ax(gy > 1, 0), -1), (_ax(gx > 1, 1), -1, -1), (_ax(gx > 1, 1), _ax(gy > 1, 0), -1)

def _g_norm_linear(mi, p):
    """Mirage RMSNorm(+G)+Linear: forloop over k: accum (X∘G)·W, accum rms(X); div."""
    M, K, N, BM, BN, TK = (p[k] for k in ("M", "K", "N", "BM", "BN", "TK"))
    dt = _dt(mi, p["dtype"])
    g = _new_graph(mi)
    X = g.new_input(dims=(M, K), strides=(K, 1), dtype=dt)
    Gm = g.new_input(dims=(1, K), strides=(K, 1), dtype=dt)
    W = g.new_input(dims=(K, N), strides=(N, 1), dtype=dt)
    gx, gy, xmap, wmap, omap = _mm_maps(M, N, BM, BN)
    tb = mi.new_threadblock_graph(grid_dim=(gx, gy, 1), block_dim=_bd(p), forloop_range=K // TK,
                                  reduction_dimx=64)
    tX = tb.new_input(dtensor=X, input_map=xmap, forloop_dim=1)
    tG = tb.new_input(dtensor=Gm, input_map=(-1, -1, -1), forloop_dim=1)
    tW = tb.new_input(dtensor=W, input_map=wmap, forloop_dim=0)
    tM = tb.matmul(tb.mul(tX, tG), tW)
    aM = tb.forloop_accum(tM)
    aX = tb.forloop_accum(tX, "rms")
    tb.new_output(stensor=tb.div(aM, aX), output_map=omap)
    O = g.customized([X, Gm, W], tb)
    g.mark_output(O[0], (N, 1))                              # row-major output, like torch.mm
    return g, [(K, 1), (K, 1), (N, 1)]

def _g_gated_mlp(mi, p):
    """Mirage GatedMLP: forloop over k: accum X·W1, X·W2; silu(a1)*a2."""
    M, K, N, BM, BN, TK = (p[k] for k in ("M", "K", "N", "BM", "BN", "TK"))
    dt = _dt(mi, p["dtype"])
    g = _new_graph(mi)
    X = g.new_input(dims=(M, K), strides=(K, 1), dtype=dt)
    W1 = g.new_input(dims=(K, N), strides=(N, 1), dtype=dt)
    W2 = g.new_input(dims=(K, N), strides=(N, 1), dtype=dt)
    gx, gy, xmap, wmap, omap = _mm_maps(M, N, BM, BN)
    tb = mi.new_threadblock_graph(grid_dim=(gx, gy, 1), block_dim=_bd(p), forloop_range=K // TK,
                                  reduction_dimx=64)
    tX = tb.new_input(dtensor=X, input_map=xmap, forloop_dim=1)
    t1 = tb.new_input(dtensor=W1, input_map=wmap, forloop_dim=0)
    t2 = tb.new_input(dtensor=W2, input_map=wmap, forloop_dim=0)
    a1 = tb.forloop_accum(tb.matmul(tX, t1))
    a2 = tb.forloop_accum(tb.matmul(tX, t2))
    tb.new_output(stensor=tb.mul(tb.silu(a1), a2), output_map=omap)
    O = g.customized([X, W1, W2], tb)
    g.mark_output(O[0], (N, 1))
    return g, [(K, 1), (N, 1), (N, 1)]

def _g_lora(mi, p):
    """Mirage LoRA: forloop over k: accum X_c·W_c + (X_c·A_c)·B."""
    M, K, N, R, BM, BN, TK = (p[k] for k in ("M", "K", "N", "R", "BM", "BN", "TK"))
    dt = _dt(mi, p["dtype"])
    g = _new_graph(mi)
    X = g.new_input(dims=(M, K), strides=(K, 1), dtype=dt)
    W = g.new_input(dims=(K, N), strides=(N, 1), dtype=dt)
    A = g.new_input(dims=(K, R), strides=(R, 1), dtype=dt)
    B = g.new_input(dims=(R, N), strides=(N, 1), dtype=dt)
    gx, gy, xmap, wmap, omap = _mm_maps(M, N, BM, BN)
    tb = mi.new_threadblock_graph(grid_dim=(gx, gy, 1), block_dim=_bd(p), forloop_range=K // TK,
                                  reduction_dimx=64)
    tX = tb.new_input(dtensor=X, input_map=xmap, forloop_dim=1)
    tW = tb.new_input(dtensor=W, input_map=wmap, forloop_dim=0)
    tA = tb.new_input(dtensor=A, input_map=(-1, -1, -1), forloop_dim=0)
    tB = tb.new_input(dtensor=B, input_map=wmap, forloop_dim=-1)
    # the saved Mirage LoRA graph (lora.json): add(X·W, (X·A)·B) then accum, all in-loop;
    # with forloop over k this is exact by linearity: Σ_c (X_c A_c) B = (X A) B
    tE = tb.matmul(tb.matmul(tX, tA), tB)
    tb.new_output(stensor=tb.forloop_accum(tb.add(tb.matmul(tX, tW), tE)), output_map=omap)
    O = g.customized([X, W, A, B], tb)
    g.mark_output(O[0], (N, 1))
    return g, [(K, 1), (N, 1), (R, 1), (N, 1)]

_BUILDERS = {"attn_k1": _g_attn_k1, "norm_linear": _g_norm_linear,
             "gated_mlp": _g_gated_mlp, "lora": _g_lora}

_KV = {"lora": 2}      # per-builder revisions (lora: in-loop form)

def _key(spec):
    kv = f"|kv{_KV[spec['kind']]}" if spec["kind"] in _KV else ""
    return hashlib.sha1((VERSION + kv + json.dumps(spec, sort_keys=True)).encode()).hexdigest()[:24]

def _paths(spec):
    k = _key(spec)
    return os.path.join(CACHE, k + ".so"), os.path.join(CACHE, k + ".json")

def _worker(specs_file):
    """Subprocess: build+transpile every spec first (a Mirage C++ abort then leaves no nvcc
    running), then nvcc in parallel. Writes <key>.json (+ .so)."""
    specs = json.load(open(specs_file))
    mi = _import_mirage()
    from mirage.kernel import HARD_CODE, get_key_paths
    from mirage.utils import get_shared_memory_capacity
    _, inc, deps = get_key_paths()
    py_inc = os.environ.get("AK_MIRAGE_PYINC") or _py_include()
    nvcc = _nvcc()
    jobs = []
    for spec in specs:
        so, meta = _paths(spec)
        if os.path.exists(meta):
            continue
        open(meta + ".inprogress", "w").close()          # if we abort here, parent marks it failed
        try:
            tcc, flags = _arch(spec["cc"])
            tcc = spec.get("tcc", tcc)
            g, strides = _BUILDERS[spec["kind"]](mi, spec)
            kw = dict(target_cc=tcc, input_strides=[list(s) for s in strides])
            if tcc >= 90:
                kw.update(num_warp_groups=spec.get("nwg", 2), pipeline_stages=spec.get("stages", 2))
            res = mi.generate_cuda_program(g.cygraph, **kw)
            if not res["code"]:
                json.dump(dict(error="transpile error (Mirage returned no code: layout/config/smem)",
                               spec=spec), open(meta, "w"))
                os.remove(meta + ".inprogress")
                continue
            info = dict(buf_size=res["buf_size"], max_smem_size=res["max_smem_size"],
                        profiler_buf_size=res.get("profiler_buf_size", 0),
                        output_directives=res["output_directives"], spec=spec)
            cap = get_shared_memory_capacity(tcc)
            if res["max_smem_size"] > cap:
                info["error"] = f"smem {res['max_smem_size']} > {cap}"
                json.dump(info, open(meta, "w"))
                os.remove(meta + ".inprogress")
                continue
            cu = so[:-3] + ".cu"
            with open(cu, "w") as f:
                f.write(res["code"] + HARD_CODE)
            cmd = [nvcc, cu, "-O3", f"-I{py_inc}", f"-I{os.path.join(inc, 'mirage/transpiler/runtime')}",
                   f"-I{os.path.join(deps, 'cutlass/include')}"] + flags + [
                   "-DMIRAGE_BACKEND_USE_CUDA", "-shared", "-std=c++17", "-use_fast_math", "-lcublas",
                   "-Xcompiler=-fPIC", "--expt-relaxed-constexpr", "-o", so + f".tmp{os.getpid()}"]
            jobs.append((cmd, so, meta, info))
        except Exception as e:  # noqa: BLE001
            json.dump(dict(error=f"build: {type(e).__name__}: {str(e)[:300]}", spec=spec), open(meta, "w"))
        if os.path.exists(meta + ".inprogress"):
            os.remove(meta + ".inprogress")
    pool = cf.ThreadPoolExecutor(int(os.environ.get("AK_MIRAGE_JOBS", min(32, os.cpu_count() or 8))))
    for f in [pool.submit(_nvcc_job, *j) for j in jobs]:
        f.result()

def _run_group(cmd, timeout, **kw):
    """subprocess.run in its own session; the whole group is killed afterwards, so a timed-out
    or crashed child leaves no orphaned nvcc behind. Raises TimeoutExpired like run()."""
    p = subprocess.Popen(cmd, start_new_session=True, **kw)
    try:
        out, err = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, 9)
        p.communicate()
        raise
    finally:
        try:
            os.killpg(p.pid, 9)
        except (ProcessLookupError, PermissionError):
            pass
    return subprocess.CompletedProcess(cmd, p.returncode, out, err)

def _nvcc_job(cmd, so, meta, info):
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode == 0:
        os.replace(cmd[-1], so)
        info["compile_s"] = round(time.time() - t0, 1)
    else:
        info["error"] = "nvcc: " + (r.stderr or r.stdout)[-1500:]
    tmp = meta + f".tmp{os.getpid()}"
    json.dump(info, open(tmp, "w"))
    os.replace(tmp, meta)

def compile_specs(specs, timeout=3600):
    """Ensure artifacts for specs exist (compiling missing ones in CPU-only subprocesses)."""
    os.makedirs(CACHE, exist_ok=True)
    todo = [s for s in specs if not os.path.exists(_paths(s)[1])]
    while todo:
        sf = os.path.join(CACHE, f"specs_{os.getpid()}_{time.time_ns()}.json")
        json.dump(todo, open(sf, "w"))
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", AK_MIRAGE_PYINC=_py_include())
        r = _run_group([_worker_python(), "-I", os.path.abspath(__file__), "_worker", sf], timeout, env=env,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        os.remove(sf)
        progressed = False
        for s in todo:                                   # crashed mid-spec (C++ assert): mark failed
            so, meta = _paths(s)
            if os.path.exists(meta + ".inprogress"):
                json.dump(dict(error="build/transpile aborted: " + (r.stderr or "")[-600:], spec=s),
                          open(meta, "w"))
                os.remove(meta + ".inprogress")
            progressed |= os.path.exists(meta)
        left = [s for s in todo if not os.path.exists(_paths(s)[1])]
        if left and (r.returncode == 0 or not progressed):  # worker cannot make progress at all
            for s in left:
                json.dump(dict(error="worker failed: " + (r.stderr or r.stdout or "")[-800:], spec=s),
                          open(_paths(s)[1], "w"))
            left = []
        todo = left
    return [json.load(open(_paths(s)[1])) for s in specs]

_MODS = {}

def _preload_cublas12():
    import ctypes
    lib = os.path.join(os.path.dirname(os.path.dirname(_nvcc_or_none() or "/x/x")), "lib64")
    for name in ("libcublasLt.so.12", "libcublas.so.12"):
        for p in (name, os.path.join(lib, name)):
            try:
                ctypes.CDLL(p, mode=ctypes.RTLD_GLOBAL)
                break
            except OSError:
                continue

def _nvcc_or_none():
    try:
        return _nvcc()
    except RuntimeError:
        return None

def _load(spec):
    so, meta = _paths(spec)
    info = json.load(open(meta))
    if "error" in info:
        raise RuntimeError(f"mirage {spec['kind']}: {info['error'][:300]}")
    if so not in _MODS:
        import importlib.util
        _preload_cublas12()
        sp = importlib.util.spec_from_file_location("__mirage_launcher", so)
        mod = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(mod)
        _MODS[so] = mod.launch
    return _MODS[so], info

class MKernel:
    """A compiled Mirage µGraph bound to fixed input/output tensors."""

    def __init__(self, spec, ins, outs=None, flat=None):
        import torch
        self.launch, self.info = _load(spec)
        dev = ins[0].device
        dt = ins[0].dtype
        self.buf = torch.empty(max(16, self.info["buf_size"]), dtype=torch.uint8, device=dev)
        self.prof = torch.empty(max(2, self.info["profiler_buf_size"]), dtype=torch.uint64, device=dev)
        if outs is None:
            outs = out_tensors(self.info, dt, dev, flat)
        self.ins, self.outs = ins, outs
        self._ip = [t.data_ptr() for t in ins]
        self._op = [t.data_ptr() for t in outs]

    def __call__(self):
        import torch
        self.launch(self._ip, self._op, self.buf.data_ptr(), torch.cuda.current_stream().cuda_stream,
                    self.prof.data_ptr())
        return self.outs

def out_tensors(info, dt, dev, flat=None):
    """Allocate output tensors per Mirage's output directives; if flat, as views of ONE
    contiguous buffer, which is appended as the last list element."""
    import torch
    ods = info["output_directives"]
    if not flat:
        return [torch.empty(d["alloc_size"], dtype=dt, device=dev).as_strided(d["shape"], d["strides"])
                for d in ods]
    offs, tot = [], 0
    for d in ods:
        offs.append(tot)
        tot += (d["alloc_size"] + 63) // 64 * 64
    buf = torch.zeros(tot, dtype=dt, device=dev)
    outs = [buf[o:o + d["alloc_size"]].as_strided(d["shape"], d["strides"]) for o, d in zip(offs, ods)]
    outs.append(buf)                                   # last element: the flat buffer
    return outs


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "_worker":
        _worker(sys.argv[2])
        sys.exit(0)
    sys.exit("usage: python mirage_build.py _worker <specs.json>")
