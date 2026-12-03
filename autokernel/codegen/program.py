"""Persistent program runtime: one kernel runs every member window of a Program
(search/program.py).  Each member's general-engine source (codegen/general.py) is wrapped in its own namespace and its
kernel becomes a device function body(params, unit); the program kernel walks its CTA's static task list (or pops a ready
queue), and per task: one thread spins (bounded, ERR word) on the events it waits for, the CTA runs the task's units, one
thread release-adds every event the task signals.  The grid is one wave (every CTA co-resident: in-kernel waits are safe);
shared memory is the largest body's.  Event counters are zeroed before every launch (stream memset)."""
from __future__ import annotations

import hashlib
import os
import re

from autokernel.codegen.general import GEN, NT, engine_source, parameter_source
from autokernel.codegen.wgmma import map_count
from autokernel.mesh.ir import Illegal


def _check_unit_body(member):
    """A member must execute only the unit passed to body(p, u)."""
    if isinstance(member, dict):
        merge_site, cluster_m = member.get("merge_site"), member.get("cluster_m", 1)
        contractions = member.get("selection", {}).get("contractions", ())
        # (a standalone persistent T1 kernel that walks its units inside one pipeline is saved with "units")
        pingpong = any(c.get("tile") == "T1" and (c.get("pingpong") or c.get("units")) for c in contractions)
    else:
        merge_site, cluster_m = member.merge_site, member.cluster_m
        pingpong = (member.cta or {}).get("pattern") == "pingpong"
    if merge_site == "kernel":
        raise Illegal("a separate split merge cannot run inside a persistent program body")
    if cluster_m > 1:
        raise Illegal("persistent program tasks are single-CTA units")
    if pingpong:
        raise Illegal("T1 pingpong schedules its own grid and cannot run as a persistent program unit")


def body_source(P, i, storage=None, src_modes=None, dst_modes=None):
    """the general-engine source of tile program P as namespace b<i> with a device body(p, u)"""
    _check_unit_body(P)
    from dataclasses import replace
    # the program schedules the units: a member body runs exactly the unit it is given (no unit loop of its own)
    src, em = engine_source(replace(P, persistent=False), f"k{i}", storage, src_modes, dst_modes)
    s, head = wrap_source(src, f"k{i}", i)
    return s, head, em


def wrap_source(src, fn, i, params=None):
    """a general-engine kernel source (kernel function `fn`) as namespace b<i> with a device body(p, u)"""
    head, rest = [], []
    for ln in src.splitlines():
        (head if ln.startswith("#include") else rest).append(ln)
    text = "\n".join(rest)
    if params is not None and "static int ak_make_params(" not in text:
        # Saved sources predate the shared constructor but carry the same AkP layout and binding record.
        anchor = next((a for a in ("__device__ AK_BODY_QUAL void body(const AkP& p, int u_arg) {",
                                   "__device__ __noinline__ void body(const AkP& p, int u_arg) {") if a in text),
                      'extern "C" __global__')
        text = text.replace(anchor, parameter_source(*params) + "\n" + anchor, 1)
    if "__device__ AK_BODY_QUAL void body(const AkP& p, int u_arg) {" in text or \
            "__device__ __noinline__ void body(const AkP& p, int u_arg) {" in text:
        # Current emitter exposes its unit body directly; the program supplies the scheduler.
        text = text.split('\nextern "C" __global__', 1)[0]
        text = text.replace("SCALE_OFF_", f"SCALE_OFF_b{i}_")
        return f"namespace b{i} {{\n{text}\n}}  // namespace b{i}\n", head
    cut = text.find("\nstatic int ak_dev_ready_")                     # drop the host launch / info functions
    text = text[:cut] if cut >= 0 else text
    text = re.sub(r'extern "C" __global__ void __launch_bounds__\(\d+\) ' + re.escape(fn) + r'\(const __grid_constant__ AkP p\) \{',
                  "__device__ __noinline__ void body(const AkP& p, int u_arg) {", text)
    text = text.replace("int u = blockIdx.x;", "int u = u_arg;")
    text = text.replace("SCALE_OFF_", f"SCALE_OFF_b{i}_")            # macros ignore namespaces
    return f"namespace b{i} {{\n{text}\n}}  // namespace b{i}\n", head


class _SpecEm:
    """the emitter facts a program needs, from a general-engine kernel record"""

    def __init__(self, sp):
        self.inputs, self.outputs = list(sp["inputs"]), list(sp["outputs"])
        self.smem, self.ws_floats = sp["smem"], sp["ws_floats"]
        self.n_tiles = sp["geom"]["n_tiles"]
        self.grid_units = sp["grid"]
        self.nmask = (sp.get("nbase", 2) // 2) if sp.get("nbase", 2) > 2 else 0
        self.mask_bases = sp.get("mask_bases")
        self.nt = sp.get("threads", NT)
        contractions = sp.get("selection", {}).get("contractions", ())
        t1 = next((c for c in contractions if c.get("tile") == "T1"), None)
        self.cutlass = t1 is not None or any(c.get("tile") == "T6" for c in contractions)
        self.tma_maps = map_count(t1) + sum(len(c.get("tma_loads", ())) for c in contractions)


def program_source(bodies, name, min_blocks=1, affine_steps=()):
    """bodies: [(KProg, storage, src_modes, dst_modes)] or [general-engine kernel record (dict)].  Returns (source,
    [emitter facts], shared memory) of the program kernel.  min_blocks: CTAs one SM must hold at once (a grid past the
    SM count: every CTA co-resident), passed to the compiler as the launch bound's minimum blocks."""
    parts, heads, ems = [], [], []
    for i, b in enumerate(bodies):
        if isinstance(b, dict):
            _check_unit_body(b)
            s, h = wrap_source(b["src"], b["fn"], i, (len(b["inputs"]), len(b["outputs"]), b.get("nbase", 2)))
            em = _SpecEm(b)
        else:
            P, sto, sm, dm = b
            s, h, em = body_source(P, i, sto, sm, dm)
        parts.append(s)
        heads += [x for x in h if x not in heads]
        ems.append(em)
    threads = {em.nt for em in ems}
    if len(threads) != 1:
        raise ValueError("persistent program bodies must use the same CTA thread count")
    nt = threads.pop()
    nb = len(bodies)
    cases = "\n".join(f"        case {i}: b{i}::body(*(const b{i}::AkP*)args[{i}], u); break;" for i in range(nb))
    smem = max(em.smem for em in ems)
    pack_cases = "\n".join(f"""    case {i}: {{
      if (size != sizeof(b{i}::AkP)) return (int)cudaErrorInvalidValue;
      b{i}::AkP p;
      int rc = b{i}::ak_make_params(p, ptrs, base, nbase);
      if (rc) return rc;
      memcpy(out, &p, sizeof(p));
      return 0;
    }}""" for i in range(nb))
    affine = ""
    if affine_steps:
        calls = []
        for i, first, stride, count in affine_steps:
            calls.append(f"""    if (threadIdx.x == 0) failed = err && *(volatile unsigned*)err;
    __syncthreads();
    if (failed) return;
    for (int j = 0; j < {count}; ++j) {{
      b{i}::body(*(const b{i}::AkP*)args[{i}], {first} + int(blockIdx.x) * {stride} + j);
      __syncthreads();
    }}""")
        affine = "\n  if (!sched && !delay_ns) {\n" + "\n".join(calls) + "\n    return;\n  }"
    # The affine path has a fixed dispatch order and no event polling.
    linkage = "__forceinline__" if affine_steps else "__noinline__"
    src = "\n".join(heads) + f"\n#include <stdint.h>\n#include <cstring>\n#define AK_BODY_QUAL {linkage}\n" + "\n".join(parts) + f"""
struct AkTask {{ int body, u0, u1, nwait, wait_off, nsig, sig_off, nrem, rem_off, pad0, pad1, pad2; }};
__device__ __forceinline__ unsigned akp_ld_acquire(const unsigned* p) {{
  unsigned v; asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }}
extern "C" __global__ void __launch_bounds__({nt}{f", {min_blocks}" if min_blocks > 1 else ""}) {name}(const AkTask* __restrict__ tasks, const int* __restrict__ wait_ev,
    const int* __restrict__ wait_need, const int* __restrict__ sig_ev, unsigned* ev, const int* __restrict__ list,
    const int* __restrict__ list_off, const void* const* __restrict__ args, unsigned* err, int sched, const int* __restrict__ order,
    int n_tasks, unsigned* qhead, int delay_ns, const unsigned* const* __restrict__ rem_word, const unsigned* __restrict__ rem_val) {{
  // static: this CTA's list; queue: pop the next task of one global topological order (its producers were popped
  // earlier, so they run or are done: the spin below never waits on a task not yet started)
    __shared__ int cur;
    __shared__ int failed;
{affine}
  int li = sched ? 0 : list_off[blockIdx.x];
  const int lend = sched ? n_tasks : list_off[blockIdx.x + 1];
  for (;;) {{
    if (sched) {{
      if (threadIdx.x == 0) {{ const unsigned q = atomicAdd(qhead, 1u); cur = q < (unsigned)n_tasks ? order[q] : -1; }}
      __syncthreads();
      if (cur < 0) break;
    }} else {{
      if (li >= lend) break;
      if (threadIdx.x == 0) cur = list[li];
      __syncthreads();
      ++li;
    }}
    const int ti = cur;
    const AkTask t = tasks[ti];
    if (threadIdx.x == 0 && delay_ns) {{                      // gate G3: a random delay before the task
      unsigned h = (unsigned)ti * 2654435761u + (unsigned)clock64(); h ^= h >> 13; h *= 0x5bd1e995u;
      unsigned long long t0, t1; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
      do {{ asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1)); }} while (t1 - t0 < (unsigned long long)(h % (unsigned)delay_ns));
    }}
    if (threadIdx.x == 0) {{
      failed = err && *(volatile unsigned*)err;
      for (int w = 0; w < t.nwait && !failed; ++w) {{
        const unsigned* c = ev + wait_ev[t.wait_off + w];
        const unsigned need = (unsigned)wait_need[t.wait_off + w];
        long long n = 0;
        while (akp_ld_acquire(c) < need) {{
          if (err && *(volatile unsigned*)err) {{ failed = 1; break; }}
          if (++n > (1LL << 26)) {{ if (err) atomicExch(err, 0x40000000u | (unsigned)ti); failed = 1; break; }}
          __nanosleep(64);
        }}
      }}
      for (int w = 0; w < t.nrem && !failed; ++w) {{        // cross-GPU arrivals: a peer's progress / flag word
        const unsigned* c = rem_word[t.rem_off + w];
        const unsigned need = rem_val[t.rem_off + w];
        long long n = 0;
        unsigned v;
        for (;;) {{
          asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(c) : "memory");
          if (v >= need) break;
          if (err && *(volatile unsigned*)err) {{ failed = 1; break; }}
          if (++n > (1LL << 26)) {{ if (err) atomicExch(err, 0x20000000u | (unsigned)ti); failed = 1; break; }}
          __nanosleep(64);
        }}
      }}
    }}
    __syncthreads();
    if (failed) return;
    for (int u = t.u0; u < t.u1; ++u) {{
      switch (t.body) {{
{cases}
      }}
      __syncthreads();
    }}
    if (threadIdx.x == 0 && t.nsig && !(err && *(volatile unsigned*)err)) {{
      __threadfence();
      for (int s = 0; s < t.nsig; ++s) asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(ev + sig_ev[t.sig_off + s]) : "memory");
    }}
  }}
}}

extern "C" __attribute__((visibility("default"))) int {name}_launch(const void* tasks, const void* wait_ev, const void* wait_need,
    const void* sig_ev, void* ev, int n_ev, const void* list, const void* list_off, const void* args, void* err, int grid,
    unsigned long long stream, int sched, const void* order, int n_tasks, void* qhead, int delay_ns, const void* rem_word,
    const void* rem_val) {{
  static int ready[64];
  int dev = 0; cudaGetDevice(&dev);
  if (!ready[dev]) {{ cudaFuncSetAttribute({name}, cudaFuncAttributeMaxDynamicSharedMemorySize, {smem}); ready[dev] = 1; }}
  if (n_ev) cudaMemsetAsync(ev, 0, sizeof(unsigned) * n_ev, (cudaStream_t)stream);
  if (sched) cudaMemsetAsync(qhead, 0, sizeof(unsigned), (cudaStream_t)stream);
  {name}<<<grid, {nt}, {smem}, (cudaStream_t)stream>>>((const AkTask*)tasks, (const int*)wait_ev, (const int*)wait_need,
      (const int*)sig_ev, (unsigned*)ev, (const int*)list, (const int*)list_off, (const void* const*)args, (unsigned*)err,
      sched, (const int*)order, n_tasks, (unsigned*)qhead, delay_ns, (const unsigned* const*)rem_word, (const unsigned*)rem_val);
  return (int)cudaGetLastError();
}}
extern "C" __attribute__((visibility("default"))) int {name}_occupancy() {{
  // CTAs of the program kernel one SM holds at once: the grid must not exceed SMs x this (in-kernel waits need every
  // CTA co-resident)
  int n = 0;
  cudaFuncSetAttribute({name}, cudaFuncAttributeMaxDynamicSharedMemorySize, {smem});
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, {name}, {nt}, {smem}) != cudaSuccess) return -1;
  return n;
}}
extern "C" __attribute__((visibility("default"))) int {name}_param_sizes(int* out) {{
{chr(10).join(f"  out[{i}] = (int)sizeof(b{i}::AkP);" for i in range(nb))}
  return {nb};
}}
extern "C" __attribute__((visibility("default"))) int {name}_pack(int body, void* out, size_t size,
    const unsigned long long* ptrs, const long long* base, int nbase) {{
  switch (body) {{
{pack_cases}
    default: return (int)cudaErrorInvalidValue;
  }}
}}
"""
    return src, ems, smem


class ProgramKernel:
    """a compiled persistent program: prog = search.program.Program over Body(P) members; bodies: per member
    (storage, src_modes, dst_modes) bindings of the engine"""

    def __init__(self, prog, bindings=None):
        import ctypes

        from autokernel.codegen.build import compile_so
        from autokernel.search.program import affine_schedule
        bindings = bindings or [({}, {}, {})] * len(prog.bodies)
        import torch
        spec = [(b.spec if hasattr(b, "spec") else (b.P,) + tuple(bd)) for b, bd in zip(prog.bodies, bindings)]
        sms = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
        min_blocks = -(-len(prog.lists) // sms)
        steps = affine_schedule(prog)
        src0, _, _ = program_source(spec, "akp", min_blocks, steps)
        self.name = "akp_" + hashlib.sha1(src0.encode()).hexdigest()[:12]
        src, ems, smem = program_source(spec, self.name, min_blocks, steps)
        os.makedirs(GEN, exist_ok=True)
        path = os.path.join(GEN, f"{self.name}.cu")
        if not os.path.exists(path):
            open(path, "w").write(src)
        L = ctypes.CDLL(compile_so(path, cutlass=any(em.cutlass for em in ems)))
        self.fl = getattr(L, f"{self.name}_launch")
        self.fl.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] + [ctypes.c_void_p] * 4 + [ctypes.c_int, ctypes.c_ulonglong,
                                                                                             ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
                                                                                             ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
                                                                                             ctypes.c_void_p]
        self.fl.restype = ctypes.c_int
        sizes = (ctypes.c_int * 64)()
        getattr(L, f"{self.name}_param_sizes")(sizes)
        self.param_sizes = [sizes[i] for i in range(len(prog.bodies))]
        self.pack = getattr(L, f"{self.name}_pack")
        self.pack.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_ulonglong),
                              ctypes.POINTER(ctypes.c_longlong), ctypes.c_int]
        self.pack.restype = ctypes.c_int
        self.prog, self.ems, self.smem, self.L, self.ct = prog, ems, smem, L, ctypes
        self.tables = None
        self.occupancy = getattr(L, f"{self.name}_occupancy")()
        if self.occupancy * sms < len(prog.lists):
            # a task spins on events other CTAs signal: a CTA left waiting for a slot would never be scheduled
            raise RuntimeError(f"{self.name}: grid {len(prog.lists)} exceeds the co-resident CTAs "
                               f"({self.occupancy} per SM x {sms} SMs)")

    def _tables(self, device):
        import torch
        prog = self.prog
        from autokernel.search.program import program_tables
        values = program_tables(prog)
        return dict(grid=len(prog.lists), **{k: torch.tensor(v or [0], dtype=torch.int64 if k == "rw" else torch.int32,
                                                          device=device) for k, v in values.items()})

    def set_remote(self, waits):
        """waits: {task index: [(device word address, value)]} -- cross-GPU arrivals a task waits for (rebuilds the tables)"""
        for i, w in waits.items():
            self.prog.tasks[i].wait_remote = list(w)
        self.tables = None

    def bind(self, per_body, device, err=0, workspaces=None, storage=None, tables=None, *, rank=None):
        """per_body: [(ins dict, outs dict, src dict, dst dict)] -> the parameter blocks (each body's AkP in device
        memory, same layout the engine's launch function builds). Constructed members supply their arena workspaces;
        callers without a constructed plan retain the standalone allocation path. Members with rank-dependent
        masks use the supplied rank to bind their saved launch parameters."""

        import torch

        from autokernel.codegen.general import adapter_words
        blobs = []
        self._keep = []
        for bi, (ins, outs, src, dst) in enumerate(per_body):
            em = self.ems[bi]
            bases = getattr(em, "mask_bases", None)
            if bases is not None and (rank is None or not 0 <= rank < len(bases)):
                raise ValueError(f"program body {bi}: rank does not select a saved mask position")
            if workspaces is not None and workspaces[bi] is not None:
                ws, cnt = workspaces[bi]
                ws.zero_()
                cnt.zero_()
            else:
                ws = torch.zeros(max(1, em.ws_floats), dtype=torch.float32, device=device)
                cnt = torch.zeros(max(1, em.n_tiles), dtype=torch.int32, device=device)
            self._keep += [ws, cnt]
            ptrs = [ins[n].data_ptr() for n in em.inputs] + [outs[n].data_ptr() for n in em.outputs] + [ws.data_ptr(), cnt.data_ptr()]
            words = adapter_words(em.inputs, em.outputs, src, dst, err)
            raw = self.ct.create_string_buffer(self.param_sizes[bi])
            pointers = (self.ct.c_ulonglong * (len(ptrs) + len(words)))(*ptrs, *words)
            base = () if bases is None else bases[rank]
            offsets = (self.ct.c_longlong * len(base))(*base) if base else None
            rc = self.pack(bi, raw, len(raw), pointers, offsets, len(base))
            if rc:
                raise RuntimeError(f"program body {bi}: parameter construction returned {rc}")
            blobs.append(raw.raw)
        if storage is None:
            dev_blobs = [torch.tensor(list(b), dtype=torch.uint8, device=device) for b in blobs]
            self.args = torch.tensor([b.data_ptr() for b in dev_blobs], dtype=torch.int64, device=device)
            if self.tables is None:
                self.tables = self._tables(device)
        else:
            dev_blobs = [storage[f"program:param:{i}"].view(torch.uint8) for i in range(len(blobs))]
            for dest, data in zip(dev_blobs, blobs):
                if dest.numel() != len(data):
                    raise RuntimeError("program parameter block differs from its declaration")
                dest.copy_(torch.tensor(list(data), dtype=torch.uint8))
            self.args = storage["program:args"]
            self.args.copy_(torch.tensor([b.data_ptr() for b in dev_blobs], dtype=torch.int64))
            self.tables = dict(grid=len(self.prog.lists))
            for k, values in tables.items():
                dest = storage[f"program:{k}"]
                if dest.numel() != max(1, len(values)):
                    raise RuntimeError(f"program table {k} differs from its declaration")
                dest.copy_(torch.tensor(values or [0], dtype=dest.dtype))
                self.tables[k] = dest
        self._keep += dev_blobs

    def __call__(self, stream=0, err=0, sched=None, delay_ns=0):
        tb = self.tables
        q = 1 if (sched or self.prog.sched) == "queue" else 0
        rc = self.fl(tb["tasks"].data_ptr(), tb["wev"].data_ptr(), tb["wneed"].data_ptr(), tb["sev"].data_ptr(), tb["ev"].data_ptr(),
                     self.prog.n_events, tb["lst"].data_ptr(), tb["off"].data_ptr(), self.args.data_ptr(), err, tb["grid"], stream,
                     q, tb["order"].data_ptr(), len(self.prog.tasks), tb["qhead"].data_ptr(), int(delay_ns), tb["rw"].data_ptr(),
                     tb["rv"].data_ptr())
        if rc != 0:
            raise RuntimeError(f"{self.name}: launch returned {rc}")


def _param_size(em):
    size = 56 * (max(1, len(em.inputs)) + max(1, len(em.outputs))) + 32 + 8 * max(2, 2 * em.nmask)
    return (size + 63) // 64 * 64 + 128 * em.tma_maps if em.tma_maps else size


