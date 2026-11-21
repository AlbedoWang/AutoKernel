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

from autokernel.codegen.general import GEN, NT, engine_source


def body_source(P, i, storage=None, src_modes=None, dst_modes=None):
    """the general-engine source of tile program P as namespace b<i> with a device body(p, u)"""
    src, em = engine_source(P, f"k{i}", storage, src_modes, dst_modes)
    s, head = wrap_source(src, f"k{i}", i)
    return s, head, em


def wrap_source(src, fn, i):
    """a general-engine kernel source (kernel function `fn`) as namespace b<i> with a device body(p, u)"""
    head, rest = [], []
    for ln in src.splitlines():
        (head if ln.startswith("#include") else rest).append(ln)
    text = "\n".join(rest)
    if "__device__ __noinline__ void body(const AkP& p, int u_arg) {" in text:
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


def program_source(bodies, name):
    """bodies: [(TProg, storage, src_modes, dst_modes)] or [general-engine kernel record (dict)].  Returns (source,
    [emitter facts], shared memory) of the program kernel."""
    parts, heads, ems = [], [], []
    for i, b in enumerate(bodies):
        if isinstance(b, dict):
            s, h = wrap_source(b["src"], b["fn"], i)
            em = _SpecEm(b)
        else:
            P, sto, sm, dm = b
            s, h, em = body_source(P, i, sto, sm, dm)
        parts.append(s)
        heads += [x for x in h if x not in heads]
        ems.append(em)
    nb = len(bodies)
    cases = "\n".join(f"        case {i}: b{i}::body(*(const b{i}::AkP*)args[{i}], u); break;" for i in range(nb))
    smem = max(em.smem for em in ems)
    src = "\n".join(heads) + "\n#include <stdint.h>\n" + "\n".join(parts) + f"""
struct AkTask {{ int body, u0, u1, nwait, wait_off, nsig, sig_off, nrem, rem_off, pad0, pad1, pad2; }};
__device__ __forceinline__ unsigned akp_ld_acquire(const unsigned* p) {{
  unsigned v; asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }}
extern "C" __global__ void __launch_bounds__({NT}) {name}(const AkTask* __restrict__ tasks, const int* __restrict__ wait_ev,
    const int* __restrict__ wait_need, const int* __restrict__ sig_ev, unsigned* ev, const int* __restrict__ list,
    const int* __restrict__ list_off, const void* const* __restrict__ args, unsigned* err, int sched, const int* __restrict__ order,
    int n_tasks, unsigned* qhead, int delay_ns, const unsigned* const* __restrict__ rem_word, const unsigned* __restrict__ rem_val) {{
  // static: this CTA's list; queue: pop the next task of one global topological order (its producers were popped
  // earlier, so they run or are done: the spin below never waits on a task not yet started)
  __shared__ int cur;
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
      for (int w = 0; w < t.nwait; ++w) {{
        const unsigned* c = ev + wait_ev[t.wait_off + w];
        const unsigned need = (unsigned)wait_need[t.wait_off + w];
        long long n = 0;
        while (akp_ld_acquire(c) < need) {{
          if (err && *(volatile unsigned*)err) break;
          if (++n > (1LL << 26)) {{ if (err) atomicExch(err, 0x40000000u | (unsigned)ti); break; }}
          __nanosleep(64);
        }}
      }}
      for (int w = 0; w < t.nrem; ++w) {{                   // cross-GPU arrivals: a peer's progress / flag word
        const unsigned* c = rem_word[t.rem_off + w];
        const unsigned need = rem_val[t.rem_off + w];
        long long n = 0;
        unsigned v;
        for (;;) {{
          asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(c) : "memory");
          if (v >= need) break;
          if (err && *(volatile unsigned*)err) break;
          if (++n > (1LL << 26)) {{ if (err) atomicExch(err, 0x20000000u | (unsigned)ti); break; }}
          __nanosleep(64);
        }}
      }}
    }}
    __syncthreads();
    for (int u = t.u0; u < t.u1; ++u) {{
      switch (t.body) {{
{cases}
      }}
      __syncthreads();
    }}
    if (threadIdx.x == 0) {{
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
  cudaMemsetAsync(ev, 0, sizeof(unsigned) * (n_ev > 0 ? n_ev : 1), (cudaStream_t)stream);
  cudaMemsetAsync(qhead, 0, sizeof(unsigned), (cudaStream_t)stream);
  {name}<<<grid, {NT}, {smem}, (cudaStream_t)stream>>>((const AkTask*)tasks, (const int*)wait_ev, (const int*)wait_need,
      (const int*)sig_ev, (unsigned*)ev, (const int*)list, (const int*)list_off, (const void* const*)args, (unsigned*)err,
      sched, (const int*)order, n_tasks, (unsigned*)qhead, delay_ns, (const unsigned* const*)rem_word, (const unsigned*)rem_val);
  return (int)cudaGetLastError();
}}
extern "C" __attribute__((visibility("default"))) int {name}_param_sizes(int* out) {{
{chr(10).join(f"  out[{i}] = (int)sizeof(b{i}::AkP);" for i in range(nb))}
  return {nb};
}}
"""
    return src, ems, smem


class ProgramKernel:
    """a compiled persistent program: prog = search.program.Program over Body(P) members; bodies: per member
    (storage, src_modes, dst_modes) bindings of the engine"""

    def __init__(self, prog, bindings=None):
        import ctypes

        from autokernel.codegen.build import compile_so
        bindings = bindings or [({}, {}, {})] * len(prog.bodies)
        spec = [(b.spec if hasattr(b, "spec") else (b.P,) + tuple(bd)) for b, bd in zip(prog.bodies, bindings)]
        src0, _, _ = program_source(spec, "akp")
        self.name = "akp_" + hashlib.sha1(src0.encode()).hexdigest()[:12]
        src, ems, smem = program_source(spec, self.name)
        os.makedirs(GEN, exist_ok=True)
        path = os.path.join(GEN, f"{self.name}.cu")
        if not os.path.exists(path):
            open(path, "w").write(src)
        L = ctypes.CDLL(compile_so(path))
        self.fl = getattr(L, f"{self.name}_launch")
        self.fl.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] + [ctypes.c_void_p] * 4 + [ctypes.c_int, ctypes.c_ulonglong,
                                                                                             ctypes.c_int, ctypes.c_void_p, ctypes.c_int,
                                                                                             ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p,
                                                                                             ctypes.c_void_p]
        self.fl.restype = ctypes.c_int
        sizes = (ctypes.c_int * 64)()
        getattr(L, f"{self.name}_param_sizes")(sizes)
        self.param_sizes = [sizes[i] for i in range(len(prog.bodies))]
        self.prog, self.ems, self.smem, self.L, self.ct = prog, ems, smem, L, ctypes
        self.tables = None

    def _tables(self, device):
        import torch
        prog = self.prog
        tasks, wev, wneed, sev, rw, rv = [], [], [], [], [], []
        for t in prog.tasks:
            tasks.append([t.body, t.u0, t.u1, len(t.wait), len(wev), len(t.signal), len(sev), len(t.wait_remote), len(rw), 0, 0, 0])
            for e, n in t.wait:
                wev.append(e)
                wneed.append(n)
            sev += sorted(t.signal)
            for word, val in t.wait_remote:              # word: a device address (a peer-written flag / progress word)
                rw.append(int(word))
                rv.append(int(val))
        lst, off = [], [0]
        for l_ in prog.lists:
            lst += l_
            off.append(len(lst))
        T = lambda x: torch.tensor(x if x else [0], dtype=torch.int32, device=device)   # noqa: E731
        # queue: one global topological order of the event graph (_topo)
        return dict(tasks=T([v for row in tasks for v in row]), wev=T(wev), wneed=T(wneed), sev=T(sev),
                    ev=torch.zeros(max(1, prog.n_events), dtype=torch.int32, device=device), lst=T(lst), off=T(off),
                    grid=len(prog.lists), order=T(_topo(prog)), qhead=torch.zeros(1, dtype=torch.int32, device=device),
                    rw=torch.tensor(rw if rw else [0], dtype=torch.int64, device=device), rv=T(rv))

    def set_remote(self, waits):
        """waits: {task index: [(device word address, value)]} -- cross-GPU arrivals a task waits for (rebuilds the tables)"""
        for i, w in waits.items():
            self.prog.tasks[i].wait_remote = list(w)
        self.tables = None

    def bind(self, per_body, device, err=0, workspaces=None):
        """per_body: [(ins dict, outs dict, src dict, dst dict)] -> the parameter blocks (each body's AkP in device
        memory, same layout the engine's launch function builds). Constructed members supply their arena workspaces;
        callers without a constructed plan retain the standalone allocation path."""

        import torch

        from autokernel.codegen.general import adapter_words
        blobs = []
        self._keep = []
        for bi, (ins, outs, src, dst) in enumerate(per_body):
            em = self.ems[bi]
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
            blobs.append(_pack_akp(em, ptrs, words, self.param_sizes[bi]))
        dev_blobs = [torch.tensor(list(b), dtype=torch.uint8, device=device) for b in blobs]
        self._keep += dev_blobs
        self.args = torch.tensor([b.data_ptr() for b in dev_blobs], dtype=torch.int64, device=device)
        if self.tables is None:
            self.tables = self._tables(device)

    def __call__(self, stream=0, err=0, sched=None, delay_ns=0):
        tb = self.tables
        q = 1 if (sched or self.prog.sched) == "queue" else 0
        rc = self.fl(tb["tasks"].data_ptr(), tb["wev"].data_ptr(), tb["wneed"].data_ptr(), tb["sev"].data_ptr(), tb["ev"].data_ptr(),
                     self.prog.n_events, tb["lst"].data_ptr(), tb["off"].data_ptr(), self.args.data_ptr(), err, tb["grid"], stream,
                     q, tb["order"].data_ptr(), len(self.prog.tasks), tb["qhead"].data_ptr(), int(delay_ns), tb["rw"].data_ptr(),
                     tb["rv"].data_ptr())
        if rc != 0:
            raise RuntimeError(f"{self.name}: launch returned {rc}")


def _pack_akp(em, ptrs, words, size):
    """the bytes of one body's AkP: the same field order as the engine's struct (in, out, ws, cnt, base, src, dst, err,
    rot), natural alignment (every field 8 bytes except the int fields of AkSrc / AkDst)"""
    import struct
    ni, no = len(em.inputs), len(em.outputs)
    nb = max(2, 2 * em.nmask)
    b = bytearray()
    ins, outs = ptrs[:ni], ptrs[ni:ni + no]
    ws, cnt = ptrs[ni + no], ptrs[ni + no + 1]
    for x in ins + [0] * (max(1, ni) - ni):
        b += struct.pack("<Q", x)
    for x in outs + [0] * (max(1, no) - no):
        b += struct.pack("<Q", x)
    b += struct.pack("<QQ", ws, cnt)
    b += struct.pack("<" + "q" * nb, *([0] * nb))
    w = list(words)
    for i in range(max(1, ni)):
        f = w[7 * i: 7 * i + 7] if i < ni else [0, 0, 0, 1, 1, 0, 1]
        n, slot = f[6] & 0xffffffff, f[6] >> 32
        b += struct.pack("<QQQqiiii", f[0], f[1], f[2], f[3], f[4], f[5], n, slot)
    base = 7 * ni
    for i in range(max(1, no)):
        f = w[base + 6 * i: base + 6 * i + 6] if i < no else [0, 0, 0, 1, 0, 1]
        b += struct.pack("<QQQqiiii", f[0], f[1], f[2], f[3], f[4], f[5], 0, 0)
    tail = w[base + 6 * no:]
    b += struct.pack("<Qq", tail[0], tail[1])
    if len(b) != size:
        raise RuntimeError(f"AkP packing: {len(b)} bytes vs sizeof {size}")
    return bytes(b)


def _topo(prog):
    """a topological order of the tasks (Kahn, ties by the static schedule's position)"""
    from autokernel.search.program import producers_of
    prods = producers_of(prog.tasks, prog.need)
    rank = {}
    for l_ in prog.lists:
        for k, i in enumerate(l_):
            rank[i] = k
    left = {i: len(ps) for i, ps in enumerate(prods)}
    cons = [[] for _ in prog.tasks]
    for i, ps in enumerate(prods):
        for p_ in ps:
            cons[p_].append(i)
    ready = sorted([i for i in left if left[i] == 0], key=lambda i: (rank.get(i, 0), i))
    out = []
    while ready:
        i = ready.pop(0)
        out.append(i)
        for j in cons[i]:
            left[j] -= 1
            if left[j] == 0:
                ready.append(j)
        ready.sort(key=lambda i: (rank.get(i, 0), i))
    return out
