"""Task-runtime event microbenchmarks on GPU 0 (ported from the H100 task-runtime P0 probe, event-probe.py; the cp.async
prefetch-timing kind 2 is not ported, it feeds no machine parameter). Kernels in event_probe.cu, timed in-kernel with
%globaltimer. Each row: 8 trials of 12 launches on one stream, trial 0 discarded; a trial's value is the median over its
12 launches; `samples` are the 7 kept trial values, `median` / `sd` over them.
  kind 0          cross-SM release/acquire flag round trip; value = CTA 0 elapsed / (2 * rounds) = one half round trip
                  (two CTAs on different SMs, asserted)
  kind 1 mode 0   32 CTAs, task id = loop index; value = median over CTAs of elapsed / tasks
  kind 1 mode 1   same with the id read from a task table in global memory
Counts 128 and 2048 are the fit points, 512 is held out (hw_probe.py: syncs.event_hop = kind 0,
syncs.task_dispatch = kind 1 mode 1 - mode 0).
usage: python event_probe.py <event_probe.so>"""
import ctypes
import json
import sys
from statistics import median, stdev

import torch


def main():
    torch.cuda.set_device(0)
    lib = ctypes.CDLL(sys.argv[1])
    lib.sample.argtypes = (ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                           ctypes.c_int, ctypes.c_int, ctypes.c_void_p)
    lib.sample.restype = ctypes.c_int
    stream = torch.cuda.Stream()
    flags = torch.empty(2, dtype=torch.int32, device="cuda")
    indices = torch.arange(4096, dtype=torch.int32, device="cuda")
    torch.cuda.synchronize()

    def sample(kind, count, mode=0):
        result = torch.empty((12, 64), dtype=torch.int64, device="cuda")
        values = []
        for trial in range(8):
            with torch.cuda.stream(stream):
                for row in result:
                    rc = lib.sample(kind, indices.data_ptr(), flags.data_ptr(), row.data_ptr(), count, mode,
                                    stream.cuda_stream)
                    if rc:
                        raise RuntimeError(f"CUDA return {rc}")
            stream.synchronize()
            host = result.tolist()
            if kind == 0:
                current = [r[0] / (2 * count) for r in host]
                assert all(v > 0 for v in current) and all(r[2] != r[3] for r in host)
            else:
                assert all(v == count * (count - 1) // 2 for r in host for v in r[1::2])
                current = [median(r[::2]) / count for r in host]
            if trial:
                values.append(median(current))
        print(json.dumps(dict(probe="event", kind=kind, count=count, mode=mode, unit="ns", holdout=count == 512,
                              samples=values, median=median(values), sd=stdev(values))), flush=True)

    for rounds in (128, 512, 2048):
        sample(0, rounds)
        for mode in (0, 1):
            sample(1, rounds, mode=mode)


if __name__ == "__main__":
    main()
