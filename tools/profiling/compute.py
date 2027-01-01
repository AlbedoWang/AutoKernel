"""SM compute-rate probes (kernels in compute.cu) and their fit into machine parameters, on one GPU (device 0).

Probes (each kernel reports per-CTA clock64 / %globaltimer deltas besides the CUDA-event time of the launch):
  ew     5 fp32 instruction forms, 8 CTAs x 256 threads per SM, 8 chains x 16 steps per loop iteration per thread.
         Unit: ew ops/s (kernel/kstats.py ew_ops: one non-SFU node on one element); fma.rn.f32 counts 2 ew ops.
  sfu    5 special-function forms as codegen/general.py UNARY_C writes them, same launch shape.
         Unit: sfu ops/s in kstats.SFU_FNS weights (exp, rsqrt, inv = 1 per evaluation; sigmoid = 2).
  smem   ld.shared.v4 / st.shared.v4 / ld.shared.b32, one 1024-thread CTA per SM. Unit: bytes per SM per SM clock
         (CTA bytes / CTA clock64 delta), as sm90.json smem_bw_bytes_per_clk_sm.
  wgmma  wgmma.mma_async m64nNk16 bf16 -> f32, SS operands, one CTA per SM with 1..4 consumer warpgroups,
         N in 8..256. Unit: dense FLOP/s, 2 x 64 x N x 16 per instruction, as gpu.compute.tc.
Protocol. Sustained tensor-core load lowers the SM clock (power), so a sequential sweep confounds configuration with
thermal state. Every configuration's iteration count is first calibrated so one launch takes about --target-ms; the
GPU is then held under the heaviest WGMMA configuration for --warm-s seconds; then --reps rounds each time every
configuration once in a fixed order (round robin). Rows go to <out_dir>/compute_raw.jsonl, the fitted fragment to
<out_dir>/compute_fit.json:
  gpu.compute.ew   median rate of add.f32 (one ew op = one fp32 instruction; the other forms are reported)
  gpu.compute.sfu  median rate of the exp form __expf(-x) (softmax / exp nodes; the other forms are reported)
  gpu.compute.tc   highest median FLOP/s over N and warpgroups
  sm90 mma_eff     per N: highest median FLOP/s over warpgroups / gpu.compute.tc (per-clock ratios reported too)
  sm90 smem_bw_bytes_per_clk_sm  median ld.shared.v4 bytes per SM clock
  sm90 clock_hz    median SM clock (clock64 / globaltimer) during the gpu.compute.tc configuration
usage: python compute.py <compute.so> <out_dir> [--reps 5] [--target-ms 60] [--warm-s 5]"""
import argparse
import ctypes
import json
import os
import time
from statistics import median, stdev

import torch

EW_FORMS = {0: ("add.f32", 1), 1: ("mul.f32", 1), 2: ("max.f32", 1), 3: ("fma.rn.f32", 2), 4: ("cast_bf16", 1)}
SFU_FORMS = {0: ("exp: __expf(-x)", 1), 1: ("ex2.approx.ftz.f32", 1), 2: ("rsqrt: rsqrtf(x)", 1),
             3: ("inv: 1.0f / x", 1), 4: ("sigmoid: __fdividef(1, 1 + __expf(-x))", 2)}
SMEM_FORMS = {0: ("ld.shared.v4", 16), 1: ("st.shared.v4", 16), 2: ("ld.shared.b32", 4)}
CHAINS, UNROLL = 8, 16            # compute.cu
WGMMA_N = (8, 16, 32, 64, 96, 128, 192, 256)
WARPGROUPS = (1, 2, 3, 4)


class Timer:
    def __init__(self, blocks):
        self.clk = torch.zeros(blocks, 4, dtype=torch.int64, device="cuda")
        self.start, self.stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

    def __call__(self, launch, iters):
        """(cudaError, ms, per-CTA clock64 deltas, per-CTA globaltimer deltas in ns)"""
        self.start.record()
        rc = launch(iters, self.clk.data_ptr(), torch.cuda.current_stream().cuda_stream)
        self.stop.record()
        torch.cuda.synchronize()
        if rc:
            return rc, None, None, None
        c = self.clk.cpu()
        return 0, self.start.elapsed_time(self.stop), (c[:, 1] - c[:, 0]).double(), (c[:, 3] - c[:, 2]).double()


def calibrate(cfg, target_ms):
    timer = Timer(cfg["blocks"])
    iters = 64
    while True:
        rc, ms, _, _ = timer(cfg["launch"], iters)
        if rc:
            return dict(error=rc)
        if ms >= 5.0:
            return dict(iters=max(1, int(iters * target_ms / ms)))
        iters *= 4


def sample(cfg):
    rc, ms, dclk, dns = Timer(cfg["blocks"])(cfg["launch"], cfg["iters"])
    if rc:
        raise RuntimeError(f"{cfg['key']}: CUDA error {rc}")
    s = dict(ms=ms, rate=cfg["work_per_iter"] * cfg["iters"] / (ms * 1e-3),
             clock_hz=float((dclk / dns).median() * 1e9), cta_clk=float(dclk.median()))
    if "cta_work_per_iter" in cfg:                  # one CTA per SM: work per SM per SM clock
        s["per_clk_sm"] = cfg["cta_work_per_iter"] * cfg["iters"] / s["cta_clk"]
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("so")
    ap.add_argument("out_dir")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--target-ms", type=float, default=60.0)
    ap.add_argument("--warm-s", type=float, default=5.0)
    args = ap.parse_args()
    torch.cuda.set_device(0)
    props = torch.cuda.get_device_properties(0)
    sms = props.multi_processor_count
    lib = ctypes.CDLL(args.so)
    u, p, i = ctypes.c_size_t, ctypes.c_void_p, ctypes.c_int
    lib.ew_run.argtypes = [i, i, i, i, ctypes.c_float, ctypes.c_float, p, p, u]
    lib.sfu_run.argtypes = [i, i, i, i, p, p, u]
    lib.smem_run.argtypes = [i, i, i, i, p, p, u]
    lib.wgmma_run.argtypes = [i, i, i, i, p, p, u]
    sink = torch.zeros(1 << 16, dtype=torch.float32, device="cuda").data_ptr()

    configs = []
    eb, et = sms * 8, 256
    for op, (form, ops) in EW_FORMS.items():
        configs.append(dict(key=f"ew/{form}", probe="ew", form=form, ops_per_instruction=ops, blocks=eb, threads=et,
                            work_per_iter=eb * et * CHAINS * UNROLL * ops,
                            launch=lambda it, c, s, op=op: lib.ew_run(op, eb, et, it, 1.0000001, 0.5, sink, c, s)))
    for op, (form, ops) in SFU_FORMS.items():
        configs.append(dict(key=f"sfu/{form}", probe="sfu", form=form, ops_per_evaluation=ops, blocks=eb, threads=et,
                            work_per_iter=eb * et * CHAINS * UNROLL * ops,
                            launch=lambda it, c, s, op=op: lib.sfu_run(op, eb, et, it, sink, c, s)))
    for op, (form, nbytes) in SMEM_FORMS.items():
        configs.append(dict(key=f"smem/{form}", probe="smem", form=form, blocks=sms, threads=1024,
                            work_per_iter=sms * 1024 * UNROLL * nbytes, cta_work_per_iter=1024 * UNROLL * nbytes,
                            launch=lambda it, c, s, op=op: lib.smem_run(op, sms, 1024, it, sink, c, s)))
    for n in WGMMA_N:
        for wg in WARPGROUPS:
            configs.append(dict(key=f"wgmma/{n}x{wg}", probe="wgmma", n=n, warpgroups=wg, blocks=sms,
                                work_per_iter=sms * wg * 4 * 2 * 64 * n * 16, cta_work_per_iter=wg * 4 * 2 * 64 * n * 16,
                                launch=lambda it, c, s, n=n, wg=wg: lib.wgmma_run(n, wg, sms, it, sink, c, s)))
    for cfg in configs:
        cfg.update(calibrate(cfg, args.target_ms))
    ok = [c for c in configs if "iters" in c]
    heavy = next(c for c in ok if c["key"] == "wgmma/256x2")
    t_end = time.time() + args.warm_s
    while time.time() < t_end:
        sample(heavy)
    for cfg in ok:
        cfg["samples"] = []
    for _ in range(args.reps):
        for cfg in ok:
            cfg["samples"].append(sample(cfg))

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "compute_raw.jsonl"), "w") as raw:
        raw.write(json.dumps(dict(probe="device", name=props.name, sms=sms, torch=torch.__version__,
                                  cuda=torch.version.cuda, l2_bytes=props.L2_cache_size, reps=args.reps,
                                  target_ms=args.target_ms, warm_s=args.warm_s)) + "\n")
        for cfg in configs:
            row = {k: v for k, v in cfg.items() if k not in ("launch", "key")}
            if "samples" in cfg:
                rates = [s["rate"] for s in cfg["samples"]]
                row.update(rate=median(rates), rate_min=min(rates), rate_max=max(rates),
                           rate_cv=stdev(rates) / median(rates) if len(rates) > 1 else 0.0,
                           clock_hz=median(s["clock_hz"] for s in cfg["samples"]))
                if "cta_work_per_iter" in cfg:
                    row["per_clk_sm"] = median(s["per_clk_sm"] for s in cfg["samples"])
                cfg.update(row)
            raw.write(json.dumps(row) + "\n")
            print(json.dumps({k: v for k, v in row.items() if k != "samples"}), flush=True)

    ew = {c["form"]: c for c in ok if c["probe"] == "ew"}
    sfu = {c["form"]: c for c in ok if c["probe"] == "sfu"}
    smem = {c["form"]: c for c in ok if c["probe"] == "smem"}
    mma = [c for c in ok if c["probe"] == "wgmma"]
    best = max(mma, key=lambda c: c["rate"])
    per_n = {n: max((c for c in mma if c["n"] == n), key=lambda c: c["rate"]) for n in WGMMA_N}
    best_clk = max(c["per_clk_sm"] for c in mma)
    fit = {
        "gpu.compute.ew": ew["add.f32"]["rate"],
        "gpu.compute.sfu": sfu["exp: __expf(-x)"]["rate"],
        "gpu.compute.tc": best["rate"],
        "sm90.mma_eff": {str(n): round(c["rate"] / best["rate"], 4) for n, c in per_n.items()},
        "sm90.smem_bw_bytes_per_clk_sm": smem["ld.shared.v4"]["per_clk_sm"],
        "sm90.clock_hz": best["clock_hz"],
        "detail": {
            "ew_forms": {f: dict(rate=c["rate"], cv=c["rate_cv"], clock_hz=c["clock_hz"],
                                 per_clk_sm=c["rate"] / (c["clock_hz"] * sms)) for f, c in ew.items()},
            "sfu_forms": {f: dict(rate=c["rate"], cv=c["rate_cv"], clock_hz=c["clock_hz"],
                                  per_clk_sm=c["rate"] / (c["clock_hz"] * sms)) for f, c in sfu.items()},
            "smem_forms": {f: dict(bytes_per_clk_sm=c["per_clk_sm"], bytes_per_s=c["rate"], cv=c["rate_cv"],
                                   clock_hz=c["clock_hz"]) for f, c in smem.items()},
            "tc_config": dict(n=best["n"], warpgroups=best["warpgroups"], cv=best["rate_cv"],
                              per_clk_sm=best["per_clk_sm"]),
            "mma_per_n": {str(n): dict(warpgroups=c["warpgroups"], rate=c["rate"], cv=c["rate_cv"],
                                       clock_hz=c["clock_hz"], per_clk_sm=c["per_clk_sm"],
                                       per_clk_eff=round(c["per_clk_sm"] / best_clk, 4))
                          for n, c in per_n.items()},
            "mma_all": {f"{c['n']}x{c['warpgroups']}": dict(rate=c["rate"], clock_hz=c["clock_hz"],
                                                             per_clk_sm=c["per_clk_sm"]) for c in mma},
            "failed": [dict(key=c["key"], error=c["error"]) for c in configs if "error" in c],
        },
    }
    json.dump(fit, open(os.path.join(args.out_dir, "compute_fit.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in fit.items() if k != "detail"}, indent=1))


if __name__ == "__main__":
    main()
