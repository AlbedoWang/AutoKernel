"""M0 part 2 (full-layer probe): per expert of BASELINE_JSON (step3/b_baseline.py on a full-layer case and mesh), its
program at its best 1/N placement (fused, as b_baseline prices it) -- or, with - for BASELINE_JSON, every expert that
lowers (experts.programs) at its own placement (fused, weights as the program places them: b_baseline's section 10.3
value) -- lowered and priced by S1 with a fresh Blocks per expert: S1, its breakdown, the attention pieces priced by
the roofline (Blocks.fallback of its own Blocks), and per einsum block S1 priced (Blocks.compute calls, wrapped
without changing a price) how its leaf was priced, classified after pricing by fresh calls on the block's own
(graph, Tiling) (Blocks._tiling; price/leaf's op_time memo is not consulted):
  leaf row   -- Blocks.leaf_impl took a measured leaf row (price/leaf.measured_time: leaf_measured.jsonl);
  stream     -- op_model made no table GEMM call that answered (batched / degenerate contraction, min(M, N) < 16:
                the stream model);
  otherwise the LeafTable.gemm call op_model priced it with (the last one that answered: an NK_transpose grid call
  that is out of its domain answers None and op_model falls back to the legacy rows), its group and, the definition
  the MLP GEMM calibration applies, within that group:
  exact      -- the (N, K) has measured rows whose M sweep covers the needed M;
  M-extrap   -- the (N, K) has rows, the needed M outside their M range (legacy: linear in M beyond the last row);
  absent     -- no row with that (N, K) (legacy: the nearest measured (N, K) scaled by N K; grid: interpolated over
                the grid's N / K points or its nearest anchor).
usage: python -P m0_gemm.py BASELINE_JSON|- OUT.json --case CASE --mesh {8,2x4,4x2}  (README section 5 environment)"""
import argparse
import json
from collections import Counter
from dataclasses import replace

import autokernel.price.leaf as LF
from autokernel.mesh.ir import Illegal
from autokernel.price.machine import load
from proto.ir_study.common.builders import ivs
from proto.ir_study.common.cases import add_target_args, case, mesh_name, target
from proto.ir_study.common.cost import Blocks, price
from proto.ir_study.ir_c import experts as E
from proto.ir_study.ir_c.ir import Digit
from proto.ir_study.ir_c.lower import lower
from proto.ir_study.ir_c.milp import fuse


def status(tab, call):
    M, N, K, layout, residency = call["M"], call["N"], call["K"], call["b_layout"], call["residency"]
    group = "legacy" if layout is None else f"{layout} grid"
    if layout is not None:
        ms = sorted(m for (m, n, k) in tab.gemm_rows.get((layout, residency, "bf16"), {}) if (n, k) == (N, K))
    else:
        ms = [m for m, _ in tab._legacy_index.get((N, K), [])]
    if not ms:
        return f"{group}: absent", None
    return f"{group}: {'exact' if ms[0] <= M <= ms[-1] else 'M-extrap'}", [ms[0], ms[-1]]


def classify(blocks, m, tab, op, ext):
    """(status, M range of the (N, K)'s rows, the answering table call) of op's leaf on a block of extents ext"""
    impl, _ = blocks.leaf_impl(op, ext)
    gm, tiling = blocks._tiling(op, ext)
    if impl is not None or LF.measured_time(gm, op, tiling, m) is not None:
        return f"leaf row{f' ({impl})' if impl else ''}", None, None
    calls, orig = [], tab.gemm

    def gemm(M, N, K, **kw):
        t = orig(M, N, K, **kw)
        calls.append(dict(M=M, N=N, K=K, b_layout=kw.get("b_layout"), residency=kw.get("residency", "rotation"),
                          seconds=t))
        return t
    tab.gemm = gemm
    try:
        LF.op_model(gm, op, tiling, m, tab)
    finally:
        del tab.gemm                            # back to the class method
    answered = [c for c in calls if c["seconds"] is not None]
    if not answered:
        return "stream", None, None
    st, rng = status(tab, answered[-1])
    return st, rng, answered[-1]


def main(baseline, out, case_name, mesh):
    cs = case(case_name, "full")
    print(f"case {case_name} ({len(cs.ops)} ops), mesh {mesh_name(mesh)}", flush=True)
    m, tab = load("h100x8")
    best = {(p["program"], json.dumps(p["knobs"], sort_keys=True)): p
            for p in (json.load(open(baseline))["programs"] if baseline != "-" else [])}
    res, skipped = {}, {}
    for label, knobs, make in E.programs(cs, mesh):
        ref = best.get((label, json.dumps(knobs, sort_keys=True)))
        if baseline != "-" and (not ref or "best" not in ref):
            continue
        try:
            lower(cs, mesh, make())
        except (Illegal, ValueError, IndexError) as ex:
            skipped[f"{label} {knobs}"] = f"{type(ex).__name__}: {ex}"[:300]
            continue
        blocks, used = Blocks(cs, m, tab), {}
        orig_compute = blocks.compute

        def compute(op_name, region, blocks=blocks, orig_compute=orig_compute, used=used):
            t = orig_compute(op_name, region)
            op = cs.g.op_by_name(op_name)
            if op.kind == "einsum":
                ext = tuple(sorted((a, sum(hi - lo for lo, hi in ivs(cs.g, region, a))) for a in op.iter_axes))
                used[(op_name, ext)] = t
            return t
        blocks.compute = compute
        prog, _ = fuse(cs, mesh, make(), m, tab, blocks)
        if baseline != "-":
            prog = replace(prog, params=tuple((w, tuple(Digit(a, n, u) for (u, n), a in zip(mesh, axes)))
                                              for w, axes in ref["best"]["params"]))
        used.clear()                            # the blocks of the priced plan only, not fuse's candidates
        r = price(cs, lower(cs, mesh, prog), m, tab, blocks)
        gemms = []
        for (op_name, ext), t in sorted(used.items()):
            st, rng, call = classify(blocks, m, tab, cs.g.op_by_name(op_name), dict(ext))
            gemms.append(dict(op=op_name, ext=dict(ext), status=st, m_range=rng, call=call, block_us=t * 1e6))
        name = f"{label} {knobs}"
        b = r.breakdown
        res[name] = dict(s1_ms=r.makespan * 1e3, breakdown={k: (v * 1e3 if isinstance(v, float) else v)
                                                            for k, v in b.items()},
                         roofline_pieces=sum(blocks.fallback.values()),
                         fallback={str(k): v for k, v in blocks.fallback.items()},
                         gemm_status=dict(Counter(g["status"] for g in gemms)), gemm_blocks=gemms)
        print(f"\n## {name}: S1 {r.makespan * 1e3:.3f} ms; compute {b['compute'] * 1e3:.3f}, merge "
              f"{b['merge'] * 1e3:.3f}, NCCL {b['nccl'] * 1e3:.3f}, CE {b['ce'] * 1e3:.3f}, wait comm "
              f"{b['wait_comm'] * 1e3:.3f}, wait devices {b['wait_devices'] * 1e3:.3f}, launches {b['kernels']}; "
              f"roofline pieces {res[name]['roofline_pieces']}; einsum blocks by status {res[name]['gemm_status']}",
              flush=True)
        for g in gemms:
            c = g["call"]
            mnk = f"M {c['M']} N {c['N']} K {c['K']} layout {c['b_layout']}" if c else "-"
            print(f"    {g['op']} {g['ext']}: {g['status']} ({mnk}; rows' M range {g['m_range']}); block "
                  f"{g['block_us']:.1f} us")
    total = Counter(g["status"] for x in res.values() for g in x["gemm_blocks"])
    print(f"\n{len(res)} experts priced, {len(skipped)} not applicable; einsum blocks by status over all experts "
          f"{dict(total)}; roofline pieces over all experts {sum(x['roofline_pieces'] for x in res.values())}")
    for k, v in skipped.items():
        print(f"not applicable: {k}: {v}")
    json.dump(dict(case=case_name, mesh=mesh_name(mesh), baseline=baseline, experts=res, not_applicable=skipped),
              open(out, "w"), indent=1, default=str)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("baseline")
    ap.add_argument("out")
    add_target_args(ap)
    args = ap.parse_args()
    main(args.baseline, args.out, *target(args))
