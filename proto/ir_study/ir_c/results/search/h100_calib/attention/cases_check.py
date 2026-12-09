"""Attention table for the full IR C space, step 4: do the whole-layer cases (C3, C4, C6, C7) price regional attention
calls outside the C2 / C5 set?  Per case: its regional attention ops (attn_calls.regional_ops: the ones S1 prices per
library call); for each, the C2 / C5 op of the same name in the same traced model, whether the two graphs are one object
or agree on the op (inputs, outputs, spec, the extents and parts of every axis the op reads), and whether
ir_c/space.skeletons gives the same skeletons on every mesh.  attn_calls.work maps (graph, op, mesh, skeletons) to
calls and reads nothing else of the case, so equal ops and skeletons give equal calls; that is also checked directly on
SAMPLE random skeleton chunks per (op, mesh) (the calls of the chunk in both cases).  The attention ops a case has that
are not regional are listed with what S1 prices them by.
usage: PYTHONPATH=<repo> python -P proto/ir_study/ir_c/results/search/h100_calib/attention/cases_check.py [SAMPLE]
       (README section 5 environment)"""
from __future__ import annotations

import random
import sys
import time

from proto.ir_study.common.cases import CASES, MESHES, case
from proto.ir_study.h100_anchor.attn_calls import regional_ops, work
from proto.ir_study.ir_c import space as SP

BASE = {"llama_prefill": "C2", "deepseek_v3_prefill": "C5"}


def signature(g, op):
    axes = sorted({a for t in (*op.inputs, *op.outputs) for a in g.tensors[t].axes} | set(op.iter_axes))
    return (op.kind, tuple(op.inputs), tuple(op.outputs), repr(sorted(op.spec.items())),
            tuple((a, g.axes[a].size, tuple(g.axes[a].parts or ())) for a in axes),
            tuple((t, tuple(g.tensors[t].axes), g.tensors[t].dtype) for t in (*op.inputs, *op.outputs)))


def main(sample=3):
    rng = random.Random(0)
    for name in ("C3", "C4", "C6", "C7"):
        t0 = time.time()
        cs = case(name, "full")
        g = cs.g
        att = [n for n in cs.ops if g.op_by_name(n).kind == "attention"]
        reg = regional_ops(cs)
        print(f"{name} ({CASES[name][0]}, {CASES[name][1]}): attention ops {att}; regional {reg}")
        for n in att:
            if n not in reg:
                op = g.op_by_name(n)
                print(f"  {n}: not regional (causal {op.spec.get('causal')}, position_mask "
                      f"{bool(op.spec.get('position_mask'))}, inputs {len(op.inputs)}): S1 prices it by "
                      f"Blocks._leaf / op_time (the non-regional branch), no regional library call")
        base = BASE.get(CASES[name][0])
        if not reg:
            continue
        bcs = case(base, "full")
        bg = bcs.g
        for n in reg:
            op = g.op_by_name(n)
            if n not in regional_ops(bcs):
                print(f"  {n}: NOT a regional op of {base}")
                continue
            bop = bg.op_by_name(n)
            same_sig = signature(g, op) == signature(bg, bop)
            print(f"  {n}: same graph object as {base}: {g is bg}; same op signature: {same_sig}")
            for mesh in MESHES:
                sk, bsk = list(SP.skeletons(g, op, mesh)), list(SP.skeletons(bg, bop, mesh))
                same_sk = sk == bsk
                chunks = [sk[i:i + 16] for i in range(0, len(sk), 16)]
                checked = same_calls = 0
                for ch in rng.sample(chunks, min(sample, len(chunks))) if same_sk else []:
                    a = work((name, mesh, n, ch))
                    b = work((base, mesh, n, ch))
                    checked += 1
                    same_calls += a[3:] == b[3:]
                print(f"    mesh {'x'.join(str(x) for _, x in mesh)}: skeletons {len(sk)} vs {len(bsk)} in {base}, equal "
                      f"{same_sk}; sampled chunks with equal digit tuples and calls: {same_calls} / {checked}")
        print(f"  ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 3)
