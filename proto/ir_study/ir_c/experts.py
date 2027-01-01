"""CP2 of the IR C search plan (S2): the expert table.  Every evaluation program of programs.py, on C2 / C5 x the three
meshes at full size, lowered and priced by common/cost.py on h100x8 (model values):
  the catalog families (catalog.families, USP per head dim) with every knob value the catalog generators take: zigzag
  for the agkv / aglatent / ring / passq attentions (catalog.py:298-325), chunks 2 (default) and 4 for asynctp /
  domino (catalog.py:418, :453; test_catalog KNOBS); the carried ring is left out (carry is off).  A composition
  "a|m" (a full layer) and domino-layer take the knobs of each of their parts (`knob_sets`);
  the Mercury hybrid, and on a case with an absorbed attention its absorbed form;
  the absorbed families the e-graph tests place their precomputed weight products for (test_egraph_v2
  test_derived_residents: tpsp[absorb], agkv[absorb] with programs.precomputed, started where read / heads-sharded);
  the programs outside the catalog: heads_x_agkv, tp_x_sp, head_chunked_ulysses, cm_asynctp, ring_merged_qkv,
  column_split, split_kv.
A program that cannot be built or lowered for a case is a row "not applicable" with its error.  `family`: the
catalog family whose generated plans have the lowered plan's signature (catalog.family's definition), over the
families whose generator builds a plan on the case (the domino generator reads each chunk's key prefix only,
catalog.py:453-468, so it cannot build a non-causal case; such families are listed per table).
Variant "noncausal": the non-causal ablation cases (common/noncausal.py), not a workload.  "fused": every program with
every fusable contraction-free edge fused (milp.fuse: the search-mode MILP's rule over the program's own options).

usage (README section 5 environment):
  python -P proto/ir_study/ir_c/experts.py run OUT_DIR {causal|noncausal} [fused]   one JSON per case x mesh, tables
  python -P proto/ir_study/ir_c/experts.py compare DIR_A DIR_B                      the rank of every program in both
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from dataclasses import replace

from autokernel.mesh.ir import Illegal
from autokernel.price.machine import load
from proto.ir_study.common import catalog as C
from proto.ir_study.common import noncausal
from proto.ir_study.common.cases import MESHES, case
from proto.ir_study.common.cost import Blocks, price
from proto.ir_study.common.signature import signature
from proto.ir_study.ir_c import programs as P
from proto.ir_study.ir_c.lower import lower
from proto.ir_study.ir_c.milp import fuse

ZIGZAG = ("agkv", "aglatent", "ring", "passq")
CHUNKS = {"asynctp": (2, 4), "domino": (2, 4)}
OUTSIDE = (P.heads_x_agkv, P.tp_x_sp, P.head_chunked_ulysses, P.cm_asynctp, P.ring_merged_qkv, P.column_split,
           P.split_kv)
PRECOMPUTED = ("tpsp" + C.ABSORB, "agkv" + C.ABSORB)


def knob_sets(name):
    """the knob sets of catalog family `name` beyond its catalog variants: the parts of a composition "a|m" (each
    part's kind after "fsdp+"; domino-layer: domino over the whole layer) -- chunks 2 and 4 when a part is asynctp /
    domino, each crossed with zigzag when a part is a ZIGZAG attention; one set for both parts, as catalog.generate and
    programs.program hand both parts the same knobs (a chunks value is the same in both)"""
    kinds = [p.rpartition("+")[2] for p in name.replace(C.ABSORB, "").split("|")]
    kinds = ["domino" if k == "domino-layer" else k for k in kinds]
    out = [{}]
    chunks = sorted({c for k in kinds if k in CHUNKS for c in CHUNKS[k]})
    if chunks:
        out = [dict(chunks=c) for c in chunks]
    if any(k in ZIGZAG for k in kinds):
        out += [dict(kn, zigzag=True) for kn in out]
    return out


def programs(cs, mesh):
    """[(label, knobs, make)] of every evaluation program on case cs and mesh"""
    out = []
    for name, variants in C.families(cs, mesh).items():
        knobs = [dict(v, **kn) for kn in knob_sets(name) for v in variants]
        out += [(name, kn, lambda name=name, kn=kn: P.program(cs, mesh, name, **kn)) for kn in knobs]
    out.append((C.MERCURY_HYBRID, {}, lambda: P.program(cs, mesh, C.MERCURY_HYBRID)))
    if C.absorbed(cs):
        absorbed = C.through(cs, C.absorbed(cs))
        out.append((C.MERCURY_HYBRID + C.ABSORB, {}, lambda: P.program(cs, mesh, C.MERCURY_HYBRID, choice=absorbed)))
        for name in PRECOMPUTED:
            for sharded in (False, True):
                out.append((name, dict(precomputed="heads-sharded" if sharded else "where read"),
                            lambda name=name, sharded=sharded: _precomputed(cs, mesh, name, absorbed, sharded)))
    out += [(f.__name__, {}, lambda f=f: f(cs, mesh)) for f in OUTSIDE]
    return out


def _precomputed(cs, mesh, name, absorbed, sharded):
    choice = P.precomputed(cs, absorbed)
    prog = P.program(cs, mesh, name, choice=choice)
    if not sharded:
        return prog
    products = sorted(n for c, n in choice.items() if n in cs.params and c in cs.g.extraction.residents)
    heads = P.over(mesh, C.roles(cs, choice).heads[0])
    return replace(prog, parameter_placement=tuple((n, heads) for n in products))


def catalog_keys(cs, mesh):
    """(family -> signature keys of the catalog generators' plans, families whose generator cannot build cs)"""
    keys, failed = {}, []
    for name, variants in C.families(cs, mesh).items():
        try:
            keys[name] = {signature(cs, C.generate(cs, mesh, name, **v)).key for v in variants}
        except ValueError:
            failed.append(name)
    return keys, failed


def rows(cs, mesh, m, tab, keys, fused=False):
    blocks, out = Blocks(cs, m, tab), []
    for label, knobs, make in programs(cs, mesh):
        try:
            prog, edges = make(), ()
            if fused:
                prog, edges = fuse(cs, mesh, prog, m, tab, blocks)
            plan = lower(cs, mesh, prog)
            t0 = time.time()
            r = price(cs, plan, m, tab, blocks)
        except (Illegal, ValueError, IndexError) as e:
            out.append(dict(program=label, knobs=knobs, applicable=False, error=f"{type(e).__name__}: {e}"[:300]))
            continue
        moves = {}
        for grp in r.groups:
            moves[f"{grp.kind} {grp.chosen}"] = moves.get(f"{grp.kind} {grp.chosen}", 0) + 1
        key = signature(cs, plan).key
        out.append(dict(program=label, knobs=knobs, applicable=True,
                        family=next((name for name, ks in keys.items() if key in ks), None),
                        tasks=len(plan.tasks), makespan=r.makespan, critical=r.critical, breakdown=r.breakdown,
                        weight_bytes=[r.weight_bytes[d] for d in sorted(r.weight_bytes)],
                        peak_bytes=[r.peak_bytes[d] for d in sorted(r.peak_bytes)], moves=moves,
                        fused_edges=len(edges), price_seconds=time.time() - t0))
    return out


def table(rs):
    """markdown rows, fastest first (milliseconds, GiB per device: max)"""
    head = ("| rank | program | knobs | family | makespan | compute | merge | NCCL | CE | wait comm | wait devices | "
            "launches | fused edges | weights | peak |\n|" + "---|" * 15)
    lines = [head]
    ok = sorted((r for r in rs if r["applicable"]), key=lambda r: r["makespan"])
    for k, r in enumerate(ok, 1):
        b = r["breakdown"]
        ms = [f"{x * 1e3:.3f}" for x in (r["makespan"], b["compute"], b["merge"], b["nccl"], b["ce"], b["wait_comm"],
                                         b["wait_devices"])]
        knobs = " ".join(f"{k_}={v}" for k_, v in r["knobs"].items()) or "-"
        gib = f"{max(r['weight_bytes']) / 2**30:.3f} | {max(r['peak_bytes']) / 2**30:.2f}"
        lines.append(f"| {k} | {r['program']} | {knobs} | {r['family'] or 'outside'} | " + " | ".join(ms)
                     + f" | {b['kernels']} | {r.get('fused_edges', 0)} | {gib} |")
    for r in rs:
        if not r["applicable"]:
            knobs = " ".join(f"{k_}={v}" for k_, v in r["knobs"].items()) or "-"
            lines.append(f"| n/a | {r['program']} | {knobs} | not applicable: {r['error'][:120]} |")
    return "\n".join(lines)


CASES = {"causal": case, "noncausal": noncausal.case}


def run(out_dir, variant, fused=""):
    m, tab = load("h100x8")
    here = os.path.dirname(os.path.abspath(__file__))
    code = {f: hashlib.sha256(open(os.path.join(here, "..", f)).read().encode()).hexdigest()
            for f in ("common/cost.py", "common/noncausal.py", "ir_c/experts.py", "ir_c/lower.py", "ir_c/price.py",
                      "ir_c/milp.py")}
    if fused not in ("", "fused"):
        raise ValueError(f"run OUT_DIR VARIANT [fused]: got {fused!r}")
    os.makedirs(out_dir, exist_ok=True)
    for name in ("C2", "C5"):
        cs = CASES[variant](name, "full")
        for mesh in MESHES:
            keys, failed = catalog_keys(cs, mesh)
            rs = rows(cs, mesh, m, tab, keys, bool(fused))
            with open(os.path.join(out_dir, f"{_tag(name, mesh)}.json"), "w") as f:
                json.dump(dict(case=name, variant=variant, fused=bool(fused), mesh=mesh, machine="h100x8",
                               sha256=code, generators_failed=failed, rows=rs), f, indent=1)
            print(f"\n### {name} {dict(mesh)} ({variant}{', fused' if fused else ''}; catalog generators that cannot "
                  f"build it: {', '.join(failed) or 'none'})\n\n{table(rs)}", flush=True)


def _tag(name, mesh):
    return f"{name}_{'x'.join(str(n) for _, n in mesh)}"


def compare(dir_a, dir_b):
    """per case x mesh: the programs priced in both runs, their makespans and ranks among them (fastest = 1)"""
    for name in ("C2", "C5"):
        for mesh in MESHES:
            rows_, names = [], []
            for d in (dir_a, dir_b):
                with open(os.path.join(d, f"{_tag(name, mesh)}.json")) as f:
                    res = json.load(f)
                rows_.append({(r["program"], json.dumps(r["knobs"], sort_keys=True)): r
                              for r in res["rows"] if r["applicable"]})
                names.append(res["variant"] + (" fused" if res.get("fused") else ""))
            common = set(rows_[0]) & set(rows_[1])
            both = [{k: (i, rs[k]) for i, k in enumerate(sorted(common, key=lambda k: rs[k]["makespan"]), 1)}
                    for rs in rows_]
            lines = [f"| program | knobs | family | {names[0]} ms | rank | {names[1]} ms | rank | rank change |",
                     "|" + "---|" * 8]
            for key in sorted(common, key=lambda k: both[1][k][0]):
                (r0, a), (r1, b) = both[0][key], both[1][key]
                knobs = " ".join(f"{k}={v}" for k, v in a["knobs"].items()) or "-"
                lines.append(f"| {key[0]} | {knobs} | {b['family'] or a['family'] or 'outside'} | "
                             f"{a['makespan'] * 1e3:.3f} | {r0} | {b['makespan'] * 1e3:.3f} | {r1} | {r0 - r1:+d} |")
            only = sorted(f"{k[0]} {k[1]}" for k in set(rows_[0]) ^ set(rows_[1]))
            print(f"\n### {name} {dict(mesh)}: {names[0]} vs {names[1]}\n\n" + "\n".join(lines)
                  + (f"\n\npriced in one variant only: {'; '.join(only)}" if only else ""), flush=True)


if __name__ == "__main__":
    {"run": run, "compare": compare}[sys.argv[1]](*sys.argv[2:])
