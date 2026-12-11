"""Plan JSONs, unfused and fused, of already-searched programs (no search): for the H100 executor (h100_anchor/
execute.py), the plans.py record -- top-level case / mesh, program, Plan, S1 report -- plus `fused` (false / true):
  unfused   the program with every "group:" kernel back to "own" (lns.own_kernels; the record run_twostage.py writes by
            default, unchanged)
  fused     the program as milp.fuse grouped it: its "group:<name>" kernels kept, so the Plan's Compute tasks carry them
            and S1's timeline has one compute node per (device, group) -- the nodes the executor runs as one fused
            callable (h100_anchor/fused_group.py)
both at the program's weight starts, each with its own S1 (fused_s1_ms / unfused_s1_ms both recorded).
Sources (SOURCES): the run_twostage.py `programs` of fullayer/m3_final/<case>_<mesh> (search_1, expert_best,
static_default: macro program -> coarsen.unpack -> milp.fuse, at the recorded starts) and M0c experts (experts.programs'
program -> milp.fuse, at its M0c final starts, fullayer/m0c/out/2_baseline).
usage (README section 5 environment): python -P export_plans.py OUT_DIR [CASE_MESH_NAME ...]
  (default: every SOURCES entry; names as "C4_2x4_search_1")"""
import json
import os
import sys
from dataclasses import replace

from autokernel.price.machine import load
from proto.ir_study.common.cases import MESH_NAMES, case, mesh_name
from proto.ir_study.common.cost import Blocks, price
from proto.ir_study.h100_anchor.plans import plan_from, plan_json, program_json, report_json
from proto.ir_study.ir_c import experts as E
from proto.ir_study.ir_c import lns
from proto.ir_study.ir_c.coarsen import coarsen, unpack
from proto.ir_study.ir_c.ir import Digit, Family, Program
from proto.ir_study.ir_c.lower import lower
from proto.ir_study.ir_c.milp import fuse
from proto.ir_study.ir_c.space import param_options

FULLAYER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fullayer")
SOURCES = {("C4", "2x4", "search_1"): ("m3_final", "search_1"),
           ("C4", "2x4", "ulysses_sp"): ("m3_final", "expert_best"),
           ("C4", "2x4", "tpsp_sp"): ("m0c", "tpsp|sp", {}),
           ("C4", "2x4", "static_spmd_default"): ("m3_final", "static_default"),
           ("C6", "2x4", "search_1"): ("m3_final", "search_1"),
           ("C6", "2x4", "tpsp_sp"): ("m3_final", "expert_best"),
           ("C6", "2x4", "ulysses_sp"): ("m0c", "ulysses|sp", {}),
           ("C4", "2x4", "tpsp_tpsp"): ("m0c", "tpsp|tpsp", {}),
           ("C6", "2x4", "tpsp_tpsp"): ("m0c", "tpsp|tpsp", {}),
           # every weight starting where its readers read it (no params: lower.place_params / price.Space's None
           # placement); ulysses|sp reads every weight whole on every device, so this is the replicated start
           ("C4", "2x4", "ulysses_sp_replicated"): ("m0c", "ulysses|sp", {}, "where_read"),
           ("C6", "2x4", "ulysses_sp_replicated"): ("m0c", "ulysses|sp", {}, "where_read"),
           ("C6", "2x4", "cm_asynctp"): ("m0c", "cm_asynctp", {}),
           ("C6", "2x4", "static_spmd_default"): ("m3_final", "static_default")}


def starts(cs, mesh, axes_params):
    out = []
    for w, axes in axes_params:
        cand = [d for d in param_options(cs.g, w, mesh) if [x.axis for x in d] == list(axes)]
        assert len(cand) == 1, (w, axes)
        out.append((w, cand[0]))
    return tuple(out)


def macro(pj):
    fams = tuple(Family(d["op"], tuple(Digit(x["axis"], x["n"], x["role"], tuple(x["shift"]), x["zigzag"])
                                       for x in d["digits"]), d["merge"], d["kernel"],
                        tuple(tuple(r) for r in d["routes"])) for d in pj["families"])
    return Program(fams, (), tuple(tuple(c) for c in pj["choice"]), tuple(pj["fences"]))


def fused_program(cn, ms, src, m=None, tab=None, blocks=None):
    """(case, mesh, the source's program as milp.fuse groups it, at its recorded weight starts)"""
    cs, mesh = case(cn, "full"), MESH_NAMES[ms]
    if m is None:
        m, tab = load("h100x8")
        blocks = Blocks(cs, m, tab)
    if src[0] == "m3_final":
        rec = json.load(open(os.path.join(FULLAYER, "m3_final", f"{cn}_{ms}", f"twostage_{cn}_{ms}_full.json")))
        p = rec["programs"][src[1]]
        prog = fuse(cs, mesh, unpack(coarsen(cs), macro(p["macro_program"])), m, tab, blocks)[0]
        axes = p["starts"]
    else:
        label, knobs = src[1], src[2]
        rows = json.load(open(os.path.join(FULLAYER, "m0c", "out", "2_baseline", f"b_baseline_{cn}_{ms}.json")))
        p = next(x for x in rows["programs"] if x["program"] == label and x["knobs"] == knobs)
        make = next(mk for lb, kn, mk in E.programs(cs, mesh) if lb == label and kn == knobs)
        if src[3:] == ("where_read",):
            return cs, mesh, replace(fuse(cs, mesh, replace(make(), params=()), m, tab, blocks)[0], params=())
        prog = fuse(cs, mesh, make(), m, tab, blocks)[0]
        axes = p["best"]["params"]
    return cs, mesh, replace(prog, params=starts(cs, mesh, axes))


def records(cs, mesh, label, name, prog, m, tab, blocks, source):
    """the unfused and the fused plans.py record of program `prog` (its kernels as milp.fuse left them)"""
    out = {}
    s1 = {}
    for fused, p in ((False, lns.own_kernels(prog)), (True, prog)):
        plan = lower(cs, mesh, p, name)
        if plan_from(plan_json(plan)).tasks != plan.tasks:
            raise AssertionError(f"{name}: the plan JSON does not round-trip")
        r = price(cs, plan, m, tab, blocks)
        s1[fused] = r.makespan * 1e3
        out[fused] = dict(label=label, name=name, case=cs.name, mesh=mesh_name(mesh), fused=fused,
                          program=program_json(p), weights=dict(source=source), plan=plan_json(plan),
                          s1=report_json(r))
    for rec in out.values():
        rec.update(unfused_s1_ms=s1[False], fused_s1_ms=s1[True])
    return out[False], out[True]


def write_pair(out_dir, stem, unfused, fused):
    paths = []
    for rec, tag in ((unfused, "unfused"), (fused, "fused")):
        path = os.path.join(out_dir, f"{stem}_{tag}.json")
        json.dump(rec, open(path, "w"))
        paths.append(path)
    return paths


def main(out_dir, names):
    os.makedirs(out_dir, exist_ok=True)
    m, tab = load("h100x8")
    blocks = {}
    for (cn, ms, name), src in SOURCES.items():
        stem = f"{cn}_{ms}_{name}"
        if names and stem not in names:
            continue
        if cn not in blocks:
            blocks[cn] = Blocks(case(cn, "full"), m, tab)
        cs, mesh, prog = fused_program(cn, ms, src, m, tab, blocks[cn])
        u, f = records(cs, mesh, name, name, prog, m, tab, blocks[cn], f"{'/'.join(map(str, src))} (export_plans.py)")
        paths = write_pair(out_dir, stem, u, f)
        groups = sum(1 for nd in f["s1"]["nodes"] if nd["kind"] == "compute" and len(nd["tasks"]) > 1)
        print(f"{stem}: S1 unfused {u['unfused_s1_ms']:.3f} ms, fused {f['fused_s1_ms']:.3f} ms; fused compute nodes "
              f"{groups}; {[os.path.basename(p) for p in paths]}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
