"""M0c step 1: experts.programs before / after the per-part knob fix, per case (C4, C6) x mesh (8, 2x4, 4x2).
  before  experts_head.py (ir_c/experts.py at HEAD b7dd03f, saved here unchanged): its (label, knobs) list; for 2x4 / 8
          checked equal to the M0b baseline's program list (m0b_baseline/2_baseline/b_baseline_<case>_<mesh>.json)
  after   ir_c/experts.programs of this worktree
  diff    added and removed (label, knobs); a removed entry whose label has an added entry building the same Program
          (old maker vs new maker, both through this worktree's programs.py) is listed as renamed (e.g. {} -> chunks 2,
          the default)
  check   every added (label, knobs) on the case's small instance: built, lowered (ir_c/lower), executed by
          common/check (ok and the largest output error <= 1e-9); a build / lowering that raises ValueError / Illegal /
          IndexError is not applicable, its error kept
  names   the knob rule on every single family name the catalog defines (no "|": the one-block cases' names), with the
          catalog variants it gives the name (head_dim a / b for usp, catalog.py:519-520; {} for every other), equal
          to the HEAD rule (experts.py:53-55 at b7dd03f, restated in `head_rule`), list order included: nothing
          changes for C2 / C5 (by name only; no C2 / C5 case is built)
usage (README section 5 environment): python -P m0c_variants.py OUT.json [PROCESSES]"""
import json
import os
import sys
from multiprocessing import Pool

from autokernel.mesh.ir import Illegal
from proto.ir_study.common import catalog as C
from proto.ir_study.common.cases import MESH_NAMES, case, mesh_name
from proto.ir_study.common.check import check
from proto.ir_study.ir_c import experts as E
from proto.ir_study.ir_c.lower import lower

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import experts_head as H  # noqa: E402

M0B = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "m0b_baseline", "2_baseline")
CASES = ("C4", "C6")
MESHES = ("8", "2x4", "4x2")
TOL = 1e-9


def key(label, knobs):
    return label, json.dumps(knobs, sort_keys=True)


def head_rule(name, variants):
    kind = name.replace(C.ABSORB, "").rpartition("+")[2]
    knobs = [dict(v, chunks=c) for v in variants for c in E.CHUNKS[kind]] if kind in E.CHUNKS else list(variants)
    return knobs + ([dict(v, zigzag=True) for v in variants] if kind in E.ZIGZAG else [])


def small_check(args):
    case_name, mesh_s, label, knobs = args
    cs, mesh = case(case_name), MESH_NAMES[mesh_s]
    try:
        prog = next(mk for lb, kn, mk in E.programs(cs, mesh) if key(lb, kn) == key(label, knobs))()
        plan = lower(cs, mesh, prog)
    except (ValueError, Illegal, IndexError) as ex:
        return dict(case=case_name, mesh=mesh_s, label=label, knobs=knobs, applicable=False,
                    error=f"{type(ex).__name__}: {ex}"[:200])
    r = check(cs, plan)
    err = max(r.error.values()) if r.error else None
    return dict(case=case_name, mesh=mesh_s, label=label, knobs=knobs, applicable=True, ok=r.ok, max_error=err,
                violations=sorted(r.violations), passed=bool(r.ok and err is not None and err <= TOL),
                tasks=len(plan.tasks))


def main(out, procs):
    res, jobs = {}, []
    for cn in CASES:
        cs = case(cn, "full")
        for ms in MESHES:
            mesh = MESH_NAMES[ms]
            before = H.programs(cs, mesh)
            after = E.programs(cs, mesh)
            kb, ka = [key(lb, kn) for lb, kn, _ in before], [key(lb, kn) for lb, kn, _ in after]
            old_make = {key(lb, kn): mk for lb, kn, mk in before}
            new_make = {key(lb, kn): mk for lb, kn, mk in after}
            added = [k for k in ka if k not in set(kb)]
            removed = [k for k in kb if k not in set(ka)]
            renamed = {}
            for k in removed:
                same = [a for a in added if a[0] == k[0] and _same(old_make[k], new_make[a])]
                if same:
                    renamed[k] = same[0]
            m0b = None
            path = os.path.join(M0B, f"b_baseline_{cn}_{ms}.json")
            if os.path.exists(path):
                m0b = [key(p["program"], p["knobs"]) for p in json.load(open(path))["programs"]]
            res[f"{cn} {ms}"] = dict(before=kb, after=ka, added=added, removed=removed,
                                     renamed={f"{a} {b}": f"{c} {d}" for (a, b), (c, d) in renamed.items()},
                                     m0b_equals_before=None if m0b is None else m0b == kb)
            print(f"### {cn} {mesh_name(mesh)}: before {len(kb)}, after {len(ka)}; added {len(added)}, removed "
                  f"{len(removed)} (renamed, same Program: {len(renamed)}); before == M0b program list: "
                  f"{res[f'{cn} {ms}']['m0b_equals_before']}", flush=True)
            for k in removed:
                print(f"    removed {k[0]} {k[1]}" + (f" -> renamed {renamed[k][1]}" if k in renamed else ""))
            for k in added:
                print(f"    added   {k[0]} {k[1]}" + (" (renames a removed entry)" if k in renamed.values() else ""))
            jobs += [(cn, ms, lb, json.loads(kn)) for lb, kn in added if (lb, kn) not in renamed.values()]
    print(f"\nsmall-instance checks: {len(jobs)} added programs (renamed entries excluded)", flush=True)
    with Pool(procs) as pool:
        checks = pool.map(small_check, jobs, chunksize=1)
    for r in checks:
        tail = (f"ok {r['ok']}, max error {r['max_error']:.2e}, tasks {r['tasks']}, violations {r['violations']}"
                if r["applicable"] else f"not applicable: {r['error']}")
        print(f"    {r['case']} {r['mesh']} {r['label']} {json.dumps(r['knobs'], sort_keys=True)}: {tail}")
    app = [r for r in checks if r["applicable"]]
    print(f"small checks: {len(checks)} programs, {len(app)} applicable, {sum(r['passed'] for r in app)} passed "
          f"(ok and max error <= {TOL}), not applicable {len(checks) - len(app)}")
    names = list(C.ATTENTION_FAMILIES) + [f"fsdp+{a}" for a in C.ATTENTION_FAMILIES] + list(C.TP_FAMILIES) + \
        list(C.MLA_FAMILIES) + [a + C.ABSORB for v in C.ABSORBED.values() for a in v] + list(C.DECODE_FAMILIES) + \
        list(C.DECODE_MLP_FAMILIES) + ["sp", "fsdp", "dp"]
    bad = []
    for n in names:
        v = [dict(head_dim="a"), dict(head_dim="b")] if n.rpartition("+")[2] == "usp" else [{}]
        if head_rule(n, v) != [dict(x, **kn) for kn in E.knob_sets(n) for x in v]:
            bad.append((n, v))
    print(f"single names: {len(names)} names, knob rule == HEAD rule (order included) for all: {not bad} {bad}")
    json.dump(dict(lists=res, checks=checks, single_name_mismatches=bad), open(out, "w"), indent=1)
    if bad or any(not r["passed"] for r in app):
        sys.exit(1)


def _same(old, new):
    try:
        return old() == new()
    except (ValueError, Illegal, IndexError):
        return False


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 16)
