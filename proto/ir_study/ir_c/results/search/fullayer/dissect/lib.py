"""Dissection of the final-M3 search #1 (shared parts of compare.py / ablate.py / ce_order.py).
  load        the #1 and the expert best of fullayer/m3_final/<case>_<mesh>/twostage_*_full.json (run_twostage.py's
              `programs`: macro program, weight starts as axes, mapped back to space.param_options digits)
  blocks      a MacroOp's block from catalog.roles (case's default G'): attention block (R.attn) or MLP block (R.mlp)
              by its first op in case order, and a part inside it by graph position -- the MacroOp holding R.attention:
              "attention"; a contracting MacroOp before / after it: "QKV" / "o_proj"; a non-contracting one before the
              block's first contracting MacroOp: "norm", between that and R.attention: "QKV path (RoPE, norms)", after
              R.attention: before an o_proj "attention epilogue", else "residual"; in the MLP block "norm" before its
              first contracting MacroOp, else "MLP".  A descriptive labelling for the report, not a search rule
  states      a macro program built from the expert E and the #1 P by feature group: per MacroOp the spatial digits
              (zigzag included) of P where its block's layout is taken, else E's; the time digits, routes and merge of
              P where "time" is taken (P's time digits remapped onto the chosen spatial digits by (axis, extent, mesh
              dim) of their shift digits: lns.Moves.remap; one that does not remap is dropped and counted), else E's
              (remapped likewise); the fence of P where "fence" is taken, else E's; routes kept only where still legal
              (lns.Moves.family), merge consumer unless the family leaves a partial
  price       lns.S1Pool + lns.m4 (unpack -> milp.fuse or every kernel own -> weight_coord_descent -> S1) for the
              re-descended starts, lns.S1Pool.evaluate_macro for given starts"""
import json
import os
from dataclasses import replace

from proto.ir_study.common import catalog as C
from proto.ir_study.common.cases import MESH_NAMES, case
from proto.ir_study.ir_c import lns
from proto.ir_study.ir_c.coarsen import coarsen
from proto.ir_study.ir_c.ir import Digit, Family, Program, is_spatial, timed
from proto.ir_study.ir_c.space import param_options

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "m3_final")
PARTS = ("compute", "merge", "nccl", "ce", "wait_comm", "wait_devices")
SUMMARY = {"norm": "norm", "QKV": "QKV", "QKV path (RoPE, norms)": "RoPE", "attention": "attention",
           "o_proj": "o_proj + residual", "attention epilogue": "o_proj + residual", "residual": "o_proj + residual",
           "MLP": "MLP"}


def fam_of(d):
    digits = tuple(Digit(x["axis"], x["n"], x["role"], tuple(x["shift"]), x["zigzag"]) for x in d["digits"])
    return Family(d["op"], digits, d["merge"], d["kernel"], tuple(tuple(r) for r in d["routes"]))


def macro(pj):
    return Program(tuple(fam_of(f) for f in pj["families"]), (), tuple(tuple(c) for c in pj["choice"]),
                   tuple(pj["fences"]))


def starts(cs, mesh, axes_params):
    out = []
    for w, axes in axes_params:
        cand = [d for d in param_options(cs.g, w, mesh) if [x.axis for x in d] == list(axes)]
        assert len(cand) == 1, (w, axes)
        out.append((w, cand[0]))
    return tuple(out)


class Case:
    def __init__(self, name):
        self.name = name
        cname, ms = name.split("_")
        self.rec = json.load(open(os.path.join(ROOT, name, f"twostage_{name}_full.json")))
        self.cs = case(cname, "full")
        self.mesh = MESH_NAMES[ms]
        self.cg = coarsen(self.cs)
        self.mv = lns.Moves(self.cg, self.mesh)
        P = self.rec["programs"]
        self.P, self.E = macro(P["search_1"]["macro_program"]), macro(P["expert_best"]["macro_program"])
        self.P_starts = starts(self.cs, self.mesh, P["search_1"]["starts"])
        self.E_starts = starts(self.cs, self.mesh, P["expert_best"]["starts"])
        self.P_s1, self.E_s1 = P["search_1"]["s1_ms"], P["expert_best"]["s1_ms"]
        self.label = self._labels()

    def _labels(self):
        cs, cg = self.cs, self.cg
        R = C.roles(cs)
        pos = {op: i for i, op in enumerate(cs.ops)}
        att_pos = pos[R.attention] if R.attention else None
        present = {f.op for f in self.P.families} | {f.op for f in self.E.families}
        out = {}
        for block, ops in (("attention", set(R.attn)), ("MLP", set(R.mlp))):
            mcs = sorted((mc for mc in cg.macros if mc.name in present and mc.ops[0] in ops),
                         key=lambda mc: pos[mc.ops[0]])
            first_c = next((pos[mc.ops[0]] for mc in mcs if mc.is_contracting), None)
            o_projs = [pos[mc.ops[0]] for mc in mcs if mc.is_contracting and att_pos is not None
                       and pos[mc.ops[0]] > att_pos]
            for mc in mcs:
                p = pos[mc.ops[0]]
                if block == "MLP":
                    part = "norm" if first_c is not None and p < first_c and not mc.is_contracting else "MLP"
                elif R.attention in mc.ops:
                    part = "attention"
                elif mc.is_contracting:
                    part = "QKV" if p < att_pos else "o_proj"
                elif first_c is None or p < first_c:
                    part = "norm"
                elif p < att_pos:
                    part = "QKV path (RoPE, norms)"
                else:
                    part = "attention epilogue" if o_projs and p < min(o_projs) else "residual"
                out[mc.name] = (block, part)
        return out

    def block_of(self, name):
        return self.label.get(name, ("?", "?"))[0]

    def state(self, take):
        """the macro program with feature groups `take` (a subset of {"fence", "time", "attention", "MLP"}) from #1,
        the rest from the expert -> (program, dropped time digits)"""
        fp, fe = {f.op: f for f in self.P.families}, {f.op: f for f in self.E.families}
        assert set(fp) == set(fe) and self.P.choice == self.E.choice, "the #1 and the expert differ in G'"
        fams, dropped = [], 0
        for name in [f.op for f in self.E.families]:
            mc = self.cg.macro_by_name[name]
            sp = _spatial(fp[name]) if self.block_of(name) in take else _spatial(fe[name])
            src = fp[name] if "time" in take else fe[name]
            times = tuple(d for _, d in timed(src.digits))
            ts = self.mv.remap(times, src.digits, sp) if times else ()
            if ts is None:
                dropped += len(times)
                ts = ()
            fams.append(self.mv.family(mc, sp + ts, like=src))
        fences = self.P.fences if "fence" in take else self.E.fences
        return Program(tuple(fams), (), self.E.choice, fences), dropped


def _spatial(f):
    return tuple(d for d in f.digits if is_spatial(d))


def strip_time(mv, f):
    """f without its time digits: spatial digits only, routes stream, merge consumer"""
    return Family(f.op, _spatial(f), "consumer", f.kernel)


def row(res, base=None):
    """a priced Result as a report row: S1, breakdown (ms), delta against base (ms)"""
    if res is None or res.illegal is not None:
        return dict(illegal=res.illegal if res is not None else "not priced (M4 failed)")
    b = res.breakdown
    out = dict(s1_ms=res.s1_ms, signature=res.signature, **{k: b[k] * 1e3 for k in PARTS})
    if base is not None:
        out["delta_ms"] = res.s1_ms - base
    return out
