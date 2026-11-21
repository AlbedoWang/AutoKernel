"""run tools/solve.py (argv after --) with milp.solve wrapped: dump the problem's transfer candidates / needs of some tensors"""
import json, sys
import autokernel.search.milp as M
TENS = sys.argv[1].split(",")
OUT = sys.argv[2]
orig = M.solve


def wrapped(p, *a, **kw):
    rows = []
    for i, xf in enumerate(p.xfers):
        if xf.tensor in TENS:
            rows.append(dict(i=i, t=xf.tensor, ph=xf.phase, src=str(xf.src), dst=str(xf.dst), real=xf.real.kind,
                             depth=getattr(xf.real, "depth", None), time=xf.time, c_first=xf.c_first, c_last=xf.c_last, p_seg=xf.p_seg))
    needs = [dict(k=[str(x) for x in k], dst=str(d["dst"]), segs=sorted(d["segs"])) for k, d in p.needs.items() if k[0] in TENS]
    sol = orig(p, *a, **kw)
    json.dump(dict(xfers=rows, needs=needs, obj=sol["obj"] if sol else None, nx=len(p.xfers)), open(OUT, "w"), indent=0)
    return sol


M.solve = wrapped
import autokernel.tools.solve as S  # noqa: E402
S.milp.solve = wrapped if hasattr(S, "milp") else None
sys.argv = ["solve"] + sys.argv[sys.argv.index("--") + 1:]
S.main()
