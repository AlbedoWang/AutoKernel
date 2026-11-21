"""The one printer of fold code: the in-loop update of a contract's fields, the merge of two
partial states and the finalize, as C / CUDA expressions.  Every user prints through here: the general engine's loop
body and split merge (codegen/general.py), a standalone merge kernel, the mesh-level partial merge and the
carried state between ring steps.  Semantics = kernel.contract.fold_states (tests/unit/test_fold.py compiles the printed
merge on the CPU and compares it with fold_states on random states, -inf rows included).

Per element of a field: an independent max  m <- max(m, v);  its coupled sums (fields rescaled with it)
s <- s * g(m_old - m_new) (0 when m_old = -inf) before the chunk's sum, computed with the new max, is added (0 when the
new max is -inf: every key of the row masked so far); an independent sum s <- s + v.
"""
from __future__ import annotations


def _f(ty):
    return "f" if ty == "float" else ""


def g_fn(g, ty="float"):
    return {"exp": "exp", "exp2": "exp2"}[g or "exp"] + _f(ty)


def max_expr(a, b, ty="float"):
    return f"fmax{_f(ty)}({a}, {b})"


def neg_inf(ty="float"):
    return "(-INFINITY)"


def scale_expr(m_old, m_new, g, ty="float"):
    """g(m_old - m_new), 0 when m_old is -inf (an empty partial state contributes nothing)"""
    return f"(isinf({m_old}) && {m_old} < 0 ? ({ty})0 : {g_fn(g, ty)}({m_old} - {m_new}))"


def guard_expr(v, m_new, ty="float"):
    """a coupled chunk sum computed with the new max: 0 where the max is still -inf (exp(-inf - -inf) is NaN)"""
    return f"(isinf({m_new}) && {m_new} < 0 ? ({ty})0 : {v})"


# ----------------------------------------------------------------------------------------------- loop body
def fold_max_stmts(field, v, scale_out, g, ty="float"):
    """m <- max(m, v); scale_out <- g(m_old - m_new) (the factor its coupled sums are multiplied by)"""
    return [f"{{ const {ty} _mo = {field}; const {ty} _mn = {max_expr('_mo', v, ty)};",
            f"  {scale_out} = {scale_expr('_mo', '_mn', g, ty)}; {field} = _mn; }}"]


def fold_sum_stmt(field, v, norm=None, ty="float"):
    if norm is not None:
        return f"{field} += {guard_expr(v, norm, ty)};"
    return f"{field} += {v};"


# ----------------------------------------------------------------------------------------------- merge of two states
def merge_max_stmts(L, R, sl_out, sr_out, g, ty="float"):
    """for one element of a max field: the merged max into L, the two scales its coupled sums use"""
    return [f"{{ const {ty} _m = {max_expr(L, R, ty)};",
            f"  {sl_out} = {scale_expr(L, '_m', g, ty)}; {sr_out} = {scale_expr(R, '_m', g, ty)}; {L} = _m; }}"]


def merge_sum_stmt(L, R, sl=None, sr=None):
    if sl is not None:
        return f"{L} = {L} * {sl} + {R} * {sr};"
    return f"{L} += {R};"


def merge_c_function(contract, spans, name="ak_merge", ty="double"):
    """a C function merging state R into state L for `contract`.  spans: field name -> (outer, inner) element counts:
    a coupled sum field has outer = the elements of its max field and inner = its extra elements per max element
    (attention's O: one max per row, D outputs per row).  Fields are passed in contract.accs order as pointers."""
    accs = contract.accs
    args = ", ".join(f"{ty}* L{i}, const {ty}* R{i}" for i in range(len(accs)))
    idx = {a.name: i for i, a in enumerate(accs)}
    out = [f"void {name}({args}) {{"]
    maxes = [a for a in accs if a.kind == "max" and a.norm is None]
    for a in maxes:
        i = idx[a.name]
        n = spans[a.name][0]
        coupled = [b for b in accs if b.norm is a]
        out.append(f"  for (long e = 0; e < {n}; ++e) {{")
        out.append(f"    {ty} sl, sr;")
        out += ["    " + s for s in merge_max_stmts(f"L{i}[e]", f"R{i}[e]", "sl", "sr", getattr(a, "_g", "exp"), ty)]
        for b in coupled:
            j = idx[b.name]
            inner = spans[b.name][1]
            out.append(f"    for (long q = 0; q < {inner}; ++q) {merge_sum_stmt(f'L{j}[e * {inner} + q]', f'R{j}[e * {inner} + q]', 'sl', 'sr')}")
        out.append("  }")
    for a in accs:
        if a.kind == "sum" and a.norm is None:
            i = idx[a.name]
            n = spans[a.name][0] * spans[a.name][1]
            out.append(f"  for (long e = 0; e < {n}; ++e) {merge_sum_stmt(f'L{i}[e]', f'R{i}[e]')}")
    out.append("}")
    return "\n".join(out)


def print_finalize(value, pulled_values):
    return f"{value} * " + " * ".join(pulled_values) if pulled_values else value
