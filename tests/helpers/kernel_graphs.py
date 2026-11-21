"""small mesh-IR graphs (mesh/ir.py) for the kernel-level tests (one mesh unit so local sizes = global sizes)"""


from autokernel.mesh.ir import Graph, Mesh, Tiling  # noqa: E402
MESH = Mesh((("u", 1),))


def no_tiling(g):
    return {o.name: Tiling("mesh", o.name, ()) for o in g.ops}


def attention_graph(s=32, k=32, h=2, d=16, causal=False):
    g = Graph("attn", MESH)
    g.axis("s", s)
    g.axis("k", k)
    g.axis("h", h)
    g.axis("d", d, flags=("inner",))
    g.tensor("Q", ("s", "h", "d"), role="input")
    g.tensor("K", ("k", "h", "d"), role="input")
    g.tensor("V", ("k", "h", "d"), role="input")
    g.tensor("O", ("s", "h", "d"))
    g.tensor("L", ("s", "h"), dtype="fp32")
    g.op("attn", "attention", ("Q", "K", "V"), ("O", "L"), contract=("k",),
         spec=dict(causal=causal, merge={"k": "lse"}, stats=("L",)))
    g.outputs = ["O"]
    return g


def norm_gemm_graph(m=32, e=32, n=16):
    """C7: rmsnorm then GEMM"""
    g = Graph("c7", MESH)
    g.axis("m", m)
    g.axis("e", e)
    g.axis("n", n)
    g.tensor("X", ("m", "e"), role="input")
    g.param("G", ("e",))
    g.param("W", ("e", "n"))
    g.tensor("Xn", ("m", "e"))
    g.tensor("rstd", ("m",), dtype="fp32")
    g.op("norm", "rowwise", ("X", "G"), ("Xn", "rstd"), spec=dict(fn="rmsnorm", reduce_axis="e", stats=("rstd",)))
    g.tensor("Y", ("m", "n"))
    g.op("gemm", "einsum", ("Xn", "W"), ("Y",), contract=("e",))
    g.outputs = ["Y"]
    return g


def gated_mlp_graph(m=32, e=32, f=16, with_down=False):
    g = Graph("mlp", MESH)
    g.axis("m", m)
    g.axis("e", e)
    g.axis("f", f)
    g.tensor("X", ("m", "e"), role="input")
    g.param("Wup", ("e", "f"))
    g.param("Wgate", ("e", "f"))
    g.tensor("H", ("m", "f"))
    g.tensor("Gt", ("m", "f"))
    g.tensor("Ha", ("m", "f"))
    g.op("up", "einsum", ("X", "Wup"), ("H",), contract=("e",))
    g.op("gate", "einsum", ("X", "Wgate"), ("Gt",), contract=("e",))
    g.op("act", "elementwise", ("Gt", "H"), ("Ha",), spec=dict(fn="silu_mul"))
    if with_down:
        g.param("Wdown", ("f", "e"))
        g.tensor("Z", ("m", "e"))
        g.op("down", "einsum", ("Ha", "Wdown"), ("Z",), contract=("f",))
        g.outputs = ["Z"]
    else:
        g.outputs = ["Ha"]
    return g


def gemm_graph(m=64, k=32, n=32):
    g = Graph("gemm", MESH)
    g.axis("m", m)
    g.axis("k", k)
    g.axis("n", n)
    g.tensor("A", ("m", "k"), role="input")
    g.param("B", ("k", "n"))
    g.tensor("C", ("m", "n"))
    g.op("gemm", "einsum", ("A", "B"), ("C",), contract=("k",))
    g.outputs = ["C"]
    return g


def lora_graph(m=16, k=32, r=8, n=16):
    """Y = (X A) B  with a low-rank r"""
    g = Graph("lora", MESH)
    g.axis("m", m)
    g.axis("k", k)
    g.axis("r", r)
    g.axis("n", n)
    g.tensor("X", ("m", "k"), role="input")
    g.param("A", ("k", "r"))
    g.param("B", ("r", "n"))
    g.tensor("T", ("m", "r"))
    g.tensor("Y", ("m", "n"))
    g.op("xa", "einsum", ("X", "A"), ("T",), contract=("k",))
    g.op("tb", "einsum", ("T", "B"), ("Y",), contract=("r",))
    g.outputs = ["Y"]
    return g


def out_proj_graph(s=16, h=2, d=8, e=16):
    """Wo projection: Y[s,e] = sum_{h,d} O[s,h,d] W[h,d,e]  (a two-axis contraction -> nested reductions)"""
    g = Graph("wo", MESH)
    g.axis("s", s)
    g.axis("h", h)
    g.axis("d", d)
    g.axis("e", e)
    g.tensor("O", ("s", "h", "d"), role="input")
    g.param("W", ("h", "d", "e"))
    g.tensor("Y", ("s", "e"))
    g.op("wo", "einsum", ("O", "W"), ("Y",), contract=("h", "d"))
    g.outputs = ["Y"]
    return g


def scaled_gemm_graph(m=32, k=64, n=32, per_column=False):
    """Y = sum_k X[m,k] W[k,n] S[k,n]  -- an elementwise (dequant-style) scale on the weight operand;
    per_column=True: S[n] (no contraction axis -> an epilogue scale)"""
    g = Graph("sgemm", MESH)
    g.axis("m", m)
    g.axis("k", k)
    g.axis("n", n)
    g.tensor("X", ("m", "k"), role="input")
    g.param("W", ("k", "n"))
    g.param("S", ("n",) if per_column else ("k", "n"))
    g.tensor("Y", ("m", "n"))
    g.op("gemm", "einsum", ("X", "W", "S"), ("Y",), contract=("k",))
    g.outputs = ["Y"]
    return g


def both_sides_scaled_gemm_graph(m=32, k=64, n=32):
    """Y = sum_k (X[m,k] T[m,k]) (W[k,n] S[k,n])  -- elementwise prologues on both MMA operands"""
    g = Graph("bgemm", MESH)
    g.axis("m", m)
    g.axis("k", k)
    g.axis("n", n)
    g.tensor("X", ("m", "k"), role="input")
    g.tensor("T", ("m", "k"), role="input")
    g.param("W", ("k", "n"))
    g.param("S", ("k", "n"))
    g.tensor("Y", ("m", "n"))
    g.op("gemm", "einsum", ("X", "T", "W", "S"), ("Y",), contract=("k",))
    g.outputs = ["Y"]
    return g


def two_gemm_sum_graph(m=16, k=32, n=16):
    """Y = X A + X B"""
    g = Graph("dist", MESH)
    g.axis("m", m)
    g.axis("k", k)
    g.axis("n", n)
    g.tensor("X", ("m", "k"), role="input")
    g.param("A", ("k", "n"))
    g.param("B", ("k", "n"))
    g.tensor("Y1", ("m", "n"))
    g.tensor("Y2", ("m", "n"))
    g.tensor("Y", ("m", "n"))
    g.op("g1", "einsum", ("X", "A"), ("Y1",), contract=("k",))
    g.op("g2", "einsum", ("X", "B"), ("Y2",), contract=("k",))
    g.op("add", "elementwise", ("Y1", "Y2"), ("Y",), spec=dict(fn="add"))
    g.outputs = ["Y"]
    return g
