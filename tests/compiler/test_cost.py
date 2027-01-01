"""The S1 plan pricer (common/cost.py) on the full-size traced cases (Llama-3-8B layer at S = 32768: llama_prefill_attention; DeepSeek-V3
layer 0 prefill at 32768: deepseek_v3_prefill_attention), IR C programs of the catalog families lowered at full size, machine h100x8.  Model
values only.

T1 prices agree with IR-0 on the work both price: every block of an SPMD family (one spatial digit, no time digit)
   equals price/leaf.op_time on the equivalent IR-0 Tiling; complete causal attention split on heads uses measured
   calls or the piece's visible pairs and attn_waves (score-part forms: + one launch per
   piece); S1's copy of the per-piece compute lines + IR-0's regional clear and merges == _causal_piece_time; every
   ring step's compute + accumulate fold equals price/serial._library_compute of the IR-0 serial ring, the partial's
   state bytes IR-0's state_bytes, the score-part ring fold serial.py:307-309; Ulysses' all-to-alls, AG-KV's K / V
   all-gathers and TP's reduce-scatter equal price/transfer.lib_time (NCCL) and copy_time (copy engine; without its
   receiver merge pass, which S1 prices as the Merge tasks' folds) of the IR-0 transfer.
T2 timeline semantics on catalog programs: every dependence and resource order respected, makespan >= the busiest
   compute stream and >= the longest dependence path, the critical device's idle = wait_comm + wait_devices; a kernel
   grouping the contraction-free ops ahead of the first contraction is priced below the unfused plan by exactly IR-0's
   fusion savings, recomputed here from the op graph.
"""
import math
from dataclasses import replace

import pytest

from autokernel.mesh.ir import BLOCK, P, Layout, Tiling, bytes_local, layout_of, local_size, replicated, sharded
from autokernel.mesh.steps import StepReal, derive_program, derive_steps, step_x_ranges
from autokernel.mesh.transfer import derive_transfer
from autokernel.price.leaf import attn_waves, measured_time, op_bytes, op_time
from autokernel.price.leaf_tables import stream_time
from autokernel.price.machine import load
from autokernel.price.serial import _causal_piece_time, _library_compute, state_bytes
from autokernel.price.transfer import copy_time, lib_time
from autokernel.runtime.dispatch import _attention_interval_pieces, attention_roles, capable_impls, dispatch, library_op
from tests.compiler import catalog as C
from autokernel.compiler.ir.geometry import coverage, ivs, project
from workloads.cases import MESHES, case
from autokernel.compiler.cost import Blocks, _piece_compute, nbytes, price
from autokernel.compiler.ir.tasks import Compute
from autokernel.compiler.ir.signature import CONTRACTING
from autokernel.compiler.ir.block import BlockProgram
from autokernel.compiler.lower import computed, lower
from tests.compiler.programs import program

FLAT = MESHES[0]


@pytest.fixture(scope="module")
def machine():
    return load("h100x8")


def _plan(name, mesh, family, **knobs):
    cs = case(name, "full")
    prog = program(cs, mesh, family, **knobs)
    return cs, prog, lower(cs, mesh, prog)


# ----------------------------------------------------------------------------------------------- T1
def _attention_sizes(g, op, tiling):
    """(instances, score width, value width) of a library attention under an IR-0 tiling (serial.py:71-75)"""
    q, _, v = op.inputs
    inst = math.prod(math.prod(local_size(g, op, tiling, a) for a in axes) for axes in attention_roles(g, op, q)[1:3])
    score, value = (math.prod(local_size(g, op, tiling, a) for a in attention_roles(g, op, t)[4]) for t in (q, v))
    return inst, score, value


@pytest.mark.parametrize("name,family", [("llama_prefill_attention", "ulysses"), ("llama_prefill_attention", "agkv"), ("llama_prefill_attention", "tpsp"), ("deepseek_v3_prefill_attention", "ulysses"),
                                         ("deepseek_v3_prefill_attention", "tpsp"), ("deepseek_v3_prefill_attention", "tpsp" + C.ABSORB), ("deepseek_v3_prefill_attention", "agkv" + C.ABSORB)])
def test_spmd_blocks_equal_ir0(name, family, machine):
    """Check the minimum over legal IR-0 calls, including live output copies for regional attention."""
    m, tab = machine
    cs, prog, plan = _plan(name, FLAT, family)
    g, blocks = cs.g, Blocks(cs, m, tab)
    tc, hbm, sms = m.gpu.compute["tc"], m.memories["hbm"].peak, m.gpu.sms
    fams = {f.op: f for f in prog.mappings}
    checked = attention = 0
    for task in plan.tasks:
        if not isinstance(task, Compute):
            continue
        fam, op = fams[task.op], g.op_by_name(task.op)
        assert all(d.role == "u" for d in fam.splits), fam            # SPMD on the flat mesh: one spatial digit
        tiling = Tiling("mesh", op.name, tuple(("u", d.axis, BLOCK) for d in fam.splits))
        mine, ir0 = blocks.compute(task.op, task.region), op_time(g, op, tiling, m, tab)
        if not (op.kind == "attention" and op.spec.get("causal")):
            assert mine == ir0, (task.op, task.dev)
            checked += 1
            continue
        qa, ka = op.spec["query_axis"], op.spec["key_axis"]
        if {d.axis for d in fam.splits} & {qa, ka}:
            continue        # a query-sharded causal leaf: IR-0 prices it with its cp_ranges geometry, not shared work
        lop = library_op(g, op)
        impls = capable_impls(g, lop, tiling)
        if len(lop.inputs) == 3:
            S = g.axes[qa].size
            inst, score, value = _attention_sizes(g, lop, tiling)
            exact = 2 * (score + value) * inst * (S * (S + 1) // 2) / (tc * attn_waves(S, inst, sms))
            half = 2 * (score + value) * S * S * inst * 0.5 / tc                         # leaf.py:441, :452, :509
            assert min(exact, half) > op_bytes(g, lop, tiling) / hbm
            calls = [measured_time(g, lop, tiling, m, impl) for impl in impls]
            copies = sum(stream_time(m, 2 * bytes_local(g, layout_of(g, o, tiling, "out"))) + m.launch("graph")
                         for o in lop.outputs if o in blocks.live)
            expected = min(t if t is not None else exact + m.launch("graph") for t in calls) + copies
            assert mine == pytest.approx(expected, rel=1e-12), (task.op, task.dev)
        else:                                                   # one diagonal piece: the whole leaf + its launch
            best = min(op_time(g, op, tiling, m, tab, impl=impl) for impl in impls)
            assert mine == best + m.launch("graph"), (task.op, task.dev)
        print(f"{name} {family} {task.op} dev {task.dev}: S1 {mine * 1e3:.4f} ms, IR-0 op_time {ir0 * 1e3:.4f} ms "
              f"(model)")
        attention += 1
    assert checked and (attention or "agkv" in family)


def _ring(cs, choice=None):
    """the attention of `cs` (G' `choice`), its library op, the IR-0 ring Tiling (queries over u, keys serial along
    u) and its StepPlan"""
    g = cs.g
    op = g.op_by_name(C.roles(cs, choice).attention)
    qa, ka = op.spec["query_axis"], op.spec["key_axis"]
    ring = Tiling("mesh", op.name, (("u", qa, BLOCK),), serial=((ka, 1, ("u",), BLOCK),))
    return op, library_op(g, op), ring, derive_steps(g, op, ring)


@pytest.mark.parametrize("name", ["llama_prefill_attention", "deepseek_v3_prefill_attention"])
def test_piece_compute_plus_regional_terms(name, machine):
    """S1's copy of the per-piece compute lines (cost._piece_compute) + the region clear (serial.py:85-91) + the
    per-piece regional merges (:98-101), recomputed here, == IR-0's _causal_piece_time on every ring step's pieces"""
    m, _ = machine
    cs, _, plan = _plan(name, FLAT, "ring")
    g = cs.g
    op, lop, ring, _ = _ring(cs)
    qa, ka = op.spec["query_axis"], op.spec["key_axis"]
    flash = dispatch(g, op) == "flash"
    assert not flash                                            # the cuDNN branches of serial.py:85-101
    inst, _, value = _attention_sizes(g, lop, ring.base())
    out_bytes, work_bytes = inst * (value * g.tensors[lop.inputs[0]].esize + 4), inst * (4 * value + 4)
    launch = m.launch("graph")
    steps = 0
    for task in plan.tasks:
        if isinstance(task, Compute) and task.op == op.name:
            rows = ivs(g, task.region, qa)
            pieces = _attention_interval_pieces(rows, ivs(g, task.region, ka), True)
            total = sum(hi - lo for lo, hi in rows)
            clear = stream_time(m, total * (work_bytes + 4 * inst)) + 3 * launch
            merges = sum(stream_time(m, r * (out_bytes + work_bytes)) + 2 * launch if len(pieces) == 1 and not causal
                         else stream_time(m, r * (out_bytes + 2 * work_bytes)) + launch
                         for _, r, _, _, causal in pieces)
            ref = _causal_piece_time(g, lop, ring.base(), m, flash)(pieces, total)
            assert _piece_compute(g, lop, ring.base(), m, flash, pieces) + clear + merges == pytest.approx(ref,
                                                                                                         rel=1e-12)
            steps += 1
    assert steps == 8 * 9 // 2


@pytest.mark.parametrize("name", ["llama_prefill_attention", "deepseek_v3_prefill_attention"])
def test_ring_steps_equal_ir0(name, machine):
    """every ring step writing a partial: S1's step compute + its accumulate fold == IR-0's _library_compute of the
    serial ring (serial.py:279-354).  S1 folds r times on device r (its first block is the accumulator), IR-0 r + 1
    times (it also folds the first step into its initial state); device 0's one block is complete under the mask (S1:
    one library call writing values).  The partial's state bytes == IR-0's state_bytes"""
    m, tab = machine
    cs, _, plan = _plan(name, FLAT, "ring")
    g, blocks = cs.g, Blocks(cs, m, tab)
    op, lop, ring, sp = _ring(cs)
    ka = op.spec["key_axis"]
    prog = derive_program(g, op, ring, StepReal("owner", "collective"), sp)
    comp = _library_compute(g, op, ring, sp, prog, m, tab)
    report = price(cs, plan, m, tab, blocks)
    o = lop.outputs[0]
    for dev in range(8):
        computes = sorted((t for t in plan.tasks if isinstance(t, Compute) and t.op == op.name and t.dev == dev),
                          key=lambda t: t.step)
        folds = [nd.dur for nd in report.nodes if nd.kind == "merge" and nd.res == (("compute", dev),)]
        task = computes[0]
        fold = blocks.fold(lop, o, coverage(g, lop, o, task.region), project(g, lop, task.region, o), own=True)
        assert len(computes) == dev + 1
        assert (folds == [0.0]) if dev == 0 else (len(folds) == dev and set(folds) == {fold})
        ir0 = {st.s: c for st, c in zip(prog.steps[dev], comp[dev])}
        for task in computes:
            s, = [s for s in range(sp.T)
                  if tuple(map(tuple, step_x_ranges(g, sp, dev, s))) == ivs(g, task.region, ka)]
            mine = blocks.compute(op.name, task.region)
            if dev:
                assert mine + fold == pytest.approx(ir0[s], rel=1e-12), (dev, s)
            else:       # device 0's one block is complete under the mask: one library call writing values (Fix 1)
                print(f"{name} ring device 0: S1 {mine * 1e6:.1f} us (values) vs IR-0 regional step + fold "
                      f"{ir0[s] * 1e6:.1f} us (model)")
        cov = coverage(g, lop, o, task.region)
        assert blocks.state(lop, o, cov, project(g, lop, task.region, o)) == state_bytes(g, ring, sp, o)
    print(f"{name} ring: S1 fold per step {fold * 1e6:.2f} us = IR-0's (model)")


def test_score_part_ring_fold_equals_ir0(machine):
    """the absorbed MLA ring (a score-part form, no regional call): S1's accumulate fold == serial.py:307-309 from
    IR-0's state_bytes of the IR-0 ring (the step compute differs: IR-0's pair rate comes from its query-sharded
    leaf)"""
    m, tab = machine
    cs, prog, plan = _plan("deepseek_v3_prefill_attention", FLAT, "ring" + C.ABSORB)
    g = cs.g
    op, lop, ring, sp = _ring(cs, dict(prog.graph_selection))
    lse = [o for o, rule in sp.out_rule.items() if rule == "accumulate" and sp.contract.get(o) is not None
           and any(a.kind == "max" for a in sp.contract[o].accs)]
    ref = stream_time(m, sum(5 * state_bytes(g, ring, sp, o) + bytes_local(g, layout_of(g, o, ring.base(), "out"))
                             for o in lse)) + 3 * m.launch("graph")
    folds = {nd.dur for nd in price(cs, plan, m, tab).nodes if nd.kind == "merge" and nd.dur}
    assert lse and folds and all(f == pytest.approx(ref, rel=1e-12) for f in folds)


def _group(report, t, kind):
    found = [grp for grp in report.groups if grp.tensor == t and grp.kind == kind]
    assert len(found) == 1, (t, kind, [(grp.tensor, grp.kind) for grp in report.groups])
    return found[0]


def _check_transfer(g, m, grp, tr):
    """the copies only: copy_time's receiver merge pass (transfer.py:178-179) is S1's Merge folds"""
    nccl, ce = lib_time(g, tr, m), copy_time(g, replace(tr, merge=""), m, "ce")
    assert grp.options[f"nccl:{grp.kind}"] == nccl and grp.options["ce"] == ce
    print(f"{grp.tensor} {grp.kind}: NCCL {nccl * 1e6:.1f} us, CE {ce * 1e6:.1f} us"
          + (f" + IR-0 merge pass {(copy_time(g, tr, m, 'ce') - ce) * 1e6:.1f} us" if tr.merge else "")
          + f", chosen {grp.chosen} (model)")


def test_move_groups_equal_ir0(machine):
    m, tab = machine
    cs, _, plan = _plan("llama_prefill_attention", FLAT, "ulysses")
    g, R = cs.g, C.roles(cs)
    report = price(cs, plan, m, tab)
    att = g.op_by_name(R.attention)
    out = cs.class_of[att.outputs[0]]
    for t in dict.fromkeys(att.inputs):
        _check_transfer(g, m, _group(report, t, "all-to-all"),
                        derive_transfer(g, t, sharded(g, t, "u", R.seq), sharded(g, t, "u", R.heads[0])))
    _check_transfer(g, m, _group(report, out, "all-to-all"),
                    derive_transfer(g, out, sharded(g, out, "u", R.heads[0]), sharded(g, out, "u", R.seq)))
    cs, _, plan = _plan("llama_prefill_attention", FLAT, "agkv")
    report = price(cs, plan, m, tab)
    for t in dict.fromkeys(att.inputs[1:]):
        _check_transfer(g, m, _group(report, t, "all-gather"),
                        derive_transfer(g, t, sharded(g, t, "u", R.seq), replicated(g, t)))
    cs, prog, plan = _plan("llama_prefill_attention", FLAT, "tpsp")
    report = price(cs, plan, m, tab)
    row, = [f.op for f in prog.mappings if C._gemm_kind(R, g, f.op, cs.params) == "row"]
    t = cs.class_of[g.op_by_name(row).outputs[0]]
    over = g.op_by_name(row).contract_axes[0]
    _check_transfer(g, m, _group(report, t, "reduce-scatter"),
                    derive_transfer(g, t, Layout(t, "mesh", (("u", P("sum", over=over)),)), sharded(g, t, "u", R.seq)))


# ----------------------------------------------------------------------------------------------- T2
SEMANTICS = [("llama_prefill_attention", FLAT, "ulysses", {}), ("llama_prefill_attention", FLAT, "ring", {}), ("llama_prefill_attention", FLAT, "agkv", {}),
             ("llama_prefill_attention", FLAT, C.MERCURY_HYBRID, {}), ("llama_prefill_attention", FLAT, "tpsp", {}), ("llama_prefill_attention", MESHES[1], "usp", dict(head_dim="a")),
             ("deepseek_v3_prefill_attention", FLAT, "tpsp", {}), ("deepseek_v3_prefill_attention", FLAT, "ring", {}), ("deepseek_v3_prefill_attention", FLAT, "agkv" + C.ABSORB, {})]


@pytest.mark.parametrize("name,mesh,family,knobs", SEMANTICS)
def test_timeline_semantics(name, mesh, family, knobs, machine):
    m, tab = machine
    cs, _, plan = _plan(name, mesh, family, **knobs)
    r = price(cs, plan, m, tab)
    nodes = r.nodes
    assert sorted(i for nd in nodes for i in nd.tasks) == list(range(len(plan.tasks)))
    eps = 1e-12
    for nd in nodes:
        assert all(nd.start >= nodes[p].finish - eps for p in nd.deps), nd.name
        assert nd.dur >= 0 and nd.finish == nd.start + nd.dur
    by = {}
    for k, nd in enumerate(nodes):
        for res in nd.res:
            by.setdefault(res, []).append(k)
    for ks in by.values():
        ks.sort(key=lambda k: nodes[k].order)
        assert all(nodes[b].start >= nodes[a].finish - eps for a, b in zip(ks, ks[1:]))
    path = {}

    def longest(k):
        if k not in path:
            path[k] = nodes[k].dur + max((longest(p) for p in nodes[k].deps), default=0.0)
        return path[k]
    assert r.makespan >= max(longest(k) for k in range(len(nodes))) - eps
    assert r.makespan >= max(b["compute"] for b in r.busy.values()) - eps
    b = r.breakdown
    assert b["wait_comm"] >= 0 and b["wait_devices"] >= 0
    assert b["wait_comm"] + b["wait_devices"] == pytest.approx(b["idle"], abs=1e-12)
    print(f"{name} {dict(mesh)} {family}: makespan {r.makespan * 1e3:.3f} ms (model) on device {r.critical}: "
          + ", ".join(f"{k} {b[k] * 1e3:.3f} ms" for k in ("compute", "merge", "nccl", "idle", "wait_comm",
                                                             "wait_devices", "ce"))
          + f", {b['kernels']} launches; peak {max(r.peak_bytes.values()) / 2**30:.2f} GiB, "
          f"weights {max(r.weight_bytes.values()) / 2**30:.3f} GiB")


def test_group_kernel_saves_the_fusion_savings(machine):
    """the contraction-free ops ahead of the first contraction (the input RMSNorm) in one kernel per device"""
    m, tab = machine
    cs, prog, plan = _plan("llama_prefill_attention", FLAT, "agkv")
    g, choice = cs.g, {**cs.choice, **dict(prog.graph_selection)}
    ops = computed(cs, choice)
    first = next(k for k, o in enumerate(ops) if g.op_by_name(o).kind in CONTRACTING)
    group = set(ops[:first])
    assert len(group) > 1
    fused = BlockProgram(tuple(replace(f, kernel="group:norm") if f.op in group else f for f in prog.mappings),
                    prog.parameter_placement, prog.graph_selection, prog.fences)
    fplan = lower(cs, FLAT, fused)
    blocks = Blocks(cs, m, tab)
    base, mine = price(cs, plan, m, tab, blocks), price(cs, fplan, m, tab, blocks)
    producer = {cs.class_of[o]: n for n in ops for o in g.op_by_name(n).outputs}
    readers = {}
    for n in ops:
        for t in g.op_by_name(n).inputs:
            readers.setdefault(t, set()).add(n)
    saved = {}
    for task in fplan.tasks:
        if isinstance(task, Compute) and task.op in group:
            op = g.op_by_name(task.op)
            moved = sum(nbytes(g, t, project(g, op, task.region, t)) for t in dict.fromkeys(op.inputs)
                        if producer.get(t) in group)
            moved += sum(nbytes(g, o, project(g, op, task.region, o)) for o in op.outputs
                         if readers.get(cs.class_of[o]) and readers[cs.class_of[o]] <= group
                         and cs.class_of[o] not in cs.outputs)
            saved[task.dev] = saved.get(task.dev, 0.0) + moved / m.memories["hbm"].peak
    expect = {d: s + (len(group) - 1) * m.launch("graph") for d, s in saved.items()}
    kernels = [nd for nd in mine.nodes if nd.kind == "compute" and len(nd.tasks) > 1]
    assert len(kernels) == 8
    for nd in kernels:
        dev = nd.res[0][1]
        assert nd.saved == pytest.approx(expect[dev], rel=1e-12)
        assert nd.dur == pytest.approx(sum(blocks.compute(plan_task.op, plan_task.region)
                                           for plan_task in (fplan.tasks[i] for i in nd.tasks)) - expect[dev],
                                       rel=1e-12)
    assert base.makespan - mine.makespan == pytest.approx(expect[mine.critical], rel=1e-9)
    print(f"llama_prefill_attention agkv, {len(group)} ops in one kernel per device: makespan {base.makespan * 1e3:.4f} -> "
          f"{mine.makespan * 1e3:.4f} ms, savings {expect[mine.critical] * 1e6:.2f} us (model)")
