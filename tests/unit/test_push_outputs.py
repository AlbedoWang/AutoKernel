"""A selected C2 push delivers its shard before any further output resharding.

Use the existing full-size mechanism fixtures. These compiler checks cover the executable Plan contract;
the same exported assignments are run by tools.run and check_ops on eight H100s.
"""
import json
from pathlib import Path

import pytest

from autokernel.mesh.ir import Layout, S, replicated
from autokernel.mesh.frag import frag_from_json
from autokernel.mesh.schedule import Realization
from autokernel.runtime.lower import lower
from autokernel.runtime.plan import Plan
from autokernel.search.export import assignment_to_json, plan_from_json
from autokernel.workloads.registry import workload

FIXTURES = Path(__file__).resolve().parents[1] / 'fixtures/plans/mech'


def push_plan(provider, destination):
    data = json.loads((FIXTURES / ('push_gen.json' if provider == 'gen' else 'push_lib.json')).read_text())
    graph, _ = workload(data['workload'])
    assignment = plan_from_json(data)
    if provider == 'template':
        assignment.real = {key: Realization('fused_producer:push') for key in assignment.real}
    target = {'default': None, 'replicated': replicated(graph, 'out'),
              'columns': Layout('out', 'mesh', (('u', S('n')),)),
              'rows': Layout('out', 'mesh', (('u', S('m')),))}[destination]
    assignment.output_layouts = {} if target is None else {'out': target}
    data.update(assignment_to_json(assignment))
    data['kernels'] = assignment.kernels
    # A changed required output layout has no prediction from the original solve.
    data.pop('pred_us', None)
    data.pop('pred_peak_bytes', None)
    return graph, plan_from_json(json.loads(json.dumps(data))), data


@pytest.mark.parametrize('provider', ['gen', 'template', 'lib'])
@pytest.mark.parametrize('destination', ['default', 'replicated', 'columns', 'rows'])
def test_selected_push_delivers_output(provider, destination):
    graph, assignment, _ = push_plan(provider, destination)
    program = Plan.from_json(json.loads(json.dumps(lower(graph, assignment).to_json())))
    buffers = {b.id: b for b in program.buffers}
    check = next(c for c in program.checks if c['tensor'] == 'out')
    rows = Layout('out', 'mesh', (('u', S('m')),))
    expected = assignment.output_layouts.get('out', rows)
    assert buffers[check['buffer']].layout == str(expected)
    # The selected producer edge must run even when no downstream port requests its row shard.
    assert any(t.kind == 'push_block' or (t.kind == 'steps' and t.args.get('program') == 'scatter')
               for t in program.tasks)
    for task in program.tasks:
        if task.kind == 'kernel':
            assert task.args['progress']['out'] in buffers
        if task.kind == 'xfer' and task.args['tensor'] == 'out':
            frag = frag_from_json(task.args['frag'])
            assert dict(frag.body.args)['transfer'].src == rows


@pytest.mark.parametrize('provider', ['gen', 'template', 'lib'])
def test_push_to_lamport_gather_declares_its_persistent_workspace(provider):
    """The same full C2 composition as tests.gpu.test_push_outputs, including the receive-buffer source alias."""
    from copy import copy
    from autokernel.mesh.frag import xfer_frag
    from autokernel.mesh.schedule import derive_transfers, order
    from autokernel.runtime.alloc import _ceil, allocate
    from autokernel.search.export import plan_to_json
    graph, assignment, _ = push_plan(provider, 'replicated')
    key = ('fwd', 'gemm', 'out', str(assignment.output_layouts['out']))
    assignment.real[key] = Realization('lamport_ag')
    phases = [graph.op_by_name(n).phase for n in order(graph)]
    transfer = next(t for t in derive_transfers(graph, assignment) if t.real.kind == 'lamport_ag')
    frag = xfer_frag(graph, transfer.tensor, transfer.src, transfer.dst, transfer.real, transfer.p_seg,
                     transfer.c_segs, phases, phase=transfer.phase)
    assignment.frags += (frag,)
    saved = plan_from_json(json.loads(json.dumps(plan_to_json(assignment))))
    frozen = copy(saved)
    frozen.real = {k: v for k, v in saved.real.items() if v.kind != 'lamport_ag'}
    program = Plan.from_json(json.loads(json.dumps(lower(graph, saved).to_json())))
    assert lower(graph, frozen).to_json() == lower(graph, saved).to_json()
    task = next(t for t in program.tasks if t.kind == 'steps' and t.args['frag']['body']['impl'] == 'lam_ag')
    assert frag_from_json(task.args['frag']) == frag
    buffers = {'dst': task.args['dst'], **task.args['workspace']}
    own = [b for b in frag.buffers if not b.name.startswith('context:')]     # (the executor context: one per run)
    for declared in own:
        actual = program.buffer(buffers[declared.name])
        assert (_ceil(actual.nbytes), actual.space) == (declared.bytes, declared.space)
        if declared.live == ('run',):
            assert actual.live == (0, len(program.segments) - 1)
    _, arenas, _ = allocate([program.buffer(bid) for bid in buffers.values()], len(program.segments))
    assert sum(arenas.values()) == sum(b.bytes for b in own)
