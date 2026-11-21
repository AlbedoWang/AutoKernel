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
