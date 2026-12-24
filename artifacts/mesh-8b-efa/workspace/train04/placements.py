"""Read the two frozen GPU inputs. Count queue assignments, never estimate latency."""
import gzip
import pickle
import sys
from collections import Counter

from proto.ir_study.common.plan import Move
from proto.ir_study.h100_anchor.plans import load, program_from_json
from proto.ir_study.ir_c.ir import timed


def inspect(label, case, plan, rep):
    nodes = rep['nodes']
    owner = {j: node for node in nodes for j in node['tasks']}
    assert len(owner) == len(plan.tasks) == sum(len(node['tasks']) for node in nodes)
    remote = {j for j, t in enumerate(plan.tasks)
              if isinstance(t, Move) and t.src // 8 != t.dst // 8}
    assert all(owner[j]['kind'] == 'nccl' for j in remote)
    print(label, plan.mesh, 'tasks', Counter(type(t).__name__ for t in plan.tasks),
          'queues', Counter(node['kind'] for node in nodes))
    groups, ranks, bindings = Counter(), set(), Counter()
    print('cross-host moves', len(remote), 'on NCCL', sum(owner[j]['kind']=='nccl' for j in remote))
    for g in rep['groups']:
        members = tuple(g['members'])
        kind = g['chosen']
        scope = 'remote' if not remote.isdisjoint(g['moves']) else 'local'
        role = 'parameter' if g['tensor'] in case.params else 'other'
        resources = tuple(sorted(set(q for i in g['moves'] for q, _ in owner[i]['res'])))
        groups[scope, kind, len(members), role, *resources] += 1
        if kind.startswith('nccl'):
            ranks.add(members)
        if scope == 'remote':
            bindings[g['tensor'], kind, len(members), role] += 1
    print('groups', groups)
    print('remote tensors', bindings)
    print('nccl ranks', sorted(ranks))
    return ranks


with gzip.open('case.pkl.gz') as f:
    case = pickle.load(f)
p, rep, d = load('full8.json')
program = program_from_json(d['program'])
print('temporal', [(f.op, timed(f.digits)) for f in program.families if timed(f.digits)])
print('per-layer parameter layouts', program.params)
print('activation inputs', {t: p.inputs[t] for t in case.inputs})
print('activation outputs', {t: p.outputs[t] for t in case.outputs if t not in case.paired})
ranks = inspect('decoder', case, p, rep)
if 'decoder' not in sys.argv:
    with gzip.open('exterior.pkl.gz') as f:
        ext, q, er, layer_bindings = pickle.load(f)
    print('layers', len(layer_bindings))
    ranks |= inspect('exterior', ext, q, er)
    print('all nccl groups', len(ranks), sorted(ranks))

from autokernel.price.machine import load as machine
from proto.ir_study.common.cost import Blocks
from proto.ir_study.common.cases import leaves
from proto.ir_study.common.builders import ivs
from proto.ir_study.h100_anchor.stack import Stack
from proto.ir_study.h100_anchor.execute import Executor


def signals(label, executor):
    flags = list(executor._remote_edges())
    remote = [edge for edge in flags if edge[-2] // 8 != edge[-1] // 8]
    print('peer signals', label, 'total', len(flags), 'cross-host', remote)
    assert not remote


def cut(g, table, name):
    return sorted((rank, tuple(ivs(g, box, a) for a in leaves(g, name))) for rank, box in table[name])


m, tab = machine('h100x8')
layer = Stack(case, p, rep, Blocks(case, m, tab), 0, 16)
layer._cut()
signals('layer', layer)
print('load nodes', len(layer.fetches), 'fwd', len(layer.fetch_phase[0]), 'bwd', len(layer.fetch_phase[1]))
for src, dst in (('X1', 'X0'), ('dX0', 'dX1')):
    assert cut(case.g, p.outputs, src) == cut(case.g, p.inputs, dst)
if 'decoder' not in sys.argv:
    signals('exterior', Executor(ext, q, er, Blocks(ext, m, tab), 0, 16))
    for key in ('X0', 'X1', 'dX0', 'dX1'):
        target, = {mapping[key] for mapping in layer_bindings} & (q.inputs.keys() | q.outputs.keys())
        x, y = (p.inputs, q.outputs) if key in p.inputs else (p.outputs, q.inputs)
        print('cut shapes', key, target, 'same placement', cut(case.g, x, key) == cut(ext.g, y, target))
        assert cut(case.g, x, key) == cut(ext.g, y, target)
    print('PASS structural transfer checks')
