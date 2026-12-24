set -euo pipefail
source cpu.sh
cd train04
PYTHONDONTWRITEBYTECODE=1 python -B - <<'PY'
from collections import Counter,defaultdict
import json,gzip,pickle
from proto.ir_study.common.cost import nbytes
from proto.ir_study.common.plan import Compute, Move, Box
from proto.ir_study.common.builders import union_box
from proto.ir_study.h100_anchor.plans import load, program_from_json
from proto.ir_study.ir_c.coarsen import coarsen,_reduction_partitions
from proto.ir_study.ir_c.spatial import macro_digits
from proto.ir_study.ir_c.space import param_options
from proto.ir_study.common.topology import profile
with gzip.open('case.pkl.gz') as f: cs=pickle.load(f)
with gzip.open('exterior.pkl.gz') as f: ext,end,s1,maps=pickle.load(f)
p,rep,d=load('full8.json')
program=program_from_json(d['program'])
endprog=program_from_json(json.load(open('ends.json'))['program'])
digits=lambda ds:','.join(f'{d.axis}={d.role}{d.n}' for d in ds)
table={(row['group'],row['prim'],row['bytes']) for row in map(json.loads,profile.open())}
summary=Counter()
for label,case,plan,report,pr in [('EXTERIOR',ext,end,s1,endprog),('BLOCK',cs,p,rep,program)]:
    print('section',label,plan.mesh)
    g=case.g
    print('params',[(w,digits(ds)) for w,ds in pr.params])
    for f in pr.families:
        o=g.op_by_name(f.op)
        if o.kind not in ('einsum','attention','attention_bwd','rowwise'):continue
        tasks=[t for t in plan.tasks if isinstance(t,Compute) and t.op==f.op]
        print('compute',f.op, o.phase, digits(f.digits), 'tasks',len(tasks),'unique',len(set(t.region for t in tasks)), 'sums',o.contract_axes)
    for gr in report['groups']:
        if not gr['chosen'].startswith('nccl'):continue
        members=gr['members']
        if min(members)//8==max(members)//8:continue
        n=len(members)
        shape='2x'+str(n//2)
        prim=gr['chosen'].split(':')[1].replace('-','_')
        moves=[plan.tasks[j] for j in gr['moves']]
        t=gr['tensor']
        if prim=='all_gather':
            block=nbytes(g,t,union_box(g,[m.box for m in moves if m.src==moves[0].src]))
        else:
            block=nbytes(g,t,moves[0].box)
        total=block if prim in ('all_reduce','rotation') else block*n
        aligned=len(members)==n and all(d+8 in members for d in members if d<8)
        raw=sorted(x for k,v,x in table if k==shape and v==prim)
        pair=(max(x for x in raw if x<=total),min(x for x in raw if x>=total))
        exact_group=any(tuple(members)==tuple([w+h for h in (0,8) for w in range(s,s+n//2)]) for s in range(0,8,n//2))
        summary[label,shape,prim,total,pair,exact_group]+=1
        print('bounds', pair, 'physical partition',exact_group,'ranks',members)
        print('group', t, prim,shape,'lookup bytes',total,'tensor bytes',nbytes(g,t,Box()),'direct row',(shape,prim,total) in table,'aligned',aligned,'uniform',len({nbytes(g,t,m.box) for m in moves})==1)

for key in sorted(summary):
    print('message profile',key,'occurrences',summary[key])
with gzip.open('training-plan.json.gz','rt') as f: full=json.load(f)
families=full['program']['families']
print('active',len(families),'params',len(full['program']['params']),'choice',len(full['program']['choice']))
updates=[row for row in families if ext.g.op_by_name(row['op']).phase=='opt']
print('selected ops',Counter(ext.g.op_by_name(row['op']).phase for row in families))
print('updated matrices',len(updates))
print('Adam digit roles',Counter(tuple((d['role'],d['n']) for d in row['digits']) for row in updates))
PY
