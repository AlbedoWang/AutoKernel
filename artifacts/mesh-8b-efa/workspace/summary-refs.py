import json,sys
from pathlib import Path
src=Path('node0/eight')/sys.argv[1]
rows=sum([json.loads((src/f'ak-reference-{i}.json').read_text()) for i in range(8)],[])
assert sorted((r['layer'],r['step'],r['phase']) for r in rows)==[(i,j,p) for i in range(32) for j in (1,2) for p in ('eager','graph')]
for j in (1,2):
    subset=[r for r in rows if r['step']==j]
    print('step',j,'local error maxima')
    for what in ('X1','dX0','dW','replay'):
        errors=[(e,r['layer'],k,r['phase']) for r in subset for k,e in r['replay' if what=='replay' else 'local'].items() if what=='replay' or what==k or (what=='dW' and k not in ('X1','dX0'))]
        assert errors and all(0<=e<=.025 for e,*_ in errors)
        print(what,len(errors),max(errors))
    endpoints=json.loads((src/f'ak-ends-{j}.json').read_text())
    assert all(0<=e<=.025 for e in endpoints['errors'].values())
    print(endpoints)
