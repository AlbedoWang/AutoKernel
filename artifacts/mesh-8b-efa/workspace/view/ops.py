"""Count codegen call sites per PG and rank. These are not execution times."""
from pathlib import Path
from collections import Counter
import re,sys,difflib
root=Path(sys.argv[1])
groups={}
for f in sorted(root.rglob("*.py")):
    if f.stat().st_size<1000000:continue
    data=f.read_text()
    names=re.findall('cuda:(\\d+)',data)
    if not names:continue
    dev=Counter(names).most_common(1)[0][0]
    ops = [s.strip() for s in data.splitlines() if 'torch.ops._c10d_functional.' in s and '.default(' in s and 'wait_tensor.' not in s and not s.startswith('#')]
    if not ops: continue
    names = [re.findall(r", '([0-9a-f]+)'",s)[-1] for s in ops]
    labels = [s.split('_c10d_functional.')[1].split('.')[0]+':'+(re.findall(r", (\d+), '[0-9a-f]+'",s) or ['?'])[-1] for s in ops]
    groups[int(dev)]=(ops,labels)
    print('rank',dev,'calls',len(ops),Counter(names),Counter(labels),f)
if 0 in groups and 1 in groups:
    left,a=groups[0]
    right,b=groups[1]
    for i,(x,y) in enumerate(zip(a,b)):
        if x!=y:
            print('first rank difference',i,*left[i-1:i+2],*right[i-1:i+2],sep='\n')
            break
