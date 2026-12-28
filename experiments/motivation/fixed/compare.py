import json
from statistics import median as med
from pathlib import Path
from collections import defaultdict
for root in ('measurement', 'single/measurement'):
    data=defaultdict(list)
    for line in Path(root,'raw.log').read_text().splitlines():
        if line.startswith('{"layer":'):
            r=json.loads(line)
            data[r['projection'],r['copy'],r['arm']].extend(t*1000 for t in r['raw'])
    for p,a,b in [('GateUp','whole','tiled'),('QKV','contiguous','interleaved')]:
        for c in (False,True):
            x,y=data[p,c,a],data[p,c,b]
            print(f'{root} {p} transfers={c} {a} to {b}, median difference in microseconds {med(y)-med(x):.3f}, relative delta {(med(y)/med(x)-1)*100:.2f}%, ranges [{min(x):.3f},{max(x):.3f}] vs [{min(y):.3f},{max(y):.3f}]')
