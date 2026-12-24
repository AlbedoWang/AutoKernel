"""Decompose the captured AutoKernel step at stream-ordered layer barriers."""
import json
from pathlib import Path
from statistics import median
for tag in ('fourth',):
    rows=[json.loads(p.read_text()) for p in sorted(Path('.').glob(f'node?/{tag}-trace/rank-*.json'))]
    assert len(rows)==16
    # See marked_body.step/section/head and decoder.Stack.stack.
    # The kbar preceding a section is counted with the following section.
    def field(row,region,key):
        return sum(seg[key] for seg in row['segments'][region])
    ranges=[('embedding',slice(None,2)),('32F',slice(2,34)),('head+loss+head backward',slice(34,37)),
            ('32B',slice(37,69)),('embedding backward/optimizer',slice(69,None))]
    for r in rows:
        assert len(r['segments'])==73
        assert all(seg['attention']>0 for seg in r['segments'][2:34]+r['segments'][37:69])
        assert sum(seg['attention']>0 for seg in r['segments'])==64
    print('|',tag,'| attention | GEMM/relayout | elementwise | other | comm/sync exposed | comm/sync overlapped |')
    print('|---|---|---|---|---|---|---|')
    for name,region in ranges:
        values=[[field(r,region,k) for r in rows] for k in ('attention','gemm_relayout','elementwise','unclassified','comm_sync')]
        values.append([field(r,region,'comm_union')-field(r,region,'comm_sync') for r in rows])
        print('|',name,'|',' | '.join(f'{median(v):.2f}' for v in values),'|')
