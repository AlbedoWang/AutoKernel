"""Direct CUDA-kernel records from the single profiled step, retaining full names via the sqlite files."""
import sqlite3,statistics as st
from collections import defaultdict
from pathlib import Path
events=defaultdict(lambda:defaultdict(list))
for host in range(2):
    db=sqlite3.connect(f'file:node{host}/full-trace/replay.sqlite?mode=ro',uri=True)
    for d,a,b,n in db.execute('select k.deviceId,k.start,k.end,s.value from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on k.demangledName=s.id where graphNodeId!=0'):
        if 'nccl' in n.lower() or 'FlashAttn' in n or 'FusedOptim' in n:
            name=n.split('(')[0] if 'nccl' in n.lower() else next((x for x in ('FlashAttnBwd','FlashAttnFwd','FusedOptim') if x in n),'other FA')
            events[name][host*8+d].append((b-a)/1e6)
    db.close()
print('CUDA kernel activity per rank for one captured step. Sums include overlap. Units in ms.')
print('| name | ranks | count min–max | min | median | max |')
print('|---|---|---|---|---|---|')
for name,byrank in sorted(events.items()):
    dur=[sum(x) for x in byrank.values()]
    count=list(map(len,byrank.values()))
    print(f'| {name[:110]} | {len(dur)} | {min(count)}–{max(count)} | {min(dur):.3f} | {st.median(dur):.3f} | {max(dur):.3f} |')
