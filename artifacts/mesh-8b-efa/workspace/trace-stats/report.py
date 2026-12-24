import json
from pathlib import Path
import statistics as stats
data={str(p):json.loads(p.read_text()) for p in Path('.').glob('node?/full-trace/rank-*.json')}
assert len(data)==16
crit=max(data,key=lambda k:data[k]['all']['wall'])
print('Critical device',crit)
for k,v in data[crit]['all'].items():
    measured=[d['all'][k] for d in data.values()]
    print(k, 'critical',v, 'rank range',min(measured),max(measured))
for k,n,c,t in data[crit]['byname'][:14]:
    print(k,n[:95],c,t)
