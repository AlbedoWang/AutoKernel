import collections, json, math, statistics as st, sys
from pathlib import Path
base=Path(sys.argv[1])
rows=[json.loads(line) for line in (base/'raw.log').read_text().splitlines() if line.startswith('{')]
if not rows or rows[-1].get('status')!='OK' or not rows[-1]['finite']:
    raise ValueError('Missing prefill completion')
data=collections.defaultdict(list)
for r in rows[:-1]:
    key=r['projection'],r['copy'],r['arm']
    assert r['block']==len(data[key]) and r['input_error']==0
    assert len(r['raw'])==7 and all(math.isfinite(x) and x>0 for x in r['raw'])
    assert math.isfinite(r['relL2']) and math.isfinite(r['replay_relL2'])
    data[key].append([1000*x for x in r['raw']])
assert len(data)==22 and all(len(d)==2 for d in data.values())
print(rows[-1])
print('max relL2 eager/replay:',max(r['relL2'] for r in rows[:-1]),max(r['replay_relL2'] for r in rows[:-1]))
print('us; median, sample SD, block 0/1 medians, min, max')
for key,(a,b) in data.items():
    print('%-7s %-5s %-14s'%(key[0],str(key[1]),key[2]),' '.join('%.3f'%v for v in [st.median(a+b),st.stdev(a+b),st.median(a),st.median(b),min(a+b),max(a+b)]))
