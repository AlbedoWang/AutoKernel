"""Group the existing timing records by position in the pair to isolate the initial state."""
from statistics import median,stdev
from pathlib import Path
import json
print('| 批次 | 方法 | 步 | 整步 | 前反向含 loss | 更新 |')
print('|---|---|---|---|---|---|')
for label in ('A-ak','A-tp','A-async','B-async','B-tp','B-ak'):
    lines=(Path('node0')/f'matched-full4-{label}.log').read_text().splitlines()
    if label.endswith('-ak'):
        steps=[item for line in lines if line.startswith('[rank0]:timed ') for item in json.loads(line.split(' ',1)[1])['steps']]
    else:
        steps=[json.loads(line.split(' ',2)[2]) for line in lines if line.startswith('[rank0]:TT timing ')][6:]
    for i in (0,1):
        data=[max(step['ranks_ms'],key=lambda x:x[0])[:3] for step in steps[i::2]]
        if len(data)!=9:
            raise ValueError((label,i,len(data)))
        print('| '+label.replace('-',' | ')+f' | {i+1} | '+' | '.join(f'{median(x):.3f} ± {stdev(x):.3f}' for x in zip(*data))+' |')
