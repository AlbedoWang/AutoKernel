"""Compare full 16-rank raw data from the two hosts. Derived from the five-workload eight.py."""
import json
import math
import re
import sys
from pathlib import Path
from statistics import mean, median, stdev

model=sys.argv[1]
roots=[Path('node0'),Path('node1')]
def devices(raw):
    return re.findall(r"^([0-7]), (GPU-[\da-f-]+), (\S+)$", raw, re.M)

def read(name,arm):
    trainer=arm in ('tp','async','lora')
    for root in roots:
        log = root / (name + '.log')
        assert log.with_suffix('.exit').read_text().strip()=='0',log
        lines=log.read_text()
        original=(root/'profile/run.log').read_text()
        assert (root/'eight/actual.sha256').read_bytes()==(roots[0]/'eight/actual.sha256').read_bytes()
        uuid=devices(lines)
        assert len(uuid)==16 and uuid[:8]==uuid[8:] and len(set(u[1] for u in uuid))==8
        assert all(f'{u}, {d},' in original for i,u,d in uuid)
        port=re.search(r'--master_port=(\d+)',lines).group(1)
        nccl=list((root/('nccl-'+port)).glob('net.*'))
        assert len(nccl)==8, (log,len(nccl))
        for path in nccl:
            net=path.read_text()
            assert 'Using network Socket' not in net and 'Selected provider is efa' in net and '/GDRDMA' in net,path
    lines=(roots[0]/(name+'.log')).read_text()
    if trainer:
        rows=[json.loads(l.removeprefix('[rank0]:TT timing ')) for l in lines.splitlines() if l.startswith('[rank0]:TT timing ')]
        assert [x['step'] for x in rows]==list(range(1,25)),name
        assert all(r['flash']=='FA3' and r['states']==(195 if model.startswith('full') else 256) and
                   math.isclose(r['lr'],.001,rel_tol=1e-6) and r['adam_step']==1+i%2 for i,r in enumerate(rows))
        global_losses=[float(k) for k in re.findall(r'^\[rank0\].*?step:\s+\d+.*?loss: ([\d.e+-]+)',lines,re.M)]
        assert len(global_losses)==24,(name,len(global_losses))
        for row,loss in zip(rows,global_losses):
            row['loss']=loss
        return [rows[i:i+2] for i in range(6,24,2)]
    trials=[json.loads(l.removeprefix('[rank0]:timed ')) for l in lines.splitlines() if l.startswith('[rank0]:timed ')]
    assert [r['trial'] for r in trials]==list(range(9)),name
    assert f"Adam {291 if model.startswith('full') else 352} " in lines and f"PASS timing {arm}" in lines
    return [trial['steps'] for trial in trials]

def summarize(groups,trainer):
    assert len(groups)==9 and all(len(p)==2 for p in groups)
    def sample(step):
        ranks=step['ranks_ms']
        assert len(ranks)==16 and all(len(r)==(4 if trainer else 6) and all(math.isfinite(x) and x>0 for x in r) for r in ranks)
        slow=max(ranks,key=lambda r:r[0])
        assert math.isclose(slow[0],slow[1]+slow[2],abs_tol=.01)
        return slow[:-1]+[max(r[-1] for r in ranks)]
    trials=[list(map(mean,zip(*map(sample,pair)))) for pair in groups]
    columns=[f"{median(col):.3f} ± {stdev(col):.3f}" for col in zip(*trials)]
    if trainer:
        columns[3:3]=['—','—']
    return ' | '.join(columns),median(row[0] for row in trials)

print('| 批次 | 方法 | 整步 | F+B 等 | 更新 | 前向含 loss | 反向 | 同步墙钟 |')
print('|---|---|---|---|---|---|---|---|')
times={}
for suffix in sys.argv[2:]:
    batch,arm=suffix.split('-')
    name='matched-'+model+'-'+suffix
    groups=read(name,arm)
    desc,value=summarize(groups,arm in ('tp','async','lora'))
    print(f'| {batch} | {arm} | {desc} |')
    times.setdefault(batch,{})[arm]=value
    for i,steps in enumerate(zip(*groups)):
        losses=[step['loss'] for step in steps]
        assert all(math.isfinite(x) for x in losses)
        print(name,'loss',i+1,min(losses),max(losses),losses,file=sys.stderr)
print()
for batch,rows in times.items():
    if 'ak' in rows:
        for arm,x in rows.items():
            if arm!='ak':
                print(f'{batch} AK 相对 {arm} 的整步时间变化 {(rows["ak"]/x-1)*100:+.2f}%')
