"""Summarize real per-rank data in the full training step, not a second timing run."""
from pathlib import Path
import json
from statistics import median
print('| 单步采集，ms | attention | GEMM/重排 | 逐元素 | 未分类 | 独占通信同步 | 通信同步并集 | 空闲 | 总窗口 |')
print('|---|---|---|---|---|---|---|---|---|')
def field(arr):
    return f'{median(arr):.2f} ({min(arr):.2f}–{max(arr):.2f})'
for tag in ['fourth','flash-tp','flash-async']:
    paths=sorted(Path('.').glob('node?/'+tag+'-trace/rank-*.json'))
    assert len(paths)==16
    data=[json.loads(p.read_text())['all'] for p in paths]
    keys=['attention','gemm_relayout','elementwise','unclassified','comm_sync','comm_union','idle','wall']
    print('| '+tag+' | '+' | '.join(field([r[k] for r in data]) for k in keys)+' |')
print()
print('| 每卡 CUDA 内核或复制活动次数 | AG | RS | AR | SendRecv | P2P | barrier |')
print('|---|---|---|---|---|---|---|')
for tag in ['fourth','flash-tp','flash-async']:
    data=[json.loads(p.read_text())['byname'] for p in sorted(Path('.').glob('node?/'+tag+'-trace/rank-*.json'))]
    entries=[]
    for k in ['AllGather','ReduceScatter','AllReduce','SendRecv','P2P','_k_kbar']:
        vals=[sum(n for _,name,n,t in row if k in name and (k in ('P2P','_k_kbar') or 'nccl' in name.lower())) for row in data]
        entries.append(str(vals[0]) if min(vals)==max(vals) else f'{min(vals)}–{max(vals)}')
    print('| '+tag+' | '+' | '.join(entries)+' |')
