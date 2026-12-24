"""Partition existing comm_sync intervals using their active CUDA classes."""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
import sqlite3, json
from stack_split import bucket

def segments(folder, capture):
    data = defaultdict(list)
    with sqlite3.connect(f'file:{folder}/replay.sqlite?mode=ro',uri=True) as db:
        windows = {}
        if not capture:
            for a,b,tid in db.execute("SELECT start,end,globalTid FROM NVTX_EVENTS WHERE text='full training step' AND end IS NOT NULL"):
                windows[tid>>24<<24] = a,b
        for table,col in [('KERNEL','s.value'),('MEMCPY','k.copyKind'),('MEMSET','NULL')]:
            if not db.execute("select 1 from sqlite_master where name=?", ('CUPTI_ACTIVITY_KIND_'+table,)).fetchone():
                continue
            query = f'SELECT k.globalPid,k.deviceId,k.start,k.end,{col} FROM CUPTI_ACTIVITY_KIND_{table} k'
            if table=='KERNEL':
                query+=' JOIN StringIds s ON k.demangledName=s.id'
            if capture:
                query+=' WHERE graphNodeId!=0'
            for pid,d,a,b,name in db.execute(query):
                if not capture:
                    if pid not in windows:
                        continue
                    lo,hi=windows[pid]
                    a,b=max(a,lo),min(b,hi)
                    if a>=b:
                        continue
                if table=='KERNEL':
                    key='compute'
                    if bucket(name)=='comm_sync':
                        key=next((k for k in ['AllGather','ReduceScatter','AllReduce','SendRecv'] if 'nccl' in name.lower() and k in name),'sync')
                elif table=='MEMCPY':
                    key='P2P' if name==10 else 'compute'
                else:
                    key='sync'
                data[d].extend(((a,key,1),(b,key,-1)))
    for d,events in sorted(data.items()):
        active=Counter()
        total=Counter()
        prev=0
        for t,key,delta in sorted(events):
            if active and not active['compute']:
                total[next(iter(active)) if len(active)==1 else 'multiple']+=t-prev
            active[key]+=delta
            if not active[key]:
                del active[key]
            prev=t
        prior=json.loads((folder/f'rank-{d}.json').read_text())['all']['comm_sync']
        if abs(sum(total.values())*1e-6-prior)>.00006:
            raise ValueError((folder,d,total,prior))
        yield total

keys=['AllGather','ReduceScatter','AllReduce','SendRecv','P2P','sync','multiple']
print('| ms | '+' | '.join(keys)+' |')
print('|---'*(len(keys)+1)+'|')
for case in ('fourth','flash-tp','flash-async'):
    ranks=[row for i in range(2) for row in segments(Path(f'node{i}/{case}-trace'),case=='fourth')]
    if len(ranks)!=16:
        raise ValueError(case)
    print('| '+case+' | '+' | '.join(f'{median(row[k] for row in ranks)*1e-6:.2f}' for k in keys)+' |')
