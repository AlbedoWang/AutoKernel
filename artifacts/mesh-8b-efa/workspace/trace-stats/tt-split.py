from pathlib import Path
import sqlite3,sys,collections,json
from stack_split import union, bucket, BUCKETS

def summarize(path):
    db=sqlite3.connect(f'file:{path}?mode=ro',uri=True)
    evts=db.execute("select start,end,globalTid from NVTX_EVENTS where text='full training step' and end is not null").fetchall()
    windows={tid>>24<<24:(a,b) for a,b,tid in evts}
    assert len(windows)==8,windows
    def timed(rows):
        for pid,*row in rows:
            if pid in windows:
                lo,hi=windows[pid]
                if row[1]<hi and row[2]>lo:
                    row[1]=max(row[1],lo)
                    row[2]=min(row[2],hi)
                    yield row
    events=collections.defaultdict(list)
    for d,a,b,n in timed(db.execute('select k.globalPid,k.deviceId,k.start,k.end,s.value from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on k.demangledName=s.id')):
        events[d].append((a,b,bucket(n),n.split('(')[0]))
    for d,a,b,k in timed(db.execute('select globalPid,deviceId,start,end,copyKind from CUPTI_ACTIVITY_KIND_MEMCPY')):
        events[d].append((a,b,'comm_sync' if k==10 else 'gemm_relayout','P2P' if k==10 else 'local copy'))
    if db.execute("select name from sqlite_master where name='CUPTI_ACTIVITY_KIND_MEMSET'").fetchone():
        for d,a,b in timed(db.execute('select globalPid,deviceId,start,end from CUPTI_ACTIVITY_KIND_MEMSET')):
            events[d].append((a,b,'comm_sync','memset'))
    assert len(events)==8,events.keys()
    for dev,ev in sorted(events.items()):
        ev.sort()
        lo,hi=ev[0][0],max(b for _,b,*_ in ev)
        def stats(section):
            iv=[]
            data={}
            busy=0
            for key in BUCKETS:
                group=[(a,b) for a,b,k,n in section if k==key]
                iv+=group
                total=union(iv)
                data[key]=round((total-busy)*1e-6,4)
                if key=='comm_sync':
                    data['comm_union']=round(union(group)*1e-6,4)
                busy=total
            data['wall']=round((max(b for _,b,*_ in section)-section[0][0])*1e-6,4)
            data['idle']=round(data['wall']-busy*1e-6,4)
            return data
        barriers=[i for i,(_,_,_,n) in enumerate(ev) if '_k_kbar' in n]
        print(dev,stats(ev),'barriers',len(barriers))
        counts=collections.Counter()
        byname=collections.Counter()
        for a,b,k,n in ev:
            counts[k,n]+=1
            byname[k,n]+=(b-a)*1.e-6
        detail=[(k,n,counts[k,n],round(t,4)) for (k,n),t in byname.most_common()]
        segments=[stats(ev[i:j]) for i,j in zip([0]+barriers,barriers+[len(ev)]) if j>i]
        path.with_name(f'rank-{dev}.json').write_text(json.dumps(dict(all=stats(ev),byname=detail,segments=segments),indent=2))
    db.close()

for path in sys.argv[1:]:
    summarize(Path(path).resolve())
