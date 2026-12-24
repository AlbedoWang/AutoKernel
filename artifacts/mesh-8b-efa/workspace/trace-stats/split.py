from pathlib import Path
import sqlite3,sys,collections,json
from stack_split import union, bucket, BUCKETS

def summarize(path):
    db=sqlite3.connect(f'file:{path}?mode=ro',uri=True)
    events=collections.defaultdict(list)
    for d,a,b,n in db.execute('select k.deviceId,k.start,k.end,s.value from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on k.demangledName=s.id where graphNodeId!=0'):
        events[d].append((a,b,bucket(n),n.split('(')[0]))
    for d,a,b,k in db.execute('select deviceId,start,end,copyKind from CUPTI_ACTIVITY_KIND_MEMCPY where graphNodeId!=0'):
        events[d].append((a,b,'comm_sync' if k==10 else 'gemm_relayout','P2P' if k==10 else 'local copy'))
    if db.execute("select name from sqlite_master where name='CUPTI_ACTIVITY_KIND_MEMSET'").fetchone():
        for d,a,b in db.execute('select deviceId,start,end from CUPTI_ACTIVITY_KIND_MEMSET where graphNodeId!=0'):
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
