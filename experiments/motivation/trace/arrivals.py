"""Read the captured four-layer trace and match the seven incoming activation transfers to each rank."""
import csv, json, sqlite3
from collections import defaultdict
from pathlib import Path
from statistics import mean,stdev
db=sqlite3.connect(Path('gpu/trace/training/replay.sqlite').resolve().as_uri()+'?mode=ro',uri=True)
p=json.load(open('training/full/winner.json'))
nodes=p['s1']['nodes']
rows=[]
def us(x):
    return x*1e-3

for d in range(8):
    ops=sorted((n['order'],j,n['name'].split()[1]) for j,n in enumerate(nodes) if n['kind']=='compute' and n['name'].endswith(' @'+str(d)))
    focus=[(j,op) for _,j,op in ops if op in ('einsum58','einsum46','einsum79','attention_bwd80')]
    F=next(j for j,(_,op) in enumerate(focus) if op=='attention_bwd80')
    copy_ids=sorted({k for j,op in focus if op=='einsum79' for k in nodes[j]['deps'] if nodes[k]['kind']=='ce'},key=lambda k:nodes[k]['order'])
    src=[int(nodes[k]['name'].split()[-1].split('->')[0]) for k in copy_ids]
    print("rank",d,"node IDs",copy_ids,"sources",src)
    transfers=defaultdict(list)
    for s,a,b,u,v,n in db.execute("select streamId,start,end,srcDeviceId,dstDeviceId,bytes from CUPTI_ACTIVITY_KIND_MEMCPY where copyKind=10 and bytes=33554432 and deviceId=? order by start",(d,)):
        transfers[s].append((a,b,u,v,n))
    matches=[]
    for s,tx in transfers.items():
        for i in range(len(tx)-len(src)+1):
            g=tx[i:i+len(src)]
            if all((u,v,n)==(q,d,32<<20) for q,(_,_,u,v,n) in zip(src,g)):
                matches.append((s,g))
    kernels=db.execute("""select k.start,k.end,s.value,k.gridX,k.gridY,k.gridZ from CUPTI_ACTIVITY_KIND_KERNEL k
        join StringIds s on s.id=k.demangledName where k.deviceId=? and (s.value like '%nvjet_%' or s.value like '%FlashAttnBwdSm90<%') order by k.start""",(d,)).fetchall()
    fs=[k for k,row in enumerate(kernels) if 'FlashAttnBwdSm90<' in row[2]]
    print("found",len(matches),"peer groups and",len(fs),"attention backward kernels")
    for ix,k in enumerate(fs):
        f=kernels[k]
        candidates=[(s,g) for s,g in matches if g[-1][1]<=f[0] and (ix==0 or g[0][0]>=kernels[fs[ix-1]][1])]
        if len(candidates)!=1:
            print("ambiguous",d,ix,len(candidates))
            continue
        s,g=candidates[0]
        by_node=dict(zip(copy_ids,g,strict=True))
        work=kernels[k-F:k+len(focus)-F]
        record={'rank':d,'replay':ix//4,'layer':3-ix%4,'FA_start_ns':f[0],'CE_stream':s,
                'last_src':g[-1][2],'last_CE_duration_us':us(g[-1][1]-g[-1][0]),'last_CE_before_FA_us':us(f[0]-g[-1][1])}
        for j,ce in by_node.items():
            record[f'from_{(ce[2]-d)%8}_start_ns']=ce[0]
            record[f'from_{(ce[2]-d)%8}_end_ns']=ce[1]
        a_n=0
        valid=True
        for (j,op),(a,b,name,x,y,z) in zip(focus,work,strict=True):
            if op=='attention_bwd80': continue
            if op=='einsum79':
                a_n+=1
                key='A'+str(a_n)
                if (name[-3:],x,y,z)!=('NNT',2,64,1): valid=False
                deps=[by_node[m][1] for m in nodes[j]['deps'] if m in by_node]
                record[key+'_CE_slack_us']=us(a-max(deps))
                record[key+'_node']=j
            else:
                if (name[-3:],x,y,z)!=('NTT',2,66,1): valid=False
                key='G' if op=='einsum58' else 'D'
                record[key+'_and_all_CE_us']=us(sum(max(0,min(b,v)-max(a,u)) for u,v,*_ in g))
                record[key+'_and_last_CE_us']=us(max(0,min(b,g[-1][1])-max(a,g[-1][0])))
            record[key+'_start_us']=us(a-f[0])
            record[key+'_end_us']=us(b-f[0])
        if valid:
            rows.append(record)
        else:
            print("GEMM alignment mismatch",d,ix)
with open('arrivals.csv','w',newline='') as fh:
    if rows:
        w=csv.DictWriter(fh,fieldnames=sorted(rows[0]))
        w.writeheader()
        w.writerows(rows)
print("aligned",len(rows))
for d in range(8):
    rr=[row for row in rows if row["rank"]==d]
    if not rr: continue
    print('rank',d,'A numbering follows execution order. Means and sample SD in us over full 4-layer replay averages')
    for key in ('A1_start_us','G_start_us','G_and_all_CE_us','A3_end_us','D_start_us','D_end_us','D_and_last_CE_us','last_CE_duration_us','A4_CE_slack_us','A4_start_us','A4_end_us','last_CE_before_FA_us'):
        vals=[r[key] for r in rr]
        per=[mean(r[key] for r in rr if r['replay']==q) for q in sorted(set(r['replay'] for r in rr))]
        print(key,round(mean(per),2),round(stdev(per),2) if len(per)>1 else 'NA',sum(x>0 for x in vals),len(vals))
db.close()
