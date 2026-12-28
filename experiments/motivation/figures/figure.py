import ast
import csv
import json
from collections import defaultdict, Counter
from pathlib import Path
from statistics import median, stdev
import matplotlib as mpl
import matplotlib.pyplot as plt

fixed = Path('../fixed')
trace = Path('../trace')
samples = defaultdict(list)
for line in (fixed / 'measurement/raw.log').read_text().splitlines():
    if line.startswith('{"layer":'):
        r = json.loads(line)
        samples[r['projection'], r['copy'], r['arm']].extend(t * 1000 for t in r['raw'])
def point(proj, transfer, arm):
    data = samples[proj, transfer, arm]
    return median(data), stdev(data)
for key, values in samples.items():
    print(*key, len(values), *point(*key))
for proj, a, b in [('GateUp','whole','tiled'), ('GateUp','contiguous','interleaved'),
                   ('QKV','separate','contiguous'),('QKV','separate','interleaved'),
                   ('QKV','contiguous','interleaved')]:
    print(proj, a, b, 'delta_percent_ready_and_transfer',
          *[100*(point(proj,t,b)[0]/point(proj,t,a)[0]-1) for t in (False,True)])

rows = list(csv.DictReader((trace/'arrivals.csv').open()))
row, = [r for r in rows if (r['rank'],r['layer'],r['replay']) == ('6','1','0')]
regions = {r['id']: dict(ast.literal_eval(r['task'])[0]['region'])['s'][0]
           for r in csv.DictReader((trace/'queue.csv').open())
           if r['rank']==row['rank'] and r['name']=='einsum79'}
number = {op:i for i,op in enumerate(sorted(regions,key=regions.get))}
count = Counter(sum(float(r[f'A{i}_end_us']) <= -float(r['last_CE_before_FA_us'])
                    for i in range(1,5)) for r in rows)
print('completed tiles before last copy',count,'windows',len(rows),'regions',regions)
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'svg.fonttype':'none',
                     'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.spines.left':False,'axes.edgecolor':'#a5b4bf','xtick.major.size':0,
                     'ytick.major.size':0,'axes.labelcolor':'#33465c','axes.labelpad':5,
                     'xtick.color':'#33465c','ytick.color':'#33465c','text.color':'#15283c',
                     'svg.hashsalt':'ak-illustration'})
ink, jade, gold, grey, faint = '#244768','#007b72','#b14b19','#677989','#dfe6ed'
fig = plt.figure(figsize=(8.25,5.42))
a=fig.add_axes([.097,.594,.305,.287])
b=fig.add_axes([.646,.594,.331,.287])
c=fig.add_axes([.115,.11,.854,.239])
def title(x,y,label,text):
    fig.text(x,y,label,fontsize=10,weight='bold',color=jade)
    fig.text(x+.041,y,text,fontsize=10,weight='bold')
title(.022,.949,'a','Gate + Up  /  Joint projection')
title(.462,.949,'b','QKV  /  With input transfers')
fig.text(.022,.91,'Llama 3 8B   ·   Whole vs. eight row blocks', color=grey)
fig.text(.462,.91,'Llama 3 8B   ·   Rows 2 and 3 use the same 24 GEMMs',color=grey)
a.set(xlim=(-.52,1.54),ylim=(268,647),yticks=[300,400,500,600],
      ylabel='Window time (µs)', xticks=[0,1],xticklabels=['Inputs ready','With transfers'])
a.grid(axis='y',color=faint,linewidth=.75)
a.set_axisbelow(True)
a.tick_params(axis='x',pad=6)
for arm,lab,color,marker in [('whole','Whole',ink,'o'),('tiled','Tiled',jade,'s')]:
    p,q=[point('GateUp',t,arm) for t in (False,True)]
    a.errorbar([0,1],[p[0],q[0]],yerr=[p[1],q[1]],color=color,marker=marker,ms=4.6,lw=1.7,elinewidth=1.1,capsize=3)
    a.text(-.082,p[0],f'{p[0]:.1f}',color=color,ha='right',va='center',weight='bold')
    a.text(1.09,q[0],f'{q[0]:.1f}',color=color,ha='left',va='center',weight='bold')
    a.text(.60,q[0]*.60+p[0]*.40+(46 if arm=="whole" else 17),lab,color=color,ha='center',va='bottom',weight='bold')
b.set(xlim=(270,498),ylim=(-.6,4.75),xticks=[300,350,400,450],yticks=[4,3,2,.7,-.3],
      yticklabels=['Separate, whole','Tiled by projection','Tiled by block','Merged, whole','Merged, tiled'])
b.set_axisbelow(True)
b.grid(axis='x',color=faint,lw=.7)
b.tick_params(axis='x',pad=6)
b.tick_params(axis='y',pad=3)
b.axhline(1.32,lw=.75,color=faint)
b.axvline(point('QKV',True,'separate')[0],ymin=.37,ymax=.98,ls='--',color=ink,lw=.8)
for y,arm,color,m in [(4,'separate',ink,'o'),(3,'contiguous',gold,'s'),(2,'interleaved',jade,'s'),
                      (.7,'whole',grey,'D'),(-.3,'tiled',grey,'D')]:
    t,sd=point('QKV',True,arm)
    b.errorbar(t,y,xerr=sd,color=color,marker=m,capsize=2.7,ms=4.6,lw=1.25)
    b.text(t+sd+6,y,f'{t:.1f}',va='center',weight='bold',color=color)
b.set_xlabel('Window time (µs)')
title(.022,.425,'c','Llama 3 70B backward  /  An automatically scheduled training fragment')
fig.text(.022,.383,f'GPU 6, layer 2 shown. Across all GPUs, three tiles finished before the final copy in {count[3]} of {len(rows)} windows.',color=grey)
zero = max(int(row[f'from_{i}_end_ns']) for i in range(1,8))
offset = (int(row['FA_start_ns'])-zero)/1e3
c.set(xlim=(-2050,1450),ylim=(-.21,1.83),yticks=[.4,1.14],yticklabels=['Compute','Copies'],
      xticks=[-2000,-1500,-1000,-500,0,500,1000],xlabel='Time relative to the last input arrival (µs)')
c.tick_params(axis='y',pad=7)
c.tick_params(axis='x',pad=5)
for i in range(1,8):
    lo,hi=[(int(row[f'from_{i}_{side}_ns'])-zero)/1e3 for side in ('start','end')]
    c.barh(1.14,hi-lo,left=lo,height=.37,color='#95b4ce',edgecolor='white',lw=.4)
    print('copy',i,lo,hi)
for k in ['A1','A2','A3','A4','G','D']:
    lo,hi=[float(row[k+'_'+side+'_us'])+offset for side in ('start','end')]
    part=k.startswith('A')
    lab='P'+str(number[row[k+'_node']]) if part else ('Gate weight gradient' if k=='G' else 'Down weight gradient')
    print(lab,lo,hi)
    c.barh(.4,hi-lo,left=lo,height=.42,color=jade if part else ink,edgecolor='white',lw=.45)
    c.text((lo+hi)*.5,.4,lab,va='center',ha='center',color='white',weight='bold',fontsize=6.8 if part else 8.2)
c.axvline(0,ymin=.05,ymax=.83,linestyle='--',lw=1,color=gold)
c.text(25,1.53,'All projection inputs ready',ha='left',va='center',color=gold,weight='bold')
c.text(-1910,1.45,'Seven peer copies',ha='left',va='center',color=ink,weight='bold')
c.plot([offset,offset],[.12,.72],lw=1,color=ink)
c.text(offset+10,.76,'Attention bwd\nstarts',ha='right',va='bottom',color=ink)
print('attention start',offset)
for fmt in ('svg','pdf','png'):
    fig.savefig('motivation.'+fmt,dpi=155,facecolor='white')

plt.close(fig)
sweep = Path('../blocks')
weights = {}
arms = ['fused','separate','tiled']
for r in csv.DictReader((sweep/'summary.csv').open()):
    if r['projection']=='QKV_weights' and r['arm'] in arms:
        weights[r['model'],int(r['tokens']),int(r['transfers']),r['arm']] = (float(r['median_us']),float(r['sd_us']))
fig = plt.figure(figsize=(8.55,3.12))
title(.018,.922,'a','QKV weights  /  Llama 3 70B')
title(.473,.922,'b','QKV with weight transfers (µs)')
fig.text(.018,.856,'8,192 tokens   ·   Fixed TP2 × 4 placement',color=grey)
fig.text(.473,.856,'Lowest median in each row is shaded.',color=grey)
a = fig.add_axes([.076,.17,.36,.585])
a.set(xlim=(-.61,1.61),ylim=(0,565),xticks=[0,1],xticklabels=['Weights ready','With transfers'],
      yticks=[0,100,200,300,400,500],ylabel='Window time (µs)')
a.set_axisbelow(True)
a.grid(axis='y',color=faint,lw=.65)
a.tick_params(axis='x',pad=6)
for j,(arm,col) in enumerate(zip(arms,[ink,gold,jade])):
    for t in (0,1):
        val,sd=weights['70b',8192,t,arm]
        x=t+(j-1)*.264
        a.bar(x,val,width=.232,color=col,yerr=sd,error_kw=dict(elinewidth=.85,capsize=2,ecolor='#10253c'))
        a.text(x,val+sd+11,f'{val:.0f}',ha='center',weight='bold',color=col,fontsize=8)
    fig.text(.076+j*.125,.777,['1 merged','3 separate','12 by shard'][j],weight='bold',color=col,fontsize=8)
from matplotlib.patches import Rectangle
ax=fig.add_axes([.47,.113,.522,.707])
ax.set_axis_off()
xcols=[.363,.618,.873]
for x,lab in zip([.013,.18,*xcols],['Model','Tokens','1 GEMM','3 GEMMs','12 GEMMs']):
    ax.text(x,.937,lab,va='center',ha='left' if x<.02 else 'center',fontsize=7.85,color=grey,weight='bold')
for i,model in enumerate(['8b','70b']):
    for j,n in enumerate([2048,8192,32768]):
        y=.806-(i*3+j)*.146
        vals=[weights[model,n,1,arm] for arm in arms]
        win=min(v for v,_ in vals)
        print(model,n,'with transfers',vals,'vs merged %',[(v/vals[0][0]-1)*100 for v,_ in vals])
        if j==0:
            ax.text(.013,y,model.upper(),weight='bold',va='center')
            ax.axhline(y+.075,color='#b5c5d0',lw=.7)
        ax.text(.18,y,f'{n:,}',ha='center',va='center',fontsize=8)
        for x,(v,sd) in zip(xcols,vals):
            if v==win:
                ax.add_patch(Rectangle((x-.124,y-.063),.248,.126,facecolor='#d8f1eb',linewidth=0))
            ax.text(x,y,f'{v:.1f}±{sd:.1f}',ha='center',va='center',color=jade if v==win else ink,
                    fontsize=7.65,weight='bold' if v==win else 'normal')
ax.set(xlim=(0,1),ylim=(0,1))
fig.text(.479,.058,'Median ± sample SD over 14 groups of 20 replays.',fontsize=8,color=grey)
for fmt in ('svg','pdf','png'):
    fig.savefig('weights.'+fmt,dpi=155,facecolor='white')

