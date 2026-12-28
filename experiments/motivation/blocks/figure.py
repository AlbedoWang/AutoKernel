import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

navy,blue,teal,orange,gray = '#172b40','#406697','#087a70','#b85b25','#526476'
ink,grid = '#24394b','#d9e2e9'
mpl.rcParams.update({'font.size':8.1,'axes.spines.top':False,'axes.spines.right':False,
    'axes.spines.left':False,'axes.edgecolor':gray,'axes.linewidth':.6,'ytick.color':gray,
    'xtick.color':ink,'text.color':ink,'axes.labelcolor':ink,'svg.fonttype':'none',
    'svg.hashsalt':'granularity','pdf.fonttype':42,'font.family':'DejaVu Sans','axes.titleweight':'bold'})
data = {}
with open('summary.csv') as f:
    for r in csv.DictReader(f):
        data[r['model'],int(r['tokens']),r['projection'],int(r['transfers']),r['arm']] = float(r['median_us']),float(r['sd_us'])

fig = plt.figure(figsize=(7.12,6.0))
lefts = [.070,.399,.729]
L = [fig.add_axes([.015,1-h-.230,.444,.216]) for h in lefts]
R = [fig.add_axes([.564,1-h-.198,.420,.179]) for h in lefts]
for i,(a,b,title,sub) in enumerate(zip(L,R,
    ['(a)  How many row blocks?','(b)  Which projection runs next?','(c)  When can a projection start?'],
    ['Gate and up  ·  70B, 2,048 tokens','Separate Q, K, V  ·  8B, with transfers','QKV weights  ·  8B, 8,192 tokens'])):
    a.set(xlim=(0,10),ylim=(0,5))
    a.axis('off')
    b.set_axisbelow(True)
    b.grid(axis='y',color=grid,linewidth=.56)
    b.tick_params(length=0,pad=3)
    fig.text(.019,1-lefts[i]+.019,title,fontsize=9.4,weight='bold',color=navy)
    fig.text(.527,1-lefts[i]+.019,sub,fontsize=8.6,weight='bold',color=navy)
    if i:
        fig.add_artist(Line2D([.02,.98],[1-lefts[i]+.065]*2,color=grid,linewidth=.9))
def tile(ax,x,y,w,label,c,ht=.82,fg='white'):
    ax.add_patch(Rectangle((x,y-ht/2),w,ht,facecolor=c,linewidth=0))
    ax.text(x+w/2,y,label,ha='center',va='center',color=fg,fontsize=7.9,weight='bold')
def legend(ax,n):
    ax.legend(loc='lower left',bbox_to_anchor=(-.02,1.0),frameon=False,ncol=n,
              fontsize=7.5,handlelength=1.25,handletextpad=.4, columnspacing=1.1,borderaxespad=0,borderpad=.1)
def tag(ax,x,y,txt):
    ax.text(x,y,txt,va='center',fontsize=8,color=ink)
a,b=L[0],R[0]
for y,n,name,col in [(4.56,8,'Input shards','#dfe7f0'),(3.56,1,'1 call',blue),(2.56,2,'2 calls',teal),(1.56,4,'4 calls',teal),(.56,8,'8 calls',teal)]:
    tag(a,.1,y,name)
    for j in range(n):
        tile(a,3+j*7/n,y,7/n-.08,str(j+1) if n==8 else f'{j*8//n+1}–{(j+1)*8//n}',col,ht=.74,fg=navy if y>4 else 'white')
for c,mark,col,name in [(0,'o',blue,'Inputs ready'),(1,'s',teal,'With transfers')]:
    vals=[data['70b',2048,'GateUp',c,'joint'+str(k)] for k in [1,2,4,8]]
    b.errorbar(range(4),[v[0] for v in vals],yerr=[v[1] for v in vals],marker=mark,label=name,
               markersize=4,capsize=2,color=col,lw=1.45,elinewidth=.8)
b.set(xticks=range(4),xticklabels=['1','2','4','8'],xlabel='Row blocks',ylabel='Time (µs)',xlim=(-.16,3.16),ylim=(302,510),yticks=[320,360,400,440,480])
legend(b,2)
a,b=L[1],R[1]
for row,(title,work) in enumerate([('By projection',[(p,i) for p in 'QKV' for i in range(3)]),
                                    ('By input block',[(p,i) for i in range(3) for p in 'QKV'])]):
    y=4.72-2.26*row
    tag(a,.1,y,title)
    for j,(p,k) in enumerate(work):
        tile(a,.1+j*1.093,y-.95,1.01,p+str(k+1),dict(Q=blue,K=teal,V=orange)[p],ht=.92)
a.text(.1,.25,'Three of eight blocks shown per projection.',color=gray,fontsize=7.5)
for j,(arm,name,color) in enumerate([('separate','Whole','#77889c'),('contiguous','By projection',blue),('interleaved','By block',teal)]):
    xx=[i+.263*(j-1) for i in range(3)]
    ratios=[data['8b',t,'QKV',1,arm][0]/data['8b',t,'QKV',1,'separate'][0] for t in (2048,8192,32768)]
    b.bar(xx,ratios,width=.239,color=color,label=name)
    for x,r in zip(xx,ratios):
        if j:
            b.text(x,r+.035,f'{r:.2f}',fontsize=6.7,ha='center')
b.set(xticks=range(3),xticklabels=['2,048','8,192','32,768'],xlabel='Tokens per batch',ylabel='Relative time',ylim=(0,2.0),yticks=[0,.5,1,1.5])
legend(b,3)
a,b=L[2],R[2]
for j,(p,col) in enumerate(zip('QKV',[blue,teal,orange])):
    xpos=2.89+j*2.37
    tile(a,xpos,2.60,2.22,'$W_{'+p+'}$',col)
    a.annotate('',(xpos+1.11,4.05),(xpos+1.11,3.05),arrowprops=dict(arrowstyle='->',color=gray,lw=.9))
    tile(a,xpos,4.5,2.22,p,col)
    a.annotate('',(xpos+1.11,1.11),(xpos+1.11,2.15),arrowprops=dict(arrowstyle='->',color=gray,lw=.9))
tag(a,.1,2.60,'Weights')
tag(a,.1,4.50,'Separate')
tag(a,.1,.69,'Fused')
tile(a,2.89,.69,6.96,'QKV waits for all three',navy)
for j,(arm,name,color) in enumerate([('fused','Fused',navy),('separate','Separate',teal),('tiled','12 pieces',orange)]):
    xx=[i+.258*(j-1) for i in range(2)]
    vs=[data['8b',8192,'QKV_weights',c,arm] for c in (0,1)]
    b.bar(xx,[t for t,_ in vs],width=.232,label=name,color=color,yerr=[s for _,s in vs],error_kw={'ecolor':navy,'elinewidth':.8,'capsize':2})
    for x,(v,s) in zip(xx,vs):
        b.text(x,v+s+4,f'{v:.0f}',fontsize=7.4,ha='center')
b.set(xticks=[0,1],xticklabels=['Weights ready','With transfers'],ylabel='Time (µs)',ylim=(0,225),yticks=[0,50,100,150,200])
legend(b,3)
for ext in ['png','pdf','svg']:
    fig.savefig('cases.'+ext,dpi=210,metadata={'CreationDate':None} if ext=='pdf' else {})
print(mpl.__version__)
