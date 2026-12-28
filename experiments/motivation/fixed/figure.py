import json
from collections import defaultdict
from pathlib import Path
from statistics import median, stdev
import matplotlib as mpl
import matplotlib.pyplot as plt

measurements = defaultdict(list)
for line in Path('measurement/raw.log').read_text().splitlines():
    if line.startswith('{"layer":'):
        r = json.loads(line)
        measurements[r['projection'], r['copy'], r['arm']].extend(t * 1000 for t in r['raw'])

mpl.rcParams.update({'font.size': 9, 'svg.fonttype': 'none', 'pdf.fonttype':42, 'font.family':'DejaVu Sans',
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.spines.left': False,
                     'axes.edgecolor': '#647483', 'xtick.color':'#243440', 'ytick.color':'#435365',
                     'text.color':'#172B3A', 'axes.labelcolor':'#172B3A', 'svg.hashsalt':'llama8b'})
fig, axs = plt.subplots(1, 2, figsize=(7.1,2.55), sharey=True)
fig.subplots_adjust(left=.098, right=.992, bottom=.15,top=.76,wspace=.105)
for ax, name, title, pair in [
    (axs[0], 'GateUp', '(a) Joint gate and up projection', [('whole','Whole'),('tiled','Eight blocks')]),
    (axs[1], 'QKV', '(b) Separate Q, K, V projections', [('contiguous','By projection'),('interleaved','By block')])
]:
    ax.set_title(title, loc='left', pad=24, fontsize=10, weight='semibold')
    ax.set_axisbelow(True)
    ax.set_xlim(-.47,1.47)
    ax.set_ylim(0,655)
    ax.set_yticks([0,200,400,600])
    ax.grid(axis='y',color='#DCE3E9', linewidth=.7)
    ax.set_xticks([0,1],['Inputs ready','With transfers'])
    ax.tick_params(axis='both',length=0,pad=4)
    for j, (arm, label) in enumerate(pair):
        samples=[measurements[name, copy, arm] for copy in (False,True)]
        values=list(map(median,samples))
        sigma=list(map(stdev,samples))
        xx=[i+(.19 if j else -.19) for i in range(2)]
        ax.bar(xx,values,width=.33,color=['#4F6784','#007F76'][j],label=label,
               yerr=sigma,error_kw=dict(ecolor='#192733',capsize=2,elinewidth=.8,capthick=.8))
        for pos,v,sd in zip(xx,values,sigma):
            ax.text(pos,v+sd+14,f'{v:.0f}',ha='center',va='bottom',fontsize=8.5)
    ax.legend(loc='lower left',bbox_to_anchor=(0,1.02),ncol=2,frameon=False,
              handlelength=1,handletextpad=.45,columnspacing=1.2,borderaxespad=0,borderpad=0,fontsize=8.5)
axs[0].set_ylabel('Elapsed time (µs)')
fig.savefig('motivation.svg')
fig.savefig('motivation.png',dpi=240)
fig.savefig('motivation.pdf',metadata={'CreationDate':None})
print(mpl.__version__)
