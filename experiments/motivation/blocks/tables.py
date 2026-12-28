import csv
from pathlib import Path
rows = list(csv.DictReader(open("summary.csv")))
D = {(r['model'], int(r['tokens']), r['projection'], int(r['transfers']), r['arm']): r for r in rows}
out = ['# 每个工作负载的固定对照', '', '同批 8 张 H100，BF16，首层投影。时间为 14 个样本的中位数 ± 样本标准差，单位 µs。每个样本取 20 次 CUDA Graph 回放平均耗时的最慢卡。正负百分数为两组中位数之比减一。计算组只有投影，传输组从本地分片开始，包含接收所需数据和全部计算。接收单测另列。','', '[分次统计及精确数值](summary.csv)','']
def value(r):
    return f"{float(r['median_us']):.1f} ± {float(r['sd_us']):.1f}"
def rel(a,b,k='median_us'):
    return f"{100*(float(b[k])/float(a[k])-1):+.1f}%"
traces=[]
for name,projs,arms,cols,pairs in [
('M4　合并列，改变行分块',['GateUp','QKV'],['joint1','joint2','joint4','joint8'],['1 块','2 块','4 块','8 块'],[(0,2),(2,3)]),
('M5　独立投影，改变次序',['QKV','GateUp'],['separate','contiguous','interleaved'],['整块','分路连续','按块穿插'],[(0,1),(0,2),(1,2)]),
('M6　QKV 权重到达与计算合并',['QKV_weights'],['fused','separate','tiled'],['合并','独立','逐片'],[(0,1),(0,2)])]:
    out.extend(['## '+name,''])
    for proj in projs:
        out.extend(['### '+proj.replace('_',' '),'','|模型|总 token|范围|'+'|'.join(cols)+'|接收单测|'+'|'.join(cols[i]+' → '+cols[j] for i,j in pairs)+'|','|---|---:|---|'+'---:|'*(len(cols)+len(pairs)+1)])
        for model in ('8b','70b'):
            for t in (2048,8192,32768):
                for transfer in (0,1):
                    key=(model,t,proj,transfer)
                    d=[D[key+(a,)] for a in arms]
                    label='含传输' if transfer else '计算'
                    side=value(D[key+('copies',)]) if transfer else ''
                    out.append('|'+ '|'.join([model.upper(),str(t),label]+[value(r) for r in d]+[side]+[rel(d[i],d[j]) for i,j in pairs])+'|')
                    for i,j in pairs:
                        traces.append(' '.join([model,str(t),proj,label,arms[i],arms[j]]+[rel(d[i],d[j],k) for k in ('median_us','forward_order_us','reverse_order_us')]))
        out.append('')
Path('tables.md').write_text('\n'.join(out))
Path('deltas.txt').write_text('model tokens projection scope baseline variant overall first-order reverse-order\n'+'\n'.join(traces)+'\n')
