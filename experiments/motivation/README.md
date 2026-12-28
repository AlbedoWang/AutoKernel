# Motivation 实验

用 Llama 3 样例对照少数固定实现，观察输入就绪时间、分块和执行顺序怎样影响同一个计算窗口。这里不运行 AutoKernel 搜索。所有时间都是局部窗口的 GPU 实测，不代表训练步、完整 prefill 或跨机性能。

## 查找数据

在 pro6000 的 `/home/kaijian/YK-Group/Projects/AutoKernel/experiments/motivation/` 下，先看 `results/`。本地工作树只保留代码和文档。下表路径均相对于 `results/`，其中 `original/` 指向只供查阅的原始归档，可追溯逐次报告、原运行脚本、精确环境和源码包。分析时把每张表的文件路径和筛选条件一起记录。

|问题|代码|结果与筛选条件|
|---|---|---|
|Gate/Up 局部排名反转，QKV 的 24 次 GEMM 如何排序|[fixed/window.patch](fixed/window.patch)|`fixed/summary.csv`。取 `GateUp` 的 `whole, tiled` 或 `QKV` 的 `contiguous, interleaved`。百分比和范围在 `fixed/comparisons.txt`|
|每样本只回放一次时结果如何|[fixed/single.patch](fixed/single.patch)|`fixed/single/summary.csv`。独立复核，不拼入主实验|
|1、2、4、8 块，投影次序和权重分片|[blocks/window.patch](blocks/window.patch)|`blocks/tables.md` 可直接读，`blocks/summary.csv` 可按模型、总 token 和投影筛选。`QKV_weights` 专门测获取权重|
|把同一批权重提前预取会不会改变排名|[context/qkv.patch](context/qkv.patch)|`context/summary.csv` 的 `context-70b-1024`。在 `early` 和 `late` 各自比较 `fused, separate, tiled`|
|空间布局和分块的关系|[context/ffn.patch](context/ffn.patch) 与 [groups.patch](context/groups.patch)|同表的 `spatial-8b-1024`、`spatial-70b-1024`、`groups-8b-1024`。按 `run` 分开，后者新增 TP2。分块后 TP8 与 TP4 的样本范围有重叠|
|共享 dY 的 dX 和 dW 应否一起切|[context/backward.patch](context/backward.patch)|同表的 `backward-70b-c8`。比较 `whole, dx_only, both_grouped, both_interleaved`。dW 按块累加时有 BF16 舍入差异|
|70B 训练时间线|[trace/read_four.py](trace/read_four.py) 和 [arrivals.py](trace/arrivals.py)|`trace/queue.csv`、`trace/arrivals.csv`、`trace/gemms.csv`。这是 12 月 23 日独立 profile 的归档解读，历史计划仅用于匹配时间线|
|已有图片和精确绘图数据|[fixed](fixed/figure.py)、[blocks](blocks/figure.py)、[组合图](figures/figure.py)|`fixed/motivation`、`blocks/cases`、`figures/motivation`、`figures/weights` 均有 PDF、SVG、PNG。组合图数据在 `figures/points.txt`|

完整的历史报告分别在 `fixed/original/REPORT.md`、`blocks/original/REPORT.md`、`context/original/REPORT.md`、`trace/original/REPORT.md` 和 `figures/original/REPORT.md`。最初未完成的运行保留在 `fixed/original/incomplete/`，没有进入任何汇总。共 13 次成功运行，324 行条件记录，4,130 个计时样本。独立 trace 未计入。

## 统计口径

- 单机 8 张 H100 80GB，BF16。每项公平比较限定在同一次启动的同一批卡、相同数据和相同计时边界内。每个样本先用 CUDA events 计各卡回放平均时长，再取最慢卡。原始 `raw.log` 的 `raw` 单位为 ms，CSV 的 `median_us` 和 `sd_us` 分别是 µs 中位数和样本标准差。`min_us, max_us` 为观察极值。
- `fixed` 按环形次序取输入，`blocks` 的激活按 XOR 次序取。两组都保留原协议的顺序和逆序各 7 个样本。每个样本回放 20 次，只有 `fixed/single` 回放 1 次。`transfers=0` 表示输入已齐，`1` 表示包含接收，`copies` 是单测。`forward_order_us, reverse_order_us` 是同一实验两种测量顺序的中位数。原始样本在 `fixed/{measurement,single/measurement}/raw.log` 和 `blocks/gpu/<模型>-<序列长度>/raw.log`。
- `context` 每项单向 7 组，每组 20 次。`run, tp, condition, arm` 一起定位一行。`trial1_us` 到 `trial7_us` 保留测量顺序。`ready` 和 `transfer` 是独立窗口，`early` 与 `late` 都包含相同的前序计算。FFN 的 `ready` 仍含 ReduceScatter。反向误差按 dX、dW 排列。原始记录在 `context/<run>/raw.log`。
- 不合并两种接收顺序、两种回放次数、不同运行或不同硬件的样本。不能用单测时间相减推断真实重叠。原始日志和校验信息优先于四舍五入后的图表。

## 不用 GPU 重新汇总

在 pro6000 项目根目录执行。只分析已整理结果时可直接用 `$m/results`。以下在新目录重建全部表格，不改原始归档。

```bash
m=$(realpath experiments/motivation)
runs=$(realpath archive/runs)
out=$(mktemp -d "$runs/motivation-analysis-XXXXXXXX")
(cd "$out" && bash "$m/collect.sh" "$runs")
```

[collect.sh](collect.sh) 校验原始文件，收集必要日志，调用 [summarize.sh](summarize.sh) 从原始样本生成四张 CSV，并将旧版已有的输出逐字节比对。另从 SQLite 和相应计划重建三张 trace 表。已有图片复制到分析目录。若已有本套件的原始运行目录，直接在该目录运行 `bash "$m/summarize.sh"`，支持单独的 fixed、blocks 或 context。统计只用 Python 标准库。

重画图片需要 Matplotlib。pro6000 可以复用已验证的 Python 3.12.12、Matplotlib 3.11.2、NumPy 2.5.5 环境。重画会更新分析目录内的图片。含 trace 时才绘制组合图。

```bash
(cd "$out" && source "$runs/motivation-repro-20261226/plot-env.sh" && bash "$m/draw.sh")
```

例如，从新生成的表中取出同一前序窗口的两种预取时机。

```bash
python3 - "$out/context/summary.csv" <<'PY'
import csv, sys
with open(sys.argv[1]) as f:
    for row in csv.DictReader(f):
        if row["run"] == "context-70b-1024" and row["condition"] in {"early", "late"}:
            print(row["condition"], row["arm"], row["median_us"], row["sd_us"])
PY
```

## 从源码准备 GPU 重跑

在 pro6000 项目根目录使用上述 `m`、`runs`。在空目录打包，保留 `code.sha256`。前向从 `motivation-fixed-20261226/base.tar` 的 61bc3fa2 示例生成。反向复用 `experiments-current-20261226` 的 dense 运行时、输入清单和仓库 70B 四层样例，基于 5b673338 工作树。各窗口补丁只作用于运行副本。准备过程不读历史计划、排名、测量值或训练张量。`code/` 里的七份展开源码可直接阅读。

```bash
pack=$(mktemp -d "$runs/motivation-gpu-XXXXXXXX")
(cd "$pack" && bash "$m/prepare.sh" "$runs")
```

将 `$pack/` 从 pro6000 直接传到 GPU 节点的新工作目录。只跑 fixed 或 blocks 无需额外数据。跑 context 时还需把 `$runs/experiments-current-20261226/inputs/dense/tt-raw/` 传到该工作目录的 `tt-raw/`，共 52 份文件。内含真实权重、X0 和 dX4。已存在同一份输入时可以用链接，脚本会检查 SHA-256。

在一台独占的 8×H100 节点上激活已有训练环境，进入刚才的工作目录。原环境使用 CUDA 13.2、Python 3.12.3、torch 2.15.0+cu132、NCCL 2.30.7，反向还需 Transformers 5.22.2 和 FA3。完整包版本见对应 `environment.log` 和 `$runs/experiments-current-20261226/GPU-method.md`。

```bash
bash execute.sh fixed
bash execute.sh blocks
bash execute.sh context
```

三行可以独立执行，也可以在全新目录用 `bash execute.sh` 一次执行全部。每个组的输出目录须尚未存在。fixed 是 8B 主实验与单次回放复核，blocks 测 8B 和 70B 各三种序列长度，context 测 QKV、FFN 和下投影反向。新入口默认单机串行，历史归档的 QKV 单独在第二台主机运行。每组内都使用同一批卡。将运行目录直接归档回 pro6000 的新目录并校验后，在该目录运行 `bash "$m/summarize.sh"`。分析新测量时请与旧表分开保存。

本次整理的离线核验记录在 `$runs/motivation-repro-20261226/REPORT.md`。核验覆盖部署包内容、52 份反向输入、统计和重画。未重复占用 H100 给新启动脚本计时。
