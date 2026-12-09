# 当前 cost model：S1 全尺寸 plan 定价器怎么估算

写于 2026-12-08，对应 `prototype/ir-c-search` 分支 HEAD `909c70d`。本文描述 `common/cost.py`（S1）的每一项估算公式、它依赖的 IR-0 定价函数和机器表，最后列出 MILP（S3）怎样近似 S1，以及 8×H100 锚点实测暴露出的偏差。

**2026-12-09 更新：** H100 校准（`e4a478a`）后 attention 按实测 piece 行定价、CE 按 `peer_ce_2d` 表和 `copy_src` 源端队列定价、实现方式改为 CE 优先；§4.3–4.4 已改，§1–§2.5 中屋顶线和 `peer_ce` 曲线的描述只在没有实测行时作为兜底成立，详见 `proto/ir_study/h100_anchor/NOTES.md` §8 和 `ir_c/NOTES_search.md` §13。

除特别注明外，代码路径都相对 `/Users/wangkaijian/YK-Group/Projects/AutoKernel/ir-c-search/`。

---

## 0. 总览

**输入**

- `case`：trace 出来的全尺寸图（例如 C2 = HF Llama-3-8B prefill 层的 attention 块）。
- `plan`：任一 IR 下降出的 `common.plan.Plan`。它是一串带整数 step 的任务，分三类：
  - `Compute(op, dev, region, step, kernel)`
  - `Move(tensor, src, dst, box, coverage, step)`
  - `Merge(tensor, dev, box, step)`
- `(m, tab)`：机器模型，`autokernel.price.machine.load("h100x8")`。

**输出**：`Report`（`proto/ir_study/common/cost.py:373-386`），包括：

- `makespan`；
- 关键设备，以及它的分解：compute / merge / nccl / idle（= wait_comm + wait_devices）/ ce / fused / kernels / launch；
- 每设备、每引擎的忙碌时间；
- 每设备的峰值显存和权重字节。

**组成**，入口 `price()` 在 `cost.py:659-661`，`_Run.__init__` 在 `cost.py:390-403`：

| 步骤 | 做什么 | 位置 |
|---|---|---|
| `kernels()` | 同一设备、同一 kernel id 的计算/合并任务合成一个 launch（节点） | `cost.py:414-427` |
| `transfers()` | 把 Move 分组、归类、选实现（NCCL 或 CE），生成通信节点 | `cost.py:429-451` |
| `replay()` | 按 plan 的 step 语义回放，得到每个任务读哪些数据块、依赖哪些节点 | `cost.py:455-540` |
| `durations()` | 给每个节点定时长（计算价格、fold 价格、通信价格、融合节省） | `cost.py:542-564` |
| `schedule()` | 每设备两条有序队列（计算流、copy engine）上的列表调度 | `cost.py:627-656` |
| `report()` | makespan、关键设备分解、峰值显存 | `cost.py:566-608` |

**原则**（`cost.py:1-4`）：

- 每个价格都是 IR-0 对同一份库工作的价格，只用库表和模型；我们自己的 kernel 和 plan 不计时，也不拟合任何参数。
- 输出是模型值，只用于排序。

---

## 1. 机器模型：h100x8 的参数和表

来源：`autokernel/data/machines/h100x8.json`，以及 `autokernel/data/tables/h100/`。

| 参数 | 值 | 用途 |
|---|---|---|
| `gpu.compute.tc` | 9.209e14 FLOP/s | Tensor Core 峰值，用于 attention 屋顶线 |
| `gpu.sms` | 132 | attention 的 wave 量化 |
| `memories.hbm.peak` | 3.067e12 B/s | 屋顶线的带宽项、融合节省、attention 驻留字节 |
| `gpu.launch.graph` | 0.827 µs | 每个 kernel 的 launch 开销（CUDA graph 模式） |
| `movers.peer_ce` | 曲线 peak 395.5 GB/s，latency 1 µs，p = 3，fixed 3.50 µs，duplex 1.886 | CE 点对点拷贝 |
| `movers.nccl_*` | 实测表（字节 → 秒），例如 all-to-all 1 KiB = 10.5 µs，all-gather 1 KiB = 14.5 µs | NCCL 集合通信 |
| `data/subgroups/h100x8.jsonl` | 子组（n < 8）的 NCCL 实测表 | 2-D mesh 的子组集合通信 |

几张表的情况：

- **GEMM 表**：`tables/h100/leaf_tables.jsonl`。cuBLAS 实测，包括 70 行旧格式（按 (N, K) 索引）和 288 行 `NK_transpose` 网格（另有 288 行 warm）。M 取 1 到 16384 的 2 的幂。
- **带宽表**：`tables/h100/copy.jsonl`。torch `copy_` 在 cold L2 下按字节数实测，`stream_bw` 在它上面做 log-log 插值。
- **attention**：h100 上**没有 attention 表**。
  - `leaf_measured.jsonl` 只有 3 行（一个 elementwise、两个 scatter），没有任何 attention 行。
  - `noncausal_attention_eff` 因此退化为 1.0（`autokernel/price/leaf.py:204-238`，没有可用行时返回 1）。
  - `attn_table("h100")` 也没有文件。
  - 所以 **H100 上的 attention 全部按屋顶线公式定价**。

两个通用公式：

- **带宽曲线**（`autokernel/price/hw.py:23-29`）：
  `bw(x) = (peak^-p + (x / latency)^-p)^(-1/p)`
- **mover 时间**（`hw.py:56-63`）：
  - 有表时，在表上做 log-log 插值；超出最后一个点后线性外推（`hw.py:74-82`）。
  - 无表时，`fixed + nbytes / bw(nbytes)`。
  - 双向（`bidir=True`）且 duplex < 2 时，乘以 `2 / duplex`，peer_ce 约 ×1.06。

---

## 2. 计算任务（Compute）

入口 `Blocks.compute(op, region)`（`cost.py:107-117`），按块的各轴长度做 memo。

### 2.1 怎样得到一个块的价格

- 复制一份图，把每个受限轴切到块的长度，然后用 IR-0 的 `op_time` 按「全复制」定价（`Blocks._tiling`，`cost.py:119-150`，调用 `tools/check_ops.sliced_graph`）。
- 例外：同一个图轴在 op 里被读成长度不同的几个 op 轴（attention 的 key 存在 query 轴上），这个轴保持完整，改用 mesh 维去切。
- `op_time`（`leaf.py:258-303`）的取值顺序：
  1. 如果 `leaf_measured` 里有这个本地形状的精确行，就用它；
  2. 否则取 `max(op_model(...), launch_floor)`。

### 2.2 GEMM（einsum，两个输入，K > 1，没有 batch 轴）

`op_model`，`leaf.py:402-435`：

1. 从输出轴、输入轴和收缩轴算出 M、N、K、B。
2. 如果是 bf16，并且算子形状正好是 `A[M,K] · B[N,K]^T`，就在 `NK_transpose` 网格上做对数线性插值（`tab.gemm(M, N, K, b_layout="NK_transpose")`，`leaf_tables.py:66-100`）。
3. 否则 `min(M, N) < 16` 时按带宽算：`stream_time(op_bytes) + launch`。
4. 再否则查旧表（`leaf_tables.py:106-129`）：
   - 同一 (N, K) 在 M 上插值；
   - (N, K) 不在表里时，取最近的 (N, K) 行，**按 FLOP 比例线性缩放**，并以读写字节 / HBM + launch 为下界。
5. 非稠密 GEMM（batch 轴、K = 1、`rmsnorm_dgain`）：整个当作一个带宽型 kernel，`stream_time(op_bytes) + launch`。

### 2.3 带宽型算子（elementwise、rowwise）

`leaf.py:516-518` 及后续：

- `time = stream_time(op_bytes) + launch`。
- `stream_time(traffic) = traffic / stream_bw(traffic)`（`leaf_tables.py:135-161`）。`stream_bw` 是 torch `copy_` 表在流量（读 + 写）上的 log-log 插值，并扣掉了它自身的 graph 节点开销。
- `fn = "expr"` 的逐元素表达式：按表达式节点逐个算子执行，每个节点读一遍操作数、写一遍输出（`leaf.py:516-523`）。

### 2.4 非 causal attention（或 decode）

`op_model` 的 attention 分支在 `leaf.py:436-515`，普通 softmax 路径在 `leaf.py:509-515`：

```
flops = 2·(score_width + value_width) · S_q · S_k · heads · batch
eff   = noncausal_attention_eff (= 1.0 on h100) × attn_waves(S_q, heads·batch, 132)
time  = max(flops / (tc · eff), op_bytes / hbm) + launch + output copies
```

- `attn_waves(rows, heads, sms)`（`leaf.py:19-23`）：每个 CTA 负责 128 行 query × 1 个 head（`ATTN_Q_TILE = 128`，`leaf.py:16`），按 132 个 SM 分 wave，最后一波没占满的部分算作效率损失：
  `tiles = ceil(rows / 128) · heads`，`waves = tiles / (ceil(tiles / sms) · sms)`
- **输出拷贝**（`leaf.py:318-326`）：库的 SDPA 自己分配输出，runtime 再拷进 plan 的缓冲。每个输出加 `stream_time(2 × 输出字节) + launch`。

### 2.5 causal attention（C2 / C5 的大头）

IR-0 的 `op_model` 对 causal 一律乘 0.5，这对不在对角线上的满块是错的。所以 S1 自己处理 causal（`Blocks._causal`，`cost.py:156-174`）：

1. 把块的可见区域切成「对角块」和「满块」两种 piece（`runtime/dispatch._attention_interval_pieces`）。
2. 每个 piece 的工作量：
   - 对角块：`pairs = rows·(2·keys − rows + 1) / 2`；
   - 满块：`pairs = rows · keys`。
3. 按 attention 的形态分三种算法：
   - **不走 regional 库调用的形态**（score-part 等，`_regional` 判定在 `cost.py:246-251`）：整个 leaf 的价格 × 可见 pair 占比 + 每个 piece 一次 launch（`cost.py:164-167`）。
   - **完整块**（这个块写出的是最终值）：一次库调用 = 每个 piece 的计算之和 + 输出拷贝（`cost.py:173-174`）。`_piece_compute` 在 `cost.py:221-243`，抄自 `price/serial.py:69-81, :92-97`：
     ```
     compute  = 2·(score + value)·instances·pairs / (tc · eff · attn_waves(rows, instances, 132))
     resident = (rows·(q_bytes + out_bytes) + keys·kv_bytes) / hbm
     piece    = max(compute, resident) + launch
     ```
     其中 `instances` = heads × batch；对角 piece 的 `eff` 取 1；满 piece 的 `eff` 在 flash 路径取 1，在 cuDNN 路径取 `noncausal_attention_eff`，h100 上两者都等于 1。
   - **写 partial 的块**（ring 的一步、key 被切开的一部分）：用 IR-0 的 regional step，`_causal_piece_time`（`autokernel/price/serial.py:65-104`）。在上面每个 piece 的计算之外，还要加：
     - 清 region：cuDNN 是 `stream_time(rows·(work + 4·inst)) + 3 launch`，flash 只在有空行时才清；
     - 每个 piece 的 regional LSE merge：`stream_time(rows·(out + 2·work)) + launch`。

**要点**：attention 的时间完全是「FLOP / 峰值 TC × wave 量化」和「驻留字节 / HBM」两者取大，再加 launch。**它不反映库 kernel 对小 head 数、小块的实际效率。**

---

## 3. 合并（Merge / fold）

由 `_Run.merge`（`cost.py:526-540`）和 `Blocks.fold`（`cost.py:196-213`）定价。规则：

- 合并的若干 piece 里，留一份本地的作为累加器，其余每个 piece 计一次 fold。
- 已经由 NCCL reduce-scatter / all-reduce 送达的 piece 不再 fold，因为它在集合通信里已经加过了。

| partial 的类型 | 单个 piece 的 fold 价格 | 依据 |
|---|---|---|
| sum partial（GEMM 的 K 被切开） | `stream_time(b + 8·b/esize) + launch`：读 piece，读写 fp32 累加器 | `serial.py:348-351` |
| online-softmax，收到的 piece | `stream_time(2 × state_bytes) + launch` | `serial.py:348-351` |
| online-softmax，本地步骤结果 | regional causal 时为 `stream_time(3·4 B × 元素数) + launch`；否则为 `stream_time(5·state + out) + 3 launch` | `serial.py:301-309` |

- `state_bytes` = `4·(n + 2n/inner)`：fp32 的值，加上每行的 max 和 sum（`cost.py:185-194`，对应 `serial.py:152-159`）。
- 传输 partial 时，Move 携带的字节数是：sum partial 按输出 dtype，online-softmax 按 fp32 state。

---

## 4. 通信（Move → Group）

### 4.1 分组

同一个 (tensor, step, 值或 partial) 的所有 Move，按 src → dst 图的连通分量分成若干组（`_components`，`cost.py:611-624`）。组的成员数 n 是组内涉及的设备数。

### 4.2 归类和候选实现

全部用块的代数运算判定，不看名字（`_group`，`cost.py:283-339`）：

| 归类 | 判定条件 | NCCL 价格 |
|---|---|---|
| rotation | 每个成员恰好发给一个成员、收自一个成员 | `piece_time(nccl)` = `mover_time(all_to_all, B·n/(n−1), n)`（`steps.py:43-60`） |
| all-to-all | n·(n−1) 个有序对都传同样的字节数 B | `mover_time(all_to_all, B·n, n)` + 重排 `stream_time(2·held) + launch` |
| all-reduce | sum partial，完全图，每个成员收到同一个块 | `mover_time(all_reduce, 块字节, n)` |
| reduce-scatter | sum partial，完全图，各成员收到的块互不相交 | `mover_time(reduce_scatter, held, n)`，按 rank 顺序连续时不加重排 |
| all-gather | 多个源，每个源一个块，块互不相交且等大 | `mover_time(all_gather, n·块, n)`，按 rank 顺序连续时不加重排 |
| p2p | 以上都不是 | 只有 CE |

- `mover_time`（`autokernel/price/transfer.py:68-82`）：
  - n = 8 或者是整个 mesh 时，用全 mesh 的实测表；
  - n < 8 时，用子组实测表，同规模的组取较慢的一个；
  - 两者都没有时，按 ring 系数 `((n−1)/n) / ((W−1)/W)` 缩放。

**CE 实现**（任何一组都有这个选项，`cost.py:297, 304`）：

```
ce_into[d] = Σ_{发往 d 的 move} peer_ce.time(bytes, bidir=True)
CE 时长    = max_d ce_into[d]     （最忙的接收方）
```

rotation 组的 CE 用 `piece_time(ce)`，含一次 launch。

### 4.3 选择

（2026-12-09 起，CE 优先；原来的逐组独立取较快者已删除，H100 上同一程序 NCCL 3.907 ms vs 全 CE 3.599 ms。）

- 非归约组（all-gather、all-to-all、rotation、p2p）：只走 CE。
- 归约组（有 `nccl:reduce-scatter` / `nccl:all-reduce` 选项）：`price` 先全走 CE 重放一遍，再按张量类逐个试切到 NCCL，整个 plan 的 makespan 变短才保留，重复到没有改进（`cost.py` 的 `price` / `reducing_units`）。单位是张量类，因为 MILP 对一个类送往同一读者的 moves 只有一个实现变量 `yr`，两边的选项集必须相同，MILP ≤ S1 才由构造成立。
- `price(realized=)`：按给定实现定价被点名的组（复现已执行的 plan），其余走 CE。

### 4.4 引擎占用

- 选了 CE（校准后）：每个 move 一个节点，占用接收方的 `("copy", dst)` 和源端的 `("copy_src", src)`，时长是该 move 按 `peer_ce_2d` 表定价的 2-D 拷贝；组内按 `(src − dst) mod W` 错开拉取顺序（见 `h100_anchor/NOTES.md` §8.5）。
- 选了 NCCL：一个节点同时占用所有成员的 `("compute", d)`（`steps.py:81-85`，`occupies_sm("nccl") = True`：NCCL 占用 SM，记在计算流上）。

---

## 5. kernel 与融合

见 `cost.py:414-427, 542-564`。

- 同一设备上 kernel id 相同的任务就是一次 launch。多任务 kernel 只允许包含「无收缩算子的 Compute，且来自不同的 op」，不能含 Merge，也不能是同一 op 的多个块（carry 关闭）。违反时直接报错（`cost.py:421-424`）。
- 融合 kernel 的时长 = 各成员价格之和 − 节省。节省对应 IR-0 的融合模型（`search/fusion.py:162-220`）：
  ```
  saved = (成员数 − 1)·launch
        + ( Σ 成员读的、由本 kernel 写出的块字节
          + Σ 本 kernel 写出、所有读者都在本 kernel 里的块字节（case 输出除外） ) / hbm.peak
  ```

---

## 6. 时间线

**节点**：一次 kernel launch（计算或合并）、一次 NCCL 集合通信、或一个接收方的 CE 拷贝。

**资源**：每台设备两条有序队列，队内按节点的 `(step, plan 列表位置)` 排序（`cost.py:627-638`）：

- `("compute", d)`：计算、合并、NCCL；
- `("copy", d)`：发往 d 的 CE 拷贝。

**依赖**（`replay()`，`cost.py:455-540`）：按 plan 的 step 语义回放。

- Move 读上一步结束时的数据，在本步结束时送达；
- 同一设备同一步的计算和合并按列表顺序执行；
- 每个任务依赖于「它读的那些数据块的创建节点」。

**调度**：列表调度（`cost.py:639-656`）。

- 节点的开始时间 = max(所有依赖的结束时间, 同队列前一个节点的结束时间)。
- NCCL 节点占所有成员的计算流，所以要等所有成员都空出来才能开始。
- 有环（kernel 等它后面的工作）时报错。

**makespan 和分解**（`cost.py:566-595`）：

- makespan = 所有设备最后结束的时间，关键设备是最后结束的那一台。
- 关键设备计算流上的空闲，沿着「结束这段空闲的前驱链」往回追：前驱是 CE 或 NCCL 就记作 `wait_comm`，是其他设备的计算就记作 `wait_devices`。

**引擎约定小结**：

| 工作 | 在哪里 | 含义 |
|---|---|---|
| 计算、合并 | 计算流 | 串行 |
| NCCL | 计算流（所有成员） | 不与计算重叠 |
| CE 拷贝 | 接收方的 copy engine | 与计算完全并行；同一接收方的 CE 按 (step, 位置) FIFO 串行 |
| 源端 | 不计 | 多个接收方同时从一个源拉数据，没有争用 |

---

## 7. 记账（显存、权重）

见 `cost.py:596-607`。

- 每个数据块从创建活到最后一次被读；输入和输出全程存活。
- 每设备的峰值 = 各 step 上存活字节数的最大值。
- 权重字节 = `Plan.inputs` 里属于参数的那些块。

MILP 里不建内存约束，这里只报告。

---

## 8. 8×H100 锚点暴露的偏差

C2 平 8、不融合、1/N 权重、7 个方案，Spearman(实测, S1) = 0.393。报告在 `proto/ir_study/h100_anchor/NOTES.md`，汇总在 `proto/ir_study/ir_c/results/search/h100_anchor/summary.log`。

| 组件 | S1 的假设 | H100 实测 | 对排序的影响 |
|---|---|---|---|
| attention | 屋顶线 + wave 量化；h100 没有表，eff = 1 | cuDNN 是 S1 的 1.20–1.51 倍；两个 2 头块 2 × 0.956 ms，一个 4 头块 1.712 ms，S1 认为两者相同（0.633 × 2 对 1.260） | **大**：head 分块的代价看不到，偏向 head-chunked 方案 |
| GEMM | cuBLAS 网格插值，或最近 (N, K) 按 FLOP 缩放 | 分块方案 0.63–0.68 ms、普通方案 0.50 ms，S1 都是 0.44；不分块的单个 GEMM 对得上（172 对 177 µs） | 中：分块 GEMM 偏乐观，原因未查 |
| CE 拷贝 | 每接收方求和，`fixed + bytes/bw`；不区分连续还是 strided；源端无争用 | strided 的 4096 行 × 512 B 拷贝实测 230 µs，S1 算 65 µs；多个接收方同拉一个源是 S1 的 1.75–1.95 倍 | **大**：按 head 块搬权重的代价被低估 |
| CE 发出顺序 | 按 (step, 位置) FIFO；lowering 把 move 放在源数据最早存在的那一步 | 按 need 顺序发出，搜索方案的 S1 会降 113–240 µs（D5 诊断，`NOTES_search.md` §12.13）；真机上拉取顺序的影响是 1.4–2.5 倍 | 中到大 |
| 重叠 | NCCL 和计算串行；CE 和计算完全并行 | NCCL 与 GEMM 并发时互相拖慢 1.21 / 1.16 倍（比串行好）；CE 与 GEMM 并发只差约 5%（假设成立） | 小 |
| 分块循环藏通信 | 依赖满足即开始，CE 在 copy engine 上并行，所以分块能把 all-to-all 藏住 | 分块方案关键设备空等 0.59–0.89 ms，S1 只算 0.02–0.08 ms | **大**：原因（harness 还是硬件）还在查 |
| 逐元素 | copy 表插值 | 所有方案都是 S1 的约 1.6 倍 | 小（各方案一致） |
| NCCL 表 | 实测表 | 在这些消息大小上是实测的 0.84–1.00 倍 | 无 |

---

## 9. MILP（S3）怎样近似 S1

模型在 `proto/ir_study/ir_c/milp.py`（模块 docstring）和 `factored.py`。

| S1 的部分 | MILP 的写法 |
|---|---|
| 计算时长 | 每个选项每设备的时长 = S1 `Blocks` 对这个选项的块定价，减去可能的融合节省；`x[o, r]` 二选一 |
| 通信和 fold | 对每个 pair（生产者接口 i，读者需求 j），用 `lower.emit` 做一个 mini plan，交给 S1 定价，得到每 (引擎, 设备) 的忙碌时间和 lag；`y[t, i, j]` 选中这个 pair |
| 时间线 | op 级同步：每个 op 一组 `S_o, F_o`，`F_o ≥ S_o + dur(o, d)` 对每台设备成立 |
| 依赖 | 阻塞行 `S_c ≥ F_p + lag − M·overlap`；首任务行 `S_c ≥ S_p + first + lag_first`；尾部行 `F_c ≥ F_p + tail + last`。lag 从 mini plan 里最后结束的生产者设备（`Pair.latest`）量起 |
| 计算流串行 | 按 lowering 的顺序：`S_b ≥ F_a + inflow − M·overlap`，加容量行 `F_b ≥ S_a + dur_a + dur_b + inflow`，再加 `S_{k+1} ≥ S_k` |
| 引擎 | 每设备每引擎一行 `T ≥ Σ busy`；另有 CE 的前缀/区间累积下界 |
| 骨架级（factored） | `x` 按（骨架，merge 方式，route）建，local digit 和 zigzag 在定价时取最好；`y` 只配对空间接口；partial 输出的 chain merge 作为单侧项；consumer merge 在 `y` 上 |
| 目标 | `min T`；解池去重后，前 20 名用 S1 重排 |

已知的盲区（`NOTES_search.md` §12.11–12.13）：

- **CE 排队**：MILP 只有忙碌总和和区间累积量，看不到 FIFO 顺序造成的等待。
- **读者设备上的到达延迟**：阻塞 lag 取各读者设备的最小值。例如 attention → O 投影，MILP 是 0，S1 是 105–120 µs。
- **op 级同步**：上游负载不均衡时不是严格下界。

结果是：在 C2 平 8 全空间上，搜索新找到的方案 MILP / S1 只有 0.61–0.87，两者排序倒挂。

---

## 10. 一句话总结

S1 = 「库表或屋顶线给每个块定价」 + 「按 step 回放 plan 得到依赖」 + 「每设备一条计算流、一条 CE 队列的 FIFO 列表调度」。

它不建模的东西：

- 库 kernel 在小形状上的效率（attention 没有表）；
- strided 拷贝和源端争用；
- 按需排序的 CE 队列；
- NCCL 与计算的部分重叠。

H100 锚点显示，前两项和「分块循环藏通信」这一假设，决定了 head-chunked 系方案在 S1 里虚高的排名。
