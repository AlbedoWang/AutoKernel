# IR C search 原型：系统设计、组件原理与全部实验报告

- **代码版本**：分支 `prototype/ir-c-search`，HEAD `c997961`。worktree 为 `/Users/wangkaijian/YK-Group/Projects/AutoKernel/ir-c-search`，从 `prototype/egraph-v2` 的 `d1c3e6a` 拉出，本分支共 35 个 commit（附录 A）。
- **时间范围**：2026-12-07 至 2026-12-09（本地时间）。日志和 NOTES 用 UTC，部分条目记为 2026-12-10。
- **写作方式**：
  - 第 2–4 部分由三个只读子代理按来源起草：第 2 部分读 HEAD 代码和文档，第 3 部分读 NS §1–§16 和 HN，第 4 部分读 NS §17–§24、MLA 提案和结果文件。
  - 主会话汇总全文，抽查了关键数字和代码行号：Spearman 日志、`cost.py` / `milp.py` / `dispatch.py` 的行号、模型规模、H100 实测汇总、单位更正。
  - 第 0、1、5、6、7 部分和附录由主会话撰写。
  - 抽查中发现的口径问题已在正文改正，并汇总在附录 B。
- **缩写与标记**：
  - NS = `proto/ir_study/ir_c/NOTES_search.md`，HN = `proto/ir_study/h100_anchor/NOTES.md`，COST_MODEL = `proto/ir_study/common/COST_MODEL.md`，PROPOSAL = `proto/ir_study/h100_anchor/PROPOSAL_mla_leaf.md`。
  - 结果路径若未写全，相对于 `proto/ir_study/ir_c/results/search/`。
  - **[S1]** = S1 模型值，**[MILP]** = MILP 模型值，**[H100]** = 在 8×H100 上实测。
- **适用范围**：全部结果都是**单层原型**，C2、C5 只在 flat 8 mesh 上搜索过。它们不是 CLAUDE.md 硬约束 2 意义上的最终测试（开了子图聚类的整模型）。

---

## 0. 摘要

- **做了什么**：
  - 用 IR C 表示"分布式切分 + kernel 融合"的执行计划，每个 op 一个 digit family。
  - 先把 C2（Llama-3-8B attention 块，32K prefill）和 C5（DeepSeek-V3 第 0 层 MLA attention 块，32K prefill）在 8×H100 flat mesh 上的全尺寸计划下降成 task 级 Plan。
  - 计划由事件模拟器 S1 定价。S1 只用按机器预先打好的库 kernel 表（cuDNN attention、cuBLAS GEMM、CE 2-D 拷贝、NCCL）。
  - Gurobi MILP 在 factored option 空间上求一个 makespan 的松弛下界，解池和全部专家方案（作为 MIP start）合在一起再按 S1 重排。
  - 选中的计划可以在 H100 上逐节点执行，用来校准 S1。
  - 设计见第 2 部分。
- **S1 与硬件的一致性 [H100]**：
  - 锚点 7 个 C2 计划的 Spearman 从初始的 0.393 校准到 0.929（目标 ≥ 0.85）。
  - 校准时冻结的 S1：held-out 5 个计划 0.900，全部 12 个 0.944。
  - 改成 CE 优先的实现规则后重测：锚点 7 个为 0.929–0.964（差别来自 f、g 两次实测的先后顺序互换，S1 没有变），held-out 4 个为 0.400，13 个为 0.868。
  - 被低估最多的是 passq zigzag（i），实测是 S1 的 1.41–1.42 倍。
  - 见 §3 B.14–B.21、B.24。
- **搜索结论 [S1]**：
  - **C2 flat 8**：S1 第 1 名是专家 d（Ulysses，fused 2.807 ms）。不带专家 start 时，最好的是 3.090 ms，比 d 慢 10.1%（D10）。
  - **C5 flat 8**：S1 第 1 名是专家 cm_asynctp（13.805 ms）。MILP 自己的最优解在 S1 中为 15.934–17.799 ms（D13、D16）。
  - 两个 case 上，MILP 搜出的计划都没有超过最好的专家。搜索结果之所以等于专家最优，靠的是"pool ∪ 全部 start"的 S1 重排（D14 的 `merge_starts`）。
  - 见 §4 C.3、C.4.5、C.7.4、C.8.7、C.11.3。
- **H100 实测的 C2 计划 [H100]**：
  - d（严格全 CE）3.640 / 3.655 ms < n 3.812 < o 3.975 ms，与 S1 的顺序一致。
  - 部分 NCCL 的 d（v2）为 3.599 ms，h（fsdp_ulysses）为 3.907 ms。
  - 见 B.15.7、B.16、B.18、B.20。
- **MILP 的能力与局限 [MILP]**：
  - **作为下界是成立的**：T3 32/32，MILP ≤ S1；DAG 行在 66 个 S1 调度上 0 违反（D9–D11）。
  - **规模可解**：C5 模型 86.7 万变量（20 万个二元变量）、7,540 万非零元。带 start 时，774 s 达到 0.745% gap，整轮 17.2 min（D16）。
  - **对 CE 重的计划排序不准**：搜出计划的 MILP/S1 为 0.51–0.81（D9、D10、D13）；同一个池里的专家方案（ulysses、tpsp、cm_asynctp）为 0.89–0.97。
    - D14 定位到，C5 上 o 的 6.13 ms 通信等待里，有 5.31 ms 是跨边的 copy 队列排队。
    - 静态的 op 级行表达不了这种排队。
  - 用户决定不再往静态 MILP 里补 CE 队列行（D15 失败后回滚）。若以后要找出超过专家的解，方向是换外层搜索。
- **吸收式 MLA**：
  - 新增库叶子 `fa3_qv`（FlashAttention-3 的 qv 路径），覆盖形式 A。
  - **[H100]**：`--check` 的 20 项判定（10 个 call × whole / regional）全部通过。实测比原来的 math path 快 50–101 倍，比同一块 GPU 上 naive cuDNN 慢 2.14–3.12 倍（FLOP 比为 3.4）。
  - **[S1]**：吸收式专家降到 32.6–71.5 ms，但仍远慢于 plain 的最优方案（2.36 倍），C5 的搜索结果不变（C.10、C.11）。
- **还没有做的**：
  - 2-D mesh（2×4、4×2）上的搜索；
  - 整层 C4 / C6 / C7；
  - C5 计划的 GPU 端到端执行（`execute.py` 目前只构建 C2）；
  - 整模型；
  - 内存约束。

---

## 1. 背景、目标与约束

### 1.1 目标

- **原定计划**（plan of record，`/Users/wangkaijian/.claude/plans/prancy-juggling-bentley.md`，2026-12-07）：
  - 在全尺寸单层上用 IR C 做一次真实搜索：定价器 S1，加 Gurobi MILP，加 S1 重排。
  - 和 catalog 专家族、Mercury 混合方案在同一定价下对比。
  - 顺序：先注意力块 C2、C5，再整层 C4、C6、C7，每个 case 三种 mesh（8、2×4、4×2）。
  - 用户当时的选择：
    - 无收缩算子按边融合；
    - 不开 carry kernel（只用库 kernel，partial 用单独的 fold）；
    - 不和 IR-0 比；
    - MILP 不建内存约束，只报告峰值。
- **校准**（2026-12-08，用户）：
  - 用库算子微基准打表（attention、GEMM、CE 2-D 加源端队列），并用 nsys 找出空闲的根因。
  - 目标：S1 在锚点 7 个计划上的 Spearman ≥ 0.85（HN §8.1）。
  - 之后把 S1 接回 MILP，在 C2 上重跑，再推进到 C5 和整层。

### 1.2 约束（`/Users/wangkaijian/YK-Group/Projects/AutoKernel/CLAUDE.md` 的硬约束，以及本工作适用的条目）

| 约束 | 在本工作中的体现 |
|---|---|
| 只有库 kernel 可以计时，并且按机器预先打表；不用我们自己的计划时间去拟合参数 | S1 的计算和通信价格全部来自 `autokernel/data/tables/h100/` 的微基准行（第 2 部分 A.6）。H100 上实测计划只用来检验排序，不回填任何参数 |
| 一般的、基于图的规则，不做模式匹配 | 例如：`fa3_qv_fits` 按语义判定；必需 op 规则按"去掉某个 op 之后输出能否推导"判定；时间类按 digit 结构判定 |
| 求解一律用 Gurobi | 全部 MILP 都在 pro6000 上用 Gurobi 13.0.3 求解 |
| 超过 1 小时的搜索先抽样估计、报告再跑 | 每次全空间求解前都先做抽样估计（A.9.5；B.9、C.4.6） |
| 不悄悄缩小搜索空间 | 空间界（SPLITS、LOCALS、MAX_TIME）不变。已知的空间表示局限都写在第 6 部分 |
| 最终测试必须是开聚类的整模型 | **没有满足**：本报告全是单层原型 |

### 1.3 过程中的关键决定（谁定的、记录在哪里）

| 日期 | 决定 | 决定者 | 记录 |
|---|---|---|---|
| 12-07 | 用 IR C 做搜索；融合按边进行；不开 carry kernel；先做 C2、C5 | 用户 | plan of record |
| 12-08 | 校准循环：库算子打表、nsys 找根因、Spearman ≥ 0.85 | 用户 | HN §8 |
| 12-08 | 实现规则改为 CE 优先，只在归约组按 class 翻成 NCCL | 用户批准（依据 h 对 d 的实测：3.907 对 3.599 ms） | NS §13，commit 76397da |
| 12-08 | 测量全空间 attention 表。用户原本提议去重后再测，但"去重"的前提不成立：57,405 个 call 本来就互不相同，取整到 128 的检查也失败；最后全部精确测量，用时 691 s | 用户提出，前提核查后改为精确测量 | HN §8.11–§8.12 |
| 12-08 | D8：pair lag 改用 mini plan 的 S1 调度；CE 下界改在读者的 S_k 上计 | 用户 | NS §16 |
| 12-09 | D9：用 DAG 偏序行 (1)/(2)/(3) 替换按 case 顺序的行（用户先提的多 slot 门控规则，前提不成立） | 用户 | NS §17 |
| 12-09 | D10：加 (3′) S_v − S_u，time class 加上 block；"不要在 C2 平 8 上陷入过度调优"，转向 C5 | 用户 | NS §18 |
| 12-09 | D11：forest 行改成精确的多商品流形式；D13：必需 op 改为精确规则 | 主会话（等价改写，不改变语义） | NS §19、§21 |
| 12-09 | D14 只做诊断；所有结论必须可核实、有证据 | 用户 | NS §22 |
| 12-09 | D15 的 first-slot share 规则（用户提出）检查失败；回滚，不再往静态 MILP 里补 CE 队列行；以后的方向是换外层搜索 | 用户 | NS §23.5 |
| 12-09 | 吸收式 MLA 叶子按 D1–D7 实施（只做 fa3_qv、表驱动选择实现、`--check`、重编 FA3）；不改 S1 | 用户 | PROPOSAL §7、C.10.3 |

---

## 2. 系统设计与各组件的工作原理（A）

### A.0 范围、版本与引用约定

- **对象**：worktree `AutoKernel/ir-c-search`，分支 `prototype/ir-c-search`，HEAD `c997961`。本节只描述当前代码（读码得出），不叙述实验结果；数字只在说明规模或规则来源时引用。
- **代码与文档冲突时以代码为准**，冲突列在 §A.13。
- **所有时间都是模型值**（h100x8 的库表和模型），只用于排序；只有 §A.10 的 H100 harness 产生实测时间。
- 引用一律相对于仓库根（即 worktree 根）。为了可读，使用下列缩写：

| 缩写 | 仓库相对路径 |
|---|---|
| `ir_c/` | `proto/ir_study/ir_c/` |
| `common/` | `proto/ir_study/common/` |
| `h100/` | `proto/ir_study/h100_anchor/` |
| `step3/` | `proto/ir_study/ir_c/results/search/step3/` |
| `tables/h100/` | `autokernel/data/tables/h100/` |
| NS §N | `proto/ir_study/ir_c/NOTES_search.md` §N |
| NC §N | `proto/ir_study/ir_c/NOTES.md` §N（IR C 本身） |
| CM §N | `proto/ir_study/common/COST_MODEL.md` §N |
| HN §N | `proto/ir_study/h100_anchor/NOTES.md` §N |
| PM §N | `proto/ir_study/h100_anchor/PROPOSAL_mla_leaf.md` §N |
| README §N | `proto/ir_study/README.md` §N |
| plan of record | `prancy-juggling-bentley.md`（仓库外的批准计划） |

- 代码行号是 HEAD `c997961` 上的行号。

---

### A.1 端到端流水线

#### A.1.1 总图

```mermaid
flowchart TD
  CASE["common/cases.case(name, size)<br/>trace HF 层 + e-graph 抽取<br/>(G' 备选、常驻参数、I/O 契约)"]
  SPACE["ir_c/space.py 生成空间<br/>skeletons / cores / family_options / param_options(1/N)"]
  LOWER["ir_c/lower.lower<br/>Program -> common.plan.Plan"]
  S1["common/cost.price = S1<br/>库表定价 + 静态 FIFO 事件调度"]
  FS["ir_c/factored.FSpace (d2_price.py)<br/>选项定价 / 支配剪枝 / pair 定价 -> pickle"]
  EXP["experts.programs + b_baseline.py<br/>专家程序, 融合, 最优 1/N 权重起点"]
  BUILD["d2_build.py<br/>FMILP 构建 + 专家映射为 MIP start"]
  SOLVE["d4_solve.py<br/>Gurobi 求解, 解池"]
  DEDUP["池去重: 选项赋值 -> 签名<br/>merge_starts 并入全部 start"]
  RERANK["S1 重排 (lower + price)"]
  T4["T4: translate 到 small + check<br/>或 not applicable"]
  PLANS["d6_plans.py<br/>m / n / o 的 plan JSON (不融合)"]
  H100["h100_anchor/execute.py<br/>8xH100 逐节点执行 + CUDA graph 计时"]
  CASE --> SPACE --> FS
  LOWER -. "mini plan" .-> FS
  S1 -. "定价" .-> FS
  FS --> BUILD
  EXP --> BUILD
  BUILD --> SOLVE --> DEDUP --> RERANK
  RERANK --> T4
  RERANK --> PLANS --> H100
```

#### A.1.2 各阶段的输入、输出与实现

| 阶段 | 输入 | 输出 | 代码 |
|---|---|---|---|
| case | case 名（C2 / C5）、尺寸 full / small | `Case`：traced 图、抽取图 `g`、ops（含 G′ 备选）、`alternatives`、默认 `choice`、params（含派生常驻参数）、I/O 契约 | `common/cases.py:85-110`（`case`），`:113-124`（`_layer`） |
| 程序空间 | `Case`、mesh | 每个 op 的 skeleton / 完整 digit 元组 / Family 选项；权重 1/N 起点 | `ir_c/space.py:68-87`（`skeletons`），`:222-242`（`cores`），`:245-253`（`family_options`），`:256-267`（`param_options`） |
| lowering | `Program` | `common.plan.Plan`（带整数 step 的 Compute / Move / Merge） | `ir_c/lower.py:338-340`（`lower`），`common/builders.py:193-396`（`Builder`） |
| S1 | 全尺寸 `Plan`、`(m, tab) = load("h100x8")` | `Report`：makespan、关键设备分解、每设备忙碌、峰值显存、move group 及其实现、时间线节点 | `common/cost.py:852-871`（`price`） |
| 因子化定价 | case、mesh、机器 | `FSpace`：每 op 的 `FOption`（支配剪枝后）、producer / need 类、每对 `(t, i, j)` 的 `Pair`；存为 pickle | `ir_c/factored.py:594-714`；驱动 `step3/d2_price.py:23-67` |
| 专家基线 | 专家程序 | 每个程序融合后、在所有 1/N 权重组合中 S1 最优者（`b_baseline.json`） | `ir_c/experts.py:49-66`，`step3/b_baseline.py` |
| MILP 构建 + start | pickle、`b_baseline.json` | `FMILP` 模型规模；每个专家映射成的 start（x、z、mat、f）及其固定解 T | `step3/d2_build.py:63-154` |
| 求解 | pickle、start JSON（或 `none`）、TimeLimit | Gurobi 解池、日志、callback 轨迹 | `step3/d4_solve.py:44-108` |
| 池 + start → S1 重排 | 解池、start | 按 S1 排序的行（签名哈希、标签、分解）、Spearman(MILP T, S1) | `step3/d4_solve.py:110-151`，`:225-240`（`merge_starts`） |
| T4 | S1 第一名的程序 | small 实例上的 `check` 报告，或 `applicable: false` | `step3/d4_solve.py:152-163` |
| 待计时 plan | 求解 JSON、`b_baseline.json`、锚点 d 的 JSON（或 `-`） | `m_<tag>_winner.json`、`n_<tag>_best_outside.json`、`o_<tag>_milp_optimum.json`（不融合）和 `d6_plans.json` | `step3/d6_plans.py:45-159` |
| H100 执行 | plan JSON（含 S1 节点） | 每个 plan 一行 jsonl：相对误差、CUDA graph 计时、统计 | `h100/execute.py:969-1095` |

C5 一次完整运行的具体命令链见 `step3/d16/scripts/chain_d16a.sh`、`chain_d16b.sh`：`b_baseline.py → d2_price.py (16 进程) → d16_impls.py → d2_build.py (固定 start 求解 120 s) → d15_gate.py build → d4_solve.py (TimeLimit 1800) → d6_plans.py (锚点 -) → d16_summary.py`。所有 Python 和 Gurobi 只在 pro6000 上跑（README §5 环境行）。

---

### A.2 Case 与图

#### A.2.1 trace 上游模型，不手写

- `_layer` 通过系统 registry trace 一层：`workload(dict(kind="torch", model=..., L=1, batch=..., mesh=[8], ends={}, config=...))`（`common/cases.py:118-119`），再用 `autokernel.search.problem.structure` 在 e-graph 上建抽取图（`:124`）。
- 模型：C2 用 `llama_prefill`（HF Llama-3-8B），C5 用 `deepseek_v3_prefill`（HF DeepSeek-V3 第 0 层，MLA 注意力 + dense MLP）（`:31-33`）。
- I/O 契约取 registry 的 layout：被切分的轴（prefill 的序列轴）在所有设备上按 rank 顺序块切，其他边界张量复制（`Case.io`，`:67-77`）。如果 registry 切了多根轴就报错（`:122-123`）。

#### A.2.2 抽取图、e-class 与 G′ 备选

- 抽取图里每个值是一个 e-class，每个 e-node 是写该 class 的一个 op；一个 class 有多个 producer 就是 **G′ 备选**（cases.py 模块 docstring）。
- `Case.alternatives`：class → 它的 producer op；`Case.choice`：只有一个 producer 时取它，否则取 extraction 声明的那个（`common/cases.py:97-102`）。
- `Plan.choice` 覆盖 `Case.choice`（`common/plan.py` docstring）。
- case 的切法只看图结构：残差流 R 由 `_residual` 找出（`:156-165`）；"above" 是 R 依赖的全部 op（含全部备选），C2 / C5 都是 "above"（`:31-33, :89-93`）。

#### A.2.3 派生常驻参数

- `g.extraction.residents`（class → 权重名）中，class 也可以取一个预计算的权重积作为"常驻参数"。例如 MLA 的 W_UQ·W_UK、W_UV·W_O（NC §11.0(c)、§11.2(c)）。
- `Case.params` 把常驻参数和模型权重一起列出（`common/cases.py:103`）。
- `Builder.place` 把选中的常驻参数作为它的 class 持有（`common/builders.py:216-221`）；`lower.place_params` 按名字放置模型权重和常驻参数（`ir_c/lower.py:216-233`）。
- 搜索里：
  - 常驻参数由 MILP 的 `mat[w]` 选择（`ir_c/milp.py:335-349`）；
  - 起始位置和模型权重一样只取 1/N 起点（`ir_c/space.py:256-267`）。
- 常驻 class 的数量：C2 有 1 个（producer `N_8c451512c3fac5b1`），C5 有 6 个（NS §21.2）。

#### A.2.4 尺寸

| | full | small（只用于 `check`：T4、单测） |
|---|---|---|
| Llama（C2） | 上游配置，`max_position_embeddings=32768`，batch 1 | hidden 256、32 head、8 KV head、intermediate 512、S = 256 |
| DeepSeek-V3 prefill（C5） | 上游配置，`max_position_embeddings=32768`，batch 1 | hidden 256、32 head、q_lora 128、kv_lora 64、rope 8、nope 16、v 16、intermediate 512、S = 256 |

来源：`common/cases.py:39-47`。small 的宽度选得让 e-graph 的 ε-Pareto 抽取结果与 full 相同，因此两种尺寸的备选相同（`:34-38` 注释，common/NOTES_check.md）。

#### A.2.5 C2 的内容

34 个 op，其中 8 个可选，26 个必需（`step3/d13/1_required/required.json`，NS §21.2）。

- 输入 RMSNorm：`elementwise0, 1, rowwise2, elementwise3–8`。
- Q / K / V 投影：`einsum9, 10, 11`（可选，因为有 packed QKV 备选）。
- Q 的 RoPE 链 `elementwise12–18`，K 的 RoPE 链 `elementwise19–25`。
- 因果 GQA 注意力 `attention26`。
- O 投影 `einsum27`。
- 残差加 `elementwise28`（case 输出）。
- 其余 5 个可选 op 是 `N_…` 备选，其中 `N_8c451512c3fac5b1` 是常驻 class 的 producer。

`attention26` 走 regional 库调用，dispatch 为 cuDNN（`autokernel/runtime/dispatch.py:329`，`ATTN_BACKEND = "cudnn"`，`:18`；HN "How the harness executes"）。

#### A.2.6 C5 的内容与吸收式四种形式

- **流程**（README §2）：输入 RMSNorm → q_a / kv_a 投影及其 RMSNorm、RoPE → q_b / kv_b 投影 → 注意力 → O 投影 → 残差加。
- **规模**：74 个 op，30 个可选，44 个必需（NS §21.2）。
  - 必需：三条 RMSNorm 链（`elementwise0–8, 10–18, 25–33`）、`einsum19`、`elementwise21`、两条 RoPE 链（`34–40, 41–47`）、`elementwise55`。
  - 可选：包括朴素注意力 `attention53`、四个 score-part 备选、6 个常驻 class 的 producer、`einsum54` 等（`step3/d13/1_required/required.json`）。
- **packed q_a ⊕ kv_a**：作为 G′ 备选存在，但 IR C 不能在它的 direct-sum 轴上切分（C1，NC §11.2(b)）。
- **五个注意力 op**：一个朴素（3 输入，regional）、四个吸收式（5 输入，score parts，非 regional）（PM §2.3 引 `h100_calib/attention/c5_attention_ops.log`）。

四种吸收式形式（PM §2.3；h 为 query head 轴的块 extent，取 1–128）：

| 形式 | op | score part 1 (q·k) | value | score part 2 | 每个可见对·head 的 FLOP | S1 叶子 |
|---|---|---|---|---|---|---|
| A 完全吸收 | `N_9d65473e956e3366` | q_lat [S, h, 512] · c_kv [S, 512]（无 head） | = c_kv（同一张量） | q_pe [h, S, 64] · k_pe [S, 64] | 2·(512+64+512) = 2176 | `fa3_qv`（`fa3_qv_fits` 为真；NS §24.1） |
| B latent score / 逐 head value | `N_1705ab9181c38fe6` | q_lat · c_kv | v [S, h, 128] | q_pe · k_pe | 1408 | 默认 `sdpa_math_parts` |
| C 逐 head score / latent value | `N_32bde52c5310b992` | q_nope [S, h, 128] · k_nope [S, h, 128] | c_kv | q_pe · k_pe | 1408 | 默认 `sdpa_math_parts` |
| D 拆开的朴素形式 | `N_ff0c413e3c8cba84` | q_nope · k_nope | v | q_pe · k_pe | 2·(128+64+128) = 640 | 默认 `sdpa_math_parts` |

- 这四种形式来自 e-graph 的一般规则：score 按 direct sum 拆项，再对"保留的 score lowering × value 子集"取组合（PM §2.1 引 `autokernel/mesh/saturate.py:574-596, 637-643`），不是针对 MLA 的特化。
- 朴素 `attention53` 的 D_qk = 192、D_v = 128，dispatch 为 cuDNN（HN §8.3）。

---

### A.3 IR C

#### A.3.1 语法（`ir_c/ir.py:33-59`）

| 构件 | 字段 | 含义 |
|---|---|---|
| `Digit` | `axis, n, role, shift=(), zigzag=False` | 把 op 的一根迭代轴切成 n 份。`role` 是一个 mesh 维（空间）、`"t0"` / `"t1"`（时间层）或 `"-"`（local）。`shift` 是时间 digit 所依据的空间 digit 下标。`zigzag` 只能放在轴上的第一个 digit |
| `Family` | `op, digits, merge, kernel, routes` | 一个 op 的符号任务族 T_o[β]。`merge` ∈ {consumer, chain}；`kernel` ∈ {own, carry, group:\<name\>}；`routes` 为 (输入 class, stream / hoist / relay)，未列出的输入默认 stream（`:50-51`） |
| `Program` | `families, params, choice, fences` | 每个计算 op 一个 Family。`params` 为每个权重的起始空间 digit；`choice` 覆盖 G′；`fences` 中的 op 的 family 在此前所有任务之后开始 |

不按 op 名或轴名特化：digit 只说"这个 op 的某根轴"，role 只说"某个 mesh 维或时间层"（NC §1.1）。

#### A.3.2 角色语义

**空间 digit（放置 π）**
- 设备 d 在某个 mesh 维上的坐标，按 digit 的列出顺序做混合进制分解，得到各空间 digit 的值（`spatial_values`，`ir_c/ir.py:127-135`）。
- 某个 mesh 维上没有 digit 时，该 family 在这个维上复制。复制品之间不交换 partial（`ir_c/lower.py:105-106`，`replica`）。

**时间 digit（τ 只是顺序，不是时刻）**
- slot 是所有时间 digit 的乘积空间，t0 在外层；设备在每个 slot 运行一个块。
- 不带 shift 的时间 digit 在 slot τ 取值 τ。
- 带 shift 的时间 digit 取值 (σ − τ) mod n，σ 是它所依据的空间 digit 的混合进制值（`values`，`:145-150`）。这就是 ring 的旋转，也就是 Mercury 的 Shift。
- 规则 C5 要求 shift 依据的 digit 必须是其他轴上的空间 digit，乘积等于 n（`:112-115`）。

**local digit `"-"`**
- 任务覆盖这个 digit 的所有取值。放在同一轴其他 digit 之前时，得到 strided / cyclic 块（`blocks`，`:153-170`）。
- C6 不允许 local digit 是轴上的最后一个 digit（`:103-104`）。

**块数学**（`:153-170`）
- 一根轴上开头连续的空间 digit 合成一个块下标（混合进制），按 block 或 zigzag 分布：zigzag 的第 i 块是 2n 份中的第 i 份和第 2n−1−i 份（`common/builders.py:170-175`）。
- 之后的每个 digit 把已有的每个区间再切成 n 段（`chunk_of`）。

**因果裁剪**
- 因果 op 的任务只计算 mask 保留的部分：key 区间裁到块内最后一个 query（`clip`，`ir_c/ir.py:173-180`）。
- 整块都被 mask 掉的任务不存在（`instantiate`，`:183-193`）。

#### A.3.3 merge、routes、kernels、fences、weight starts

- **partial 的来源**：收缩轴上的 digit 使输出成为 partial。
- **merge**（NC §1.2，`ir_c/lower.py:14-22`）：
  - `consumer`：只有一个贡献的值块就地折叠；否则每个被需要的 box 在第一个需要它的设备上折叠一次，其他需要的设备再取值。
  - `chain`：每个设备边算边折叠自己的贡献，最后一个贡献之后把折叠好的 partial 传给下一个贡献设备（按最后贡献的时间排序，平局按 rank），最后一个设备持有值。
- **routes**（`ir_c/lower.py:7-13`）：
  - `stream`：每个 slot 的需要在一个集合 step 内从创建者取来。
  - `hoist`：第一个 slot 之前一次取完所有 slot 的块需要。
  - `relay`：所跟随的 shifted 时间 digit 在第 0 步时直接取；之后每步由上一步用过这块的设备转发给后继（`successor`，`ir_c/ir.py:196-208`）。规则 C7 要求恰好有一个 shifted 时间 digit 覆盖该输入的轴，且它的 shift digit 不在这些轴上（`relay_digit`，`:77-85`）。
- **kernels**：
  - `own`：一个任务一次 launch。
  - `carry`：每个设备一次 launch，覆盖所有 slot。
  - `group:<name>`：同组 family 在同一 (设备, slot) 上共享一次 launch（`ir_c/lower.py:108-114`）。
- **搜索中 kernel 的实际取值**：
  - 只用 `own`；融合由 MILP 的 f 决定，再组装成 `group:`（`ir_c/milp.py:662-676`）。
  - `carry` 在 IR 和生成器里存在（`ir_c/space.py:249`），但被排除：S1 遇到同一 op 的多个块在同一 kernel 时直接报错（`common/cost.py:602-605`）；price.py / factored.py 只构造 own（`ir_c/price.py:4`，`ir_c/factored.py:322`）。
- **fences**：lowering 在该 family 之前调用 `Builder.barrier()`（`ir_c/lower.py:149-150`；`common/builders.py:244-246`）。搜索组装的 Program 不设 fences（`ir_c/milp.py:585-595`）。
- **weight starts**：`Program.params` 给出权重的空间 digit；没有列出的权重放在读者直接取的位置（`ir_c/lower.py:216-233`）。搜索里只提供 1/N 起点（A.3.5）。

#### A.3.4 规则 C0–C9

违反任何一条都抛出 `Illegal("<rule> …")`。

| 规则 | 要求 | 代码 |
|---|---|---|
| C0 | 程序恰好为 G′ 计算的每个 op 给一个 family | `ir_c/lower.py:69-70` |
| C1 | digit 只能落在非 inner 的迭代轴上，n ≥ 2，role 合法 | `ir_c/ir.py:92-97` |
| C2 | 每根轴上 digit 的乘积（zigzag 时 ×2）整除轴长；zigzag 只能在因果轴的第一个 digit | `:98-102` |
| C3 | 一个 mesh 维上 digit 的乘积等于该维大小 | `:105-108` |
| C4 | 时间层依次为 t0、t1，每层最多一个 digit | `:109-111` |
| C5 | shift 依据其他轴上的空间 digit，乘积等于时间 digit 的 n | `:112-115` |
| C6 | local digit 不能是轴上最后一个 digit | `:103-104` |
| C7 | merge / kernel / route 取值合法；carry 需要时间 digit；relay 需要恰好一个合适的 shifted 时间 digit | `:116-124`，`:77-85` |
| C8 | （lowering）relay 的后继需要的正好是转发来的块 | `ir_c/lower.py:245-246` |
| C9 | （lowering，融合组）组之间不能互读对方的输出；组内 slot 数相同；组内成员在本 slot 运行时，其输入已经存在（D9 新增） | `ir_c/lower.py:137-138`，`:159-160`，`:203-214` |

C9 的最后一条是 D9 加的：先前 `earliest` 在输入不存在时比较了 None 和 int，现在改为抛 `Illegal`，`d4_solve.py` 把它当作"不能 lower"跳过（NS §17.5）。

#### A.3.5 `space.py` 生成的有界空间

- **界**（`ir_c/space.py:27-29`）：`SPLITS = (2, 4)`，`LOCALS = (2, 4, 8)`，`MAX_TIME = 2`。
- **每个 mesh 维的 digit 列表**（`dim_options`，`:49-55`）：无、一个等于维大小的 digit、或两根不同轴上乘积等于维大小的 digit 对（因子取自 SPLITS）。
- **时间 digit**（`time_options`，`:58-65`）：
  - 不带 shift 的，extent 取自 SPLITS；
  - 带 shift 的，依据空间 digit 的任一非空子集，extent 是它们的乘积，所在轴不能是子集中 digit 的轴。
- **`skeletons`**（`:68-87`）：空间 digit 加至多 MAX_TIME 个时间 digit，按每轴的 2-adic 上限检查整除（`cap`，`:44-46`）。
- **`cores`**（`:222-242`）：skeleton × 每根轴的（local extent ∈ {无} ∪ LOCALS，因果轴上是否 zigzag），每个都过 `check_family`。
- **`family_options`**（`:245-253`）：
  - merge：有活的 partial 输出时取 consumer / chain，否则只有 consumer；
  - kernel：有时间 digit 时取 own / carry；
  - routes：每个输入按 `route_options`（`:100-106`）取值，即 stream、有时间 digit 时 hoist、满足 relay 条件时 relay。
- **`param_options`**（`:256-267`）：只有 1/N 起点。每个 mesh 维在权重的一根非 inner 轴上放一个等于维大小的 digit，并检查整除；不提供复制，也不提供"读者在哪就放哪"（NS §12.2）。

规模（flat 8，full，新 e-graph）：

| 量 | C2 | C5 | 来源 |
|---|---|---|---|
| ops（count.py 意义下的可选数） | 34（8） | 74（25） | NC §11.4 |
| log10 #families / #signatures | 163.6 / 52.4 | 348.4 / 99.0 | NC §11.4 |
| Σ skeletons | 30,754 | 51,899 | NC §11.4；`step3/d16/1_price/price.json` |
| digit 元组（cores） | 1,469,162 | — | NS §9.5 |
| families（kernel own） | 17,910,643 | — | NS §9.5 |
| skeleton 级选项（skeleton × merge × routes），支配前 | 257,750 | 933,867 | `step3/d10/2_price/price.json`；`step3/d16/1_price/price.json` |
| 支配后 | 62,830 | 199,043 | 同上 |
| pairs | 113,099 | 348,327 | 同上 |

count.py 的"可选 op"定义（`ir_c/count.py:109-110`：不在默认 G′ 内，或输出 class 有多个备选）与搜索用的 `price.optional_ops` 不同。按后者，C5 有 30 个可选 op（NS §21.2）。

#### A.3.6 评测程序

- `ir_c/programs.py` 用 `common.catalog` 的图角色函数（不看 op 名）写出以下程序：
  - catalog 专家族：ulysses、ring、agkv、passq、tpsp、asynctp、domino、USP 等；
  - Mercury 混合（`mercury_digits`，`:98-113`）；
  - catalog 之外的组合：`heads_x_agkv`、`tp_x_sp`、`head_chunked_ulysses`、`cm_asynctp`、`ring_merged_qkv`、`column_split`、`split_kv`（`:201-323`）。
- `experts.programs` 枚举它们和 catalog 生成器取的 knob 值：zigzag，asynctp / domino 的 chunks 2 / 4；吸收式还加上 precomputed 起点的两种放置（`ir_c/experts.py:42-66`）。
- 这些程序不进入生成器（`ir_c/programs.py:1-4`），只用作基线和 MIP start。

---

### A.4 Lowering（`ir_c/lower.py` + `common/builders.Builder`）

#### A.4.1 Builder 的原语

- **数据记账**：`Builder` 记录每个 (设备, class) 持有的 piece：box、可读 step、coverage、是否本地创建、已折叠部分（`common/builders.py:184-221`）。
- **`present(dev, t, need)`**：数值 piece 覆盖 need 的最早 step（`:249-256`）。
- **`fetch(t, need)`**（`:263-280`）：
  - 缺的设备在一个集合 step 内补齐：数值能覆盖时走 `gather`（直接从创建者搬，`:289-312`），否则走 `reduce`（把 partial 搬到需要者，在下一 step 做一次 Merge，`:314-340`）。
  - 集合 step = max(floor, 这些流上一次 move + 1, 源数据就绪 step)。
  - 若该 class 是一个没人放置过的常驻参数，就放在读者处（`:269-272`）。
- **`compute`**（`:375-396`）：step = `at`，或 max(输入就绪 step, 同一 op 在该设备上一块的 step + 1)。
- **`move`**（`:343-351`）和 **`merge`**（`:359-373`）：显式的转发、partial 传递、折叠。
- **`barrier`**（`:244-246`）：之后发出的任务都在已发出任务之后开始。

#### A.4.2 `_Lowering.run` 的流程（`ir_c/lower.py:62-123`）

1. 检查 C0 / C1–C7；`instantiate` 每个 family（每个 slot、每个设备的名义块和裁剪后的区域）（`:63-74`）。
2. `place_params`：在 Builder 构造时放置 case 输入，然后放置权重和常驻参数（`:216-233`）。
3. `units()` 按拓扑顺序排出发射单元：单个 op，或一个融合组的全部成员（`:125-141`）。
4. 每个单元：
   - 如在 fences 中，先 barrier；
   - 发出 hoist 输入的 fetch；
   - 逐 slot：stream 和 relay 起点 fetch → 计算 → relay 转发 → partial 输出的 merge；
   - 结束后 `sweep()` 安排 consumer 折叠（`:143-178`）。
5. 把每个 case 输出取到契约 box（`:121-122`）。

#### A.4.3 任务如何得到 step

- **非融合 op**：`Builder.compute(fetch=False, at=None)`，即数据流上最早的 step：max(输入就绪, 同一 op 前一块 + 1, barrier floor)（`ir_c/lower.py:168-170`，`common/builders.py:375-391`）。step 不写进 IR（NC §1.2）。跨 family 的重叠和流水都由块级依赖推出。
- **fences**：`barrier()` 把 floor 抬到此前最大 step + 1。

#### A.4.4 fetch / gather / reduce 按 route

| route | 取什么 | 代码 |
|---|---|---|
| stream | 每个 slot：各设备裁剪后区域投影到输入的 box，一次 `fetch` | `ir_c/lower.py:184-185` |
| hoist | 第一个 slot 之前：每个设备所有 slot 的名义块投影的 hull | `:153-157` |
| relay | 所跟随的时间 digit 为 0 的那些 slot 直接 fetch 名义块；其他 slot 由 `forward` 发 Move：从持有者到 `successor`，step = max(持有 step, 本设备该 slot 任务的 step) | `:186-187`，`:235-247` |

`direct` / `need` 汇总一个设备对某个 class 的所有直接需要，包括输出契约（`:85-103`）。

#### A.4.5 merge

- **consumer**（`ir_c/lower.py:269-284`）：
  - 一个 (值块, 复制组) 只有一个贡献时，同 step 就地 `merge`（`same_step=True`）。
  - 否则，对每个与该 partial 值块相交的需要 box，在第一个需要它的设备上设一个折叠点；不在本地时，在 step+1 发一个带 coverage 的 Move。
  - `sweep()`（`:286-300`）在 family 结束后逐个折叠点安排 Merge：从该点可见 ≥ 2 个 piece 或一个 mask 完整 piece 的 step 起，且不早于该设备最后一次发出该张量 partial 的 step。理由是 check 按 step 执行折叠，不按发出顺序（NC §1.3，§8.3 第 4 条）。
- **chain**（`:302-323`）：
  - 设备在自己贡献到来时折叠；最后一个贡献（以及前驱的 partial 到达）之后，把折叠结果 Move 给下一设备。
  - 一个 partial 只传一次：Move 是复制，传出后不能再折叠（NC §1.3）。

#### A.4.6 融合组与 C9

`emit(ops)` 对一个融合组逐 slot 交错执行（`ir_c/lower.py:143-178`）：
1. 先发出组内所有成员的外部 fetch。
2. 计算 `inputs_ready`：每个设备上本 slot 所有外部输入都存在的 step（`:193-201`）。
3. 每个成员任务放在 max(floor, `earliest`)（`:164-170`）。`earliest` 在输入不存在时抛 `Illegal C9`（`:203-214`）。
4. kernel id：同一 (组名, 设备, slot) 共享一个（`:108-114`）。

这样做的原因：S1 按 kernel 的第一个任务的 step 排序；如果把 kernel 放在生产者的 step，它会等排在后面的工作，形成环（NS §10.1 第 1 条）。

---

### A.5 S1：全尺寸 plan 定价器（`common/cost.py`）

#### A.5.1 结构

`price(case, plan, m, tab, blocks=None, realized=None)`（`common/cost.py:852-871`）构造 `_Run`（`:569-584`）。`_Run` 依次执行：

| 步骤 | 做什么 | 代码 |
|---|---|---|
| `kernels()` | 同一设备、同一 kernel id 的 Compute / Merge 合成一个节点（资源 `("compute", d)`，order = (最小 step, 首个任务位置)） | `:595-608` |
| `transfers()` | 把 Move 分组、归类、定价；为每个 move 建一个 CE 节点，或为一个 NCCL 组建一个节点 | `:610-644` |
| `replay()` | 按 plan 的 step 语义回放，得到每个任务读的 piece 及依赖节点 | `:648-733` |
| `durations()` | 给每个节点定时长 | `:735-747` |
| `schedule()` | 每个资源上的静态 FIFO 列表调度 | `:820-849` |
| `report()` | makespan、关键设备分解、峰值显存、权重字节 | `:759-801` |

资源：每台设备三种。
- `("compute", d)`：计算、合并、NCCL。
- `("copy", d)`：拷进 d 的 CE 拷贝。
- `("copy_src", s)`：从 s 拉出的 CE 拷贝，并发的接收者共享这一队列。

依据见模块 docstring（`:66-76`）和 `price/steps.py:81` 的 `occupies_sm`。

#### A.5.2 计算定价（`Blocks`，`common/cost.py:119-274`）

**入口 `Blocks.compute(op, region)`**（`:133-143`）
- 按 (op, 各轴 extent[, 因果时 query / key 区间]) 做 memo。
- 非因果 op → `_leaf`；因果 attention → `_causal`。

**`_tiling`**（`:145-176`）
- 复制一份图，把每根受限轴切到块的 extent（`tools/check_ops.sliced_graph`）。
- 一根图轴在 op 里被读成几种不同 extent 的 op 轴时（注意力的 key 存在 query 轴上），这根轴保持完整，相应的 op 轴改用各自的 mesh 维去切，让 IR-0 的 layout 带上 rename。

**`leaf_impl`**（`:181-195`）
- 在 `runtime/dispatch.capable_impls` 给出的实现中取最便宜的：
  - dispatch 默认实现用 `price/leaf.op_time` 定价（精确的实测行，否则 max(`op_model`, launch floor)，`autokernel/price/leaf.py:307-314`）；
  - 其他实现只按它们自己的实测行定价（`measured_time`，`leaf.py:291-304`）。
- 平局或没有更便宜的行时返回 `None`，即 dispatch 默认。

**非因果 op**：`op_time` 在切片图上取值（`leaf.py:259-288`）。
- GEMM：
  - bf16 且形状正好是 A[M,K]·B[N,K]ᵀ 时，在 `NK_transpose` 网格上做对数线性插值（`leaf.py:429-441`，`leaf_tables.py:66-104`）；
  - 否则 min(M, N) < 16 时按带宽算；
  - 再否则查 legacy 表：同 (N, K) 时在 M 上做 log-log 插值；(N, K) 不在表里时取 log(N·K) 最近的行按 N·K 比例缩放，下界为字节 / HBM + launch（`leaf_tables.py:106-129`）。
- 带宽型算子：`stream_time(op_bytes) + launch`；`fn = "expr"` 按表达式节点逐个计算（`leaf.py:527-536`）。

**因果注意力 `_causal`**（`:197-226`）
- 用 `_attention_interval_pieces` 把块的可见区域切成对角块和满块（`autokernel/runtime/dispatch.py:125-157`；flash 时用 prefix 形式）。
- 三种情形：
  1. **非 regional 形式**（`_regional` 为假：不是 3 输入、不是 bf16 / fp16、dispatch 不是 cuDNN / flash，或有 position mask；`:352-357`）。score-part 形式属于这一类。
     价格 = `_leaf(op, ext, (qa, ka))` × (块的可见对数 / 整段可见对数) + piece 数 × launch（`:210-213`）。`_leaf` 让两条序列轴保持完整，所以每个 head extent 只需要一行整段（32768 × 32768）的因果行（PM §2.4）。
  2. **整块且写值**（不切任何序列轴）：Σ 每个 piece 的库调用 + 每个活输出的 `_put` 拷贝（`:220-225`）。对应 `runtime/lib._attention_batched`。
  3. **其他块**（切了序列轴，或写 partial）：`_regional_time`（`:325-349`）+ 写值时的输出拷贝。对应 `runtime/lib._attention_region`。
- 每次库调用 `_call`（`:228-235`）：先用 `piece_key` 查 `leaf_measured.jsonl` 中的实测行；没有就用屋顶线 `_piece_compute`，并计数 `Blocks.fallback`。
- `piece_key`（`:307-322`）：对角 piece 记为 rows 行的因果方阵叶子，满 piece 记为 rows × keys 的非因果叶子；head 和 head dim 取块的 extent。

公式：
- 屋顶线 `_piece_compute`（`:282-304`，抄自 `price/serial.py:69-81, :92-97`）：
  ```
  pairs    = rows·(2·keys − rows + 1)/2   (对角)   |  rows·keys   (满块)
  compute  = 2·(score + value)·instances·pairs / (tc · eff · attn_waves(rows, instances, 132))
  resident = (rows·(q_bytes + out_bytes) + keys·kv_bytes) / hbm
  piece    = max(compute, resident) + launch
  ```
  - eff：对角 piece 取 1；满 piece 在 flash 路径取 1，cuDNN 路径取 `noncausal_attention_eff`（由表中非因果行按 FLOP 加权得到，`leaf.py:205-239`）。
  - `attn_waves`：每个 CTA 处理 128 行 × 1 个 head，按 132 个 SM 分 wave（`leaf.py:19-23`）。
- `_regional_time`（`:325-349`）：
  - 清 region：cuDNN 为 `stream_time(R·(work + 4·inst)) + 3·launch`；flash 只在 piece 没覆盖全部行时为 `stream_time(R·work) + 2·launch`。
  - 每个 piece：库调用 + LSE merge。flash 或单个非因果 piece 时为 `stream_time(rows·(out + work)) + 2·launch`，否则为 `stream_time(rows·(out + 2·work)) + launch`。
  - 其中 `work = inst·(4·value + 4)`，`out = inst·(value·esize + 4)`。

#### A.5.3 合并（`_Run.merge`，`:719-733`；`Blocks.fold`，`:257-274`）

- 参与折叠的 piece：该设备上覆盖该 box 的未折叠 partial。
  - 取一个本地创建的 piece 作累加器（没有就取第一个），其余每个 piece 计一次 fold。
  - NCCL reduce-scatter / all-reduce 送达的 piece（`reduced`）不计 fold，因为集合通信已经加过（`:731-733`）。
- 每个 piece 的 fold 价格：

| partial 类型 | 价格 |
|---|---|
| sum partial | `stream_time(b + 8·b/esize) + launch`（读 piece，读写 fp32 累加器；`serial.py:348-351`） |
| online-softmax，收到的 piece | `stream_time(2·state) + launch` |
| online-softmax，本地 step 结果，regional 因果 | `stream_time(3·4·Σn_acc) + launch` |
| online-softmax，本地 step 结果，其他 | `stream_time(Σ(5·state + out)) + 3·launch` |

- state 字节（`Blocks.state`，`:246-255`）：sum partial 按输出 dtype；online-softmax 为 4·(n + 2n/inner)，即 fp32 的值加每行的 max 和 sum。
- 携带 partial 的 Move 也按这个字节数计。

#### A.5.4 Move 的分组、归类与 CE 定价

**分组**（`:610-626`，`_components` `:804-817`）
- 同一 (tensor, step, 值或 partial) 的 Move，按 src → dst 图的连通分量分组。
- 组的规模 n = 组内涉及的设备数。

**归类**（`_group`，`:470-519`）：只用块代数，不看名字。NCCL 选项如下。

| 种类 | 条件 | NCCL 价格 |
|---|---|---|
| rotation | 每个成员恰好发一个、收一个 | `piece_time(m, "nccl", 最大 pair 字节, n)` |
| all-to-all | n(n−1) 个有序对都传同样的 B 字节 | `mover_time(all_to_all, B·n, n) + stream_time(2·B·n) + launch` |
| all-reduce | sum partial，完全图，每个接收者收到同一个 box | `mover_time(all_reduce, size(box), n)` |
| reduce-scatter | sum partial，完全图，各接收者的 box 两两不交 | `mover_time(reduce_scatter, Σ size, n)` + 重排（按 rank 连续时为 0） |
| all-gather | ≥ 2 个源，每源一个 box，两两不交且等大 | `mover_time(all_gather, n·size, n)` + 重排（按 rank 连续时为 0） |
| p2p | 以上都不满足 | 只有 CE |

- `mover_time` 在 n < 8 时用子组表（`autokernel/data/subgroups/h100x8.jsonl`；CM §4.2 引 `transfer.py:68-82`）。
- 归类的优先顺序见 `:514-517`。

**CE 定价**（"ce" 选项）
- 每个 move 的 CE 秒数 = `ce_time(ce_copies(...))`（`:619`）：
  - `ce_copies`（`:385-416`）在张量的稠密存储布局中切出 2-D 拷贝：最内层连续段为行宽，嵌套的外层维合并，最长的维作为行数，其余维每个下标一次拷贝。这和 harness 的 `ce_blocks` 一致。
  - `ce_time`（`:419-438`）：单行时在 `peer_ce_2d` 的连续序列上做 log-log 插值；多行时先在实测的行宽类之间按 log(行宽) 插值（行宽截到 [256 B, 1 MiB]），再在字节上做 log-log 插值；host 没有表时退回 `peer_ce.time(b, bidir=True)`。
- partial 的 move 按一次连续拷贝、state 字节计（`:624-625`）。
- `options["ce"]` = 各接收者 CE 秒数之和的最大值（`:518`）。

#### A.5.5 实现方式：CE 优先，归约 class 按 makespan 翻到 NCCL

- `_group` 把每个组都建在 `"ce"` 上（`:519`）。
- `price`（`:860-871`）：
  1. 先全走 CE 回放一遍。
  2. `reducing_units`（`:874-883`）按张量 class 收集带 `nccl:reduce-scatter` / `nccl:all-reduce` 选项的组；一个组至多有其中一个。
  3. 逐 class 试着翻到 NCCL，整份 plan 回放后 makespan 下降才保留；重复直到没有改进。
- 非归约组（all-gather、all-to-all、rotation、p2p）永远走 CE，它们的 NCCL 选项只保留在 `Group.options` 里供报告和 `realized=` 使用（NS §13.1）。
- 翻转单位是 class 而不是组：MILP 对一个 class 送往同一读者的 moves 只有一个实现变量 `yr`，这样 S1 的实现集合才包含在 MILP 的集合里（NS §13.1）。
- 这条规则的依据：H100 上 NCCL 在计算流上运行，实测比它替代的 CE 慢（HN §8.10）。
- `realized=`：按给定实现给被点名的组定价，其余走 CE，不搜索（`:858-859`）。用于复现已执行的 plan（NS §13.3）。

#### A.5.6 kernel 与融合节省

- **合法性**：一个多任务 kernel 只能包含无收缩算子的 Compute，且来自不同的 op；否则报 ValueError（"carried state is off"，`:600-605`）。
- **时长**：Σ 成员价格 − saved（`:741-744`），其中
  ```
  saved = (k − 1)·launch + fused_bytes / hbm.peak
  fused_bytes = Σ 成员读的、由本 kernel 写出的 piece 字节
              + Σ 成员写的、所有读者都在本 kernel 内且不是 case 输出的 piece 字节
  ```
  `fused` 见 `:749-757`，对应 IR-0 的 `search/fusion.py:162-220`。

#### A.5.7 回放与依赖（`replay`，`:648-733`）

- plan 的 step 语义：
  - Move 读上一 step 结束时的数据，在本 step 结束时送达（同一 step 的到达在该 step 的计算之后入库，`:659-667`）；
  - 同一设备同一 step 的 Compute / Merge 按列表顺序执行。
- 每个任务依赖于"它读的 piece 的创建节点"（`read`，`:676-685`）。
- 常驻参数的输入 piece 以它的 class 持有（`:650-654`）。
- piece 记录 `born` / `last`，用于峰值显存记账。

#### A.5.8 调度：每个资源一条静态 FIFO（`schedule`，`:820-849`）

- 每个资源的队列按 `Node.order` 排序，队内前一个节点是后一个的前驱。
- 节点的开始时间 = 所有前驱（依赖 + 队列前驱）结束时间的最大值；`after` 记下最后结束的那个前驱。
- NCCL 节点占所有成员的计算流，因此等所有成员都空出来才开始。
- 出现环（kernel 等它后面的工作）时报错。
- `Node.order`：
  - 计算 / 合并 / NCCL 节点为 (step, 首个任务位置)；
  - CE 节点为 (step, 组首个任务, (src − dst) mod W, 任务位置)（`:640-641`），即接收者 r 依次从 r+1、r+2、… 拉取，与 harness 的发出顺序一致（HN §8.5）。

#### A.5.9 报告与等待归因（`report`，`:759-801`）

- makespan = 各设备最后一个节点结束时间的最大值；关键设备是结束最晚的那台，平局取编号最小者（`:768-769`）。
- 分解（只对关键设备）：
  - compute / merge / nccl：关键设备计算流上各类节点时长之和；
  - idle = makespan − 三者之和；
  - ce = 关键设备 copy 引擎的忙碌（与计算重叠）；
  - fused = 节省之和；kernels = 计算流上的节点数；launch = kernels × launch。
- **blame walk**（`:774-786`）：关键设备计算流上的每段空闲，沿着 `Node.after` 链往回走。链上 CE / NCCL 节点运行的时间计入 `wait_comm`，其他设备的 launch 计入 `wait_devices`；最后一个 launch 之后到 makespan 的空闲也同样处理。两项之和恰好等于 idle（NS §1，"idle split" 行）。
- 记账：
  - 每设备峰值 = 各 step 上存活 piece 字节之和的最大值；
  - 权重字节 = `Plan.inputs` 中参数 piece 的字节（`:789-800`）。
  - MILP 不建内存约束，这里只报告（plan of record "分支、位置、约束"）。

---

### A.6 库表与 fa3_qv 叶子

#### A.6.1 表的清单（`tables/h100/`，HEAD 时的行数为读码计数）

| 文件 | 行 | 内容 | 实测 / 模型 |
|---|---|---|---|
| `leaf_measured.jsonl` | 57,448 | `{"probe": "leaf", "key", "us", …}`。57,405 行是 cuDNN regional 注意力 piece 调用（对角 195、满块 57,210；source `calib_micro.py attention`，覆盖 C2 / C5 在三种 mesh 上 IR C 空间的全部精确调用，HN §8.12，commit 317c844）；32 行 `impl:sdpa_math_parts`（C5 四个 score-part 备选，每个 op 8 个 head extent，整段因果；HN §8.12）；8 行 `impl:fa3_qv`（形式 A，h = 1…128，s = s_k = 32768 因果；commit 668f792）；另有 3 行早期行（1 elementwise view、2 scatter index_copy） | 全部是实测的库调用 |
| `leaf_tables.jsonl` | 833 | 576 行 `NK_transpose` GEMM 网格（rotation 288 + warm 288；M ∈ {1…32}，N 8 个值，K 6 个值）；235 行 legacy GEMM（70 行早期 + 165 行 `calib_micro.py gemm` 补的 (N, K) ∈ {512…4096}²，不含 (4096, 4096)，M 16–32768；HN §8.4）；20 行 rmsnorm（H ∈ {4096, 8192}）；1 行 device、1 行 done | cuBLAS 实测；网格点之间是插值 |
| `peer_ce_2d.jsonl` | 125 行 + 表头 | 行宽 {连续, 256 B … 1 MiB} × 字节 {4 KiB … 64 MiB}。每个是 `cuMemcpy2DAsync`（连续时为 `copy_`），8 个 rank 各从 7 个对端错开拉取，减去 barrier，/7，取最慢 rank，5 次 trial × 5 次 replay 的中位数（表头；HN §8.5） | 实测 |
| `copy.jsonl` | 72 | torch `copy_`，contiguous / permuted 各 36 行，4 KiB … 1 GiB；`stream_bw` 在 contiguous 上做 log-log 插值并扣掉自身 graph 节点开销（`autokernel/price/leaf_tables.py:135-161`） | 实测带宽；用于所有 `stream_time` 项 |
| `autokernel/data/machines/h100x8.json` | — | `gpu.launch.graph = 8.2704e-7 s`、`sms = 132`、`compute.tc = 9.209e14`、`memories.hbm.peak = 3.067e12`；`movers.nccl_{all_reduce, all_gather, reduce_scatter, all_to_all}` 各 20 点实测表；`peer_ce` 曲线（兜底） | 实测表 + 曲线 |
| `autokernel/data/subgroups/h100x8.jsonl` | 380 | n < 8 子组的 NCCL 实测（2-D mesh；本搜索只用 flat 8） | 实测 |

#### A.6.2 键的组成

- **`leaf_key`**（`autokernel/price/leaf.py:97-177`）：
  - 基本形式为 `kind|fn|causal|` 加每个输入的 `局部形状:dtype:轴名（rename 后）`；
  - 注意力 variant 加 `form:<score_parts>:<cap>:<norm>`；
  - 因果切 query 轴时加 `q:<dist>`，regions 几何时加 `regions:…`；
  - 实现属于 `TAGGED` 时加 `impl:<name>`（`dispatch.py:16`：`flashinfer_mla, fa3_softcap, fa3_qv, torch_chunked, sdpa_math_parts, aten_flash_prefix[_paged]`），默认实现保持旧键。
  - 键里没有 op 名，所以测量可以跨图和跨层复用（docstring）。
- **`piece_key`**（`common/cost.py:307-322`）：在 `leaf_key` 的基础上，把 causal 字段换成"是否对角"，再把输入形状中的 query / key 轴换成 piece 的 rows / keys。
- **legacy GEMM**：按 (N, K) 索引，在 M 上插值；**网格 GEMM**：按 (b_layout, residency, dtype) 分组（`leaf_tables.py:12-43`）。
- **`launch_floor`**：`leaf_measured` 中 point `index_copy` 行的最小值（`leaf.py:242-253`）。当前两行为 2.396 µs 和 2.387 µs，所以 floor 是 2.387 µs。

#### A.6.3 S1 每一项是实测还是模型

| S1 项 | 来源 |
|---|---|
| regional 注意力的每个 piece 调用 | `leaf_measured` 精确行；缺行时为屋顶线（计入 `fallback`） |
| score-part 注意力（C5 A–D） | 整段叶子：精确实测行（`sdpa_math_parts` 32 行；形式 A 的 `fa3_qv` 8 行），否则 `op_model` 屋顶线；再按可见对比例缩放（模型） |
| 注意力周边 kernel（清零、LSE merge、输出拷贝） | `stream_time` 模型（基于 `copy.jsonl` 的实测带宽） |
| GEMM | cuBLAS 表的插值或缩放（`leaf_tables.jsonl`） |
| elementwise / rowwise、fold | `stream_time` 模型 |
| CE move | `peer_ce_2d` 插值；没有表时用 `peer_ce` 曲线 |
| NCCL | `mover_time` 实测表插值 |
| launch | `gpu.launch.graph` |

所有计时都是库调用的单独 microbenchmark；不计时我们自己的 kernel 或 plan，也不拟合（cost.py docstring `:1-4`；CLAUDE.md 硬约束 4）。

#### A.6.4 屋顶线兜底计数 `Blocks.fallback`

- `Counter`，键为 (op, head extents, rows, keys, diagonal)（`common/cost.py:131, 234`）。
- `d2_price.py`、`d2_build.py`、`d4_solve.py`、`d6_plans.py`、`b_baseline.py` 在任何定价用到兜底时都以 exit 1 结束（例如 `step3/d2_price.py:65-67`，`d4_solve.py:193-195`）。
- 多进程定价时，worker 的兜底计数会汇回父进程（`ir_c/factored.py:573-591`）。

#### A.6.5 fa3_qv 叶子

- **`fa3_qv_fits(g, op)`**（`autokernel/runtime/dispatch.py:276-294`）全部成立时为真：
  - library op 是 attention，没有 position mask；
  - `attention_form` 有 score parts，无 softcap，norm 为 softmax；
  - 所有输入都是 bf16；
  - `mla_dims` 非空（`:253-266`：分类结果 `shared_value` 为真，恰好两个 score part，两部分的 query / key 角色一致，且第一部分的 key 就是 value）；
  - 机器的 libs 含 `fa3`（`h100x8.json` 的 `libs` 列表含 `"fa3"`）；
  - kpe ≤ 64，256 ≤ ckv ≤ 512，二者都是 8 的倍数。
- **`capable_impls`**（`:369-379`）：fits 时返回 (dispatch 默认, `"fa3_qv"`)；对 score-part 形式，dispatch 默认是 `sdpa_math_parts`（`:317-322`，因为 causal 不能走 `flashinfer_mla`）。
- **S1 选择**：`Blocks.leaf_impl` 取较便宜者（A.5.2）。C5 中只有形式 A（`N_9d65473e956e3366`）满足条件，它的 19,982 个选项全部取了 `fa3_qv`（NS §24.1，`step3/d16/1_price/impls.log`）。
- **运行时**：`attention_fwd4` 在 impl == `"fa3_qv"` 时调用 `_fa3_qv`（`autokernel/runtime/lib.py:1113-1116`）。
  - `_fa3_qv`（`:1004-1025`）把第二个 score part 当作 FA3 的 (q, k)，第一个 part 的 query 当作 `qv`，value 为 v。
  - FA3 的因果 mask 是右下对齐，所以给定 `q_ranges` 时每段 query 单独调用一次，key 取到该段最后一个位置。
  - `_attention_region` 对 `cudnn` / `fa3_qv` 不展开 GQA（`:1415`）。
- **harness 侧**：`Executor.impl` 对非 regional 块用 `Blocks.leaf_impl` 的选择（`h100/execute.py:639-651`）。但 harness 只运行 C2（`:990`），所以 fa3_qv 没有在 plan 级执行过；它的数值检查走 `calib_micro.py leaf --check`（A.10.6）。

---

### A.7 因子化空间与定价（`ir_c/factored.py`、`ir_c/price.py`）

模块 docstring 第一句：这是精确编码（`price.py` / `milp.py`）的近似，**不保证 MILP ≤ S1**（`ir_c/factored.py:1-2`）。采用它的原因：精确编码在 C2 flat 8 的 skeleton 子空间上就有 141,251,440 个 (producer 类, need 类) pair，定价约需 57 CPU 天（NS §9.1、§9.5）。

#### A.7.1 选项（x）：`FOption`（`ir_c/factored.py:81-106`）

- **一个选项**：一个 skeleton（空间 + 时间 digit）× 一个 merge 规则 × 每个输入一个 route，kernel 为 own（`Builder.options`，`:286-340`）。
- **定价内容**：
  - `time`：每设备、每 slot 的 `Blocks.compute`（被 mask 掉的任务为 0）；
  - `reads` / `writes`：每设备的字节；`tasks`：每设备的任务数；`fusable`：是否无收缩。
- **loop entry**：每个输出、以及每个 stream 输入的 (张量轴, extent, 是否 shifted)，用于 pipe（`:301-314`）。
- **单侧项**：`span`、`extra`、`tail`、`cm`（A.7.4）。

#### A.7.2 每个 skeleton 一个 variant

`variants` / `resolve`（`:138-171`，`:274-284`）：
- **非因果 op**：取朴素 skeleton。`Blocks` 按 extent 给非因果块定价，local digit 和 zigzag 只改变位置、不改变 extent，所以算力相同（支配关系）。
- **因果 op**：对每个空间 digit 元组，在它所切的每根因果轴上枚举 (local extent ∈ {无, 2, 4, 8}, zigzag ∈ {否, 是})，保留合法的组合。取第一个 slot 的计算按 (最忙设备, 总和, knob 数) 字典序最小者，把这个 variant 应用到所有具有这些空间 digit 的 skeleton。
- **后果**：一个 skeleton 只有一个 variant 进入 MILP；非因果 op 永远不带 zigzag。这是一个被接受的近似（NS §21.3），后果见 §A.12 第 2 条。

#### A.7.3 接口键

- **producer 键**（`:342-354`）：
  - 默认是**未计时代表**的接口：去掉时间 digit 的 resolved digits（每设备块的并集），partial 时带 merge 规则（`price._prod_key`，`ir_c/price.py:131-139`）。
  - 计时的 partial 输出走 chain merge 时，键为 `(op, MERGED, 每设备 merge 后留下的值 piece)`（`:329-333`）。
  - 权重起点 `("place", w, digits)`；case 输入 `(INPUT, t)`（`ir_c/price.py:227-246`）。
- **need 键**（`_need_boxes`，`:179-191`）：每设备对该选项所有 slot 所取 box 的 hull。stream 取裁剪后的块，hoist 取名义块，relay 只取第一步（之后由读者自己的设备转发）。
- **共享**：同一 need 键的读者共享同一次传输，和精确编码相同（`:19`）。
- **y 只配对空间接口**：时间结构不进入 y（`:20-22`）。

#### A.7.4 单侧项（`kind`、`solo`、`one_sided`，`:383-432`）

活的、计时的 partial 输出（slots > 1）按 `kind` 分三类：
- **`"chain"`**：一个单侧 solo plan。只含该 timed family，所有输入在所有设备上就位，输出按 lowering 的方式 chain。由它得到 `extra`（计算之外各 (引擎, 设备) 的忙碌，即每个 slot 的传递和折叠）和 `tail`（该 class 最小的一次本地 fold，不含传输）。producer 键为 MERGED 值布局（NS §12.8）。
- **`"local"`**：只在时间上 partial 的 consumer merge。同一个 solo plan，输出取到每个设备自己的值 box，折叠留在本地，`tail` 为最小本地 fold。
- **`"pair"`**：在 mesh 维上 partial 的 consumer merge。仍放在 y 上：pair 的 mini plan 把每个 piece 移到读者的折叠点并折叠。计时时，阻塞 lag 用一个 slot 的尾巴 = pair 最小的 merge step / n，n 为该选项在输出轴上的时间 extent（`cm`，`:336-337`）。同时也在时间上 partial 的那部分折叠不定价（NS §12.8，低估）。

relay 的转发也是单侧的：它们发生在读者自己的设备之间，同样由 solo plan 给出 `span`（含等待转发的时间）和 CE 忙碌（`:28-33`，`:421-432`）。

#### A.7.5 支配剪枝（`prune`，`:435-457`；定义版 `prune_quadratic`，`:460-475`）

- **分组键**：
  - 每个张量的接口键（排序后）；
  - `cm`；
  - 可融合时再加 (tclass, reads, writes, tasks)，因为融合节省依赖这些。
- **比较向量 `_vector`**（`:478-487`）：(slot 数, 每设备 span, 每设备 dur, 每设备首任务, 每设备末任务, 每 (compute / copy, 设备) 的单侧忙碌, 排序后的 merge tail)。
- **规则**：r 被丢弃，当且仅当某个已保留的 h 在每个张量上的 loop entry 都包含 r 的，且向量逐分量 ≤。
- **实现**：按 (向量和, −loop entry 数, 下标) 排序后一趟扫完。支配是传递的，支配者一定排在前面，相同的选项保留第一个。
- slot 数是向量的第一个分量，因此 slot 多的选项永远不会支配 slot 少的选项（D4 的 slots-aware 支配，NS §12.12）。
- 精确编码的剪枝更简单：同键时每设备、每 slot 逐分量 ≤ 就剪（`ir_c/price.py:155-166`）。

#### A.7.6 Pair：(producer 类 i) × (need 类 j)

- **构造**：`need_pair`（`ir_c/factored.py:491-522`）用 lowering 自己的 `_Pair`（继承 `_Lowering`，`ir_c/price.py:169-197`）发出一个 mini plan：代表 producer（或权重起点、case 输入、MERGED 值 piece）加上把 need box 当作"契约"的一次 fetch，其他输入在每个设备上都已就位。need 本来就在起点时 pair 为全 0（`:515-519`）。
- **`realizations`**（`ir_c/price.py:290-298`）：先全 CE 回放一遍；如果 plan 有归约组，再把这些组翻到 NCCL 回放一遍，结果存为 `Pair.nccl`。这是 S1 的 CE 优先规则在 pair 上的两个实现。
- **从 S1 的 mini plan 报告读出**（`factored._read`，`:525-566`）：
  - `busy[(engine, device)]`：t 的传输和折叠节点。chain producer 自己的传递（任务下标小于 boundary）另记为 `own`。
  - `after_last[(e, d)]`：从 producer 在 e 上最后一个任务结束，到落在 d 上的 t 的传输 / 折叠结束的时间。用 `price._since`（`ir_c/price.py:358-367`）计算：节点在 S1 调度中的 finish 减去源节点的 finish，只计依赖路径可达的节点。因此接收者 copy 引擎和源端 copy_src 的排队都包含在内（D8，NS §16.1）。
  - `latest`：mini plan 中最后结束的 producer 设备。
  - `step`：最小的一次"折叠 + 它等待的那个 move"，从该 move 的开始量到折叠结束。
- **`FMILP.lags`**（`:804-812`）：
  - 阻塞 lag = min_{读者设备 d} max_{e ∈ latest} after_last(e, d)，没有落地的为 0；
  - tail lag = max_{e ∈ latest, 所有 d}。
  - 用 min 取最快读者上最慢的送达；对所有 (e, d) 取 min 会得到 0（读者自己的 piece）。这条聚合规则的有效性是假设，未证明（NS §11.3(e)）。

#### A.7.7 时间类 `tclass`（D10 的块扩展）

- 每个时间 digit 键为 `(axis, n, role, 依据的空间 digit 的轴, 同轴上排在它之前的 digit 的 (n, role))`（`ir_c/factored.py:304-306`）。
- 融合要求两端选项属于同一时间类（A.8）。加上后半部分后，`[s 2 t0]` 和 `[s 8 u, s 2 t0]` 成为不同的类，因为二者每个 slot 覆盖的区域不同。D9 的一个池解就因此在 lowering 时触发 C9（NS §17.5、§18.1）。

#### A.7.8 必需 op 规则（`optional_ops`，`ir_c/price.py:87-109`，D13）

- **定义**：op p 是必需的，当且仅当去掉 p 后，在 MILP 的 G′ 语义下 case 输出无法被推出。
  - 初始可用：case 输入、权重、常驻参数 class；
  - 一个 class 在它的某个 producer（不是 p）的所有输入 class 都可用时变为可用，迭代到不动点；
  - 要求每个 case 输出都可用。
- **计算**：每个 op 一次前向不动点。其余 op 都是可选的，其 `use` 是二元变量。
- **意义**：对 use / avail 覆盖行来说这个规则是精确的。C2 用穷举验证过（16 种 G′ 选择）；C5 有 163,840 种选择，没有穷举（NS §21.2）。
- `FSpace.load` 在载入 pickle 时重新计算它，因为定价不依赖它（`ir_c/factored.py:713`）。

#### A.7.9 并行定价与 pickle

- `FSpace(procs > 1)`：用 fork 出的 worker 池定价，选项按 op 的 skeleton 块（chunk 16）分配，pair 用 `imap`（chunksize 64），顺序与单进程一致（`:594-669`）。
- `save` / `load`：pickle 不含 case、机器、memo 和 builder（`:696-714`）。

---

### A.8 MILP（`ir_c/milp.py` 的 `MILP`；搜索使用其子类 `ir_c/factored.FMILP`）

- 时间单位是微秒（`US = 1e6`）。如果用秒，一次 launch（8.27e-7 s）会低于 Gurobi 的 1e-6 可行性容差（`ir_c/milp.py:99`，NS §9.3 第 7 条）。
- 只有线性行，没有 indicator 约束（两个规模日志中 general constraints 都是 0，A.8.5）。

#### A.8.1 变量族

| 变量 | 类型 | 含义 | 代码 |
|---|---|---|---|
| `x[o, r]` | 二元 | op o 取选项 r | `ir_c/milp.py:112-113` |
| `use[o]` | 二元，必需 op 为常数 1 | G′ 是否计算 o | `:114` |
| `mat[w]` | 二元 | 常驻参数 w 是否被选中 | `:335` |
| `z[w, k]` | 二元 | 权重 w 从 1/N 起点 k 开始 | `:118-119` |
| `need[t, j]` | 连续 [0, 1] | need 类 j 被某个读者选中 | `:370-375` |
| `y[t, i, j]` | 连续 [0, 1]（结构上取整） | 该传输由 producer 类 i 供给；传输价格只计一次 | `:376-380` |
| `w[t, c, i, j]` | 连续 | 读者 c 看到的那个 pair（多读者共享一个 need 类时） | `:384-395` |
| `yr[t, i, j]` / `wr` | 二元 / 连续 | 选 NCCL 实现 / w ∧ yr 的线性化 | `:381-383`，`:428-434` |
| `S[o]`, `F[o]`, `T` | 连续 | op 的首任务开始、末任务结束（所有设备同步的松弛）、makespan | `:123-125` |
| `f[t, p, c]` | 二元 | 融合一条无收缩边 | `:493` |
| `tg[e, k]` | 连续 [0, 1] | （FMILP）边 e 两端都在时间类 k 中 | `ir_c/factored.py:793-797` |
| `l[e]` | 连续 [0, 1] | 生成森林中的边（launch 节省） | `ir_c/milp.py:515-517` |
| `fy`, `fg` | 连续 | 森林的有向多商品流（弧变量、每个 commodity 的流） | `:753-761` |
| `fall[t, p]` | 连续，case 输出的上界为 0 | 写节省：t 的所有读者都已融合 | `:522-528` |
| `sr`, `sl`, `sw` | 连续 | 每 (边或张量, 设备) 的读 / launch / 写节省 | `:540-555` |
| `pipe[t, p, c, entry]` | 二元 | （FMILP）在一个共享 loop entry 上流水 | `ir_c/factored.py:879-887` |
| `overlap[a, b]` | 二元 | 两个相邻 op 由多条边连接时的 stream 重叠（C2 / C5 上为 0 个） | `ir_c/milp.py:477-481` |
| `D[o, d]` | 连续（自由） | op 在设备 d 上的任务秒数减去节省 | `:164-171` |
| `G[kind, key, d]` | 连续 | 按 (producer op, 读者集合) 汇总的 copy / compute / 单侧忙碌 | `:197-203` |
| `cu`, `cs` | 连续 | whole-first 读者的 CE 下界（按读者 x 切换），以及它们的和 | `:246-291` |

#### A.8.2 行族及其语义

**G′ 与覆盖**
- `cover[o]`：Σ_r x[o, r] = use[o]（`:115-116`）。
- `_gprime`（`:332-349`）：
  - `avail[c] = Σ use[producers] + mat[resident] + [c 是输入或参数] ≤ 1`；
  - case 输出 `avail = 1`；
  - `use[op] ≤ avail[c]`，对 op 的每个输入 c；
  - `mat[w] ≤ Σ use[c 的读者]`：常驻参数只在有读者时选中。
- `place[w]`：Σ_k z[w, k] = mat[w]（常驻参数）或 1（`:120-121`）。

**传输**（`_transfers`，`:363-395`）
- need ≥ 每个读者选项的 x，need ≤ Σ x；
- Σ_i y[t, i, j] = need，y ≤ sel(t, i)（所选 producer 选项的 x、或放置的 z、或常数 1）；
- 多读者时 w ≤ y，Σ_i w = X[t, c, j]；yr ≤ y。
- `variants`（`:419-434`）：把每个 pair 项写成 (y − yr) × CE pair + yr × NCCL pair，读者的 w 也同样拆开。

**时长与 makespan**
- `dur[o, d]`：F_o ≥ S_o + dur(o, d)，对每台设备；T ≥ F_o（`:128-131`）。
- FMILP 中 dur = Σ_r x·span[d] − sav[o, d]（`ir_c/factored.py:726-728`）。

**依赖**（FMILP 版，`_precedence` / `_edge_rows`，`ir_c/factored.py:837-903`）
- case 输入或权重：S_c ≥ Σ weight·阻塞 lag。
- 契约：
  - T ≥ F_p + merge_tail + Σ weight·tail lag − M·CM；
  - 对每个 n：T ≥ F_p + Σ weight·step/n − M·(1 − X_n)。
- 每条边 (t, p, c)，M = maxdur(p) + maxdur(c) + 最大 lag + 最大 merge tail，unused = (1 − use_p) + (1 − use_c)：
  - 阻塞行：S_c ≥ F_p + merge_tail + last − M·(credit + unused + CM)；
  - 尾行：F_c ≥ F_p + merge_tail + tail + task(c, −1) − M·(credit + unused + CM)；
  - 一个 slot 尾巴的行（每个 n）：S_c ≥ F_p + Σ weight·step/n − M·(credit + unused + 1 − X_n)，F 一侧同理；
  - **pipe 行**：
    - 对每个两端都有选项持有的 loop entry：pipe ≤ Σ x_p(持有) 且 pipe ≤ Σ x_c(持有)；
    - credit = Σ pipe ≤ 1；
    - 选中时：S_c ≥ S_p + task(p, 0) + last/n − M·(1 − v + unused)，F_c ≥ F_p + merge + tail/n + task(c, −1) − M·(1 − v + unused)。
    - 即流水时阻塞 lag L 只在生产者的首任务后和末任务后各计 L/n，其余传输与之重叠；传输的忙碌不变（NS §12.3）。
- 精确编码版（`ir_c/milp.py:436-460`，T3 使用）有不带门控的首任务行 S_c ≥ S_p + first_p + lag_first，lag 由 `_lags` 得出（`:618-626`），overlap 为该边非阻塞 pair 的 w 之和。
- `task(op, which)`：所选选项在各设备上最短的首 / 末任务，再减去它在该设备上可能的最大融合节省，对 x 是线性的（`:321-326`）。

**stream 行**（`_stream`，`:462-486`）
- 只对 case 顺序中相邻、且由数据边相连的 op 对 (a, b)，每台设备：
  - S_b ≥ F_a + inflow(b, d) − M·overlap；
  - F_b ≥ S_a + dur(a, d) + dur(b, d) + inflow(b, d)。
- inflow 是 b 来自 a 的输入在 d 上的 NCCL 和 fold 时间；FMILP 中 overlap 为该边的 pipe credit（`ir_c/factored.py:903`）。
- 没有数据边的相邻对不建行：lowering 把任务放在最早的数据流 step，S1 按 (step, 位置) 运行，所以它们的顺序由程序决定（D9 中 66 个程序有 27 对单 slot 对交错或换序，`ir_c/milp.py:39-45`，NS §17）。

**DAG 行**（`_dag_rows`，`:157-244`；D9 起替代按 case 顺序的单调行和 CE 区间行）
- 记号：
  - u < v 当且仅当存在 u 到 v 的数据边链（`ancestors`，`:598-610`，含 G′ 备选）；
  - Anc(v)；B(u, v) = {o : u < o < v}；Ω = {u, v} ∪ B(u, v)；
  - gate = Σ(1 − use) 只对可选端点计，big = 1e5 µs + Σ maxdur。
- **(1) `dagc[u, v, d]`**：F_v − S_u ≥ Σ_{o ∈ Ω} D[o, d] + Σ compute 组（producer ∈ Ω 且读者 ⊆ Ω）+ Σ 单侧组（op ∈ Ω 且其读者与 Ω 相交）− big·gate(u, v)（`:226-237`）。
- **(3) `dagi[u, v, d]`**：F_v − S_u ≥ Σ copy 组（producer 为 u 或 u 的后代，读者 ⊆ Anc(v) ∪ {v}）− big·gate（`:230-243`）。
- **(2) `dagp[v]`**：S_v ≥ Σ_{W ⊆ Anc(v) ∪ {v}} P[W] − big·gate(v)（`:210-217`）。
- **(3′) `dags[u, v]`**：S_v − S_u ≥ Σ_{(p, W): p = u 或 u < p, W ⊆ Anc(v) ∪ {v}} Q[p, W] − big·gate(u, v)（`:218-225`，D10）。
- `cu` 的定义（`_whole_first_ce`，`:246-291`）：
  - 对每个 (t, need 类, producer op)，u ≥ Σ weight·min_d(CE busy into d) − cap·(1 − Σ x_{whole-first 读者})，每个 whole-first 读者 op 一行；
  - P[W] 为读者集合 W 的 u 之和；Q[p, W] 为 producer 为 p 的部分。
- whole-first 的判定：
  - 精确编码：读者每个设备只有一个任务（`:293-295`）；
  - FMILP：读者选项在 t 上没有 loop entry（`ir_c/factored.py:733-736`）。
- 单侧项的键（`:738-766`）：
  - 单侧 CE：(op, 其 chained class 的读者 ∪ {op})；
  - 单侧 compute：(op, chained class 的读者，否则全部输出的读者)。

**引擎行**（`:134-148`）
- 每台设备：
  - T ≥ compute 流之和（选项 busy − 节省 + pair 的 compute 忙碌（NCCL、fold）+ chain 自己的传递）；
  - T ≥ copy 之和（pair 的 copy + 单侧 CE，`ir_c/factored.py:772-776`）；
  - T ≥ copy_src 之和。

**融合**（`_fusion`，`ir_c/milp.py:489-555`；FMILP 覆盖，`ir_c/factored.py:778-802`）
- 候选边：`candidates`（`ir_c/milp.py:638-648`），即 `Space.fusable` 的 pair：不移动任何数据，两端都是无收缩、读写值，逐 slot 逐设备消费者的块落在生产者块内（`ir_c/price.py:255-267`）。
- f ≤ Σ 该边可融合 pair 的 w（`:498`）。
- 凸性：对 p 到 c 的每条其他有向路径 q 上的每条边 a：f[e] ≤ f[a]（非候选为 0）+ 路径中间可选 op 的 (1 − use)（`:499-506`）。
- 搜索模式取最大融合：当路径全为候选且中间无可选 op 时，f ≥ fw − Σ(1 − f[a])（`:507-509`）。FMILP 把它换成 f ≥ rhs + Σ_k tg − 1（`ir_c/factored.py:799-802`），即只有两端在同一时间类才强制融合。
- FMILP 的时间类：tg ≤ Σ x_p(k)，tg ≤ Σ x_c(k)，tg ≥ Σ x_p(k) + Σ x_c(k) − 1，f ≤ Σ_k tg（`:785-798`）。
- 固定模式（T3）：f 的上下界固定为程序的融合（`ir_c/milp.py:510-514`）。

**节省**（`:529-555`）
- 每 (边, 设备)：sr ≤ Σ x_c·reads/hbm 且 sr ≤ max·f；sl ≤ Σ x_c·tasks·launch 且 sl ≤ max·l。
- 每 (张量, 设备)：sw ≤ Σ x_p·writes/hbm 且 sw ≤ max·fall；fall ≤ f[t, p, c] + 1 − use[c]，对每个读者 c。
- 节省同时进入时长行（dur）和计算流引擎行（`sav`）。

**森林行**（`core_parts` + `forest_rows`，`:705-764`；D11）
- 对候选图 2-core 的每个连通部分 H = (V, E)，加一个根 r 连向每个 v。H 的森林就是 H + r 的生成树限制到 E 上。
- 用有向多商品流公式表达生成树多面体（Magnanti & Wolsey，"Optimal trees"，§4）：
  - 两个方向的弧变量 y ≥ 0，每个 v 恰有一条入弧，r 没有入弧；
  - 每个 k ∈ V 一个从 r 到 k 的单位流 g^k ≤ y；
  - l_e ≤ y_ij + y_ji。
- 全部是连续变量，规模为 (2|E| + |V|)(1 + |V|) 个变量。
- 2-core 之外的边只有 l ≤ f（docstring：一个顶点集的森林行可以化归到其边的 2-core 上）。

**目标**（`:150-155`）：搜索模式 min T；固定模式先 min T，再最大化 Σ 节省（分层目标）。

#### A.8.3 有效性论证（来源所述）

- **引擎行**：S1 对每个资源串行，所以 T ≥ 每个资源上的忙碌和是有效松弛；copy_src 行是 D 阶段补的（NS §13.1）。
- **节省**：S1 每个 kernel 节省 (k − 1) 次 launch，等于生成森林的边数；森林多面体由 D11 精确表达，验证方法是 1,400 个实例上的 LP 与 Kruskal 相比，误差 ≤ 1e-9（NS §19.2）。读写节省都有 S1 对应项的上界。
- **实现**：S1 以 class 为单位翻转，所以它的实现在 MILP 的 {CE, yr} 集合之内（NS §13.1）。
- **DAG 行**：S 取各设备最早开始，F 取最晚结束。在这种读法下，(1)、(3) 成立的条件是 B(u, v) 和 u 的每个 op 都在 F_v 之前结束（v 的最后一个任务需要它们），并在 d 的那条流或 copy 引擎上运行于 [S_u, F_v] 之内；(2)、(3′) 成立的条件是 whole-first 读者流入一台设备的输入在 v 最早开始之前结束（`ir_c/milp.py:79-83`）。这些都在 66 个 S1 调度上逐行检查过（A.11）。
- **lag 聚合**：假设而非证明。在完整 plan 中上游不均衡、或后读者复用前读者已取的数据时，可能超出 S1（NS §11.3(e)、§16.1）。
- **因子化编码整体**：不是松弛（`ir_c/factored.py:2`），由 c_experts 逐程序检查（A.11）。

#### A.8.4 求解参数

| 场合 | 参数 | 代码 |
|---|---|---|
| 搜索（`d4_solve.py`） | Threads 8、MIPFocus 1、PoolSearchMode 0、PoolSolutions 200、MIPGap 0.01、TimeLimit = LIMIT（C2：600 s，NS §18.5；C5：1800 s，NS §21.4、§24.3）、LogFile；MIP start 用 `NumStart` / `StartNumber` 设置每个 x、mat、z 和 f | `step3/d4_solve.py:56-80` |
| 专家 start 的固定求解（`d2_build.py`） | x、mat、z 用上下界固定，其他变量自由；TimeLimit = LIMIT（D16：120 s）；OutputFlag 0 | `step3/d2_build.py:83-84, :114-142` |
| `MILP.solve`（`search.py run`、`d_estimate.py`） | 有 pool 时 PoolSearchMode 2；除 x、mat、use 外的变量都设 PoolIgnore | `ir_c/milp.py:558-571` |

求解机器：pro6000（AMD EPYC 9455，Gurobi 13.0.3，用 8 线程；`step3/d13/2_c2/rootlp.log` 表头）。

#### A.8.5 当前模型规模（flat 8，search 模式）

| 量 | C2 | C5 |
|---|---|---|
| 变量 | 236,255 | 867,136 |
| 二元变量 | 63,580 | 200,586 |
| 行 | 346,047 | 1,500,144 |
| 非零元 | 19,607,406 | 75,422,257 |
| general constraints | 0 | 0 |
| x（支配后选项） | 62,830 | 199,043 |
| y（pairs） | 113,099 | 348,327 |
| w（非 y 的读者变量） | 49,931 | 301,809 |
| f（候选融合边） | 27 | 64 |
| pipe | 482 | 905 |
| tg | 5,071 | 4,443 |
| overlap 二元 | 0 | 0 |
| 森林部分（ops/edges → vars/rows） | 8/9 → 234/289；8/9 → 234/289；7/7 → 168/210 | 24/34 → 2,300/2,842；3 × 7/7 → 168/210 |
| DAG 对 u < v | 412 | 1,540 |
| D 变量 / G 变量 | 272 / 536 | 592 / 1,432 |
| cu 变量 / 定义行 | 1,093 / 1,424 | 2,769 / 4,415 |
| dagc / dagi / dagp / dags 行 | 3,296 / 3,256 / 31 / 381 | 12,320 / 12,240 / 66 / 1,452 |
| load / build 秒 | 9.66 / 62.28 | 22.46 / 205.57 |

来源与核对：
- **C5**：全部取自 `step3/d16/2_build/build.log` 第 81 行（`MILP {...}`）。该 build 的 `milp.py`、`factored.py`、`price.py`、`cost.py`、`lower.py` 的 sha256 与 HEAD 相同（同文件表头，我已与 HEAD 文件比对）。
- **C2 总量**（变量、二元、行、非零元、load、build、森林部分）：取自 `step3/d13/2_c2/rootlp.json`；Gurobi 行 "346047 rows, 236255 columns and 19607406 nonzeros" 见 `step3/d13/2_c2/rootlp.log`。
  - 该次运行的 `factored.py`、`price.py`、`lower.py`、`space.py` 的 sha256 与 HEAD 相同。
  - `milp.py`（50da04b…）与 HEAD（e09fe84…）只差 D14 的 `assemble` 重构（`git diff 5cbf47b 7048280`），不改模型。
  - 模型建在 D10 pickle（`step3/d10/space_C2_8.pkl`）上，即 D10 时的定价。HEAD 之后 `cost.py`、`dispatch.py`、`leaf.py` 有 fa3_qv 相关改动，C2 没有 MLA 形式。**UNVERIFIED**：未在 HEAD 上对 C2 重新定价和重建。
- **C2 分项**（x、y、w、f、pipe、tg、DAG 计数）：取自 `step3/d10/2_price/build.log` 第 64 行。那是同一 pickle 上 D10 代码的 build（235,619 变量 / 345,282 行；D10 用子集枚举的森林行）。D11 的流式森林行只增加连续变量和行（+636 变量、+765 行，NS §19.2(ii)），D13 的可选集合与 D11 相同（NS §21.3）。这些分项在 HEAD 模型中保持不变是由此推出的，**不是从 D13 日志直接读到的**。

---

### A.9 搜索流水线脚本

#### A.9.1 `d2_price.py`

- 用 `FSpace(case, flat 8, procs=PROCS)` 定价整个空间，存成 pickle。
- 报告：
  - 各阶段 wall time：enumerate、options、dominance、pairs、save；
  - 计数：skeleton、支配前后的选项数、producer 键、chained 布局、need 键、pairs；
  - 峰值 RSS 和兜底计数；有兜底则 exit 1（`step3/d2_price.py:23-67`）。

#### A.9.2 `d2_build.py`：构建与 MIP start

- 载入 pickle，构建 `FMILP`，记录规模（`:63-80`）。
- 对 `experts.programs` 的每个程序：
  1. 取 `b_baseline.json` 中最优的 1/N 权重起点；没有（该 case 上不适用）就记"未映射"（`:85-91`）。
  2. 用 `milp.fuse` 融合。规则与搜索模式的凸性行相同：候选边只在其他路径上的边都融合时保留，迭代到不动点（`ir_c/milp.py:679-692`）。
  3. `map_family`（`:41-60`）：去掉 local digit 和 zigzag，按因子化规则 resolve；merge 规则在不产生 partial 时取 consumer；routes 保留。
     - 有完全相同的已保留选项就用它；
     - 否则构造这个选项，在同一支配分组里找一个支配它的已保留选项替代，并记录说明（**支配替换**）。
  4. 权重起点必须是 1/N 放置之一。
  5. 用上下界固定 x、mat、z，求解，并恢复上下界（`:114-143`）。
- 每行输出：状态、MILP T、S1 1/N、MILP / S1、S1 resolved（`FMILP.program()` 下降后再定价）；> 1 时标记。
- start 存为 x、z、mat、f（`:137-139`）。

#### A.9.3 `d4_solve.py`：求解、解池、重排、T4

1. 载入 pickle，构建，把 start 加载为 Gurobi MIP start（`:56-72`），设置参数（A.8.4），callback 记录 incumbent 和每 5 s 的 bound（`:83-91`）。
2. **池去重**（`:111-128`）：
   - 先按 op 选项赋值（x 的集合）去重，保留 T 最小者；
   - 每个保留的解经 `mi.program(k)` 组装（融合连通分量成为 `group:` kernel）并 lower；抛 `Illegal` / `ValueError` / `IndexError` 的记为"不能 lower"跳过；
   - 再按 `common.signature` 去重，保留 T 最小者。
3. **`merge_starts`**（`:225-240`，D14）：把 `d2_build.json` 中每个映射成功的 start 用 `milp.assemble` 组装、lower，按签名并入。签名已存在时保留较小的 MILP T 并标记该 start；因此每个 start 都参与重排（NS §22.8）。
4. **重排**（`:129-151`）：
   - 范围：池中 MILP T 前 20 个签名 + 所有带 start 的签名；
   - 每个由 S1 定价并按 S1 排序，打上 catalog 标签（`search.label`：精确签名 → family 名；G′ 不同但其余一致 → "family + rewrite"；否则 "outside"，`ir_c/search.py:159-171`）；
   - 计算 Spearman(MILP T, S1)。
5. **T4**（`:152-163`）：
   - 把 S1 第一名的程序 `translate` 到 small case：op 按 case 顺序中的位置匹配，class 和备选名随之改写，因为它们带形状哈希（`ir_c/search.py:174-190`）；
   - 对每个 family 做 `check_family`。抛 `Illegal`（digit 不能整除 small 实例）时记 `t4 = {applicable: false, reason}`，运行继续（D13，NS §21.1）；
   - 否则 `lower` + `common.check.check`，报告 V1–V4、相对误差和计数。
6. 输出 `<CASE>_8_factored.json`（`rows_`、solver、pool、assignments、signatures、t4、兜底计数）；有兜底则 exit 1。

#### A.9.4 `d6_plans.py`

- **重新定价**：用同一个 `Blocks` 重新定价两部分（`:45-77`）：
  - 每个专家程序（融合、最优 1/N）；
  - 每次求解的每个重排行：重新 lower，标出是否是某个专家的签名或 catalog family。
- **选出三份 plan**（`:89-114`），全部写成**不融合**（每个 `group:` 改回 `own`，与 harness 一致），格式为 h100_anchor 的 plan JSON：
  - m：两次求解中 S1 最低者；
  - n：不属于任何专家的最好行；
  - o：MILP T 最低者（平局按 S1），只在它不是 m、n 时另写。
- **对照基准**：没有锚点（`-`，如 C5）时与最好的专家比较。
- 每份写出的 plan 附带：与 d 或最佳专家的程序差异（逐 op 的 digits、merge、kernel、routes，以及权重起点），以及是否与之是同一 plan。
- 汇总写入 `d6_plans.json`（`:115-122`）。

#### A.9.5 费用估计（超过 1 小时的作业先报告）

- **`d_estimate.py`**（`step3/d_estimate.py:32-123`）：
  - **计数**：`Builder.count(lower=False)` 不定价，统计每个 op 的选项、producer 键、need 键和单侧 plan。chained 键需要 lowering，所以只给上下界。
  - **抽样**：按比例 FRACTION（带种子）抽 skeleton 建 `FSpace`，逐个 pair 计时。
  - **外推**：
    - 选项按每个 op 的 skeleton 比例外推；
    - pair 按每个 class 的平均秒数 × pair 数外推（没有样本的 class 用总体均值）；
    - build 时间按 (支配后选项 + pairs) 的比例外推。
  - **样本求解**：只报告样本 MILP 的求解时间，不外推。
- **`step3/d6/estimate/total.py`**：用 `d2_identity.py` 测得的 16 进程加速比，加上 3 次 load + build、25 次固定 start 求解（每次按 3 s 估计，这是一个假设）、两次求解的 TimeLimit、池后处理（每 plan 秒数取自 `b_baseline` 的实测），合成总时间（NS §14.2）。
- **`b_baseline.py`**：对每个专家程序融合后，枚举它所读权重的全部 1/N 起点组合，取 S1 最优；多进程运行（`step3/b_baseline.py:1-9`；NS §12.2）。

---

### A.10 H100 锚点 harness（`h100/`）

#### A.10.1 plan JSON（`h100/plans.py`）

- 内容：七个锚点程序 a–g 和留出集 h–l（`--held-out`），全部不融合、1/N 起点，用 `ir_c/lower.py` 下降、S1 定价（`h100/plans.py:1-19`，`SPECS` / `HELD_OUT` `:36-51`）。
- JSON 含：Plan（任务、输入、输出、choice）和 S1 Report（makespan、分解、每个 move group 的选项和所选实现、每个时间线节点）。
- `d6_plans.py` 的 m / n / o 也用同一格式。

#### A.10.2 一份 plan 怎样执行（`h100/execute.py`）

- **队列与发出顺序**：
  - 每台设备：计算流上放计算、合并、NCCL 节点，copy 流上放拷进本设备的 CE 节点，各按 S1 的 order 排。
  - `build()` 把两条队列合成一个主机发出顺序：在两条队列的队首中，跨流本地依赖都已发出的节点里，取 (S1 start, order) 最小者（`:516-553`）。
- **依赖**：
  - `Replay`（`:76-161`）在 harness 内重放 plan 的 step 语义，得到每个任务读的 piece；它们的创建节点在运行前被检查等于 S1 的节点依赖（`check_deps`，`:496`；HN "How the harness executes"）。
  - 同一条流：靠流序。同设备另一条流：CUDA event。其他设备：对称内存中的 flag 字。等待在节点所在流上合并为一次 `cuStreamBatchMemOp`（WAIT_VALUE_32）；写在一条单独的 signal 流上、在节点的 event 之后合并为一次写（`:560-600`，`mem_ops` `:389-399`）。
- **计算**：`runtime/lib._run_bound_op` 在 `Blocks._tiling` 的切片图上执行。注意力：
  - 不切任何序列轴的块用 `_attention_batched`（省略未读的统计量），否则用 `_attention_region`（每个因果 piece 一次库调用、LSE merge、fp32 状态）；
  - impl 取 `Executor.impl`（`:639-651`）。
- **CE move**（`ce`，`:774-809`）：接收者在自己的 copy 流上从源的对称 buffer 拉取。
  - 两侧都连续：一次 `copy_`（cudaMemcpyAsync）。
  - strided：`ce_blocks`（`:347-376`）分解为 2-D 块，每块一次 `cuMemcpy2DAsync_v2`（通过 ctypes 调 libcuda，`memcpy2d` `:336-344`）。`copy_` 一个 strided 的对端 view 会跑 SM kernel，而不是 S1 所选的 copy engine（HN "How the harness executes"）。
  - partial 的整块 state 且字段相邻：一次连续拷贝。
- **NCCL**（`run_node`，`:611-637`）：
  - 支持 `nccl:all-to-all`（`all_to_all_single`，打包 / 解包）、`nccl:all-gather`（`all_gather_into_tensor`）、`nccl:reduce-scatter`（`reduce_scatter_tensor`）；
  - 子组集合通信和其他 NCCL 实现抛 `NotImplementedError`（`:626, :634, :888`）。
- **合并**：LSE partial 用 `runtime/merge.lse_merge` 折叠进 S1 的累加器 piece；sum partial 直接相加；完整结果写成张量 dtype（docstring `:22-23`）。
- **Buffer**：每 (设备, 张量) 是稠密 tile，按存储顺序排列，复合轴拆成叶子轴；一个 partial piece 一个 buffer。一台设备一个对称 arena，同一次运行的所有 plan 共享（docstring `:24-29`）。
- **一次迭代**：fork copy 流和 signal 流 → 依次发出所有节点 → join → 清零本设备 flag → `KernBarrier`（`:560-600`）。空迭代单独计时（`empty`，`:602-609`）。
- **限制**：`main()` 固定 `cs = case("C2", "full")`（`:990`），因此这个 harness 只执行 C2 的 plan。

#### A.10.3 计时协议

- 把一次迭代捕获为 CUDA graph（`capture`，`:953-961`），再用 `runtime/harness.time_graph`：
  - 3 次热身 replay；
  - `trials`（默认 7）组，每组 `n_replays`（默认 20）次背靠背 replay；
  - 每组的 elapsed / n 在各 rank 间取 MAX（`agree`，`autokernel/runtime/harness.py:66-69`），即最慢 rank；
  - 报告 trial 的中位数、最小值（p10）和最大值（p90）（`harness.py:96-119`；调用见 `h100/execute.py:1078-1084`）。

#### A.10.4 正确性

- rank 0 用种子值（`harness.seeded_values(traced, seed=0)`）在单 GPU 上计算 traced 层的 fp32 参考，同时计算 bf16 参考与 fp32 的差距（`:1004-1017`）。
- 各 rank 的输出 box 汇集后与参考比较相对误差，eager 一次、graph replay 后一次（`:1038-1060`）。
- 另外检查对称内存中有界自旋的 err 字（`err`）。

#### A.10.5 nsys

- `--profile`：在 `cudaProfilerStart/Stop` 之间，先跑 2 次 eager 迭代，每个 S1 节点一个 NVTX range；再跑 5 次 graph replay（`:1061-1077`）。
- 命令：`nsys profile -t cuda,nvtx --cuda-graph-trace=node --capture-range=cudaProfilerApi`，导出 sqlite 后由 `nsys_split.py` 按组件拆分（HN "Environment and reproduction"）。
- `idle_trace.py` 把每个 graph-replay 活动标到它的 S1 节点，并找出每个计算队列节点之前的空隙和约束它的依赖（HN §8.2）。

#### A.10.6 `calib_micro.py` 的探针（`h100/calib_micro.py:1-34`）

所有探针都只计时库调用，不计时 plan、不拟合。

| 部分 | 测什么 | 方法 |
|---|---|---|
| `attention` | `attn_calls.json` 中的每个 regional 注意力库调用 | q / k / v 按 key 的局部形状、op 的存储布局生成，经 `lib._to4` 视图化，调用 `lib.attention_fwd4`（impl 为 dispatch 默认）；首次调用（库建 plan）不计；`reps_for` 目标 2 ms（1–50 次）；`gtime` 5 个样本取中位数；行键为 `piece_key`（`:79-134`） |
| `leaf` | 非 regional 的 op_time 调用（C5 的 score-part 备选、C7 的 decode） | 在 `Blocks._tiling` 的图上，按调用的 extent，用 `_run_bound_op`（runtime 的 dispatch，或 meta 指定的 impl）；行键为 `leaf_key(impl)` |
| `leaf --check` | 同一调用的数值 | 与 fp64 数学路径比较。输出按 FA3 测试规则：max\|out − ref\| ≤ 2·max\|pt − ref\| + fwd_atol；统计量按 FlashInfer MLA 测试规则：\|lse − ref\| ≤ 1e-3 + 1e-3\|ref\|；另用同一实现走 regional leaf（后半 query 对全部 key：一个满 piece 加一个对角 piece，LSE merge）再比较一次（`check_call`，`:137-189`） |
| `gemm` | legacy schema 中缺的 (N, K) | `torch.mm`，按 `libtables.v3_gtime` 计时（50 次调用的 graph，MNK ≥ 2^34 时 10 次，5 次 replay 取中位数）；另外比较 plan 的 einsum 块"按 harness 运行"与裸 GEMM，这部分不入表 |
| `ce2d` | `peer_ce_2d` 的行 | 见 A.6.1 |
| `fan` | 源端争用模型的验证 | k 个接收者同时拉一个源；一个接收者依次拉 k 个源；k = 1…7，1 / 4 / 16 MiB |

#### A.10.7 `tables.py`

- 把 calib_micro 的结果追加进现有 schema：`leaf_measured`（键已存在则保留旧测量）、legacy GEMM 行；重写 `peer_ce_2d.jsonl`（带表头）。
- `staging` 模式把注意力行写到单独文件，每个键取第一次测量，抛错的调用只列出（`h100/tables.py:1-99`）。

#### A.10.8 环境

- 机器：AWS 8×H100 80GB HBM3 SXM，NV18 全互联；torch 2.15.0+cu132、cuDNN 9.26.0、NCCL 2.30.7、FA3 3.0.1（HN "Environment and reproduction"）。
- 每次运行：`unset LD_LIBRARY_PATH`、`PYTHONHASHSEED=0`、`AK_MACHINE=h100x8`。
- `run.sh` 给日志写表头：日期、主机、同步前记录的 worktree 版本文件、所用文件在该机器上的 sha256、环境、版本、命令（`h100/run.sh:1-30`）。

---

### A.11 验证套件

| 名称 | 位置 | 检查什么 | 最近记录（来源） |
|---|---|---|---|
| T1 价格与 IR-0 一致 | `common/test_cost.py`（`test_spmd_blocks_equal_ir0`、`test_piece_compute_plus_regional_terms`、`test_ring_steps_equal_ir0`、`test_score_part_ring_fold_equals_ir0`、`test_move_groups_equal_ir0`） | SPMD 块 = IR-0 `op_time`；ring 每步 = IR-0 serial；move 组 = `lib_time` / `copy_time` | 校准之后 6 个 T1 用例按设计失败（实测行、`peer_ce_2d` 与 IR-0 不再相同），17 个通过（HN §8.7；NS §13.5 在 CE 优先改动上复现同样的 6 个）。HEAD 未重跑 |
| T2 S1 时间线语义 | `common/test_cost.py`（`test_timeline_semantics`、`test_group_kernel_saves_the_fusion_savings`） | 依赖和资源顺序被遵守；makespan ≥ 最忙计算流且 ≥ 最长依赖路径；idle = wait_comm + wait_devices；融合节省 = IR-0 的节省 | 通过（HN §8.7） |
| T3 MILP 编码（精确编码） | `ir_c/test_search.py::test_fixed_program_terms_equal_s1`（32 个参数化：25 个评测程序、其中 4 个再加搜索模式融合、3 个随机程序） | x 固定后：每 op 计算、节省、每 class 的传输、引擎和都等于 S1（rel 1e-7；多读者 class 列出但不比较）；MILP ≤ S1；交错边满足 F_c ≥ F_p + last_c；融合后可调度 | 32 / 32（D11 起各行逐字相同；NS §19.2、§22.8） |
| c_experts（因子化编码） | `step3/c_experts.py` | x 固定为每个评测程序映射到的因子化选项（FMILP 固定模式）；MILP / S1（按写出的程序和 resolved 程序）> 1 时标记 | NS §17.3、§20.2 |
| T4 小实例检查 | `step3/d4_solve.py:152-163` | S1 第一名 translate 到 small → `check`（V1 每个贡献恰好折叠一次、V2 每次读取已存在、V3 峰值、V4 契约、相对误差）；digit 不能整除时记 not applicable | 每次求解的 JSON 里有 `t4` |
| 行有效性检查（rows2 方法） | `step3/d9_rows.py` | 66 个程序（T3 的 32 个 + 25 个专家 start + 9 个 D6 池程序）：x 固定求解，把 S / F 设为 S1 的最早开始 / 最晚结束，门控变量取程序自己的值，`cu` 取最小值，融合 launch 中的 op 单列；逐行检查违反量是否 > 0.01 µs | dagc / dagp / dagi / dags：0 违反；保留的数据边 stream 行有违反（§A.12 第 5 条）（NS §17.3、§18.2） |
| sandbox Spearman | `step3/d8_fixed.py` | 34 个程序（25 个 start + 9 个池程序）的固定 MILP T 与 S1，按签名去重前后的 Spearman | NS §17.3、§19.2 |
| 其他编码检查 | `step3/d10_tclass.py`（时间类回归）、`d10_dags.py`、`d11_forest.py`（森林 LP 与 Kruskal 比较）、`d11_rootlp.py`、`d12_legal.py`、`d13_required.py`（必需集合穷举）、`d15_gate.py build`（所有 start 映射成功、status 2、MILP ≤ S1 resolved） | — | NS §18–§21、§24.2 |
| IR C 本身 | `ir_c/test_ir_c.py`（91）、`ir_c/test_egraph_v2.py`（69） | catalog 族、Mercury、catalog 外程序、规则禁止、计数闭式、随机程序：全部 lower 并通过 `check` | 160 passed（NC §11.6） |
| common | `common/test_check.py`、`test_catalog.py`、`test_mla.py`、`test_noncausal.py` | checker、catalog 生成器与签名、MLA 形式、非因果消融 | 本报告未重跑 |
| H100 排序 | `h100/execute.py` + `h100/summary.py` | 锚点 7 个和留出 5 个的实测与 S1 的 Spearman | HN §8.1、§8.8、§8.13 |

本报告没有运行任何测试；上表的状态都来自所注文件。

---

### A.12 来源中写明的已知设计局限

1. **S1 的静态 FIFO 与实测的源端带宽共享不一致。**
   - S1 中每个资源是按 `Node.order` 排序的单队列（`common/cost.py:820-849`）。
   - 实测：多个接收者同时拉一个源时，它们共享该源的带宽，而不是丢失带宽。S1 的 copy_src FIFO 总量对，但预计的共享很少，并把这些拷贝藏在计算后面；真机上它们在共享源上重叠，双方都变慢，并成为关键路径（HN §8.14）。
   - 串行化的源队列在 16 MiB 以下过度惩罚（k = 7、1 MiB 时为实测的 3.4 倍；HN §8.5）。按扇出实测表替代的方案只是提议，未实现（HN §8.5、§8.9）。
   - **UNVERIFIED**：S1 的静态队列是否符合 H100 的发出顺序（NS §22.7）。
2. **因子化空间只在因果 op 上保留 zigzag。** 非因果 op 永远取朴素 skeleton（`ir_c/factored.py:6-8`），所以吸收式 zigzag 专家的代表把 zigzag 注意力夹在连续序列的邻居之间。多出的 CE 和等待使 MILP 超过专家自己的 S1（agkv[absorb] zigzag 1.099、ring[absorb] zigzag 1.039）。**UNVERIFIED**：多出的 2.678 ms CE 由哪些传输构成（NS §24.4，D16）。
3. **MILP 缺少跨边的 CE 排队。**
   - DAG 行只取 "copy" 和 "compute" 忙碌；copy_src 只出现在 T ≥ Σ 行（`ir_c/milp.py:148, :182, :190`）。
   - `cu` 只对 whole-first 读者存在，并取各设备的最小值（D14，NS §22.1、§22.6）。D14 的反事实只解释了 C5 MILP 最优解 S1 − MILP 差距的一部分；**UNVERIFIED**：剩下的 3,069.8 µs 是否来自跨设备的 copy_src / copy FIFO（NS §22.7）。
   - D15 的 first-slot share 规则在检查 1 就失败并回滚；用户决定静态 MILP 不再加 CE 队列行，重排依靠 S1 对池和全部 start 做（NS §23.5）。
4. **每个 skeleton 一个 variant。** local digit 和 zigzag 在定价时按第一个 slot 的计算决定（`ir_c/factored.py:138-171`）。这被接受为近似；两个吸收式 zigzag start 因此高于它们专家自己的 S1（NS §21.3、§24.2）。因子化编码整体不保证 MILP ≤ S1（`ir_c/factored.py:1-2`）。
5. **保留的数据边 stream 行在倾斜的 plan 上不成立。** 在 rows2 读法下，未融合的 op 上 4,904 次评估中有 1,425 次违反（最差 −3,777.8 µs，ring 的 einsum27 → elementwise28）。原因是无 zigzag 的因果注意力的设备倾斜，以及 domino 的 chunk 流水。T3 仍然成立（NS §17.3、§18.2）。
6. **op 级同步的 S / F 是松弛。**
   - lag 按 `Pair.latest` 聚合，是假设而非证明（NS §11.3(e)）。
   - mini plan 的 lag 在上游不均衡、或后读者复用前读者已取的 box 时，可能超过 S1（NS §16.1）。
7. **pairwise 模型对多读者 class 不精确。** lowering 允许后读者复用前读者已取的数据；S1 把同一 step 的多读者 move 合成一组；relay 按读者转发。这些在 MILP 中都按读者分别定价（NS §9.4，`ir_c/test_search.py:13-20`）。
8. **只有无收缩融合，carry 关闭**（`common/cost.py:600-605`）。harness 只执行不融合的 plan（HN "Not verified"）。
9. **没有内存约束。** MILP 不建内存行，S1 只报告峰值（plan of record）。
10. **因子化 consumer merge 的盲区。** 一个输出同时在 mesh 维上和时间上 partial 时，时间部分的折叠不定价，是低估（NS §12.8）。
11. **harness 覆盖面窄。** 只执行 C2（`h100/execute.py:990`）、flat mesh（子组 NCCL 和子组 all-to-all 抛 `NotImplementedError`，`:626, :888`）、不融合 plan，NCCL 只支持 all-to-all、all-gather、reduce-scatter（`:627-634`）。C5 的 plan 没有在 GPU 上执行过。C7 的 decode 注意力在 runtime 中无法以这些形状运行（HN §8.12）。
12. **表的缺口。**
    - GEMM 的操作数 relayout（einsum27 比裸 GEMM 多 +41–52 µs）无法用 legacy 的 (M, N, K) schema 表达，提出了两种方案，都未实现（HN §8.4、§8.9）。
    - 把 tile 量化到 128 的近似检查失败，未采用（HN §8.11）。
    - 注意力 piece 的屋顶线兜底不能推广到全空间（中位 1.57 倍，最多 8 倍低估），因此全空间实测行是搜索的前提（HN §8.10）。现在全空间的 regional 调用都已实测，兜底计数为 0（HN §8.12）。
13. **IR C 的表达力边界**（NC §8.1）：
    - 没有斜向 / 波前时间，没有非均匀块；
    - shift 没有起始偏移（collective-matmul 的 reduce-scatter 环多走一跳）；
    - 没有延迟 merge，没有重算；
    - 通信执行器不在语法里；
    - 跨 family 的 kernel group 不由生成器枚举（搜索中由 f 提供）；
    - 显存只能通过 hoist / stream 间接控制；
    - shift 需要空间 digit；
    - MLA 的 packed q_a ⊕ kv_a 不能按分量切分（NC §11.2(b)）。
14. **实现选择的粒度。** S1 和 MILP 都只把归约 class 翻到 NCCL，非归约组永远走 CE（NS §13.1）。harness 执行过的部分非归约 NCCL 实现在新规则下落在空间之外（NS §13.3）。
15. **求解池很窄。** PoolSearchMode 0 在 C5 上只留下 6 个解（NS §21.5）。

---

### A.13 文档与代码不一致（代码为准）

1. **CM §6、§10**：说每台设备只有两条有序队列（计算流和 copy engine），并说"源端 不计……没有争用"。代码对每个 CE move 还占用 `("copy_src", src)`（`common/cost.py:640`），MILP 也有 copy_src 引擎行（`ir_c/milp.py:138, :147-148`）。CM 第 5 行的更新横幅只提到 §4.3–4.4 已改。
2. **CM §1、§2.4、§2.5、§8 与 plan of record**：说 "h100 没有 attention 表"，`leaf_measured.jsonl` 只有 3 行，`noncausal_attention_eff` 为 1.0，注意力全部按屋顶线定价。现在表中有 57,448 行（A.6.1），`Blocks._call` 先用实测行；按 HN §8.12，eff 为 0.7200（本报告未重算）。
3. **CM §1 的 GEMM 行数**：只写了 70 + 288 + 288 行，没有 e4a478a 追加的 165 行 legacy 行。"M 取 1 到 16384" 与网格实际的 M ∈ {1…32} 不符（legacy 行为 16…32768）。
4. **CM §9 的 MILP 表**：仍写"S_{k+1} ≥ S_k"、"CE 的前缀 / 区间累积下界"和按 lowering 顺序的计算流串行行。代码（D9 起）删除了这些行，stream 行只保留有数据边的相邻对，并改为 DAG 行 dagc / dagp / dags / dagi（`ir_c/milp.py:59-83, :157-244, :462-486`）。
5. **CM 中的行号**（例如 `cost.py:373-386, 390-403, 627-656`）已过期，对应位置现在是 `:553-566, :569-584, :820-849`。
6. **NS §1 的表**：写"realization: faster per group"、timeline 为计算流加 copy engine。同一文件 §13 和代码已经改为 CE 优先加 class 级翻转（`common/cost.py:852-883`），并加了 copy_src。
7. **plan of record** 有几处与代码不同：
   - 权重起点含 `None`（读者在哪放哪）和全复制；代码 `param_options` 只有 1/N（`ir_c/space.py:256-267`，NS §12.2）。
   - 实现方式"取较快者"；代码见第 6 条。
   - 解池"PoolSearchMode = 2"；`d4_solve.py:76` 用 0。
   - pipe 用 indicator；代码是线性 big-M 行，没有 indicator（`ir_c/factored.py:898-901`）。
   - "h100 没有 attention 表"（见第 2 条）。
8. **NC §6.1–6.2**："big-M: only the pipeline indicators …, via Gurobi indicator constraints"。代码不用 indicator，用带紧 M 的线性行（`ir_c/milp.py:1-4`；两份 build 日志中 `general_constraints` 都是 0）。
9. **NC §2.1 的权重计数**："1 (where read) + prod_u (1 + #non-inner axes) placements"。代码 `param_options` 只返回 1/N 起点，没有 "where read"，也没有空的全复制（`ir_c/space.py:256-267`）。
10. **NC §1.2 的规则表**只列 C0–C8。lowering 还抛 C9（融合组的三种情况，`ir_c/lower.py:137-138, :159-160, :203-214`）。NC 中引用的 `lower.py` 行号（如 `:149-166`、`:168-180`、`:189-217`）也已漂移。
11. **`h100/execute.py` 的模块 docstring**：
    - 写"the CE nodes into it (one per move group and receiver)"，但 S1 现在每个 move 一个 CE 节点（`common/cost.py:638-641`）；
    - moves 只描述了 `nccl:all-to-all`，代码还执行 `nccl:all-gather` 和 `nccl:reduce-scatter`（`:629-632`）。
12. **`ir_c/milp.py` 模块 docstring**：
    - 第 7 行写可选 op 规则为 "D12"，`price.optional_ops` 现在是 D13 的精确规则（`ir_c/price.py:87-93`）；
    - 第 84-85 行写"Pool: PoolIgnore on every variable but the op options and G'"，这只在 `MILP.solve` 中设置（`:565-569`），搜索流水线 `d4_solve.py` 不调用 `solve`，也不设 PoolIgnore。
13. **`ir_c/factored.py` 模块 docstring**："Timeline (FMILP): CP3c's op-level rows …"，没有提到 FMILP 通过继承也建了 DAG 行（`ir_c/milp.py:149` 调 `_dag_rows`）以及 copy_src 引擎行。
14. **PM §4.3(c) 描述的 `leaf_impl`**："取实测行最小的 impl；没有任何行时退回 dispatch 默认"。代码给默认实现按 `op_time` 定价（实测行，否则模型），其他实现只按实测行定价，再取较便宜者（`common/cost.py:181-195`）。
15. **"可选 op" 的两种定义**：`count.py` 用一种（`ir_c/count.py:109-110`；NC §11.4 中 C5 为 25 个），搜索用 `price.optional_ops`（C5 为 30 个，NS §21.2）。NC §11.4 的规模表按前者计。

---

## 3. 实验与结果（一）：CP1–D8、H100 锚点与校准（B）

### B.0 范围、约定与时间线

本部分按时间顺序记录 IR C 搜索原型从开工到 D8 的每一个实验和检查点。代码在 worktree `AutoKernel/ir-c-search`，分支 `prototype/ir-c-search`（当前 HEAD c997961）。D9 及以后（`NOTES_search.md` §17 起）和系统设计由另一部分负责；这里只在理解实验所需时描述机制。

**缩写**

- `NS` = `proto/ir_study/ir_c/NOTES_search.md`
- `HN` = `proto/ir_study/h100_anchor/NOTES.md`
- `RS/` = `proto/ir_study/ir_c/results/search/`
- `R/` = `RS/h100_anchor/`，`R2/` = `RS/h100_calib/`（与 HN 的写法一致）

**数值标签**（每个数都标明来源）

- **[S1]**：S1 定价器的模型值（h100x8 的库表和模型），只用于排序。
- **[MILP]**：MILP 的目标值或其中的项，是 S1 的松弛，也是模型值。
- **[H100]**：8×H100 上的实测值。

**工作负载**

- C2：trace 出的 HF Llama-3-8B prefill 层的 attention 块，32768 tokens。
- C5：DeepSeek-V3 的 MLA attention 块（prefill；D_qk 192，D_v 128，见 HN §8.3）。
- mesh：flat 8（`{'u': 8}`）、2x4（`{'a': 2, 'b': 4}`）、4x2（`{'a': 4, 'b': 2}`）。精度 bf16。
- "fused"：无收缩算子按边融合；"unfused"：每个 op 一个自己的 kernel。

**计划书里的前提**（`/Users/wangkaijian/.claude/plans/prancy-juggling-bentley.md`）

- 用户 2026-12-07 说"先用 C 试一下结果"。用户当时的选择：
  - 融合按边做；
  - carry kernel 不开；
  - 先做 C2、C5；
  - 不和 IR-0 比。
- MILP 不建内存约束（用户 12-06 定）。
- 搜索成本先抽样估计，超过 1 小时的作业先报告再跑。

**日期**：git `--date=short` 显示的是提交者时区（-0600）的日期；NOTES 和日志头用的是 UTC。所以 NOTES 里写 "2026-12-09" 的工作，在 git 里显示为 2026-12-08。

**时间线**（`git log --format='%h %ad %s' --date=short`）

| 阶段 | commit | git 日期 | 来源 |
|---|---|---|---|
| CP1、CP2、CP2b | 760d195 | 2026-12-07 | NS §1–§8 |
| CP3 | 5638584 | 2026-12-08 | NS §9 |
| CP3b | 1dc33cd | 2026-12-08 | NS §10 |
| CP3c | f3b179b | 2026-12-08 | NS §11 |
| Step 3 第一轮（A/B/C） | a100e10 | 2026-12-08 | NS §12.1–§12.6 |
| Step 3 第二轮 | cb432af | 2026-12-08 | NS §12.7 |
| Step 3 第三轮 + D 的抽样估计 | fc82c0e | 2026-12-08 | NS §12.8–§12.9 |
| D2 | c278900 | 2026-12-08 | NS §12.10 |
| D3 | db5963b | 2026-12-08 | NS §12.11 |
| D4 | f318bd6 | 2026-12-08 | NS §12.12 |
| D5 | c08db05 | 2026-12-08 | NS §12.13 |
| H100 锚点（7 个 plan） | 909c70d | 2026-12-08 | HN §1–§7 |
| S1 文档 `common/COST_MODEL.md` | 29b5e5e | 2026-12-08 | — |
| H100 校准 | e4a478a | 2026-12-08 | HN §8.1–§8.10 |
| CE 优先的 move 实现方式 | 76397da | 2026-12-08 | NS §13 |
| 全空间 attention 表 | 317c844 | 2026-12-08 | HN §8.11–§8.12 |
| D6 搜索 | a592321 | 2026-12-08 | NS §14.1–§14.5 |
| C5 非 regional 行、CE 优先下重测（11 + 13 个 plan） | 14cf5a5 | 2026-12-08 | HN §8.12–§8.13 |
| D6：把 MILP 最优写成 plan o | db5ee35 | 2026-12-08 | NS §14.5 跟进 |
| held-out i 的诊断 | adb98a7 | 2026-12-08 | HN §8.14 |
| D7 | 09bfaa3 | 2026-12-08 | NS §15 |
| D8 | d3e7fdd | 2026-12-08 | NS §16 |

---

### B.1 CP1：S1 定价器，与 IR-0 的一致性（T1）、语义（T2），以及评审修正

**问题**：能不能写一个全尺寸 plan 定价器 S1（`common/cost.py`），给任何 IR 下降出的 `common.plan.Plan` 定价，并且逐项和 IR-0 的定价函数一致？

**设置**

- 分支从 d1c3e6a 拉出，结果在 760d195 提交。
- Python 只在 pro6000 上跑，单线程（开发时用过 `-n 8`）。不上 GPU，不用 Gurobi，不建 MILP。
- 机器表 `autokernel.price.machine.load("h100x8")`。
- 规模：`cost.py` 661 行（代码 492 行），`test_cost.py` 324 行（257 行）。
- 本节的时间全部是 **[S1]**。（NS §1、§3）

**S1 算什么**（只写理解实验需要的部分，NS §1）

- 每个设备一条计算流（compute、merge、NCCL）和一个 copy engine（CE，写入接收方），各自按 (step, plan position) 有序执行。
- 每个 move 组在 NCCL 和 CE 之间取**单独看较快**的一个。这是计划书"已知近似"里写明的近似。
- 关键设备上的 idle 拆成两部分：`wait_comm`（等传输）和 `wait_devices`（等别的设备）。两者之和精确等于 idle。

**T1：与 IR-0 一致**（NS §2，证据 `RS/cp1/tests.log`、`RS/cp1/attn_terms.log`）

| 检查 | 范围 | 结果 |
|---|---|---|
| 非 attention 块 == `op_time(g, op, Tiling)` | C2：ulysses、agkv、tpsp；C5：ulysses、tpsp、tpsp[absorb]、agkv[absorb]（flat 8，所有设备） | 精确 `==` |
| 按 head 切的完整因果 attention == `op_time` − 0.5×flops/tc + 精确的逐 piece 计算 | C2 / C5 naive（ulysses、tpsp） | rel 1e-12 |
| score-part attention（一个对角 piece）== `op_time` + 1 launch | C5 tpsp[absorb] | 精确 `==` |
| `_piece_compute` + region clear + regional merge == `_causal_piece_time`，逐个 ring step | C2、C5 naive，各 36 步 | rel 1e-12 |
| 每个写 partial 的 ring step：S1 step + accumulate fold == IR-0 `_library_compute` | C2、C5 naive，各 28 个 partial step | rel 1e-12；state 字节 `==` |
| Ulysses 的 Q/K/V/输出 all-to-all、AG-KV 的 K/V all-gather、TP 的 O 投影 reduce-scatter | C2 flat | NCCL == `lib_time`；CE == `copy_time`（不含它的 93.6 us merge pass） |
| 非因果 attention 块 == `op_time` | CP2b 的 C2 ulysses/agkv、C5 ulysses/agkv[absorb] | 精确 `==` |

**有意保留的差异**（NS §2）

- 按 head 切的完整 attention：
  - C2 `attention26`：S1 1259.8 us vs `op_time` 1222.4 us；
  - C5 `attention53`：6254.8 vs 6068.1 us；
  - 差异只在计算项（精确的 pair 数 + attn_waves 0.9697），分别 +37.3 / +186.7 us。
- ring 的 device 0（它唯一的块是完整块）：
  - S1 182.4 us vs IR-0 的 regional step + fold 313.3 us（C2）；
  - 868.1 vs 1376.4 us（C5）。
  - 每个 partial step 上 S1 与 IR-0 精确相等，accumulate fold 为 71.38 us（C2）/ 277.27 us（C5）。
- 没有复刻的部分：IR-0 的 1-D zigzag all-to-all re-pack。
- 当时 h100 **没有 attention 表**（attention 走屋顶线），只有 3 行实测 leaf（launch 下限 2.387 us）。这一条到 B.15 才改变。

**T2 与测试**（NS §3）

- 结果：`35 passed in 124.58 s`（`RS/cp1/tests.log`，日志里已核对）。
- 命令：`python -P -m pytest -v -s -p no:cacheprovider proto/ir_study/common/test_cost.py proto/ir_study/common/test_noncausal.py`，pro6000，Python 3.11.14。
- T2 断言：
  - 每个 task 恰好属于一个 node；依赖和资源顺序都被遵守；
  - makespan ≥ 最长依赖路径，也 ≥ 最忙的计算流；
  - `wait_comm + wait_devices == idle`；
  - RMSNorm（9 个 op）融成一个 kernel 时，makespan 正好下降融合节省的量：3.4478 → 3.2661 ms **[S1]**。
- 定价速度：一个全尺寸 plan 0.01–0.24 s（中位数 0.02 s，118 个 plan，`RS/cp1/sweep.log`）。

**评审修正的效果**（NS §4；修正前 `RS/cp1/test_cost_cp1_initial.log`，修正后 `RS/cp1/tests.log`；C2 flat 8，全尺寸，**[S1]**）

- Fix 1：完整的因果块不再计 regional clear 和 merge，改计输出拷贝。
- Fix 2：online-softmax 的 partial 用 fp32 state，fold 用 IR-0 的 accumulate fold。
- Fix 3：idle 拆分（不影响 makespan）。

| program | 修正前 | 修正后 | 变化 | 原因 |
|---|---|---|---|---|
| ulysses | 2.490 ms | 2.431 ms | −0.059 | Fix 1：完整的按 head 切 attention −59.5 us |
| agkv | 3.567 | 3.448 | −0.119 | Fix 1（device 7 的完整 query 块） |
| ring | 3.961 | 4.284 | +0.323 | Fix 2：device 7 上 accumulate fold 71.4 us × 7 |
| mercury | 3.267 | 3.231 | −0.036 | Fix 1 与 Fix 2 相抵 |
| tpsp | 3.750 | 3.691 | −0.059 | Fix 1 |
| usp（2x4，head_dim a） | 3.292 | 3.431 | +0.139 | Fix 2（merge 0.075 → 0.214 ms） |
| C5 tpsp | 11.752 | 11.521 | −0.231 | Fix 1 |
| C5 ring | 17.903 | 19.189 | +1.286 | Fix 2（merge 0.655 → 1.941 ms） |
| C5 agkv[absorb] | 42.249 | 42.249 | 0 | score-part 形式，不受影响 |

- Mercury 修正后有 1.601 ms idle，拆为 wait_comm 0.305 + wait_devices 1.296 ms：
  - device 0、2、4、6 跑两个 attention 块（busy 2.952 ms）；
  - device 1、3、5、7 只跑一个（busy 1.630 ms）。
- 五个程序的排序在修正前后都是 ulysses < mercury < agkv < tpsp < ring，只是 ring 落得更远。

**结论与下一步**：S1 在定义好的差异之外与 IR-0 逐项一致，可以给专家程序定价（CP2）。NS §7 留给 CP3 的待定项有两条：

- G' 改写（预计算常驻、合并 QKV）按签名精确匹配算作 catalog 之外；
- split_kv 是 decode 程序，却在 prefill 上定价。

---

### B.2 CP2：因果专家表（C2 / C5 × 三种 mesh）

**问题**：在同一个 S1 下，catalog 专家族、Mercury 和若干 catalog 外程序在全尺寸 C2 / C5 上各自多快？

**设置**

- 命令：`experts.py run cp2 causal`（760d195；`RS/cp2/experts.log`，`RS/cp2/C{2,5}_{8,2x4,4x2}.json`）。
- 共定价 160 个程序：
  - 每个 catalog 族带生成器的 knob：agkv / aglatent / ring / passq 的 zigzag；asynctp / domino 的 chunks 2 和 4；USP 按 head dim；carried ring 被排除（carry 关闭）。
  - Mercury，以及 C5 上它的 absorbed MLA 形式。
  - 预计算常驻的 absorbed 族。
  - catalog 外程序：heads_x_agkv、tp_x_sp、head_chunked_ulysses、cm_asynctp、ring_merged_qkv、column_split、split_kv。
- 不适用的：heads_x_agkv 和 tp_x_sp 在 flat mesh 上不适用（它们是 2-D 程序）；head_chunked_ulysses 在 C5 上不适用（C5 只有一个 head 轴）。
- 所有时间 **[S1]**，unfused。

**各 case 最佳**（NS §5）

| case | mesh | 程序数 | 最佳 | 最佳 catalog 族 | Mercury（名次） | 最慢的族（其最佳 knob） | 族间差距 |
|---|---|---|---|---|---|---|---|
| C2 | 8 | 25 | head_chunked_ulysses 2.351 ms（outside） | ulysses 2.431 | 3.231（6） | domino chunks=4 9.377 | ×3.86 |
| C2 | 2x4 | 31 | head_chunked_ulysses 2.351 | ulysses 2.431 | 3.223（8） | domino chunks=4 9.377 | ×3.86 |
| C2 | 4x2 | 31 | head_chunked_ulysses 2.351 | ulysses 2.431 | 3.231（9） | domino chunks=4 9.377 | ×3.86 |
| C5 | 8 | 23 | ulysses 11.069 | ulysses 11.069 | 15.169（7） | ring[absorb] zigzag 38.586 | ×3.49 |
| C5 | 2x4 | 25 | ulysses 11.069 | ulysses 11.069 | 15.092（7） | ring[absorb] zigzag 38.586 | ×3.49 |
| C5 | 4x2 | 25 | ulysses 11.069 | ulysses 11.069 | 15.169（9） | ring[absorb] zigzag 38.586 | ×3.49 |

**C2 flat 8 节选**（NS §8.1，**[S1]**，ms；分解在关键设备上）

| 名次 | program | makespan | compute | merge | NCCL | CE | wait comm | wait dev |
|---|---|---|---|---|---|---|---|---|
| 1 | head_chunked_ulysses | 2.351 | 2.210 | 0.059 | 0 | 0.354 | 0.081 | 0 |
| 2 | ulysses | 2.431 | 2.186 | 0 | 0 | 0.301 | 0.244 | 0 |
| 4 | agkv zigzag | 2.566 | 2.187 | 0 | 0 | 0.425 | 0.299 | 0.080 |
| 6 | mercury | 3.231 | 1.630 | 0 | 0 | 0.344 | 0.305 | 1.296 |
| 7 | agkv | 3.448 | 3.264 | 0 | 0 | 0.367 | 0.183 | 0 |
| 9 | ring zigzag | 3.572 | 2.877 | 0.500 | 0 | 0.594 | 0.195 | 0 |
| 11 | passq zigzag | 3.639 | 2.895 | 0.341 | 0 | 2.188 | 0.403 | 0 |
| 13 | tpsp | 3.691 | 2.311 | 0 | 0.724 | 0.748 | 0.656 | 0 |
| 19 | ring | 4.284 | 3.784 | 0.500 | 0 | 0.378 | 0 | 0 |
| 22 | cm_asynctp | 4.917 | 2.307 | 0.416 | 0 | 2.769 | 2.193 | 0 |
| 23 | domino chunks=4 | 9.377 | 4.164 | 0 | 0 | 1.482 | 1.956 | 3.256 |
| 25 | split_kv | 17.625 | 5.281 | 0.341 | 0 | 3.524 | 8.439 | 3.563 |

**C5 flat 8 节选**（NS §8.1，**[S1]**，ms）：

- ulysses 11.069、cm_asynctp 11.284、tpsp 11.521、column_split 12.944；
- aglatent zigzag 14.316、ring zigzag 14.751、mercury 15.169、agkv zigzag 16.071；
- ring 19.189、agkv[absorb] zigzag 24.462、tpsp[absorb] 25.683、ring[absorb] zigzag 38.586、agkv[absorb] 42.249、ring[absorb] 56.368。

**2-D 专属程序**（NS §8.1，**[S1]**）：

- usp：2x4 上 head_dim=b 3.173；4x2 上 head_dim=a 2.964。
- heads_x_agkv：2x4 3.399，4x2 3.067。
- tp_x_sp：2x4 3.616，4x2 3.789。
- Mercury：2x4 3.223。

**读法**（NS §5，全为 **[S1]**）

- 1-D 族（对每个 mesh 维都用 `over(mesh, ...)` 写）在三种 mesh 上价格相同；只有 2-D 专属程序在三种 mesh 上价格不同。
- zigzag 对每个因果 context-parallel 族都有帮助：C2 agkv 3.448 → 2.566，ring 4.284 → 3.572；C5 ring 19.189 → 14.751。
- C5 上 absorbed prefill 形式比 naive 慢 2–4 倍（每个 head 在 32K key 上的宽度为 576 / 512），对 prefill 来说符合预期。

**一处修正**：CP2 返工时读代码发现 attention 速率里驻留（内存）项的一个 bug（query 轴被切后 K 的每 key 字节数），已修复。修复前后 CP2 的数字完全相同（NS §7，`RS/cp2/experts.log` 与第一次运行对比）。

**结论**：C2 上 head-parallel 族最好（head_chunked_ulysses 2.351，ulysses 2.431）；C5 上 ulysses 最好（11.069）。以上全部是 unfused 的模型值。

---

### B.3 CP2b：非因果消融

**问题**：把因果 mask 去掉之后，排序怎么变？这是一个消融实验，不是工作负载结果。

**设置**

- `common/noncausal.py` 的 `uncausal(g)` 做三件事：
  - 每个 Mask 节点换成它的操作数；
  - 清掉 op spec 的 `causal`；
  - 去掉轴上的 `causal` 标记。
- 命令：`experts.py run cp2b noncausal`、`experts.py compare cp2 cp2b`（`RS/cp2b/`）。
- 共 127 个程序，即 CP2 的 160 个减去 33 个 zigzag 变体（没有因果轴时 zigzag 不合法）。
- 验证：`test_noncausal` 共 12 个测试，包含在 B.1 的 35 个里。
- 全部 **[S1]**。

**结果**（NS §6）

| case | mesh | 最佳（非因果） | 最佳族 | Mercury（名次） | 最慢的族 | 族间差距 | 因果时的差距 |
|---|---|---|---|---|---|---|---|
| C2 | 8 | head_chunked_ulysses 3.582 ms | agkv 3.601 | 3.809（6） | asynctp chunks=4 4.983 | ×1.38 | ×3.86 |
| C2 | 2x4 | head_chunked_ulysses 3.582 | agkv 3.601 | 3.825（9） | asynctp 4.983 | ×1.38 | ×3.86 |
| C2 | 4x2 | head_chunked_ulysses 3.582 | agkv 3.601 | 3.809（9） | asynctp 4.983 | ×1.38 | ×3.86 |
| C5 | 8 | ulysses 17.225 | ulysses 17.225 | 18.107（4） | ring[absorb] 61.179 | ×3.55 | ×3.49 |
| C5 | 2x4 | ulysses 17.225 | ulysses 17.225 | 18.121（4） | ring[absorb] 61.179 | ×3.55 | ×3.49 |
| C5 | 4x2 | ulysses 17.225 | ulysses 17.225 | 18.107（6） | ring[absorb] 61.179 | ×3.55 | ×3.49 |

C2 的非因果 domino（10.315 ms）无法归类，所以 C2 非因果的族间差距没有算它。catalog 自带的 domino 生成器只读每个 chunk 的 key 前缀，造不出非因果 C2 plan。

**名次变化**（C2 flat，两边都定价了的 19 个程序；NS §6、§8.3）

- context-parallel 族上升：agkv 5 → 2，passq 11 → 7，ring 13 → 9。原因是因果 mask 造成的负载不均消失了：AG-KV 最后一个设备的工作量约为平均的 1.9 倍。
- head / tensor-parallel 族下降：ulysses 2 → 4，Mercury 4 → 6，tpsp 7 → 12，asynctp 9/10 → 14/15。
- head_chunked_ulysses 保持第 1。
- C5 的前三（ulysses、cm_asynctp、tpsp）不变。

**下一步**：CP3（S3 MILP）。

---

### B.4 CP3：精确 MILP（S3），C2 flat 8

**问题**：用精确的 interface class 编码 IR C 的空间，Gurobi 能不能解？MILP 是不是 S1 的下界（T3）？

**设置**

- 版本：HEAD 760d195 加上未提交的文件，提交为 5638584。
- 环境：Python 和 Gurobi 13.0.3 只在 pro6000 上跑，Gurobi 最多 8 线程（测试里 4 线程），不上 GPU。
- 新代码：`ir_c/price.py` 291 行、`ir_c/milp.py` 364 行、`ir_c/search.py` 266 行、`ir_c/test_search.py` 178 行。
- 计划书 S3 包含用户的评审意见。
- 时间全部是 **[S1]** 或 **[MILP]**。（NS §9）

**精确编码的规模**（NS §9.5，`RS/cp3/sizes_C2_8.{json,log}`）

| 量 | 值 |
|---|---|
| op（G' 覆盖整个 e-graph）/ skeleton / digit tuple | 34 / 30,754 / 1,469,162 |
| option（kernel own 的 family） | 17,910,643 |
| skeleton 级 option | 257,750 |
| skeleton 级 need class | 76,626 |
| (producer class, need class) pair，skeleton 级 | **141,251,440**（最大的一项：attention 输出 → O 投影，9,721 × 8,041 = 78.2e6） |
| option 定价估计 | ~4,338 CPU-s |
| pair 定价估计（每个 class 抽 20 个 pair，中位数 0.026 s） | ~4.89e6 CPU-s（约 57 CPU-天） |

**结论 1**：精确编码太大，按停止规则**没有**在生成空间上搜索。

**T3**（NS §9.4，`RS/cp3/tests.log`：32 passed，日志里已核对）

- 对 25 个评估程序（其中 4 个另带搜索模式 MILP 选的融合，共 21 条融合边）：每个 op 每设备的计算、融合节省、每个 class 的传输、引擎总和都等于 S1（rel 1e-7）。
- 唯一例外是 cm_asynctp 的一个 class：S1 把三个读者同一 step 的 relay 合成一组，MILP 每设备多算 63.5 us。
- MILP ≤ S1 在全部 32 个上成立。
- MILP / S1 比值：
  - ring、fsdp+ring、ring_merged_qkv：1.000；
  - ulysses：0.908（2.208 / 2.431 ms）；
  - head-chunked Ulysses 0.966，Mercury 0.903，zigzag AG-KV 0.853，TP+SP 0.922；
  - domino 0.737–0.791，cm_asynctp 0.576；
  - 随机程序 0.725–0.783。
- 差距的来源：关键路径一次只看一条边，资源行只看 busy 总和，都看不到 copy engine 把 Q、K、V 的 all-to-all 串行排在 attention 前面（ulysses：S1 wait_comm 0.244 ms），也看不到等搭档设备（Mercury：wait_devices 1.296 ms）。

**流水线检查（受限空间）**（NS §9.6，`RS/cp3/C2_8_experts.{json,log}`）

这个空间是有意限制的：每个 op 只取 25 个评估程序用到的族，共 177 个 option、1,193 个 pair。它不是 CP3 的搜索。

| 项 | 值 |
|---|---|
| 变量（binary）/ 行 + indicator | 2,948（299）/ 4,447 + 118 |
| 定价 / 建模 / 求解 | 18.3 s / 0.4 s / 3.1 s（8 线程） |
| 状态 / 目标 / 界 / gap | optimal / 1.873 ms / 1.873 ms / 0.00% **[MILP]** |
| pool / 不同签名 | 200 / 28（200 个全部在最优值上） |
| S1 重排后第 1 | 2.238 ms **[S1]**，"outside"：einsum9 在 query head 上分 2 个 chunk 循环，其余为 zigzag AG-KV |
| T4（小实例 check） | ok，error 2.1e-16 |

- **目标在顶端是平的**：`pool_depth.py` 要了 5,000 个 pool 解，它们分布在 1.8732–1.8749 ms，只有 149 种不同的 option 赋值，没有一个含 Ulysses attention。
- 所以 ulysses + 融合（MILP 1.940 / S1 2.102 ms，来自 T3）进不了 pool。
- 加上融合后 S1 低于 CP2 最佳（2.351）的有两个：ulysses + 融合 2.102、受限空间的选择 2.238 **[S1]**。

**融合环**（NS §9.8）：在随机程序上，MILP 的融合会产生 S1 排不出的 kernel 组。seed 0 有 1114 个 task 排不进去。计划书规定的下降后检查能抓到它，但 MILP 本身不阻止。

**下一步**：NS §9.7 给主会话列了 A–E 五个选项：

- A：在定价时解析掉 local digit；
- B：skeleton 级编码；
- C：列生成；
- D：pool 多样性；
- E：更紧的松弛。

主会话随后发出 CP3 跟进（步骤 1–3），即 CP3b。

---

### B.5 CP3b：修融合环、融合版专家基线、带串行计算流的 MILP

**设置**：HEAD 5638584 加未提交改动，提交为 1dc33cd；pro6000，Gurobi 13.0.3，≤ 8 线程，不上 GPU。全部为模型值（NS §10）。

**步骤 1(a)**：`lower.py` 把一个融合组当作一个单元逐 slot 发射。20 个随机程序 × 2 种融合规则，都没有环（`RS/cp3b/fusion_cycles.log`；CP3 时 seed 0 有环）。

**步骤 1(b) 融合版专家基线**（NS §10.3，**[S1]**，ms）

| 变体 | case | mesh | 不融合最佳（CP2） | 融合后最佳 | ulysses：不融合 → 融合 | Mercury：不融合 → 融合 |
|---|---|---|---|---|---|---|
| 因果 | C2 | 8 / 2x4 / 4x2 | head_chunked_ulysses 2.351 | head_chunked_ulysses 1.999 | 2.431 → 2.102 | 3.231 → 2.903（2x4：3.223 → 2.895） |
| 因果 | C5 | 8 / 2x4 / 4x2 | ulysses 11.069 | cm_asynctp 10.356 | 11.069 → 10.705 | 15.169 → 14.805（2x4：15.092 → 14.728） |
| 非因果 | C2 | 三种 | head_chunked_ulysses 3.582 | head_chunked_ulysses 3.231 | 3.662 → 3.334 | 3.809 → 3.481（2x4：3.825 → 3.497） |
| 非因果 | C5 | 三种 | ulysses 17.225 | cm_asynctp 16.512 | 17.225 → 16.861 | 18.107 → 17.743（2x4：18.121 → 17.758） |

每个程序的融合边数：

- C2：21 条（RMSNorm 9 个 op，两条 RoPE 链各 7 个 op）；ring + merged QKV 27 条。
- C5：42–46 条；ring + merged QKV 51 条。

**步骤 2：串行计算流**

- MILP 里每设备的 S / F；每条边、每对设备 (e, d) 有门控的前驱行。
- 每设备的计算流按下降顺序排。
- 途中被 T3 或 sandbox 发现的三处修正：
  1. lag 要按 (e, d) 计，不能按单个设备计；
  2. tail 行要带上 forward 链；
  3. 融合 op 的首/末 task 要减去融合节省。

**T3**（`RS/cp3b/tests.log`，32 passed）：MILP / S1 明显变紧。

| program | S1 ms | MILP / S1 CP3 | MILP / S1 CP3b |
|---|---|---|---|
| ulysses | 2.431 | 0.908 | 0.963 |
| ulysses fused | 2.102 | 0.923 | 0.978 |
| agkv zigzag | 2.566 | 0.853 | 1.000 |
| tpsp | 3.691 | 0.922 | 1.000 |
| mercury | 3.231 | 0.903 | 0.975 |
| cm_asynctp | 4.917 | 0.576 | 0.604 |
| domino chunks 2 / 4 | 11.452 / 9.377 | 0.737 / 0.791 | 0.773 / 0.791 |

**Sandbox**（177 个 option；`RS/cp3b/run_C2_8_experts.log`，日志里已核对）

- 模型：5,830 个变量（2,705 binary），7,291 行 + 6,824 个 indicator。
- 求解 245.2 s，T 1.959 ms **[MILP]**，gap 0。
- pool 200 个，T 在 1.959–1.964 ms，只有 23 种不同的 op-option 赋值，对应 63 个签名。
- S1 重排第 1：1.999 ms **[S1]**（MILP / S1 0.980）。它的 attention 按 head 并行，O 投影在 query head 上分 2 个 chunk 循环，三条链都融合。这和最佳融合基线 head_chunked_ulysses + 融合同为 1.999。

**验收没过，停在步骤 3 之前**

- 验收标准是"S1 重排后 ulysses + 融合在前 5"。
- ulysses + 融合：MILP 2.057 ms，排在每个 pool 解（1.959–1.964）之后；S1 2.102 ms，排在重排后 20 个里的 17 个之后（1.999–2.090）。
- 原因：sandbox 里有同一 head-parallel 族更好的 plan，不是松弛把它藏住了。
- 要让 pool 覆盖到它，pool 需要伸到最优值之上约 98 us。
- PoolIgnore 没有让 pool 在 op option 上变得不同（`pool_ties.log`）。

**下一步**：主会话的 CP3c 请求：在 op 级重新编码时间线，用 big-M 行，不用 indicator。

---

### B.6 CP3c：op 级时间线，big-M 行，零 indicator

**设置**：HEAD 1dc33cd 加改动，提交为 f3b179b。S1 和 `lower.py` 都没变（sha256 与 CP3b 相同）。不加 copy-engine 串行化。全部为模型值（NS §11）。

**Sandbox 对照**（同一空间、同一机器、Gurobi 13.0.3、8 线程、PoolSearchMode 2、PoolSolutions 200、TimeLimit 1800，各跑一次；NS §11.4）

| | CP3b（每设备、门控、indicator） | CP3c（op 级、big-M） |
|---|---|---|
| 变量 / binary | 5,830 / 2,705 | 2,873 / 224 |
| 行 / indicator | 7,291 / 6,824 | 5,032 / 0 |
| 根松弛（us） | 1866.604（比最优低 4.7%） | 1919.949（低 1.8%） |
| 节点 / simplex 迭代 | 75,188 / 49,786,172 | 7,975 / 142,243 |
| 找到最优 / 证明最优 | ~65 s / 231–235 s（读日志） | 0.42 s / 2.91 s（callback） |
| Gurobi 运行时间；定价 + 建模 + 求解 | 245.18 s；266.0 s | 3.60 s；22.3 s |
| MILP 最优 T **[MILP]** | 1.9585 ms | 1.9542 ms |
| pool T 范围；不同赋值；签名 | 1.9585–1.9643；23；63 | 1.9542–1.9573；37；88 |
| 前 20：S1 范围 **[S1]**；MILP / S1 | 1.999–2.168；0.903–0.980 | 1.955–2.061；0.948–1.000 |
| ulysses + 融合（MILP / S1） | 2.057 / 2.102，不在 pool | 2.057 / 2.102，不在 pool |
| head_chunked_ulysses + 融合（MILP / S1） | 未算 / 1.999，不在 pool | 1.979 / 1.999，不在 pool |

**T3**（`RS/cp3c/tests.log`，32 passed，日志里已核对）

- 与 CP3b 相比：19 个相等，12 个变低（变松），1 个变高（cm_asynctp 0.604 → 0.779）。
- **我写的第一版 lag 聚合在 3 个程序上 MILP > S1**（`t3_first_rule.log`）：
  - passq 5.371 vs 4.174 ms（+28.7%）；
  - fsdp+passq 5.371 vs 4.187（+28.3%）；
  - mercury 3.337 vs 3.231（+3.3%）。
- 原因：tail lag 从一个比最晚设备更早结束的生产者设备开始量，却加到了 F_p（最晚设备的结束时刻）上。
- 修改后的规则只从 mini plan 里**最后结束的**生产者设备开始量 lag。在 passq 上，attention → O 投影的 lag 从 1823.1 us 变成 412.0 us；S1 中对应的间隔是 412.1 us。
- NOTES 明确写明：这个修改后的规则**是一个假设，不是证明**。它在 32 个 T3 程序和 20 个重排 plan 上成立。是否应该把第一版的失败当作停止点，由主会话决定（NS §11.1 第 3 条、§11.7）。

**Sandbox 结果**（NS §11.6）

- 第 1 名 S1 1.955 ms **[S1]**，低于两个融合基线。
- 它是 head-chunked Ulysses + 融合，区别是：K 的 RoPE 链放在 head-parallel 布局上（在 K all-to-all 之后），并且 K 投影权重起始时分片。
- 前 20 名相对 1.955 ms 多出的时间，正好等于各自的 wait comm 列（7–106 us）。这些是 CE 上的排队，MILP 只看到 busy 总和。

**下一步**：主会话的 step-3 请求，A–D 四项依次做（CE tie-breaker 已改为 1e-3 × CE_max）。

---

### B.7 Step 3 第一轮：A CE tie-breaker、B 1/N 权重、C 分解（factored）编码

**设置**：HEAD f3b179b 加改动，提交为 a100e10；pro6000，Gurobi 13.0.3，≤ 8 线程；1/N 基线用了 8 个进程。S1 和 lower.py 没变。全部为模型值（NS §12）。

**A：CE tie-breaker**（NS §12.1，`RS/step3/a/`）

- 搜索目标改为 T + 1e-3 × CE_max + EPS × traffic。

| | CP3c | A |
|---|---|---|
| 根界；节点；运行时间 | 1919.949 us；7,975；3.60 s | 1920.327 us；10,536；4.37 s |
| 前 20 的 S1 范围 **[S1]** | 1.955–2.061 | 1.955–2.114 |
| 前 20 中 Spearman（目标，S1） | 无定义（目标是常数） | −0.047 |

- 结论：CE busy 总和看不到排队，所以目标在前 20 内不能给 S1 排序。权重没有调。

**B：1/N 权重**（NS §12.2，`RS/step3/b/b_baseline.log`）

- `space.param_options` 只返回 1/N 起始放置：没有全复制，也没有"在读的地方放"。
- 公平基线：每个评估程序都按 §10.3 融合，再枚举它读的权重的 1/N 起始组合（每个程序 16 种，ring + merged QKV 4 种）。共 388 个 plan，8 个进程 14 s。

| program | 最佳 1/N S1 ms **[S1]** | §10.3 ms | 变化 |
|---|---|---|---|
| head_chunked_ulysses | 2.065 | 1.999 | +0.065 |
| ulysses / fsdp+ulysses | 2.161 / 2.161 | 2.102 / 2.161 | +0.059 / 0 |
| agkv zigzag | 2.407 | 2.348 | +0.059 |
| mercury | 2.961 | 2.903 | +0.059 |
| tpsp、column_split | 3.422 | 3.422 | 0 |
| cm_asynctp | 4.648 | 4.648 | 0 |
| split_kv | 16.066 | 16.066 | 0 |

- 1/N 规则让 sequence-parallel 程序多付一次权重 gather（+59 us），tensor-parallel 程序不受影响。
- **C2 flat 8 的 1/N 专家基线是 head_chunked_ulysses + 融合，2.065 ms [S1]**：q、k、v 投影 KV-heads/8，o 投影和 RMSNorm 权重 e/8。

**C：分解编码**（NS §12.3，`RS/step3/c_experts.log`、`c_diagnose.log`）

- x 按 (skeleton, merge rule, 每个输入的 route) 取；local digit 和 zigzag 在定价时解析掉。
- y 按 (producer key, need key) 取。
- 时间结构按 route 选：relay 和本设备 fold 是单边项，stream 边用 pipe credit。
- 时间线沿用 CP3c 的 op 级行。
- 只在 x 固定为各评估程序时运行，没有在它的空间上搜索。

| program | MILP ms | MILP / S1（程序） | MILP / S1（resolved） |
|---|---|---|---|
| ulysses | 2.057 | 0.978 | 0.978 |
| ring、ring zigzag | 2.938 | 0.740、0.902 | 0.984 |
| agkv、agkv zigzag | 2.153 | 0.667、0.917 | 0.926 |
| **passq、passq zigzag** | 4.179 | **1.083、1.257** | **1.044** |
| **mercury** | 2.783 | 0.959 | **1.157** |
| head_chunked_ulysses | 1.979 | 0.990 | 0.990 |
| **cm_asynctp** | 12.005 | **2.583** | **2.583** |
| domino chunks 2 / 4 | 7.419 / 5.812 | 0.750 / 0.733 | 同左 |

- "resolved" 是分解后的 option 所代表的程序，它的 attention 更均衡。S1 也确认 resolved 更快：ring 3.969 → 2.987 ms，agkv 3.230 → 2.326，Mercury 2.903 → 2.404 **[S1]**。
- **MILP > S1 的原因**：一个 partial 输出在生产者的 time digit 还在跑的时候就被 merge（chain merge，或者在输出轴上随时间产生的 consumer-merge piece）；而 producer key 用的是不计时的代表来定价。这样 merge 和生产者的重叠就丢了。例如 cm_asynctp 的 chain lag 为 8,262 us，而 S1 中 add 在 O 投影最后一个 task 之后 666 us 就开始。
- 按本轮规则，这条规则不在这里改。主会话的选项见 NS §12.4。

**测试**：T3 32 passed，每行都与 CP3c 相同（`tests/t3.log`）。

**下一步**：用户的决定（第二轮）：

- 去掉 CE tie-breaker 和 EPS traffic 项，搜索目标改为 min T；
- 对计时的 partial 输出采用 merge tail 规则。

---

### B.8 Step 3 第二轮：min-T 目标、merge tail 规则（又停在 D 之前）

**设置**：基于 a100e10，提交为 cb432af；证据 `RS/step3/c2/`、`RS/step3/tests/t3_min_t.log`。T3 32 passed，每行与 CP3c 相同（NS §12.7）。

**检查结果**（`c2/c_experts.log`；格式为 MILP / S1，前一轮 → 本轮）

| program | 程序 | resolved |
|---|---|---|
| passq、passq zigzag | 1.083 → 0.843，1.257 → 0.978 | 1.044 → 0.812 |
| **asynctp chunks 2** | 0.968 → **1.978** | 0.942 → **1.925** |
| **asynctp chunks 4** | 0.963 → **1.963** | 0.965 → **1.967** |
| **mercury** | 0.959 → 0.880 | 1.157 → **1.062** |
| cm_asynctp | 2.583 → 0.914 | 2.583 → 0.914 |

- 通过：cm_asynctp 和每个 passq 变体。
- 没通过：Mercury resolved（1.062），以及上一轮通过的 asynctp。
- 原因（`c2/c_diagnose.log`）：
  - asynctp：我为 consumer merge 选的 fold 位置（第一个贡献者）把整个输出都 fold 在 device 0 上，导致 T ≥ 它的 CE 总和 5,837.8 / 5,889.7 us，而 S1 中是 1,403.5 us。
  - Mercury：我对 step 的理解是"fold + 它等的那次 move"，这不是 F_p 之后的下界。
- 规则没有改，停止。选项见 NS §12.7。

---

### B.9 Step 3 第三轮：检查通过；D 的抽样估计超过 1 小时（停止）

**设置**：基于 cb432af，提交为 fc82c0e；证据 `RS/step3/c3/`、`RS/step3/d/`（NS §12.8–§12.9）。

**规则**（按用户的决定实现）

- 计时的 partial 输出做 chain merge 时，tail 只取一步本地 fold。
- 跨 mesh 维的 consumer merge 放回 y 上，带一个 slot 的 tail。
- 只在时间上 partial 的 consumer merge，作为本地 fold 留在 x 上。

**检查**（`c3/c_experts.log`）：每个程序在两列上都 ≤ 1.00。例如：

- asynctp chunks 2：0.968 / 0.942；
- mercury：0.815 / 0.985；
- passq：0.745 / 0.718。

**D 抽样发现的一个缺陷（已修）**：搜索模式的最大融合行和 FMILP 的 time-class 行互相矛盾，sample 的 MILP 不可行（IIS 在 `d/first_estimate_infeasible_sample/`）。修复后 T3 32 passed，c_experts 数字不变。

**D 的成本估计**（`d_estimate.py`；2% 抽样，seed 0：624 个 skeleton，5,141 个 option，去支配后 1,650 个，9,016 个 pair；NS §12.9）

| 量 | 值 |
|---|---|
| skeleton / 去支配前 option / 去支配后（估计） | 30,754 / 257,750 / ~82,700 |
| pair | 22,350 ... 821,591 |
| option 定价 | 2,669 s |
| pair 定价（每个 pair 7.7 ms） | 179 ... 8,379 s |
| 粗略求解：sample 的 MILP | 300 s 到时限：incumbent 2.490，界 2.429，gap 2.47% |
| **合计** | **3,271 ... 11,681 s（55 min ... 3.2 h）**，`RS/step3/d/*.json` 的 `total_lower` / `total` 已核对 |

按"超过 1 h 先报告"的规则，全空间没有跑。

---

### B.10 D2：用 16 个进程给全空间定价并建模（不求解）

**设置**：基于 fc82c0e，提交为 c278900。用户批准在 pro6000 上用 8–16 个定价进程，实际用 16 个。不限制无收缩算子（主会话的决定）（NS §12.10）。

**一致性**：2% 样本用 1 个进程（121.4 s）和 16 个进程（14.3 s），每个字段都相等，skyline 剪枝与成对定义保留的 option 相同（`d2_identity.log`）。

**全空间**（`d2_price.log`）

- 30,754 个 skeleton，257,750 个 option，去支配后 62,633 个。
- 462 个 producer key 加 2,905 个 chained 布局；980 个 need key；113,099 个 pair。
- 定价总墙钟 288.3 s；主进程峰值 RSS 4.10 GiB。

**MILP（建好，没解）**：230,894 个变量（63,162 binary），328,720 行，16,609,431 个非零元，0 个 general constraint。

**专家 MIP start**：全部 25 个都能映射，固定后都可行（每个 1.5–2.6 s）。每个 start 相对它专家的 1/N S1 都 ≤ 1。相对 start 所代表的程序，有三个 > 1：

- ulysses 1.007；
- tpsp / column_split 1.025；
- Mercury 1.031。

这三个都是因为支配换掉了 option。

**下一步**：求解由用户决定；计划为专家 start、MIPGap 0.02、TimeLimit 3600。

---

### B.11 D3：全空间求解

**设置**：基于 c278900，提交为 db5963b。按用户的设置（NS §12.11，`RS/step3/d3/`）：

- 25 个 1/N 专家 start 作为 multi-start；
- MIPFocus 1，PoolSearchMode 0，PoolSolutions 200；
- TimeLimit 600，MIPGap 0.01，Threads 8。

**S1 第 1 名能否打败 1/N 专家基线（2.065 ms）？不能。**

- S1 第 1 名就是 head-chunked Ulysses 的 start 本身：MILP 2.034，S1 2.081 ms **[S1]**，比基线 2.0648 ms 慢 15.95 us（0.77%）。
- 原因：start 把专家的 Q/K/V 投影 option 换成了支配它们的 option，S1 给这些 option 定价时多 4 次 launch，多 16 us 的通信等待。
- 搜索找到的新 plan（MILP 1.900–1.975 ms）在 S1 中全部更慢：2.264–2.717 ms，MILP / S1 0.74–0.85。它们的 CE 忙 0.77–1.20 ms，等通信 0.35–0.64 ms。

**求解过程**

- 根 LP 1823.522 us（barrier）；根节点在 150 s 完成。
- 503.0 s 时 gap 0.996% ≤ 1%，status 2，9,335 个节点；最终 T 1.9004，界 1.8807 **[MILP]**。
- Gurobi MaxMemUsed 5.58 GB，进程峰值 RSS 7.02 GiB。
- pool 19 → 18 个签名。

**重排后 Spearman（MILP T, S1）= 0.127**（18 个；该值出自 NS §12.12 的对照表。`d3/d3_solve.log` 里没有这一行；用 NS §12.11 四舍五入后的表重算得 0.128）。MILP 在 pool 内对新 plan 的排序与 S1 相反：MILP T 最低的 1.900 在 S1 中排第 13（2.557）。

---

### B.12 D4：CE 区间下界行、按 slot 数的支配，带 start 和不带 start 各解一次

**设置**：基于 db5963b，提交为 f318bd6；墙钟 33 min（NS §12.12）。

**改动**

- CE 区间行：
  - 前缀行：F_k ≥ 在 F_k 之前结束的 CE 秒数；
  - 区间行：F_k − S_j ≥ 在 S_j 之后开始、F_k 之前结束的 CE 秒数。
  - 共新增 448 个变量、5,161 行。
- 支配向量的第一个分量改为 slot 数。去支配后 option 变为 64,080 个。

**有效性**

- T3 32 passed；5 个程序变紧（如 cm_asynctp 0.779 → 0.998）。
- c_experts 全部 ≤ 1.00（最大 0.997）。

**两次求解**（`d4/starts/`、`d4/nostart/`；Spearman 在两个 `d4_solve.log` 中已核对）

| | D3 | D4 带 25 个 start | D4 对照，不带 start |
|---|---|---|---|
| 重排 pool 的 S1 第 1 名 **[S1]** | 2.081 ms（head-chunked 的 start） | 2.256 ms（搜索出的） | 2.276 ms（搜索出的） |
| 打败 2.065？ | 否 | 否 | 否 |
| Spearman（MILP T, S1） | 0.127（18） | 0.502（20） | −0.118（15） |
| 搜索 plan 的 MILP / S1 | 0.74–0.85 | 0.658–0.855 | 0.607–0.871 |
| 最终 T / 界 / gap / 状态 **[MILP]** | 1.9004 / 1.8815 / 0.996% / optimal | 1.9021 / 1.8832 / 0.995% / optimal | 1.9038 / 1.8772 / 1.40% / time limit |
| 求解秒数 | 503 | 429 | 600 |

- 带 start 时，start 本身掉出了重排：MILP T 最低的 20 个全是搜索出的 plan。所以基线（head-chunked 的 start，MILP 2.034，S1 2.065）没有被 S1 重新定价。
- CE 区间行几乎没有抬高根界（+0.1 us）。
- 对照组的第一个启发式 plan 被 S1 拒绝：它的融合组里有 Merge 任务（见 D5 第 3 条）。

---

### B.13 D5（只诊断）：搜索出的 plan 的通信等待从哪来

**设置**：基于 f318bd6，提交为 c08db05；`d5_diag.py`（`RS/step3/d5/d5_diag.log`）。规则、行、S1 都没改。

**1. 关键路径按类别拆分**（us，各列之和等于 S1 makespan）

| plan | MILP T **[MILP]** | S1 **[S1]** | 关键设备上的 compute / merge | (i) 路径上的传输延迟 | (ii) CE 排队 | (iii) 其他设备 |
|---|---|---|---|---|---|---|
| A（D4 带 start 第 1） | 1.917 ms | 2.256 ms | 213.6 | 289.8 | 232.9 | 1,519.4 |
| B（D4 不带 start 第 1） | 1.904 | 2.276 | 322.2 | 275.7 | 329.6 | 1,349.0 |
| C（D3 的 MILP 最优） | 1.900（D4 模型里 1.961） | 2.557 | 213.6 | 324.5 | 544.9 | 1,474.6 |

- (ii) 主要是 O 投影的权重 gather 排在接收方 CE 队列的前面。原因有两层：
  - lowering 把 move 放在源数据出现的第一个 step，所以 1/N 权重在 step 0–7 就发出 gather；
  - S1 按 plan 顺序服务 CE 队列。
- (i) 中 attention 输出 → O 投影这条边：S1 路径上是 119.7 / 104.8 / 104.8 us，而 MILP 的 blocking lag 是 0。原因是 blocking lag 取的是对读者设备的最小值。

**2. 反事实**：把每个 CE 队列改为按需求顺序。

- A：2.256 → 2.136 ms；B：2.276 → 2.163；C：2.557 → 2.317 **[S1]**（`d5_diag.log` 已核对）。
- 结论：等待中约 1/3 来自发出顺序，其余来自 pair lag 低估的路径延迟。
- CE 行在后段没有绑定：到最后一个 op 的区间行有 1,429 / 1,440 / 1,483 us 的余量。
- 更正：`d5_diag_first_run.log` 的 slack 列实际列出的是最大的余量，而不是标签写的最小余量。

**3. 被拒绝的 plan**：融合组里一个 rowwise op 在被切的轴上做归约，它的 chain merge 落进了融合 kernel，而 S1 拒绝含 Merge 的多任务 kernel。没有修。

---

### B.14 H100 锚点：S1 对 7 个 C2 plan 的排序 vs 8×H100 实测

**问题**：S1 对 C2 flat 8 plan 的排序，和真实 H100 执行的排序一致吗？这是用户 2026-12-08 批准的计划。

**设置**（HN 开头、§2，以及 "How the harness executes a plan" 和 "Environment and reproduction" 两节）

- 工作负载：C2 全尺寸，flat 8，bf16，1/N 权重起始（gather 计入时间），unfused。
- 版本：S1 在 HEAD db5963b 定价；GPU 运行在 HEAD c08db05；提交为 909c70d。
- 机器：AWS 8× H100 80GB HBM3 SXM，NV18 all-to-all，driver 620.70.10，最大 SM 时钟 1980 MHz。
- 软件：torch 2.15.0+cu132（**偏离**：为与 pro6000 一致，固定了这个版本），transformers 5.22.2，cuDNN 9.26.0，NCCL 2.30.7，FA3 3.0.1。
- harness（`h100_anchor/execute.py`）：
  - 每个设备按 S1 自己的 timeline node 执行：计算流一条，CE 一条 copy stream，顺序与 S1 相同；
  - 依赖与 S1 的 node 依赖逐个核对相等（`Executor.check_deps`）；
  - attention 用 cuDNN；
  - 有步长的 box 用 `cuMemcpy2DAsync`（**偏离**，新机制）；
  - CE node 内按源错开拉取（**偏离**）。
- 计时：一个 iteration 一个 CUDA graph，3 次预热 replay，7 个 trial × 每个 20 次连续 replay，取最慢的 rank；报告中位数 [min, max]。空 iteration 为 8.1–8.3 us。

**7 个 plan**

| plan | 程序 |
|---|---|
| a | D3 的 S1 第 1 名（unfused） |
| b | CP3c 第 1 名（K RoPE 在 all-to-all 之后） |
| c | head_chunked_ulysses |
| d | ulysses |
| e | agkv zigzag |
| f | ring zigzag |
| g | mercury（catalog） |

**正确性**：对 fp32 参考的相对误差 1.63e-2（d、g）/ 1.64e-2（其余）；bf16 单卡参考本身与 fp32 差 2.054e-2。

**计时**（HN §4，`R/timing/timing.log`；`R/summary.log` 已核对）

| plan | S1 ms **[S1]** | 实测 ms **[H100]**（中位数 [min, max]） | 实测 / S1 | S1 名次 | 实测名次 |
|---|---|---|---|---|---|
| a | 2.342 | 4.139 [4.117, 4.145] | 1.77 | 2 | 5 |
| b | 2.312 | 3.942 [3.923, 3.953] | 1.70 | 1 | 4 |
| c | 2.364 | 3.879 [3.861, 3.889] | 1.64 | 3 | 2 |
| d | 2.444 | 3.705 [3.686, 3.720] | 1.52 | 4 | 1 |
| e | 2.566 | 3.915 [3.903, 3.921] | 1.53 | 5 | 3 |
| f | 3.572 | 4.792 [4.780, 4.804] | 1.34 | 7 | 6 |
| g | 3.245 | 4.870 [4.821, 4.892] | 1.50 | 6 | 7 |

**Spearman（实测, S1）= 0.393**（`R/summary.log` 第 66 行）。

- 预期的 "(a) < (c) < (d) < ring / mercury" 不成立：a、c、d 之间是反的（d 3.705 < c 3.879 < a 4.139）。
- ring 和 mercury 相对 S1 也对调了。

**偏差的来源，按组件分**（HN §1、§5、§6；nsys 加微基准，**[H100]** vs **[S1]**）

1. **小 head chunk 的 attention 效率**：S1 认为两个 2-head chunk 等于一个 4-head 块（2 × 0.633 = 1.266 vs 1.260 ms）。实测分块的 cuDNN leaf 为 2 × 0.956 = 1.912 vs 1.712 ms。cuDNN leaf 在每个块上都是 S1 屋顶线的 1.20–1.51 倍。
2. **S1 按接收方汇总 CE 时间看不到的通信**：
   - head-chunked 的 o_proj 权重 gather 每组 230 us，S1 是 65.4 us（×3.5）；
   - hot-source gather 慢 1.75–1.95 倍；
   - all-to-all 慢 1.17–1.32 倍；
   - 关键设备 CE busy：a / b / c 为 1.11–1.16 ms，d 为 0.71 ms。
3. **chunk 循环的 launch / 布局开销**：elementwise（主要是 RoPE 链）在每个 plan 上都是 S1 的 1.57–1.67 倍。
4. **ring vs Mercury**：Mercury 的 wait devices 从 S1 的 1.30 ms 变成实测 2.53 ms 的 idle。

**不是原因的**：NCCL（0.84–1.00 倍于表）；未分块形状上的 GEMM 表（einsum9 实测 172 vs S1 177 us）；RMSNorm 链；merge（1.06 倍）。

**微基准**（HN §6，`R/micro/micro.{json,log}`；没有拟合任何参数，也没有改表）

- attention：leaf / S1 块 1.20–1.51；FA3 piece / cuDNN piece 0.71–0.92。
- CE：o_proj chunk gather 3.51–3.53 倍；按 plan 顺序拉取比错开拉取慢 1.4–2.5 倍。
- NCCL rotation（8 MiB）：120.4 us vs S1 50.5 us（S1 对 rotation 选了 CE，所以不进入任何 plan）。
- 并发：GEMM 4096³ 单独 178.6 us，与 NCCL all-to-all 并发时慢 1.21 倍，与 CE 拉取并发时慢 1.045 倍。
- 第一次微基准运行（`micro_run1_superseded.*`）已被替换：它的 CE 干扰源按 rank 顺序拉取。

**交叉检查 IR-0 执行器**（HN §7）

- Ulysses：只有整层的 IR-0 plan，运行 5.106 ms [5.051, 5.114] **[H100]**，它自己预测 4.115 ms **[IR-0 模型]**。同一个 cuDNN leaf 在两个执行器上差约 10%，原因未查明。
- Ring：没有做出来。需要 monkey patch 或新脚本，等待用户决定。

**未验证**（HN "Not verified"）：

- fused kernel、2-D mesh、C5、整层；
- 其他执行器实现；
- 跨次运行的方差：每个 plan 只在一次运行里计时。

**下一步**：校准，即协调者的步骤 1–4。

---

### B.15 校准循环（HN §8.1–§8.10）：库算子表进 S1、修 harness、重新定价、held-out

**设置**

- 证据在 `R2/`，每个日志带 `run.sh` 头（`R2/version.txt` = HEAD 29b5e5e 加 git status）；代码提交为 e4a478a。
- 每个新系数都来自独立的库微基准（`calib_micro.py`），不从 plan 计时推导。plan 计时只用作验收检查。
- 每组计时跑一次，7 个 trial × 20 次 replay，取最慢的 rank 的中位数。

另一处变更：`common/COST_MODEL.md`（29b5e5e 写成）后来加了 "2026-12-09 更新" 一段：

> H100 校准（`e4a478a`）后 attention 按实测 piece 行定价、CE 按 `peer_ce_2d` 表和 `copy_src` 源端队列定价、实现方式改为 CE 优先；§4.3–4.4 已改，§1–§2.5 中屋顶线和 `peer_ce` 曲线的描述只在没有实测行时作为兜底成立。

#### B.15.1 步骤 2：a / b / c 上的 idle 来自 harness 自身的开销加 copy 队列顺序，不是 NCCL

**方法**：`idle_trace.py` 给每个 graph-replay 活动打上它的 S1 node，找出每个计算队列 node 之前的间隙，以及绑定这个间隙的依赖。

**锚点 trace，device 0，[H100]**（`R2/step2/*_anchor_idle0.log`，已核对）

- c：间隙和 475.4 us，加 barrier 74.5 us；
- a：761.4 + 93.5 us；
- d：460.3 + 26.3 us。

**c 上的原因**（HN §8.2）

- (iii) harness 开销一：每个有远端消费者的生产者，在计算流上用一个 `cuStreamWriteValue32` 写 7 个对端 flag。每次 3.28 us（最慢的 rank），每个生产者约 24 us。每个 CE node 用 7 次单独的 wait，每次 2.85 us。批处理后每个 op 只要 1.37 / 0.92 us（`R2/memop_probe.log`，已核对）。
- (iii) harness 开销二：2-D 拷贝分解没有合并嵌套维，o_proj 权重 gather 被拆成每组 56 次拷贝，实测 354–415 us，S1 是 65.4 us。
- (i) FIFO copy 队列推迟了 q 权重的第 2 个 chunk（einsum9 前的间隙 204.5 us）和 K 的 all-to-all（attention 前的间隙 151.9 us）。
- (ii) NCCL 不适用：唯一的 NCCL op 是很小的 RMSNorm 权重 all-to-all。

**修复**（`execute.py`）

- wait 按 node 批处理（`cuStreamBatchMemOp`）；
- flag 写入移到一条单独的 **signal stream** 上，在 node 的 event 之后，一次批量写；
- 合并嵌套维，结果记为 `timing_corrected`；
- 再按计时访问分组 tile，结果记为 `timing_v2`，这是正式记录的测量。

这些是测量的修正，plan 本身没有改。v2 中 c 仍然在等的，是 attention 等 Q / K 的 all-to-all（156.7 us），这一项 S1 有定价。

**这条 signal stream 后来的副作用**（HN §8.14，见 B.21）：每个设备一条按序执行的 signal stream 使得 plan i 的 126 个远端依赖里有 5 个在生产者结束后 40–108 us 才发出信号，延迟和为 423 us；d 上为 0（`R2/i_diag/*_hol.log`，已核对）。

#### B.15.2 步骤 1(a)：attention 调用

- **枚举**（`attn_calls.py`，pro6000，48 个进程，2120 s）：C2 / C5 × 三种 mesh 的 IR C 空间里共有 **57,405 个不同的库调用**：
  - C2 37,682，C5 19,723；
  - 对角 195，全块 57,210；
  - （`R2/attention/attn_calls.log`，已核对）。
- **抽样估计**：160 个随机调用在 8 卡上用 36.5 s，按"每个调用每卡约 1.1 s"推得全空间约 2.1 h（不扣固定成本则 3.6 h）。超过 1 h，所以当时没测。
  - **这个估计后来被更正**（HN §8.11，见 B.17）：1.1 s/调用是把 C5 的加载时间除以每卡 20 个调用得来的；实际每个调用 0.085 s，全空间约 11 min。
- **实际测了**：7 个 plan 的 21 个不同调用，加 held-out plan 里另外的 4 个，共 25 行，追加到 `tables/h100/leaf_measured.jsonl`。
- C5 用 cuDNN 跑是正确的：相对 fp32 SDPA 误差 2.0e-3（因果）/ 2.3e-3（`R2/attention/c5_cudnn_check.log`）。当时表里还没有 C5 的行。
- **`cost.py` 的改动**：每个 piece 对应一次库调用，先查实测行，否则用屋顶线（会计数）；runtime 单独发射的 kernel（region clear、LSE merge、输出拷贝）作为 `stream_time` 项保留。

#### B.15.3 步骤 1(b)：GEMM

- 分块后的投影形状在旧表里没有行（LeafTable 按 FLOPs 从最近的 (N, K) 行缩放）。
- **新增 165 行旧 schema 的 GEMM 行**：(N, K) ∈ {512, 1024, 2048, 4096}² 去掉 (4096, 4096)，M 16–32768，用 `torch.mm` 计时（`R2/gemm/gemm.json` 的 `rows.table` 有 165 行，e4a478a 的 diff 为 `leaf_tables.jsonl` +165）。
- 裸 GEMM 是 S1 的 0.98–1.14 倍 **[H100]/[S1]**。
- 例外是 **einsum27（o_proj）**：plan 里实际运行的 leaf 比裸 GEMM 多 +41 us（a）/ +52 us（d）每次调用。多出的是一个 SM elementwise kernel 加一次 32 MiB 的 device 内拷贝，也就是算子输入/输出的布局变换。
- 旧的 (M, N, K) schema 表达不了这个布局变换，所以**没有加行**，只作为提议（HN §8.9）。
- 对"eager 里 einsum 0.63–0.68 vs 0.50 ms"的回答：graph replay 中 GEMM kernel 本身是 0.461 / 0.443 / 0.438（a / b / c）vs 0.434 ms（d），S1 是 0.442。多出的部分来自 chunk 循环的 launch 间隙和 einsum27 的布局变换。

#### B.15.4 步骤 1(c)：copy engine

- **新表 `peer_ce_2d.jsonl`：125 行**。row 字节取 {contiguous, 256 B ... 1 MiB}，总字节 4 KiB ... 64 MiB；每行都是每个 rank 从其他 7 个错开拉取，减去 barrier（`R2/ce/ce2d.log`："125 rows"，已核对）。
  - 行宽几乎没有影响：从 1 MiB 起每类都在 contiguous 的 7% 以内，64 KiB 时在 14% 以内。
  - contiguous 与拟合曲线 `peer_ce` 的对比：1 MiB 8.2 vs 6.6 us；64 MiB 186.2 vs 183.6 us。
- **源端竞争**（已批准）：每个 move 一个 CE node，同时占用 `("copy", dst)` 和 `("copy_src", src)` 两个队列。用 `R2/ce/fan.json`（42 行）验证：
  - 一个接收方拉 k 个源：接收方队列模型是实测的 1.01–1.19 倍。
  - k 个接收方同时拉一个源：串行源队列模型**在 16 MiB 以下罚得过重**。k = 7 时：
    - 1 MiB：模型 80.4 vs 实测 23.9 us（3.4 倍）；
    - 4 MiB：121.3 vs 82.5（1.47 倍）；
    - 16 MiB：331.3 vs 306.2（1.08 倍）。
  - 模型值 = 7 × 单接收方时间，例如 7 × 11.48 = 80.4，与 fan.json 一致。
  - 提议改用实测的按 fan-out 分的表，**没有实现**。
- **拉取顺序**：一个 move 一个 CE node，按 `(step, group's first task, (src − dst) mod W, plan position)` 排序；harness 发射时用同样的顺序。

#### B.15.5 重新定价与 Spearman（HN §8.1，`R2/reprice/reprice_anchor.log` 已核对）

| plan | S1 旧 **[S1]** | S1 新 **[S1]** | 锚点实测（909c70d）**[H100]** | 修正后实测 **[H100]** | v2 实测 **[H100]** | v2 / S1 新 |
|---|---|---|---|---|---|---|
| a d3_winner | 2.342 | 3.342 | 4.139 | 3.762 | 3.704 | 1.11 |
| b cp3c_k_rope_after_a2a | 2.312 | 3.114 | 3.942 | 3.707 | 3.644 | 1.17 |
| c head_chunked_ulysses | 2.364 | 3.113 | 3.879 | 3.733 | 3.653 | 1.17 |
| d ulysses | 2.444 | 3.050 | 3.705 | 3.607 | 3.599 | 1.18 |
| e agkv_zigzag | 2.566 | 3.294 | 3.915 | 3.862 | 3.862 | 1.17 |
| f ring_zigzag | 3.572 | 4.255 | 4.792 | 4.785 | 4.775 | 1.12 |
| g mercury | 3.245 | 4.129 | 4.870 | 4.749 | 4.738 | 1.15 |

"S1 新"是冻结后的 S1，按 harness 实际执行的 move 实现方式定价（`realized=`）。

| 对比 | Spearman |
|---|---|
| v2 实测 vs S1 新（**正式记录**，目标 ≥ 0.85） | **0.929** |
| v2 实测 vs S1 旧 | 0.750 |
| 锚点实测 vs S1 旧（B.14） | 0.393 |
| S1 新，但去掉 `copy_src` 源端资源（打了补丁的副本） | 0.857 |
| S1 新，自己选实现方式（它会把 harness 用 CE 跑的一些组改到 NCCL） | 0.679 |

- S1 新的顺序：d < c < b < e < a < g < f；实测：d < b < c < a < e < g < f。
- d 排第一：**是**；a、b、c 都在 d 之后：**是**。
- 7 个 plan 中用屋顶线定价的 attention piece：0。

**S1 新的关键设备分解 vs v2 nsys**（ms；HN §8.1，`R2/nsys_v2/<plan>_split.{log,json}`），以 d 为例：

- **[S1]**：compute 2.744，idle 0.292，CE busy 0.722。
- **[H100]**：wall 3.613，SM busy 3.070（GEMM 0.434，attention 1.792，other 0.838），idle 0.462，CE busy 0.722。

#### B.15.6 测试（HN §8.7）

- 校准前（HEAD 29b5e5e）：23 passed（`R2/tests/test_cost_head.log`）。
- 校准后：17 passed，6 failed（`R2/tests/test_cost.log`）。T2 全部通过。
- 6 个失败都是 T1 的相等性检查，原因是输入换成了校准值。把每项在进程内切回原值后，S1 与 HEAD 的 S1 完全相等（rel diff 0，`R2/tests/t1_diff.log`）。例如：
  - 实测的 4-head leaf 比屋顶线多 +559.6 us，IR-0 的 `op_time` 现在也取这一行（1791.74 us）；
  - CE 从 `peer_ce_2d` 取：122.6 vs 104.7 us。
- 测试文件没有改（不在允许修改的文件里）。按设计，T1 与 IR-0 的相等性对这些检查不再成立。

**副作用**（HN §8.6）

- IR-0 对完整的 4-head C2 因果 leaf 的定价从屋顶线 1222.4 us 变成 1791.74 us。
- `noncausal_attention_eff` 从 1.0 变成 0.7721，即每个用屋顶线定价的非因果 attention 慢 1.30 倍。

#### B.15.7 步骤 4：held-out plan（S1 冻结；`R2/heldout/`）

| plan | S1 ms **[S1]** | 实测 ms **[H100]**（p10–p90） | 实测 / S1 | S1 compute / merge / NCCL / CE / wait comm |
|---|---|---|---|---|
| h fsdp_ulysses | 3.142 | 3.907（3.882–3.920） | 1.24 | 2.744 / 0 / 0.217 / 0.492 / 0.181 |
| i passq_zigzag | 4.133 | 5.829（5.798–5.940） | 1.41 | 3.467 / 0.341 / 0.109 / 2.520 / 0.216 |
| j tpsp | 4.396 | 5.356（5.352–5.359） | 1.22 | 2.890 / 0 / 0.833 / 0.674 / 0.674 |
| k asynctp_chunks4 | 4.553 | 6.228（6.216–6.269） | 1.37 | 2.917 / 0 / 1.109 / 0.806 / 0.527 |
| l d4_winner | 3.693 | 4.341（4.314–4.350） | 1.18 | 3.015 / 0 / 0.014 / 0.824 / 0.630 |

- held-out 5 个：**0.900**；全部 12 个：**0.944**；held-out 去掉 k：0.800；12 个去掉 k：0.927（`R2/heldout/spearman.log` 已核对）。
- k 每个 iteration 在 rank 0 上有 224 次 harness 布局拷贝（harness 的存储 tile，不是 plan 本身的）。
- h 的 task 与 d 相同（已核对），只是权重 gather 用 NCCL all-gather。
- 12 个 plan 的正确性：相对误差 1.63–1.65e-2。

#### B.15.8 主会话的评审（HN §8.10）

**屋顶线兜底不能迁移到搜索空间**（`R2/review/fallback_check.log`）

- 在从全空间抽的 160 个调用上，实测 / 屋顶线：
  - C2 中位数 1.57（p90 4.53，max 8.46）；
  - C5 中位数 1.31（p90 2.14，max 4.34）。
- 在 12 个 plan 的全块 piece 上是 1.00–1.04，因为 `noncausal_attention_eff` 本身就是这几行的 FLOP 加权平均。
- 结论：如果直接接进 MILP，没测过的块会被低估 1.3–1.9 倍（最多 8 倍），从而偏向没测过的分解。**全空间的 attention 行是搜索的前提，不是可选项。**

**实现方式的选择已经端到端测过（h vs d）**

- h 的 plan JSON 与 d 只有 `"name"` 不同。
- h 跑的是 S1 自己逐组的选择（几个组用 NCCL）；d 跑的是 CE。
- 实测 3.907 vs 3.599 ms（+8.6%）**[H100]**；S1 3.142 vs 3.050 ms **[S1]**。
- S1 自己给自己的选择定价也比全 CE 慢：b 3.631 vs 3.114，c 3.491 vs 3.113。
- 缺陷在"单独看取较快者"这个规则：被选的 NCCL 跑在计算流上。NCCL 表本身没问题。
- 注意：v2 中的 d 并不完全是 CE。它的 RMSNorm 权重组仍是 `nccl:all-to-all`（HN §2、§8.13；`reprice_anchor.log` 中 d 的 NCCL 为 0.014 ms）。严格全 CE 的 d 后来测得 3.640 / 3.655 ms（B.18 / B.20）。

**待决定的提议**（HN §8.9）：

- einsum27 的布局变换行；
- 用 fan-out 表代替串行的 `copy_src` 队列；
- `price(realized=)` 是没有经过批准的新关键字（**偏离**）。

**下一步**

- 用户（经协调者）批准了 CE 优先的实现规则（B.16）；
- 主会话把全空间 attention 行列为前提（B.17）。

---

### B.16 CE 优先的 move 实现方式：S1 和 MILP 用同一个 option 集（NS §13）

**问题与决定**：用户批准的规则（协调者，2026-12-09），基于 e4a478a，提交为 76397da。理由是 h vs d：3.907 vs 3.599 ms **[H100]**。

**规则**（NS §13.1）

- S1 先把每个组都放在 CE 上回放一遍。
- 然后对每个归约类（reduce-scatter / all-reduce）逐个尝试 NCCL：完整回放的 makespan 下降就保留，重复到没有翻转能改善为止。
- 非归约组从不翻转。
- **翻转单位是一个 tensor class，不是一个 group**（偏离任务的字面要求）：MILP 的一个 pair 只有一个实现方式 binary。
  - 在 11 个 plan 上，只有 k 受影响：按 class 4.192 ms，按 group 4.155 ms **[S1]**（`RS/step3/realization/group_flip.log` 已核对）。
- MILP：每个带归约组的 pair 加一个 binary `yr ≤ y`。
- `copy_src` 引擎：e4a478a 之后每次建 MILP 都报 `KeyError: ('copy_src', d)`（在原样的 e4a478a 上也复现）。修法是每个设备加一行 T ≥ copy-source busy 之和。

**验证 1：新规则下重新定价**（NS §13.2，`summary.log` 已核对）

注意：这里的"实测"是**旧实现方式**下的测量（v2 和 held-out），只有 S1 是新的。

| plan | S1 ms **[S1]** | 实测 ms **[H100]** | 归约类 → NCCL |
|---|---|---|---|
| a | 3.373 | 3.704 | 0 |
| b | 3.145 | 3.644 | 0 |
| c | 3.100 | 3.653 | 0 |
| d | 3.036 | 3.599 | 0 |
| e | 3.294 | 3.862 | 0 |
| f | 4.255 | 4.775 | 0 |
| g | 4.115 | 4.738 | 0 |
| i | 4.133 | 5.829 | 0 |
| j | 4.287 | 5.356 | E_000036 reduce-scatter |
| k | 4.192 | 6.228 | 无（仍为 CE） |
| l | 3.724 | 4.341 | 0 |

- Spearman：7 个 **0.929**；4 个 **0.400**；11 个 **0.909**。
- 4 个从 0.800 降到 0.400，是因为 k 落到了 j 之下。k 若按它执行时的实现方式定价（4.553），顺序又回到 l < i < j < k。
- k 的 CE 实现方式从未测过。
- 7 个 plan 按执行时的实现方式定价，与 R2 的结果逐位相等。所以新数字只在实现方式上不同。

**验证 2**（NS §13.4）

- T3：29 passed，3 failed（tpsp、tpsp fused、column_split）。失败的是传输项相等性检查，不是下界检查：MILP 选 CE（yr = 0），而 S1 的全 plan 搜索选了 NCCL。
- 把 yr 固定为 S1 的选择后（`t3_realization.log`），所有检查都成立，例如 tpsp：3.897 / 4.287，0.909 **[MILP]/[S1]**。
- yr 自由时，MILP ≤ S1 在全部 32 个上成立。
- c_experts：25 个程序都能建模求解，没有 MILP / S1 > 1（最大 0.972）。

**验证 3**：`common/test_cost.py` 在 e4a478a 上和改动后结果相同：都是 17 passed、6 failed，且是同样的 6 个。T2 的输出变化：C2 ulysses 3.032 → 3.036 ms，C2 tpsp 4.383 → 4.287 **[S1]**。

**待决**（NS §13.6）：

- 翻转单位用 class 还是 group；
- T3 在实现方式不一致时怎么比较传输项；
- MILP 在 tpsp 上偏好 CE；
- held-out 的 0.400 比较的是 harness 并没有跑过的实现方式；
- COST_MODEL §4.3 已过时。

---

### B.17 全空间 attention 表（HN §8.11–§8.12）

**动机**：B.15.8 的评审结论。提交为 317c844（57,405 行）和 14cf5a5（C5 非 regional 的 32 行，以及记录）。

**去重前提的检查，结果失败**

- 前提：把全块 piece 的行数或 key 数向上取整到 128，可以把调用数从 57,405 个降到 16,344 个全块 + 195 个对角 = 16,539 个（`R2/attention/quant_calls.log`，已核对）。
- 检查：对 200 个行数或 key 数不是 128 倍数的全块 piece，在同一个 rank 上先后测精确形状和取整形状（C2 130 个，C5 70 个；这类 piece 共 40,892 个）。
- 结果（`quant_summary.log` 已核对）：取整 / 精确的中位数 0.9719，p10 0.8984，p90 1.0061，min 0.8933，max 1.1150；只有 104 / 200 在 3% 以内。
  - C2 key 不对齐时，取整后约快 10%；
  - C5 两个方向都有失败（最差 64 head，rows 32 → 128，keys 800 → 896：21.62 → 24.11 us）。
- 不采用，也没有试别的取整方式。

**每个调用的成本（更正）**

- 每个调用平均 0.085 s：setup 0.003、cuDNN plan 构建 0.047、5 次 graph 计时采样 0.034。
- 之前的 "1.1 s/调用" 是把 C5 的加载时间（14.4 s）除以每卡 20 个调用得来的。
- 估计：57,405 / 8 × 0.085 s + ~35 s ≈ 11 min。

**批量测量**（`R2/attention/space.log`："attention: 691 s, 57405 rows"，已核对）

- 8 卡，691 s，0 个错误，57,405 个不同的 key。
- 兜底检查（`fallback_space.log` 已核对）：
  - 全部 57,405 个调用走 `Blocks._call`，`Blocks.fallback` = 0；
  - 24 个抽样 skeleton chunk 共 4,844,959 个块（C2 1,995,013，C5 2,849,946），fallback 也是 0。
- `noncausal_attention_eff`：0.7721 → 0.7200。
- 原来的 25 行重测：新 / 旧中位数 0.9994（0.9786–1.0137）。

**整层**：C4 / C6 与 C2 / C5 的 regional attention 相同，没有集合之外的调用。

**非 regional attention**

- C5 / C6 的四个 score-part 因果替代形式，共 32 个不同调用：用 `sdpa_math_parts` 测完，每个调用 45 ms（1 个 query head）到 22.6 s（128 head），共 712 s，0 个错误，得到 32 行。
- C7 的 868 个 decode 调用：runtime 的 leaf 在这些形状上报错（cuDNN SDPA `IndexError`；`ValueError: not enough values to unpack`），**没有测，没有加行**。

---

### B.18 CE 优先规则下重测 11 个 plan（HN §8.13 第一部分）

**设置**

- plan 在 76397da（计时用）和 317c844（带集成表，作为 S1 的正式值）各生成一次。两次的 S1 node 和实现方式相同，所以一次计时对两者都适用。
- 实现方式的变化：
  - 每个 plan 的 `layer_input_layernorm_weight`：nccl:all-to-all → ce；
  - i：k / v 权重的 all-gather → ce；
  - j：cos / sin → ce（它的 reduce-scatter 仍为 NCCL）；
  - k：cos / sin 和 4 个 reduce-scatter → ce。
- 一次运行，11 个 plan，同一批 8 张卡，v2 harness，02:36:31–02:38:24 UTC。全部正确（1.63–1.65e-2）。

**结果**（`R2/realization_retime/summary.log` 已核对）

| plan | S1 ms **[S1]** | 实测 ms **[H100]**（p10–p90） | 实测 / S1 |
|---|---|---|---|
| a | 3.400 | 3.742（3.708–3.750） | 1.10 |
| b | 3.171 | 3.667（3.642–3.688） | 1.16 |
| c | 3.126 | 3.642（3.607–3.668） | 1.16 |
| d | 3.027 | 3.640（3.600–3.656） | 1.20 |
| e | 3.301 | 3.865（3.857–3.885） | 1.17 |
| f | 4.227 | 4.759（4.748–4.768） | 1.13 |
| g | 4.078 | 4.762（4.695–4.769） | 1.17 |
| i | 4.107 | 5.821（5.810–5.847） | 1.42 |
| j | 4.278 | 5.199（5.190–5.203） | 1.22 |
| k | 4.183 | 6.009（5.965–6.034） | 1.44 |
| l | 3.710 | 4.381（4.364–4.385） | 1.18 |

- Spearman：锚点 7 个 **0.929**；held-out 4 个 **0.400**；全部 11 个 0.891；11 个去掉 k 0.927；held-out 去掉 k 0.500。
- 这里的 0.929 与 B.15.5、B.16 中的 0.929 是不同的数据：
  - 本次实测顺序为 d < c < b < a < e < f < g；
  - B.15.5 的 v2 顺序为 d < b < c < a < e < g < f。
- d 在 S1 和实测中都排第一，但 d 3.640 vs c 3.642 ms 落在 trial 的波动范围之内。
- held-out 的错序来自 i（1.42 倍）和 k（1.44 倍）相对 j（1.22 倍）。

---

### B.19 D6：在提交的代码和表上做 C2 flat 8 全空间搜索（NS §14）

**任务**（协调者，2026-12-09）

- 用 317c844 的 attention 表和 76397da 的 CE 优先规则重新给全分解空间定价（不复用 D4 的 pickle）。
- 带和不带 25 个专家 start 各解一次：MIPFocus 1，PoolSearchMode 0，PoolSolutions 200，TimeLimit 600，MIPGap 0.01，Threads 8；Gurobi 在 pro6000 上；16 个定价进程。
- 断言用屋顶线定价的 attention piece 为 0。
- 把要计时的 plan 写成锚点的格式。
- 提交为 a592321，跟进提交为 db5ee35。

**代码改动**：定价 worker 返回它们的 `Blocks.fallback` 增量，这样断言也能覆盖并行定价（之前 fork 出来的 worker 的计数会丢）。

**抽样估计**（`d6/estimate/total.log`）：1,959 ... 3,411 s（32.7 ... 56.9 min），低于 1 h，所以运行。

**运行**（`chain_d6.sh`，02:57–03:15 UTC，18.4 min）

- 定价：30,754 个 skeleton，257,750 个 option，去支配后 62,830 个；113,099 个 pair；304.9 s；**屋顶线 piece 为 0**。
- MILP：232,040 个变量（63,580 binary），335,141 行，18,803,674 个非零元。
- 25 个 start 全部可行；每个 MILP T ≤ 它专家的 1/N S1（最大 0.909）。

**两次求解**（`d6/starts/`、`d6/nostart/`，`d4_solve.log` 已核对）

| | 带 25 个 start | 不带 |
|---|---|---|
| 变成 incumbent 的 start | 1 个（start 0，ulysses，2.4454 ms） | — |
| 根 LP **[MILP]** | 2.367677 ms，barrier 在 212 s 结束 | 2.367637 ms，在 139 s 结束 |
| 最终 T / 界 / gap / 节点 / 状态 | 2.4269 / 2.4044 / 0.929% / 1 / optimal（gap ≤ 1%） | 2.4269 / 2.4031 / 0.980% / 1 / optimal |
| 求解秒数 | 247.3 | 170.2 |
| pool → 签名 | 7 → 7 | 6 → 5（有一个被 S1 拒绝） |
| Spearman（MILP T, S1） | −0.545（7） | 0.632（4） |

两次到达同一个 MILP 最优：2.4269 ms，签名 f092c56412。

**S1 重排**（fused 程序；关键设备上的分解）

| 运行、S1 名次 | 签名 | label | MILP ms **[MILP]** | S1 ms **[S1]** | MILP / S1 | compute / CE / wait comm | launches |
|---|---|---|---|---|---|---|---|
| starts 1 | cf4257abb0 | fsdp+ulysses（= ulysses，即 start） | 2.445 | **2.807** | 0.871 | 2.420 / 0.753 / 0.386 | 9 |
| starts 2 | ab0485dcee | outside | 2.435 | 3.017 | 0.807 | 2.410 / 0.753 / 0.607 | 11 |
| starts 3 | be76f4fbfd | outside | 2.433 | 3.064 | 0.794 | 2.423 / 0.927 / 0.642 | 12 |
| starts 4 | 6afde9bf97 | outside | 2.433 | 3.107 | 0.783 | 2.434 / 0.970 / 0.672 | 13 |
| starts 5 | b6b0add4f7 | outside | 2.433 | 3.107 | 0.783 | 2.419 / 0.970 / 0.688 | 12 |
| starts 6 = nostart 1 | f092c56412 | outside（MILP 最优） | 2.427 | 3.148 | 0.771 | 2.423 / 0.887 / 0.725 | 12 |
| starts 7 = nostart 2 | 359e8398a9 | outside | 2.442 | 3.148 | 0.776 | 2.407 / 0.887 / 0.740 | 11 |
| nostart 3 | 0b1be1ed15 | outside | 2.433 | 3.190 | 0.763 | 2.434 / 0.929 / 0.756 | 13 |
| nostart 4 | 01087e7ac4 | outside | 2.463 | 3.208 | 0.768 | 2.421 / 0.852 / 0.788 | 9 |

所有行的 merge、NCCL、wait dev 都是 0。

**同一套代码下的专家**（`d6/b_baseline.log`，fused，各自最佳 1/N 放置，**[S1]** ms）

- ulysses / fsdp+ulysses **2.807**，head_chunked_ulysses 2.970，agkv zigzag 3.231，mercury 3.858；
- passq zigzag 3.900，asynctp chunks 4 3.968，ring zigzag 4.020，tpsp / column_split 4.063；
- cm_asynctp 5.376，domino 4 / 2 12.008 / 13.535，split_kv 21.338。

这套表下 ulysses 是最好的专家；在 D4（校准之前）则是 head-chunked Ulysses 2.065 < ulysses 2.161。

**结论**

- S1 第 1 名就是 ulysses 的 start 本身：**没有打败最好的专家，它就是最好的专家。**
- MILP 偏好的搜索 plan（MILP 2.427–2.442 ms，比 start 低 3–18 us）在 S1 中慢 210–400 us，差别全在通信等待上（0.607–0.788 vs 0.386 ms）。
- 锚点的 d（unfused plan JSON，按计时时的样子）用同一套代码定价为 **3.027 ms [S1]**；2.807 是 fused 程序。

**要计时的 plan**（`d6/plans/`，unfused）

- m = S1 第 1 名，与 d 逐 task 相同（736 个 task），S1 3.027。
- n = 最好的 outside plan（ab0485dcee）：在 ulysses 基础上，einsum9 和 einsum27 各分 2 个 time step，k_proj 权重起始在 `e` 上。
  - **更正**（NS §14.5，db5ee35）：最初的版本写的是"其余都与 d 相同"，漏了 K 权重的起始位置。
  - unfused S1 3.105 ms。
- o = MILP 最优（f092c56412）：RMSNorm 链加 sequence/2 in t0，einsum9 加 KV heads/2 in t0，attention 为 query heads/4 × KV heads/2，einsum27 加 e/2 in t0。unfused S1 3.167 ms。
- S1（unfused）：**d 3.027 < n 3.105 < o 3.167 ms**；MILP（fused）的顺序相反：o 2.427 < n 2.435 < ulysses 2.445。

**下一步**：在一次 H100 运行里计时 d、n、o（协调者的跟进，B.20）；用户（经协调者）要求诊断为什么 MILP 把 o 排在前面（D7）。

---

### B.20 13 个 plan 重测，包括 D6 的 n 和 o（HN §8.13 第二部分）

**设置**：一次运行，03:20:12–03:22:17 UTC，同一批 8 张卡；`R2/realization_retime/timing13/`、`summary13.log`（已核对）。m（= d）没有跑。

| plan | S1 ms **[S1]** | 实测 ms **[H100]**（p10–p90） | 实测 / S1 | S1 compute / idle / CE busy |
|---|---|---|---|---|
| d ulysses | 3.027 | **3.655**（3.597–3.667） | 1.21 | 2.735 / 0.292 / 0.753 |
| n d6_best_outside | 3.105 | **3.812**（3.793–3.820） | 1.23 | 2.725 / 0.381 / 0.753 |
| o d6_milp_optimum | 3.167 | **3.975**（3.951–3.988） | 1.25 | 2.744 / 0.423 / 0.887 |

- **实测 d < n < o，与 S1 一致**：S1 中 n、o 比 d 慢 +0.078 / +0.140 ms；实测慢 +0.157 / +0.320 ms。
- Spearman：锚点 7 个 **0.964**；held-out 4 个 0.400；11 个 0.918（去掉 k 0.952）；全部 13 个 0.868（去掉 k 0.867）。
- 7 个 plan 的 Spearman 为什么从 0.929（B.18）变成 0.964（本次）：S1 没变，变化只在实测的 f、g 顺序。
  - B.18：f 4.759 < g 4.762，与 S1 的 g < f 相反；
  - 本次：g 4.765 < f 4.769，与 S1 一致。
  - 两次 f、g 的差都在 0.004 ms 以内（4.762 − 4.759 = 0.003；4.769 − 4.765 = 0.004）。
- 两次运行里同样的 11 个 plan 相差 −0.1% 到 +0.4%；c / d 在两次之间交换了位置（3.642 / 3.640，然后 3.657 / 3.655 ms）。

---

### B.21 held-out i 为什么是 S1 的 1.42 倍（HN §8.14，只诊断）

**设置**

- 在 i 和 d 上跑 nsys（CE 优先的 JSON，即 timing13 的实现方式），03:56–03:59 UTC，一次运行。
- harness 只加了计数（flag 的 wait / write、event wait、每次 CE 拷贝的日志），执行没有变。
- 分析在 Mac 上对拉回来的 trace 做；提交为 adb98a7。

**拆分**（`i_passq_zigzag_split.log`、`d_ulysses_split.log`）

- i dev 3 **[H100]**：wall 5.817 ms，SM busy 4.124（GEMM 0.440，attention 1.839，other 0.896，LSE merge 0.948），idle 1.651，CE busy 3.305。
- i **[S1]**：compute 3.441 + merge 0.341，idle 0.324，CE 2.666。
- d dev 0 **[H100]**：wall 3.602，SM 3.058，idle 0.484，CE 0.751；**[S1]**：2.735 / 0.292 / 0.753。

**归因**（`whatif.py`：用 S1 自己的调度回放实测的 node 时长，每次只替换一个组件；不含 `copy_src`，因为实测的拷贝时长已经包含源端共享；`i_passq_zigzag_whatif.log` 已核对）

| 替换为实测的组件 | i 的 makespan（us） | 相对 S1 4106.9 |
|---|---|---|
| 全部 | 5441.0 | +1334 |
| 只换 CE | 4801.8 | +695 |
| 只换 elementwise | 4318.1 | +211 |
| 只换 merge | 4227.2 | +120 |
| 只换 attention | 4214.8 | +108 |
| 只换 einsum | 4079.6 | −27 |

- 实测 makespan 是 5806.6 us（最后一个 node 结束）；5806.6 − 5441.0 = 365.6 us 不是 node 时间，而是等待（NOTES 写作 366 us）。
- 结论：多出的 1.70 ms 主要来自：
  - **CE**（约 0.6–0.7 ms）；
  - **node 之间的等待**（约 0.37 ms）；
  - elementwise（约 0.2–0.3 ms，和 d 上的 +0.33 ms 相当）；
  - merge（约 0.12–0.15 ms）；
  - attention（约 0.1 ms）。
- 对比 d：全部实测 3451 vs 实测 3593 us（等待 90 us），差距主要在 elementwise（+0.33 ms）。

**关键路径**：S1 的关键路径穿过 device 3 的计算；实测的关键路径穿过拷贝——启动时的权重 gather、pass-Q 链上 partial state 的回传（E_000033，路径上 752 us）和 Q 的转发（E_000025，460 us）。

**harness 清洁度**

- i 没有 harness 布局拷贝（k 有 224 次）。
- signal stream 的队头阻塞：126 个远端依赖中 5 个延迟发信号，和 423 us，最大 107.7 us；d 为 0。
- i 关键路径上最大的一次等待（291 us）这些计数解释不了。

**CE 组与源端共享**（`i_passq_zigzag_ce.log` 已核对）

- 进入 device 3 的拷贝：实测 3304 us vs S1 2666。分 tensor：E_000033 1575.8 / 1323.1（1.19 倍），E_000025 913.7 / 719.0（1.27 倍），X0 1.74 倍，E_000037 1.64 倍。
- 所有设备上 ≥ 16 MiB 的拷贝：
  - 源上没有别的拷贝：1.05–1.06 倍于表（n 51 + 15 = 66）；
  - 源上有别的拷贝：中位数 **1.65 倍**（n 73，min 1.12，max 2.74；另有 n 1 的一类为 2.16）。
- **每个源的总出带宽**：313–334 GB/s，表在平均拷贝大小处为 320–322 GB/s。
- 结论：并发拉取是在共享一个源的带宽，而不是损失带宽。S1 的 `copy_src` FIFO 总量算对了，但它的调度把这些拷贝藏在计算后面；在机器上它们在共享源上重叠，彼此变慢，Q 的转发排在 partial 回传后面，拷贝变成了关键路径。

---

### B.22 D7（只诊断）：MILP 最优 o 在哪里赢了 ulysses（NS §15）

**问题**（用户，经协调者）：MILP 把 o 排在 ulysses 之前（2.427 vs 2.445 ms **[MILP]**），而 S1（fused：3.148 vs 2.807 ms **[S1]**）和 H100（unfused：o 3.975 vs d 3.655 ms **[H100]**）都把 ulysses 排在前面。为什么？

**方法**（基于 db5ee35，提交为 09bfaa3）

- 两个程序都按 D6 写出的样子（fused）下降，用 S1 定价。
- 在 D6 的 pickle 里把 x 固定，求出一个规范的最早调度，沿着紧的行回溯 MILP 的链。
- S1 在关键设备 d*（两者都是 device 0）上的等待，按 `cost._Run.report` 的口径精确拆分。
- 两个 T 都复现了 D6 搜索的值（2445.4 / 2426.9 us），两个 S1 都复现了 D6 重排的值（2806.9 / 3147.8 us）。

**组件**（us，NS §15.1，`d7_diag.log` 已核对）

| | ulysses | o |
|---|---|---|
| MILP T **[MILP]** | 2445.4 | 2426.9 |
| MILP 每设备计算引擎 = option busy − 融合节省 | 2735.1 − 315.5 = 2419.6（到 T 余 25.8） | 2744.0 − 317.1 = 2426.9（**紧**） |
| MILP copy / copy_src 引擎（每设备） | 752.7 / 752.7 | 887.0 / 887.0 |
| MILP 链上的 lag | 8.2 + 17.5 = 25.7 | 17.5 + 17.5 = 35.0 |
| S1 makespan **[S1]** | 2806.9 | 3147.8 |
| S1 d*：compute / CE busy / launches | 2420.5 / 752.7 / 9 | 2422.7 / 887.0 / 12 |
| S1 idle = wait comm | 386.5 | 725.0 |

**逐边**（NS §15.4）

- 每条在路径上的 pair，它的 lag 都等于**一个** piece 的拷贝时间，而进入 d* 的 busy 是 7 个 piece。
- `_longest` 沿依赖路径量 after_last，路径上不包含把 7 个进来的 piece 串起来的 CE 队列。
- o 最大的几项（S1 等待 vs MILP lag）：
  - Q / K / V → attention26：322.0 vs 17.5 us；
  - q_proj 权重 → einsum9：202.6 vs 0；
  - E_000033 → einsum27：122.6 vs 17.5；
  - 全部归类为 CE FIFO 排队。

**翻转顺序的不对称**（NS §15.5，算式）

- S1 − MILP：o 3147.8 − 2426.9 = 720.9；ulysses 2806.9 − 2445.4 = 361.5；差 359.4 us。
- 分解：
  - (S1 等待 − MILP 链上 lag)：o 725.0 − 35.0 = 690.0；ulysses 386.5 − 25.7 = 360.8；差 **+329.2**。
  - pipe 行重叠掉的 RMSNorm 组计算：o 61.4 − 30.6 = 30.8；ulysses 46.1 − 45.3 = 0.8；差 **+30.0**。
  - 329.2 + 30.0 = 359.2，剩下 0.2 是舍入。
- +329.2 的组成：
  - attention 输入 +156.9（o 的 query heads/4 × KV heads/2 attention 要把 Q、K、V 送进每个设备，CE busy 887.0 vs 752.7）；
  - Q 权重 +125.1（第二个时间步排在 O 投影权重的 gather 后面）；
  - K / V 权重 +34.2 / +13.0。
- 在 MILP 里，o 的改动只换来 −18.5 us，其中 14.7 us 是 pipe 对一个融合组的重叠，而 S1 把这个组当作两次串行 launch 来跑。

**unfused**：S1 d 3.027 / o 3.167；unfused 增加的计算掩盖了 o 的一部分排队（wait 0.725 → 0.423 ms），但没改变顺序；实测 3.655 vs 3.975 ms。MILP 只对 fused 程序算过。

**下一步**：用户批准（经协调者）两处 MILP 修正，即 D8。

---

### B.23 D8：D7 引出的两处 MILP 修正，只做固定程序检查（NS §16）

**设置**：用户批准（协调者，2026-12-09），基于 09bfaa3，提交为 d3e7fdd。不做 C2 搜索。除了 CE 起始行每个 (start op, end op) 的求和变量（连续，每个一行定义）以外，不加新变量。

**Fix 1：pair lag 取自 mini plan 的 S1 调度**（NS §16.1）

- `price._longest`（依赖路径上 launch 时长的最长和）换成 `price._since`：在 S1 对 pair 的 mini plan 的调度里读完成时刻。这个调度包含接收方的 copy engine、源端的 copy_src 队列和计算流。
- 调度出的间隔不会小于依赖间隔，所以每个 lag 只会变大。
- NOTES 也写明了这个 lag 可能在完整 plan 上超过 S1 的两种情形：上游不均衡；后面的读者复用了前面读者取来的数据。

**Fix 2：在读者的起始处加 CE 行**（NS §16.2）

- 一个 pair 进入这些行的条件：读者 option 在第一个 task 就需要整个 need box。
- 系数 c = 它进入任一设备的 CE 秒数中最小的那个。
- 前缀行 S_k ≥ Σc；区间行 S_k − S_j ≥ Σc。
- NOTES §16.2 给了有效性论证。
- 第一版（kept in `d8_fix/fix2_first_version/`）要求一个 need class 的**每个**读者 option 都是 whole-first，结果什么都没动：一个 need class 同时被有循环和没循环的 option 共享。

**重新定价**（NS §16.3）

- 只重新定价固定程序检查能选到的 113 个 pair。其中 44 个改变：38 个 blocking lag 上升。例如：
  - K / V：8.2 → 57.7 us；
  - attention 输出和 Q：17.5 → 122.6；
  - q / o 权重：17.7 → 123.7；
  - RMSNorm 权重：4.4 → 30.6。
- 每个 pair 的定价时间不变：16 进程下 7.88 → 8.08 s（2% 样本）。
- 估计全量 C2 定价约 306 s。

**检查 1：在 D6 模型里固定 ulysses 和 o，逐个 fix 看**（NS §16.4，`fixed_*.log` 已核对；S1 在四种配置下都一样：ulysses 2806.9，o 3147.8 us **[S1]**）

| us | before | 只 Fix 1 | 只 Fix 2 | 两者 |
|---|---|---|---|---|
| ulysses：MILP / S1 − MILP / MILP/S1 | 2445.4 / 361.5 / 0.871 | 2718.6 / 88.4 / 0.969 | 2579.7 / 227.2 / 0.919 | 2763.1 / 43.8 / 0.984 |
| o：MILP / S1 − MILP / MILP/S1 | 2426.9 / 720.8 / 0.771 | 2730.1 / 417.6 / 0.867 | 2663.8 / 484.0 / 0.846 | 2846.9 / 300.8 / 0.904 |
| MILP(ulysses) < MILP(o)? | 否（+18.5） | 是（−11.5） | 是（−84.1） | **是（−83.8）** |
| Spearman(MILP T, S1)：34 个程序 / 20 个不同 S1 plan | 0.816 / 0.706 | 0.889 / 0.822 | 0.888 / 0.828 | **0.886 / 0.859** |
| 34 个中最大的 MILP / S1 | 0.934 | 0.9997（Mercury） | 0.942 | 0.9997（Mercury：3014.4 vs 3015.4） |
| 模型行 / 变量 | 335,141 / 232,040 | 同左 | 337,180 / 233,179 | 同左 |

- 每个 fix 单独就能让 ulysses 排在 o 前面；Fix 2 的余量更大（它的行把 o 进入一个设备的 370.9 us 拷贝算在 attention 之前）。
- 两者都开时，o 剩下的 300.8 us 差距是跨 class 的 CE 排队和 S1 的服务顺序，这里没有任何行能表达。

**检查 2：T3 和 c_experts**（NS §16.5，`t3.log`、`c_experts.log`）

- c_experts：25 个程序，没有 MILP / S1 > 1（最大 0.998）。
- **T3：30 passed，2 failed，失败在下界检查上**（`t3.log`："2 failed, 30 passed"，已核对）：
  - asynctp chunks 2：MILP 4343.9 vs S1 4251.3 us（1.022）；
  - asynctp chunks 4：4325.1 vs 4182.7（1.034）。
- §13 中失败的 tpsp、tpsp fused、column_split 现在通过了：加上 lag 之后，MILP 和 S1 一样为 reduce-scatter 选了 NCCL。
- asynctp 的原因（`d8_above.py`、`above.log`）：
  - F[einsum9] 由 tail 行确定，与 S1 的值相等；
  - S[einsum10] 由 `stream[einsum9, einsum10]` 确定（S_b ≥ F_a，两者之间没有数据边）；
  - 而在 S1 里 asynctp 的 lowering 把 einsum9 / 10 / 11 的 chunk 交错执行；
  - 超出的量 = einsum10 + einsum11 叠在 einsum9 之后：92.6 us（chunks 2）、142.4 us（chunks 4）。
- Fix 1 的 lag 在这里是对的，但它去掉了之前掩盖 stream 行假设的余量。这一点没有改，超出了两项批准的修正范围。

**没做的**（NS §16.6）：

- 没有 C2 搜索；
- 没有重新给 D6 全空间定价（估计约 5 min）；
- asynctp 的 stream 行交错问题仍未解决。

D9（NS §17，另一部分）从用户针对这个问题给出的规则开始。

---

### B.24 汇总：S1 排序 vs H100 实测的 Spearman 演变（数字出自上面各节）

| 时间点 | plan | S1 版本 | 实测 | Spearman | 来源 |
|---|---|---|---|---|---|
| 锚点 | 7 | 旧（屋顶线 attention，`peer_ce` 曲线，逐组单独选实现方式） | 锚点 harness（909c70d） | 0.393 | `R/summary.log` |
| 校准 | 7 | 旧 | v2 harness | 0.750 | `R2/reprice/reprice_anchor.log` |
| 校准 | 7 | 新，执行时的实现方式 | v2 | **0.929** | 同上 |
| 校准 | 7 | 新，去掉 `copy_src` | v2 | 0.857 | `reprice_anchor_no_copy_src.log` |
| 校准 | 7 | 新，自选实现方式 | v2 | 0.679 | `reprice_anchor.log` |
| held-out | 5 / 12 | 新，冻结 | v2 + held-out | 0.900 / 0.944 | `R2/heldout/spearman.log` |
| CE 优先（76397da） | 7 / 4 / 11 | CE 优先 | 旧实现方式（v2、held-out） | 0.929 / 0.400 / 0.909 | `RS/step3/realization/summary.log` |
| CE 优先下重测 | 7 / 4 / 11 | 317c844 | 重测（CE 优先） | 0.929 / 0.400 / 0.891 | `R2/realization_retime/summary.log` |
| 13 个 plan | 7 / 4 / 11 / 13 | 317c844（n、o 来自 D6） | timing13 | 0.964 / 0.400 / 0.918 / 0.868 | `summary13.log` |

MILP 对 S1 的排序（都是模型值，不涉及实测）：

- D3 0.127（18 个）；D4 0.502 / −0.118；D6 −0.545（7）/ 0.632（4）；
- D8 的固定程序集（34 个程序）：0.816 → 0.886。

### B.25 本部分的更正与已知限制（按出现顺序）

- CP2：驻留项 bug 已修，数字不变（NS §7）。
- CP3c：第一版 lag 规则失败（MILP > S1，3 个程序）；最终规则是没有证明的假设（NS §11.3）。
- D3 与 D4：head-chunked start 在 D3 中代表的是支配后的程序（S1 2.081）；D4 引入 slot 感知的支配后，代表的是专家程序本身（S1 2.065）。
- D5：`d5_diag_first_run.log` 的 slack 列标签写错。
- HN §8.3 的 2.1 h attention 估计在 §8.11 更正为约 11 min（0.085 s/调用）。
- d 的 S1 值随版本变化，并不矛盾：3.050（e4a478a，执行时的实现方式）→ 3.036（76397da，CE 优先，旧的 25 行表）→ 3.027（317c844，全量表）。
- NS §14.5：n 的 K 权重起始位置在 db5ee35 中更正。
- HN §8.9 的提议仍待决定：einsum27 的布局变换行、fan-out 表、`realized=` 关键字。
- 仍未验证：fused kernel、2-D mesh、C5 均没有上 GPU；每组计时只跑一次；IR-0 ring 的交叉检查没有做；两个执行器之间约 10% 的 attention 差异原因不明；i 关键路径上 291 us 的等待原因不明。

---

## 4. 实验与结果（二）：D9–D16 与吸收式 MLA 叶子（C）

### C.0 阅读约定

**代码版本。** worktree `ir-c-search`，branch `prototype/ir-c-search`，HEAD `c997961`。本部分覆盖 `aa7ebb4` 到 `c997961` 的 13 个 commit：

| commit | 日期（commit 本地时间） | 步骤 |
|---|---|---|
| `aa7ebb4` | 2026-12-08 | D9 step 1：多 slot 门控的前提检查（失败，未实现） |
| `4c3bb50` | 2026-12-09 | D9：DAG 偏序行替换按 case 顺序的 stream / CE 行；C2 flat 8 搜索 |
| `00f7669` | 2026-12-09 | D10：(3′) 行、带 block 的 time class、C2 复跑；C5 在 forest 行处停止 |
| `ddb3da1` | 2026-12-09 | D11：forest 行改为有向多商品流；C5 build；吸收式 start 不可行 |
| `5cbf47b` | 2026-12-09 | D12：optional op 的不动点规则；C5 23 个 start 可行；600 s 撞时限 |
| `fdb21c4` | 2026-12-09 | D13：精确 required-op 规则；C5 1,800 s 测量性运行 |
| `616f0f3` | 2026-12-09 | 提案：C5 吸收式 MLA 注意力的库叶子（未实现） |
| `7048280` | 2026-12-09 | D14：C5 的 0f4a85e7cd 对 ulysses 的诊断；re-rank 并入所有 start |
| `85bd918` | 2026-12-09 | D15（已回滚）：first-slot share 规则未过 S1 行检查，代码还原 |
| `94a32fe` | 2026-12-09 | fa3_qv 叶子：实现、H100 数值检查与测量 |
| `a4fb016` | 2026-12-09 | 合并 `prototype/ir-c-mla-leaf`（表行仍为 staged） |
| `668f792` | 2026-12-09 | h100 表追加 8 行 fa3_qv |
| `c997961` | 2026-12-09 | D16：带 fa3_qv 叶子的 C5 flat 8 搜索 |

**路径缩写**（都相对仓库根）：
- `NOTES` = `proto/ir_study/ir_c/NOTES_search.md`
- `step3/` = `proto/ir_study/ir_c/results/search/step3/`
- `mla_leaf/` = `proto/ir_study/ir_c/results/search/h100_calib/mla_leaf/`
- `PROPOSAL` = `proto/ir_study/h100_anchor/PROPOSAL_mla_leaf.md`

**数值性质。**
- 除 C.9 节标为“H100 实测”的数之外，本部分所有 ms / µs 都是**模型值**：
  - “S1”是事件模拟器对一个 lowered plan 的 makespan，它用每台机器预先打表的库 kernel 行定价；
  - “MILP T”是 Gurobi 模型的目标值。
- D9–D16 搜到的方案没有一个在 GPU 上运行过。
- 求解都在 pro6000 上做（Gurobi 13.0.3，Threads 8）。H100 测量在一台新开的 8×H100 box 上做。

**沿用前文的术语**（定义见 D8 之前的部分）：
- **T3**：`ir_c/test_search.py` 的 32 个固定程序测试，检查 MILP ≤ S1 等性质。
- **T4**：把胜出程序翻译到 small 实例上做 `common.check`。
- **c_experts**：sandbox 上专家程序的 MILP / S1 检查。
- **1/N S1 与 S1 resolved**：前者是专家程序本身在最佳 1/N 放置下的 S1；后者是 MILP 实际持有的那个程序（经因子化空间映射后）的 S1。
- **fused / as written**：S1 在融合后与按写出（不融合）两种方式下的值；H100 harness 按后者计时。
- **start / pool / signature**：
  - start 是作为 MIP start 输入的专家程序；
  - pool 是 Gurobi 的解池；
  - signature 是程序去重用的哈希。
  - “outside”表示不等于任何专家程序。
- **d**：C2 上 D6 的 ulysses 程序，S1 2.807 ms fused。
- **o**：各节中“MILP 最优解”的简称。注意 C2 的 o（D6/D9）和 C5 的 o（D13/D14 的 0f4a85e7cd）是两个不同的程序。

原文里的 UNVERIFIED、失败、更正和回滚全部照录。

---

### C.1 D9 step 1：stream 行多 slot 门控的前提检查——前提不成立（NOTES §17 开头至 §17.1；`step3/d9/`；commit `aa7ebb4`）

**问题与提出者。**
- 用户针对 asynctp 的 T3 失败（NOTES §16.5）给出规则：对没有数据边的相邻 stream op (a, b)，把严格的 S_b ≥ F_a + inflow 换成两行，分别用 M·multi[a] 和 M·multi[b] 放松（multi[o] = slots > 1 的选项上 x[o, r] 之和）。
- 前提是：lowering 只在两个独立相邻 op **都**有多个 slot 时才交错它们。
- 按要求先检查前提，再决定是否实现。检查在 `d3e7fdd` 上做，代码未改。

**方法。**
- `d9_premise.py` 共处理 66 个程序：
  - T3 的 32 个；
  - D6 定价的 25 个专家 start；
  - D6 pool 的 9 个程序。
- 每个程序都经 lowering 后由 S1 定价。
- 对 case.ops 中相邻、且 a 不写 b 任何输入的 op 对，在每个设备的 S1 计算流上统计两件事：
  - interleave：b 的某次 launch 在 a 的某次 launch 之前运行；
  - reorder：b 的第一次 launch 早于 a 的第一次。
- 同时包含两者 task 的 launch（即一个融合 kernel）单独计数。

**结果**（`step3/d9/premise.log`；S1 调度上的计数，模型值）：

| multi[a], multi[b] | pairs | interleave | reorder | one fused launch |
|---|---|---|---|---|
| 0, 0 | 424 | **27** | **27** | 136 |
| 0, 1 | 15 | **6** | **6** | 0 |
| 1, 0 | 28 | **21** | **6** | 0 |
| 1, 1 | 55 | 37 | 2 | 16 |

单 slot 的 op 同样会被交错或重排。三类例子：
- **(0, 0)**：未融合的 Q、K RoPE 链（elementwise12–18 与 19–25）逐步交错。
  - 在 21 个 T3 程序和 4 个 pool 方案里，elementwise19（K 链）在全部 8 个设备上都早于 elementwise18（Q 链末尾）开始。
  - 例如 T3 ulysses：558.6 对 666.3 µs。
- **(1, 0)**：o（C2）的 einsum10（单 slot）在 212.0 µs 开始，落在它的 2-slot einsum9 内部（einsum9 最后一次 launch 在 602.9 µs 结束）。
- **(0, 1)**：随机程序 seed 1 的 einsum9 → einsum10，5342.2 对 5749.2 µs。

`d9_premise_dag.py`（`step3/d9/premise_dag.log`）的结论：
- 522 对全部是相互独立的。C2 共 10 个这样的相邻对。
- 原因（`lower.py:203-207`，`Builder.earliest`）：task 放在 max(barrier floor, 该 op 上一个 block + 1, 输入就绪的 step)，S1 再按 (step, plan position) 运行每条流。所以独立 op 的相对位置取决于深度、slot 数和 move，与 case.ops 的顺序无关。
- 同样的重排也削弱了另外两类按 case.ops 读顺序的行：`smono`，以及 D4 / D8 的 CE prefix / interval 行。

**提案**（未实现，交用户决定）：只沿数据依赖加顺序行，0 个新变量。共三项：
1. stream 行只保留在有数据边的相邻对上；
2. 用依赖窗口内的计算容量行代替顺序；
3. CE 行改为按依赖序索引。

另有一个精确但不推荐的替代：每个 op 一个整数 step 变量，加上每个独立相邻对一个顺序二元变量（C2 上 10 个）。

**结论与后续。** 前提不成立，代码没有改动。用户随后给出 DAG 形式的行（C.2）。

### C.2 D9：用户的 DAG 偏序行 (1)/(2)/(3)，及 dagc 修正（NOTES §17.2–§17.3；`step3/d9/rows/`、`rows2/`、`b/`）

#### C.2.1 按规格实现的 DAG 行——(1) 被违反（NOTES §17.2）

**改动**（`milp.py` 的 `ancestors` / `_dag_rows` / `_whole_first_ce`，`factored.py` 的 `_one_sided_ce`；实现时未提交）。

删除的行：
- 没有数据边的相邻对上的 stream 行和容量行；
- `smono`；
- D4 的 F 侧 CE prefix / interval 行；
- D8 的 S 侧 CE prefix / interval 行。

新增的内容，对每个 u < v：
- **(1)** `dagc[u, v, d]`：计算容量，F_v − S_u ≥ {u, v} ∪ B(u, v) 中各 op 在设备 d 上的 D 之和，其中 D = busy − savings；
- **(2)** `dagp[v]`：whole-first CE 前缀约束 S_v，取设备上的最小值；
- **(3)** `dagi[u, v, d]`：CE 区间约束 F_v − S_u，逐设备。

没有新增二元变量。

**规模**（在 D8 模型上对比，同一台机器、同一个 pickle；`step3/d9/build/build.log` 对 `build_d8.log`）：

| | DAG 代码 | D8 |
|---|---|---|
| 变量 | 233,455 | 233,179 |
| 行 | 338,589 | 337,180 |
| 非零元 | **19,326,100** | 19,009,777 |
| build | 59.8 s | 58.9 s |

25 个 start 全部可行，且都低于各自的 S1。例如 ulysses 的 MILP 为 2.650 ms，D8 为 2.763 ms。

**检查 a**（`d9_rows.py`；`rows/rows_old.log` 在 `aa7ebb4` 上，`rows/rows_new.log` 在 DAG 代码上）：
- 66 个程序各自固定 x 求解；
- 每一行用 S1 的 S / F（每个 op 最早 launch 开始 / 最晚 launch 结束）代入，T = S1 的 makespan；
- 差距超过 0.01 µs 算违反。

| 行类 | 旧：行数 / 违反 / 最差 µs | 新：行数 / 违反 / 最差 µs |
|---|---|---|
| stream，有数据边（保留） | 10,104 / 6,056 / −3,777.8 | 10,104 / 6,193 / −3,777.8 |
| capacity，有数据边（保留） | 10,104 / 0 | 10,104 / 0 |
| stream，无数据边 | 3,168 / 1,984 / −2,598.6 | 删除 |
| capacity，无数据边 | 3,168 / 96 / −268.4 | 删除 |
| smono | 1,659 / 7 / −873.7 | 删除 |
| D4 ceprefix / ceinterval | 10,941 / 12 / −127.7；141,328 / 1,411 / −3,902.0 | 删除 |
| D8 ceprefixS / ceintervalS | 1,305 / 0；15,748 / 451 / −4,093.7 | 删除 |
| **(1) dagc** | - | **165,432 / 128 / −107.7** |
| (2) dagp | - | 1,197 / 0 |
| (3) dagi | - | 106,866 / 0 |

- **保留的 stream 行 60% 违反**：这是读法问题。融合 launch 内的各个 op 都拿到 launch 的起止时间，而 MILP 把同组 op 依次排在 launch 内。所以这种读法对融合组过严，且新旧两列相同。
- **(1) 的 128 个违反**：全部是 v = einsum27（O projection）。
  - 120 个在 cm_asynctp start：u 为 attention26 和两条 RoPE 链的每个 op，每个 u 涉及 8 个设备，最差 107.7 µs。
  - 8 个在 head_chunked_ulysses：u = attention26，59.5 µs。
  - 原因：D[einsum27] 计入了它的选项在 F_v 之后执行的单侧计算（partial 输出 E_000036 的链式 merge）。cm_asynctp 中这部分为 416.2 µs，其中 S1 在 F_v 之后作为 merge launch 运行的有 4 × 59.5 = 237.8 µs；head_chunked_ulysses 为 1 × 59.5 µs，正好等于它的违反量。
  - 窗口里没有 op 早于 S_u 开始或晚于 F_v 结束，所以关于 B(u, v) 的假设成立。

**提议的修正**（未实现，交用户决定）：
- 把 D 拆成计算部分和单侧部分；
- 单侧部分只在它必须先于的某个 reader 也在窗口内时才计入。

这时 step b、step c 都没有跑。

#### C.2.2 修正后的 (1)（dagc fix）、细化检查、step b（NOTES §17.3）

**修正**（NOTES 记为 coordinator，2026-12-09）：
- D[o, d] 只取 op 的 task 秒数减去 savings（`compute_part`）。
- 单侧计算（`_one_sided_compute`：链式传递、partial 输出的 merge、fold）按 (op, 它必须先于的 readers, 设备) 分组。只有当 op 在 {u, v} ∪ B(u, v) 中，且这些 reader 之一也在其中时，才计入 dagc[u, v, d]。
- v 自己的 merge 在 v 之后才被读，所以不计入。MILP 在 reader 边上用 `merge_tail` 收取它们。
- NOTES 记下的局限：非链式选项的单侧计算按其所有输出类的 reader 分组，对多输出 op 偏松（C2 上没有这样的 op）。

**规模**（`rows2/build.log`）：
- 233,511 变量、338,645 行、**19,591,586** 非零元（D8 为 19,009,777）；
- build 62.3 s。

**细化检查**（`d9_rows.py`）：
- 门控行用程序自身的门控值读：pipe、overlap、yr、use 取固定 x 下的解，cu 取最小值；
- 涉及“S1 用多 op 融合 launch 运行的 op”的行单列为 [fused]。

| 行类（新代码，`rows2/rows_new.log`） | 行数 / 违反（unfused） | 行数 / 违反（[fused]） |
|---|---|---|
| (1) dagc | 73,736 / **0** | 91,696 / 0 |
| (2) dagp | 479 / **0** | 718 / 0 |
| (3) dagi | 23,458 / **0** | 83,408 / 0 |
| capacity，有数据边（保留） | 4,904 / 0 | 5,200 / 0 |
| stream，有数据边（保留） | 4,904 / **1,425**（最差 −3,777.8 µs） | 5,200 / 4,736 |

同一检查下的旧行（`rows2/rows_old.log`，`aa7ebb4`），unfused：
- 无数据边 capacity：1,920 / 96（−268.4）；
- smono：853 / 7（−873.7）；
- D4 ceinterval：32,216 / 1,411（−3,902.0）；
- D8 ceintervalS：2,396 / 122（−4,093.7）。

**保留下来的 stream 行的发现**（未改，作为 finding 记录）：有数据边的 stream 行在未融合 op 上违反 1,425 次。
- 最差是 T3 的 ring、fsdp+ring、ring_merged_qkv：stream[einsum27, elementwise28, d] 在 8 个设备上都差 3,777.8 µs。S1 中 elementwise28 最早在 1,257.4 µs 开始，einsum27 最晚在 5,035.2 µs 结束。
- 原因：
  - 非 zigzag 因果注意力造成设备间偏斜：重载设备比轻载设备晚几个 ms 结束，轻载设备的 O projection 和残差加早早开始；
  - domino 的 chunk 流水也有同样效应。
- 这一行的 overlap 为 0，单个同步的 S / F 无法在有偏斜的方案上满足它。T3 仍然成立。

**Step b**（`step3/d9/b/`；MILP 与 S1 都是模型值）：
- T3：**32 / 32 通过**。asynctp chunks 2 / 4 的比值为 0.953 / 0.963（D8 为 1.022 / 1.034），最大比值 1.000。
- c_experts：没有 MILP / S1 > 1，最大 0.986（split_kv resolved）。
- ulysses 对 o（C2，D8 模型中固定）：
  - ulysses MILP 2,650.3 µs（S1 − MILP 156.6，比值 0.944）；o 2,653.1 µs（494.7，0.843）。
  - **ulysses 比 o 低 2.8 µs**。D8 中两者为 2,763.1 对 2,846.9，差 83.8。
  - 现在排在 ulysses 之下的有 pool 方案 ab0485dcee（n）：MILP 2,618.6，S1 3,016.6。
- sandbox Spearman(MILP T, S1)：**34 个程序上 0.863，20 个不同方案上 0.818**（D8 为 0.886 / 0.859）。最大 MILP / S1 为 0.984（D8 为 0.9997）。

**结论**：
- DAG 行在 66 个调度上全部成立，而旧的按 case 顺序的行并不成立。
- 代价是在均衡方案上比 D8 的行弱：D8 的行从 S_j 到 S_k 收取 CE；DAG 的 CE 行要么止于 F_v，要么从 0 开始。

### C.3 D9 step c：C2 flat 8 搜索，崩溃与修复（NOTES §17.4–§17.5；`step3/d9/c/`）

#### C.3.1 估计、定价、带 start 的运行

**估计**（`c/estimate/total.log`，2% 抽样，seed 0）：总时长 **32.7 … 57.6 min**，低于 1 h，因此运行。

**定价**（`c/price.log`，16 进程）：
- 302.8 s；
- dominance 后 62,830 个选项，113,099 个 pair；
- roofline 定价的 piece：**0**。

**Build**：
- 233,511 变量、338,645 行、19,591,586 非零元，61.6 s；
- 25 个 start 全部映射成功且可行；
- 最大 MILP / S1：对 1/N S1 为 0.944（ulysses），对 resolved 程序为 0.984（split_kv）。

**参数**：TimeLimit 600、MIPFocus 1、MIPGap 0.01、Threads 8、PoolSearchMode 0、PoolSolutions 200。

**带 25 个 start**（`c/starts/d4_solve.log`）：
- presolve 88.6 s；root LP 2.367706 ms（barrier 在 255 s 结束）；
- incumbent 依次为 2.6503（1.8 s）→ 2.6491 → 2.5359 → 2.4887 → 2.4782 → **2.4742 ms**（356.6 s）；
- 最终 bound 2.4498，gap 0.987%，27 个节点，432.8 s；
- pool 15 → 15 个 assignment → 13 个 signature；T4 ok；
- Spearman(MILP T, S1) = −0.110。

完整 re-rank 表（模型值）：

| S1 rank | MILP ms | S1 ms | MILP / S1 | signature | label | CE / wait comm (ms) | launches |
|---|---|---|---|---|---|---|---|
| 1 | 2.650 | **2.807** | 0.944 | cf4257abb0 | fsdp+ulysses（start，= d 的程序） | 0.753 / 0.386 | 9 |
| 2 | 2.536 | 3.319 | 0.764 | 1746284167 | outside | 0.932 / 0.881 | 12 |
| 3 | 2.474 | 3.389 | 0.730 | 137f9fcb0a | outside（MILP 最优） | 0.927 / 0.922 | 20 |
| 4 | 2.520 | 3.665 | 0.687 | cdfa34e2a2 | outside | 1.144 / 1.055 | 25 |
| 5 | 2.580 | 4.034 | 0.640 | 57ac858749 | outside | 1.458 / 1.462 | 28 |
| 6 | 2.597 | 4.133 | 0.628 | e7e9a3540d | outside | 1.534 / 1.531 | 24 |
| 7 | 2.649 | 4.172 | 0.635 | fbd58591a2 | outside | 1.501 / 1.635 | 24 |
| 8 | 2.599 | 4.214 | 0.617 | 9f38e6b322 | outside | 1.487 / 1.634 | 25 |
| 9 | 2.606 | 4.217 | 0.618 | 62431883b1 | outside | 1.538 / 1.632 | 26 |
| 10 | 2.581 | 4.263 | 0.605 | 0f25ab2302 | outside | 1.551 / 1.681 | 32 |
| 11 | 2.591 | 4.268 | 0.607 | ef40addafb | outside | 1.534 / 1.686 | 32 |
| 12 | 2.535 | 4.635 | 0.547 | 595d6b8ebd | outside | 0.962 / 2.195 | 13 |
| 13 | 2.489 | 4.665 | 0.533 | 10ba4ae7f0 | outside | 0.922 / 2.201 | 20 |

- S1 第一名仍是 ulysses start（即 d 的程序）。
- MILP 偏好的搜索方案（2.474–2.649 ms）在 S1 中慢 0.5–1.9 ms，差距全部出在通信等待上。NOTES 的解释是：DAG 的 CE 行（前缀从 0 起，区间止于 F_v）允许它们的 CE 等待在 MILP 中与计算重叠，而 S1 做不到。

#### C.3.2 不带 start 的运行在后处理时崩溃

求解本身正常结束：
- T 2.4776 ms，bound 2.4530，gap 0.995%；
- 41 个节点，376.0 s。

随后 `d4_solve.py` 在 lowering 某个 pool 解时崩溃：
- 错误：`TypeError: '>' not supported between instances of 'NoneType' and 'int'`，位置 `lower.py:206`；
- d4_solve 只捕获 Illegal、ValueError、IndexError，这个 TypeError 没有被捕获。

`d9_lower_fail.py`（`c/nostart/lower_fail.log`）在相同求解下确定性复现：
- pool 0–11 都能 lower；
- pool 12（第一个启发式 incumbent，MILP 12.908 ms）不能。

#### C.3.3 根因、C9 修复、重跑、方案 m/n/o（NOTES §17.5）

**根因**（`c/nostart/diag/`，`d9_lower_diag.py`）：
- pool 12 把 elementwise6 / 7 / 8 融合成一个 kernel，各自的 digit 为：
  - elementwise6：`[('s', 2, 't0')]`
  - elementwise7：`[('s', 2, 't0')]`
  - elementwise8：`[('s', 8, 'u'), ('s', 2, 't0')]`
- 在设备 4 的 slot 0 上，elementwise8 读取 E_000008 的 s ∈ [16384, 18432)，这是它 s/8 块的前一半时间切片。
- 但 elementwise7 没有空间 digit，它的 slot 0 在每个设备上产出的是 s ∈ [0, 16384)。
- 也就是说，融合成员在 slot 0 读的东西，由组内生产者在 slot 1 才产出。于是 `Builder.present` 为 None，比较时报错。

有两处放过了这个情况：
1. **MILP**：
   - `FMILP` 允许融合的条件是：该 layout 对可融合（`price.Space.fusable`，在不分时间的 piece 上判断），且两端 time class 相同。
   - time class（`factored.py:302`）只由时间 digit `(axis, n, role, shifted axes)` 构成，这里两端相同。
   - 但一个 slot 覆盖的范围还取决于同一轴上、时间 digit 之前的空间 digit（先 s/8 再对半，不同于对整个 s 对半）。
   - 因此 factored 检查实际执行的，并不是 `Space.fusable` 契约（“consumer 的 block 逐 slot、逐设备地落在 producer 的 block 内”）。
2. **lowering**：规则 C9（`lower.py:158`）只检查融合组成员的 slot 数是否相同。

**改动**（只改 lowering）：
- 融合成员的输入不存在时，`LowerC.earliest` 抛出 `Illegal("C9 fused <op> on <dev>: ... not present when its slot runs")`，不再报 TypeError；
- d4_solve 已经会跳过 Illegal 的 pool 解；
- `test_ir_c.py` 在 pro6000 上 91 passed（`c/nostart2/test_ir_c.log`）。

MILP 的 time class 没有改。提议的修复（这时未运行）：time class 的每个时间 digit 也带上同轴上排在它之前的 digit，即它所切分的 block。D10 采纳了这一修复。

**不带 start 重跑**（`c/nostart2/`）：
- 求解与之前相同：T 2.4776，gap 0.995%，41 个节点，365.7 s；
- pool 13 → 12 个 assignment（pool 12 报 `not lowered: Illegal: C9 fused elementwise8 on 4: ...`）→ 11 个 signature；
- T4 ok；Spearman = 0.173。

| S1 rank | MILP ms | S1 ms | MILP / S1 | signature | label | CE / wait comm (ms) | launches |
|---|---|---|---|---|---|---|---|
| 1 | 2.498 | 3.229 | 0.774 | 322f33a485 | outside | 0.973 / 0.730 | 19 |
| 2 | 2.498 | 3.262 | 0.766 | 310f4d4af3 | outside | 0.972 / 0.763 | 19 |
| 3 | 2.523 | 3.291 | 0.767 | 6b1ca425e6 | outside | 0.970 / 0.768 | 21 |
| 4 | 2.490 | 3.321 | 0.750 | b88759cb8d | outside | 0.853 / 0.838 | 17 |
| 5 | 2.486 | 3.329 | 0.747 | 9ef680e504 | outside | 0.963 / 0.850 | 16 |
| 6 | 2.497 | 3.337 | 0.748 | ce7f5c7c2b | outside | 0.905 / 0.821 | 19 |
| 7 | 2.486 | 3.416 | 0.728 | f29af63c0e | outside | 1.105 / 0.931 | 16 |
| 8 | 2.556 | 3.566 | 0.717 | 96e1ba5e92 | outside | 1.179 / 1.055 | 22 |
| 9 | 2.478 | 3.738 | 0.663 | c6bc645d7d | outside | 1.162 / 1.282 | 17 |
| 10 | 2.532 | 4.010 | 0.631 | e5ebd2e6c1 | outside | 1.570 / 1.514 | 22 |
| 11 | 2.540 | 4.032 | 0.630 | 70cafaab0f | outside | 1.649 / 1.525 | 23 |

（来源：`step3/d9/c/nostart2/d4_solve.log`）

- 不带 start 时，搜索到不了 ulysses 程序。最好的方案是 322f33a485，S1 3.229 ms，比 d 的 2.807 ms 高 15%。
- 322f33a485 是二维注意力切分：attention26 为 heads 2 × s 4 zigzag，elementwise19–25 为 heads 2 × s 4。

**写出的方案**（`c/plans/`，d6_plans.py；格式为 S1 fused / as written，单位 ms）：

| 方案 | 来源 | S1 fused / as written |
|---|---|---|
| m_d9_winner | 带 start 运行的第一名，与 d 相同的程序 | 2.807 / 3.027 |
| n_d9_best_outside | nostart2 的第一名 322f33a485 | 3.229 / 3.229 |
| o_d9_milp_optimum | 带 start 运行的 MILP 最优 137f9fcb0a | 3.389 / 3.409 |

**结论与后续。**
- C2 上用 DAG 行的搜索，带 start 时返回 d，不带 start 时返回一个 S1 高 15% 的方案。
- 没有任何搜索方案在 S1 上超过 d。
- commit `4c3bb50` 把 time class 漏洞记为 finding 并附带修复提案。下一步是 D10。

---

### C.4 D10：(3′) 行、带 block 的 time class、C2 确认搜索、C5 起步（NOTES §18；`step3/d10/`；commit `00f7669`）

**任务**（coordinator 下达）：
- 实现用户的行 (3′) 和更细的融合 time class；
- 在 C2 flat 8 上依次做检查 1–4，遇到第一个失败即停；
- 检查 4 之后无论结果如何，都不再调 C2；
- 然后在 C5 flat 8 上做：专家基线、注意力覆盖、抽样估计、搜索。

#### C.4.1 改动

- **Fix A**（`milp.py`，用户的 (3′)）：对每个 u ∈ Anc(v)，加一行
  `dags[u,v]: S_v − S_u ≥ Σ_{(p, W): p == u 或 u ∈ Anc(p), W ⊆ Anc(v) ∪ {v}} cs[p, W] − big·gate(u, v)`。
  - 这里 cs 是行 (2) 的 whole-first CE（设备上的最小值，按 reader 的 x 切换）；
  - 没有新增二元变量；(3) 保留。
- **Fix B**（`factored.py:304`，`tclass`）：每个时间 digit 也以同轴上排在它之前的 digit 的 `(n, role)` 为键。因此 `[s 2 t0]` 和 `[s 8 u, s 2 t0]` 属于不同的类。
- 运行脚本按 case 参数化，默认 C2，行为不变。
- 新增脚本：`d10_tclass.py`、`d10_dags.py`、`d10_cover.py`。

#### C.4.2 检查 1：(3′) 对 66 个 S1 调度——0 违反（`1_rows/rows.log`）

| 行类 | 评估行数 | 违反（> 0.01 µs） | 跳过（未用的 op） |
|---|---|---|---|
| dags | 1,851 | **0** | 2,733 |
| dags [fused] | 9,992 | 0 | 0 |
| dagc / dagc [fused] | 73,736 / 91,696 | 0 / 0 | 29,184 / 0 |
| dagi / dagi [fused] | 23,458 / 83,408 | 0 / 0 | 25,896 / 0 |
| dagp / dagp [fused] | 479 / 718 | 0 / 0 | 144 / 0 |
| stream（有数据边）/ [fused] | 4,904 / 5,200 | 1,425 / 4,576 | 0 |

保留的 stream 行违反情况与 D9 相同（最差 −3,777.8 µs）。这一 finding 不在本任务范围内。

#### C.4.3 检查 2：C2 重新定价、build、25 个 start；Fix B 的回归（`2_price/`）

**定价**（301 s）：
- 30,754 个 skeleton，257,750 个选项，dominance 后 62,830 个，113,099 个 pair；
- roofline piece 为 0。

**Fix B 对选项数的影响**：每个 op 的选项数在 Fix B 前后都相同。原因是 dominance 分组键（`factored.py:445`）已包含 need / producer key，而前置 digit 不同的选项在这些键上本来就不同。Fix B 改变的只是融合编码：tg 变量从 2,997 增加到 5,071。

**Build**：
- 235,619 变量（63,580 二元）、345,282 行、19,605,338 非零元；
- (3′) 贡献 381 行、3,350 个非零元；
- build 62.2 s；
- 25 个 start 全部映射成功，status 均为 2。

**time class 回归**（`2_price/tclass.log`）：把 D9 的 pool 12 映射到新 pickle 上。
- elementwise7 → `(('s', 2, 't0', (), ()),)`；
- elementwise8 → `(('s', 2, 't0', (), ((8, 'u'),)),)`。
- 固定 x 后单独最大化 f：
  - elementwise7 → 8 这条边 f 的最大值为 **0.0**（受 `tclass[e]` 行约束）；
  - elementwise6 → 7 这条边仍为 1.0。

#### C.4.4 检查 3：step b（`3_b/`）

- T3：32 passed。
- c_experts：没有 MILP / S1 > 1（对 S1 resolved 最大 0.986）。与 D9 相比只有 asynctp 变了：chunks 2 从 3.447 → 3.484 ms，chunks 4 从 3.464 → 3.488 ms。
- 固定程序：ulysses 2,650.3 µs（S1 2,806.9），o 2,653.1 µs（S1 3,147.8），都与 D9 相同。
- Spearman：34 个程序上 0.877，20 个不同方案上 0.830（D9 为 0.863 / 0.818）。没有 MILP / S1 > 1。
- **(3′) 是否起作用**（`3_b/dags.log`：每个程序带这些行求一次，再把所有 dags 行的右端设为 −1e9 求一次）：
  - 只在 34 个程序中的 2 个上抬高 T：asynctp chunks 2 +36.7 µs，chunks 4 +25.0 µs；起作用的紧行是 `dags[einsum27, elementwise28]`。
  - 对 ulysses、o 和 9 个 pool 程序，抬高量都是 0.0 µs。

#### C.4.5 检查 4：C2 flat 8 确认搜索，带 / 不带 start（`4_search/`）

参数与 D9 step c 相同，机器上只跑这一项。

| | D10 带 start | D10 不带 start | D9 带 start | D9 不带 start（nostart2） |
|---|---|---|---|---|
| T / bound，gap | 2.4751 / 2.4513，0.96% | 2.4811 / 2.4563，1.00% | 2.4742 / 2.4498，0.99% | 2.4776 / 2.4530，1.00% |
| 节点，秒 | 99，585.7 | 563，462.3 | 27，432.8 | 41，365.7 |
| pool → assignment → signature | 16 → 15 → 15 | 13 → 10 → 9 | 15 → 15 → 13 | 13 → 12 → 11 |
| S1 第一名 | ulysses（cf4257abb0）2.807 | fd9cfa37a0（outside）3.090 | ulysses 2.807 | 322f33a485（outside）3.229 |
| 最好的 outside，S1 ms | 9ef680e504 3.222 | fd9cfa37a0 3.090 | 3.319 | 3.229 |
| 不带 start 的第一名对 d（2.807） | | +10.1% | | +15.0% |
| pool MILP / S1 | 0.638–0.944 | 0.512–0.806 | 0.533–0.944 | 0.630–0.774 |
| pool 上的 Spearman | −0.071（15） | 0.867（9） | −0.110（13） | 0.173（11） |

- 不带 start 时 Spearman 为 0.867，但这包含一个启发式 incumbent c832ee80b0（MILP 12.976 / S1 25.320 ms，257 次 launch）。去掉它后 8 个方案上为 0.810。
- 两次运行都没有 pool 解 lower 失败，T4 均 ok，roofline piece 均为 0。

D10 带 start 的完整 re-rank 表（`4_search/starts/d4_solve.log`，模型值）：

| S1 rank | MILP ms | S1 ms | MILP / S1 | signature | label |
|---|---|---|---|---|---|
| 1 | 2.650 | 2.807 | 0.944 | cf4257abb0 | fsdp+ulysses（start = d） |
| 2 | 2.486 | 3.222 | 0.772 | 9ef680e504 | outside |
| 3 | 2.486 | 3.384 | 0.735 | b53eeb1538 | outside |
| 4 | 2.516 | 3.511 | 0.717 | 720d61e4e1 | outside |
| 5 | 2.501 | 3.513 | 0.712 | fec66a7ebe | outside |
| 6 | 2.640 | 3.684 | 0.717 | abd7214355 | outside |
| 7 | 2.475 | 3.703 | 0.668 | 6b5b594306 | outside（MILP 最优） |
| 8 | 2.478 | 3.711 | 0.668 | 400be00113 | outside |
| 9 | 2.497 | 3.731 | 0.669 | 61bac0a62e | outside |
| 10 | 2.484 | 3.786 | 0.656 | 683ad9ecfc | outside |
| 11 | 2.484 | 3.813 | 0.651 | 001b0c933b | outside |
| 12 | 2.520 | 3.852 | 0.654 | 11c03f35db | outside |
| 13 | 2.481 | 3.889 | 0.638 | 78e9a45e45 | outside |
| 14 | 2.522 | 3.948 | 0.639 | de5406b8f3 | outside |
| 15 | 2.535 | 3.949 | 0.642 | a272c6b96e | outside |

D10 不带 start 的完整表（`4_search/nostart/d4_solve.log`）：

| S1 rank | MILP ms | S1 ms | MILP / S1 | signature | label |
|---|---|---|---|---|---|
| 1 | 2.490 | 3.090 | 0.806 | fd9cfa37a0 | outside |
| 2 | 2.481 | 3.206 | 0.774 | 2ee187a023 | outside |
| 3 | 2.501 | 3.270 | 0.765 | 63d0a2f7a1 | outside |
| 4 | 2.499 | 3.276 | 0.763 | 6bbff82ef4 | outside |
| 5 | 2.500 | 3.326 | 0.752 | 76b8faec7b | outside |
| 6 | 2.608 | 3.501 | 0.745 | 59d728f8eb | outside |
| 7 | 2.570 | 3.579 | 0.718 | 72e6209fde | outside |
| 8 | 2.526 | 3.615 | 0.699 | f0621d771e | outside |
| 9 | 12.976 | 25.320 | 0.512 | c832ee80b0 | outside（启发式 incumbent） |

**写出的方案**（`4_search/plans/`，S1 fused / as written）：

| 方案 | 来源 | S1 fused / as written（ms） | 备注 |
|---|---|---|---|
| m_d10_winner | 与 d 相同的程序 | 2.807 / 3.027 | |
| n_d10_best_outside | fd9cfa37a0 | 3.090 / 3.109 | as written：compute 2.780、CE 0.853、wait comm 0.323、33 次 launch |
| o_d10_milp_optimum | 6b5b594306 | 3.703 / 3.868 | MILP 2.475 |

fd9cfa37a0 的结构：
- attention26 为 heads 2 × s 4 zigzag；
- einsum9 多一个 `('q_proj_weight001', 2, 't0')`；
- einsum27 / elementwise28 多一个 `('e', 2, 't0')`；
- 其余 op 与 d 相同。

**结论**：没有搜索方案在 S1 上超过 d。按任务要求，C2 不再继续调。

#### C.4.6 C5 flat 8 起步（NOTES §18.6；`d10/c5/`）

C5 = case("C5", "full") = deepseek_v3_prefill 的 "above" 段，即 MLA 注意力块。

**a. 校准后的专家基线**（`c5/b_baseline.log`；HEAD 上的校准 S1；872 个方案在 8 个进程上用 37 s lower 并定价；roofline piece 为 0）：
- catalog 共 26 项，其中 23 项适用：heads_x_agkv、tp_x_sp 是二维程序，head_chunked_ulysses 需要第二条 head 轴。
- 每项取最佳 1/N 放置、fused，报关键设备上的 ms。

| expert | S1 ms | compute / merge / NCCL / CE / wait comm / wait devices / launches |
|---|---|---|
| cm_asynctp | **13.805** | 12.329 / 0.715 / 0.000 / 2.124 / 0.761 / 0.000 / 43 |
| tpsp | 14.009 | 12.345 / 0.000 / 1.244 / 0.812 / 0.421 / 0.000 / 17 |
| ulysses | 14.312 | 12.291 / 0.000 / 0.000 / 3.009 / 2.020 / 0.000 / 14 |
| column_split | 15.458 | 12.643 / 0.000 / 1.244 / 1.929 / 1.571 / 0.000 / 17 |
| aglatent zigzag | 16.560 | 15.572 / 0.000 / 0.000 / 1.814 / 0.989 / 0.000 / 16 |
| ring zigzag | 16.884 | 14.173 / 1.941 / 0.000 / 8.030 / 0.770 / 0.000 / 28 |
| agkv zigzag | 19.114 | 12.159 / 0.000 / 0.000 / 7.569 / 6.808 / 0.147 / 15 |
| mercury | 19.651 | 7.865 / 0.000 / 0.000 / 3.575 / 2.399 / 9.388 / 14 |
| ring_merged_qkv | 22.431 | 20.315 / 1.941 / 0.000 / 7.507 / 0.175 / 0.000 / 26 |
| ring | 22.482 | 20.311 / 1.941 / 0.000 / 7.571 / 0.230 / 0.000 / 28 |
| aglatent | 23.515 | 23.055 / 0.000 / 0.000 / 1.386 / 0.460 / 0.000 / 15 |
| agkv | 26.224 | 19.642 / 0.000 / 0.000 / 7.571 / 6.582 / 0.000 / 14 |
| split_kv | 58.906 | 20.698 / 1.311 / 0.000 / 12.779 / 28.783 / 8.114 / 15 |
| tpsp[absorb]（3 个变体） | 2016.458–2021.132 | compute 2014.8–2019.5 |
| agkv[absorb] zigzag / ring[absorb] zigzag | 2832.731 / 2846.855 | compute 2831.9 |
| mercury[absorb] | 4295.786 | compute 1431.7，wait devices 2858.3 |
| agkv[absorb]（3 个变体）/ ring[absorb] | 5307.560–5321.679 | compute 5307.2–5311.6 |

- 校准前（NOTES §10.3）领先的是 cm_asynctp 10.356 和 ulysses 10.705 ms。校准后仍是同样三项领先（cm_asynctp、tpsp、ulysses），值为 13.8–14.3 ms。
- **吸收式形式比 naive 高 140–380 倍**（§10 时为 2–4 倍）。原因见 `c5/diag/absorb_nodes.log`：
  - tpsp[absorb] 中，吸收式注意力 `N_9d65473e956e3366` 的一次 launch 在每个设备上要 2012.036 ms；
  - 这个值来自 `tables/h100/leaf_measured.jsonl` 中 `impl:sdpa_math_parts` 那一行（2,012,035.6 µs）。该行是 H100 实测，但走的是物化 32768 × 32768 score 的 math path；
  - 作为对比，tpsp 的 naive attention53 为 9.523 ms。
- NOTES 记为“表的问题，是否测融合 kernel 由用户决定”。这一点引出了 C.9 的提案。

**b. 注意力覆盖（硬约束）**（`c5/cover.log`）：
- 对 C5 完整选项空间定价，16 个进程，464 s；
- 51,899 个 skeleton，933,867 个选项，dominance 后 198,599 个；
- roofline 定价的 attention piece 为 **0**，unique shape 也为 0。这是全量计数，不是抽样。

**c. 抽样成本估计**（`c5/estimate/`）：
- 2% 抽样给出 **42.4 … 121.9 min**。区间宽是因为 pair 数只有上下界（55,317 … 2,510,363）。
- 用精确 pair 数收窄（`cover_pairs.log`：348,327 个 pair）后得到 **52.9 min**，低于 1 h，因此运行。
- 收窄估计中的定价项为 857 s，其中 pair 部分 379 s = 348,327 × 11.55 ms / 10.62。
- 未抽样的部分：start 求解和 build 的规模扩展，假设与选项数 + pair 数线性。

**d. 搜索——停在 build**（`d10/scripts/chain_d10g.sh`）：
- **定价**（`c5/price.log`）：1,192 s，包括 options 428.9、dominance 35.5、pairs 711.2、save 10.4 s；pickle 497 MB；roofline piece 为 0。
  - 与收窄估计对比：pair 部分 711 s 对估计的 379 s（实测每 pair 2.04 ms，样本为 1.07 ms）；定价合计 1,192 s 对估计的 857 s。
- **Build 失败**（`c5/build.log`）：`ValueError: forest rows over a 2-core part of 24 ops`，出在 `_forest_sets`（`milp.py:694-725`）。
  - 融合省下的 launch 数按融合边的生成森林计。原做法是对候选图每个连通 2-core 部分的每个顶点子集 S 加一行 Σ l ≤ |S| − 1，超过 16 个 op 就拒绝。
  - C5 候选图（`c5/diag/core.log`）：54 个 op 上 64 条候选边；2-core 有 45 个 op，分成 4 部分：
    - 三个 7 op / 7 边的部分（RMSNorm 链）；
    - 一个 **24 op / 34 边**的部分：两条 RoPE 链、为它们产生输入的 op、读取它们结果的四种注意力形式，以及 elementwise48 / 50 / 52。
  - 2^24 个子集无法枚举。C5 上没有 build、solve 或出方案（`c5/STOPPED`）。

列出的三个选项都未尝试：
1. forest 多面体的扩展形式（Martin 1991），只用连续变量；
2. 带势的定向（MTZ），模型更小但松弛更弱；
3. 把子集行做成 callback 中的 lazy constraint。

**D10 的结论与后续**（NOTES §18.7）：
- C2 的检查 1–4 全部通过或已运行：
  - (3′) 在 66 个调度上成立；
  - Fix B 关上了 pool-12 漏洞；
  - 不带 start 的结果从 D9 的 +15.0% 降到 +10.1%。
- C5 完成了 a、b；c 收窄后在 1 h 内；d 停在 forest 行。
- 留给 coordinator / 用户的问题：forest 编码，以及只用 math path 测过的吸收式 MLA 叶子行。
- 下一步是 D11。

---

### C.5 D11：forest 行改为精确的有向多商品流形式；C5 build（NOTES §19；`step3/d11/`；commit `ddb3da1`）

**任务**（coordinator 下达）：
- 用只含连续变量、精确且紧凑的扩展形式替换子集枚举的 forest 行，所有部分走同一条代码路径；
- 在真实候选图和 C2 MILP 上验证；
- 然后从 D10 pickle 构建 C5（不重新定价）并搜索。

#### C.5.1 编码

- `_forest_sets` 删除。新增：
  - `core_parts(edges)`：返回候选图 2-core 的各连通部分；
  - `forest_rows(m, ops, edges, ell, tag)`。
- 对每个部分 H = (V, E)：
  - 加一个根 r，与 V 中每个顶点相连。H 的森林恰好是 H + r 的生成树限制到 E 上的结果。
  - 生成树多面体用有向多商品流形式（Magnanti & Wolsey 1995，§4，P_dmcf）：
    - 每条边两个方向的弧变量 y ≥ 0，另加 r → v 的弧；
    - 每个 v 的入弧和为 1；
    - 对每个 k ∈ V 有一份流 g^k ≤ y，在每个 v 处守恒：入 − 出 = [v == k]；
    - x_e = y_ij + y_ji，l_e ≤ x_e。
- 每个部分新增的变量数为 (2|E| + |V|)(1 + |V|)，行数为 |V| + |V|(2|E| + |V|) + |V|² + |E|，全部连续。
  - 对 C5 的 24 op / 34 边部分：变量 (68 + 24) × 25 = 2,300；行 24 + 24 × 92 + 576 + 34 = 2,842。

#### C.5.2 验证（`d11/1_valid/`）

**(i) 组件级**（`d11_forest.py`，在 D10 pickle 上）：
- 每个部分随机生成 200 个实例：每个实例从 [0.2, 1] 抽一个融合概率，权重 w ~ U[0, 1)；
- 比较三种解：
  - LP max Σ w l，约束为 l ≤ f 加 `forest_rows`；
  - 融合边上 Kruskal 求出的最大权森林；
  - 对 ≤ 16 op 的部分，再用 D10 的子集行解同一个 LP。

| 部分 | ops / edges | 新增 vars / rows | D10 行数 | 含环实例 | max \|new − Kruskal\| | max \|old − Kruskal\| |
|---|---|---|---|---|---|---|
| C2: 0 | 8 / 9 | 234 / 289 | 11 | 56 | 8.9e-16 | 8.9e-16 |
| C2: 1 | 8 / 9 | 234 / 289 | 11 | 73 | 8.9e-16 | 8.9e-16 |
| C2: 2 | 7 / 7 | 168 / 210 | 1 | 40 | 8.9e-16 | 8.9e-16 |
| C5: 0 | 24 / 34 | 2,300 / 2,842 | (2^24 个子集) | 140 | 5.3e-15 | - |
| C5: 1–3 | 每个 7 / 7 | 每个 168 / 210 | 每个 1 | 25 / 32 / 33 | 8.9e-16 | 8.9e-16 |

- 候选图：C2 为 25 个 op 上 27 条边，C5 为 54 个 op 上 64 条边；两者都没有平行边。
- `core_parts` 给出的部分与 D10 完全一致。
- 全部 1,400 个实例的误差都在 1e-9 以内，最大 5.3e-15（`forest_C2.log`、`forest_C5.log`）。

**(ii) C2 完整 MILP**：
- **LP 松弛**（`d11_rootlp.py`）：
  - T 为 2367.65980536064 对 2367.6598053606444 µs，差 4.6e-12 µs；
  - 变量 +636 = 234 + 234 + 168；
  - 行 +765 = 788 条流行 − D10 的 23 条子集行。
- **T3**：32 passed，32 行输出与 D10 逐字符相同（`compare.log`）。
- **c_experts**：与 D10 的最大 MILP T 差为 1.0e-4 µs；d8_fixed 的 34 个程序最大差 7.1e-9 µs。
  - Spearman 打印为 0.8764 / 0.8269，D10 为 0.8770 / 0.8299。差异来自近似并列：6 个程序都在 2653.085801 µs 附近，相差约 1e-10，排序属于数值噪声。T 舍入到 1e-6 µs 后两者都是 0.8764。

#### C.5.3 C5 build 与专家 start——停止（10 个吸收式 start 不可行）

**Build**（`d11/c5/build.log`）：
- 866,687 变量（200,137 二元）、1,498,368 行、75,339,042 非零元；
- forest 部分：24 / 34（2,300 变量 / 2,842 行），以及 3 个 7 / 7（各 168 / 210）；
- load 22.9 s，build 205.5 s。

**Start**：catalog 中 23 项能映射。
- **13 个可行**，全部 MILP ≤ S1（对 1/N S1 最大 0.970，对 resolved 0.971）。例如：
  - tpsp 13.585 / 14.009 ms
  - ulysses 12.795 / 14.312 ms
  - cm_asynctp 13.039 / 13.805 ms
  - column_split 14.524 / 15.458 ms
  - mercury 13.182 / 19.651 ms
- **10 个吸收式 start 不可行**（status 3）：tpsp[absorb] × 3、agkv[absorb] × 4、ring[absorb] × 2、mercury[absorb]。

**原因**（`c5/diag/infeas.log`：只对 tpsp[absorb] 求 IIS，2 s）：
- 冲突行是 `cover[elementwise48]`（Σ x = use = 1），而 elementwise48 的所有 x 都被固定为 0。
- `FSpace.optional` 只在两种情况下把 op 标为 optional：默认选择不计算它，或它某个输出类有两个生产者。
- 共 49 / 74 个 op 被判为 required。每个吸收式专家都略去了其中 5 个：elementwise48、einsum49、elementwise50、elementwise51、elementwise52。
- 这 5 个 op 都是各自类的唯一生产者，但只被 naive 的 attention53 读取，而 attention53 本身是 optional。旧规则没有沿这条依赖传播。

**提案**（未运行）：required = 从 case 输出出发、经由“恰有一个生产者 op”的类求得的不动点，其余都是 optional。

**途中发现并修复的脚本 bug**：
- 第一次 build（`c5/build_leak/`）显示 cm_asynctp、ring_merged_qkv、column_split、split_kv 也不可行。
- 原因：d2_build 恢复 start 的 bound 后，下一个 start 在 `update` 之前读取“原始” bound，而 gurobipy 返回的是上次 update 时的值（`c5/diag/lazy_update.log`：`x.LB = 0` 后不 update，读出来是 1.0）。
- 修复：恢复后调用 `M.update()`。修复后第二次 build 中这 4 个可行。
- C2 的各 start 固定的变量集合相同，所以 D6–D11 的 C2 结果不受影响。

**估计**：两次运行约 33 min。**未运行**，因为任务要求全部专家 start 可行。

**后续**：留给 coordinator / 用户的选择是 optional-op 规则，或者只用 13 个可行 start 运行。下一步是 D12。

---

### C.6 D12：optional op 的不动点规则（太弱）；C5 600 s 运行（NOTES §20；`step3/d12/`；commit `5cbf47b`）

**任务**（coordinator 下达）：
- 把 §19.3 的规则实现为统一的通用图规则，在已有 pickle 上重算 `optional`（不重新定价）；
- 检查 1–3，遇到第一个失败即停；
- 然后按 D11 规定运行 C5 搜索；
- 外加用户追加的项：resident 替代路径。

#### C.6.1 规则

`price.optional_ops(case)`：
- R 是最小不动点：从每个“恰有一个生产者 op”的 case 输出类的生产者出发；
- 若 R 中某 op 的输入类恰有一个生产者 op，且该类既不是 resident 权重类、也不是 case 输入，就把这个生产者加入 R；
- R 之外的 op 都是 optional。
- `Space`、`FSpace` 和 `FSpace.load` 都调用这个函数。

#### C.6.2 检查 1：C2——集合变了，T3 与 c_experts 不变（`1_optional/C2.log`、`1_c2/`）

- C2 共 34 个 op，optional 从 **8 → 17**。新增的 optional 是 elementwise0–8，即输入 RMSNorm。
  - 它的输出 E_000010 被 einsum9 / 10 / 11 读取，这三个 op 的输出类都有两个生产者（G′ 的替代路径）；
  - 它还被 N_58339041333edf12 读取，而后者本身是 optional。
  - 所以不动点到不了 norm，尽管每一种选择都会计算它。
- T3 32 passed，与 D11 逐行相同。
- c_experts 与 D11 的最大差为 9.1e-12 µs。
- （附记，非任务要求）C2 LP 松弛从 2367.660（D11）降到 **2361.931 µs**：9 个 use 二元变量放松了用 1 − use 门控的行。

#### C.6.3 检查 2：C5——集合、重建、23 个 start（`1_optional/C5.log`、`2_c5/build.log`）

- C5 共 74 个 op，optional 从 **25 → 73**，只有 elementwise55（case 输出的残差加）仍是 required。
- 重建：866,735 变量（+48 个 use）、1,498,365 行、75,375,300 非零元。
- **23 个 start 全部可行**（status 2）。

23 个 start 的值（ms，模型值）：

| expert | MILP | S1 1/N | MILP / S1 1/N | S1 resolved | MILP / S1 resolved |
|---|---|---|---|---|---|
| tpsp | 13.585 | 14.009 | 0.970 | 14.009 | 0.970 |
| ulysses | 12.795 | 14.312 | 0.894 | 14.312 | 0.894 |
| agkv / zigzag | 15.001 | 26.224 / 19.114 | 0.572 / 0.785 | 19.956 | 0.752 |
| ring / zigzag | 16.327 | 22.482 / 16.884 | 0.726 / 0.967 | 18.732 | 0.872 |
| aglatent / zigzag | 15.941 | 23.515 / 16.560 | 0.678 / 0.963 | 16.420 | 0.971 |
| mercury | 13.182 | 19.651 | 0.671 | 14.740 | 0.894 |
| cm_asynctp | 13.039 | 13.805 | 0.945 | 13.805 | 0.945 |
| ring_merged_qkv | 16.432 | 22.431 | 0.733 | 18.140 | 0.906 |
| column_split | 14.524 | 15.458 | 0.940 | 15.458 | 0.940 |
| split_kv | 49.904 | 58.906 | 0.847 | 51.964 | 0.960 |
| tpsp[absorb] | 2016.253 | 2016.458 | 1.000（0.9999） | 2016.458 | 1.000 |
| tpsp[absorb] precomputed（两种） | 2020.707 | 2021.132 | 1.000 | 2021.132 | 1.000 |
| agkv[absorb] / zigzag | 2835.963 | 5307.560 / 2832.731 | 0.534 / **1.001** | 2836.720 | 1.000 |
| agkv[absorb] precomputed（两种） | 2840.437 | 5313.142 | 0.535 | 2842.301 | 0.999 |
| ring[absorb] / zigzag | 2848.656 | 5321.679 / 2846.855 | 0.535 / **1.001** | 2849.394 | 1.000 |
| mercury[absorb] | 2865.438 | 4295.786 | 0.667 | 2867.283 | 0.999 |

**两个吸收式 zigzag start 超过其专家自身的 S1**：
- agkv[absorb] zigzag：2835.963 对 2832.731，**+3.232 ms**；
- ring[absorb] zigzag：2848.656 对 2846.855，**+1.801 ms**。

**单位更正（D16 中做出）**：D12 的报告、commit `5cbf47b` 的 body 和当时的 NOTES §20.3 都把这两个差写成了 “3.2 / 1.8 **µs**”，这是单位错误，表中单位是 ms。NOTES §20.3 已在 D16 中改正，commit `c997961` 的 body 也写明了更正；`5cbf47b` 的 body 仍然是旧的错误写法。

NOTES 当时的解释：
- 因子化空间每个 skeleton 只定价一个变体：局部 digit 和 zigzag 在定价时解析为计算最省的那个变体。
- 所以 zigzag 专家与对应的非 zigzag 专家从相同的选项出发，MILP T 和 resolved S1 都相同。
- 对 S1 resolved 来说，所有 start 都满足 MILP ≤ S1。
- NOTES 把这一点记为空间覆盖的事实，而不是松弛被违反。吸收式形式当时在 2,000+ ms 量级，不参与竞争，所以继续往下检查。C.11.3 对这个“代表程序”做了拆解。

**Resident 替代路径**（用户追加；`1_optional/residents.log`）：
- C2 有 1 个 resident 类，C5 有 6 个，每个类的生产者都是 optional。
- 读 resident 而不计算它的 C5 专家（tpsp[absorb] / agkv[absorb] precomputed、ring_merged_qkv）全部可行。

#### C.6.4 检查 3：合法程序没有丢失（`3_legal/legal.log`）

D9 不带 start 时的 13 个 pool 程序，固定 x / 权重 / resident 后全部可行：
- MILP T 在 2.478–2.556 ms 之间，与 D9 的 pool 值相差都不超过 0.001 ms；
- 唯一例外是 pool 12：13.008 对 12.908。这与 D10 的 time class 现在强制其 elementwise7 → 8 边 f = 0 一致。

#### C.6.5 检查 4：C5 600 s 搜索——时限在 root LP 之前就到了（`4_search/`）

参数与 D9 / D10 相同（TimeLimit 600、MIPFocus 1、MIPGap 0.01、Threads 8、pool 200）。presolve 之后剩 716,052 行、839,178 列、52.8 M 非零元。

| | C5 带 23 个 start | C5 不带 start |
|---|---|---|
| 600 s 内完成的阶段 | start 处理 150.5 s，presolve 369.1 s，root LP 未开始 | presolve 366.2 s，root barrier 214.5 s，0 次迭代 |
| incumbent | tpsp 13.585、ulysses 12.795 ms（都来自 start） | 两个启发式解，都是 31.958 ms，出现在 601 s |
| T / bound，status | 12.795 / 0.062 ms（gap 99.5%），9 | 31.958 / 0.062 ms（gap 99.8%），9 |
| pool → assignment → signature | 2 → 2 → 2 | 2 个解；后处理未到达 |
| S1 第一名 | tpsp 的程序（7a59b3cd31）14.009 ms | - |
| pool MILP / S1；Spearman | 0.894–0.970；−1.0（2 个方案） | - |
| T4 | ok（误差 3.6e-16） | 在 small 实例上 Illegal |
| 墙钟 | 20:57:59–21:12:14（14.3 min） | 21:12:14–约 21:27，exit 1 |

带 start 运行的 re-rank（`starts/d4_solve.log`）：

| S1 rank | MILP ms | S1 ms | MILP / S1 | signature | d4_solve 的 label | d6_plans 的签名匹配 |
|---|---|---|---|---|---|---|
| 1 | 13.585 | 14.009 | 0.970 | 7a59b3cd31 | outside | tpsp |
| 2 | 12.795 | 14.312 | 0.894 | 815de7c4b1 | outside | ulysses |

（d4_solve 的 C5 catalog key 对不上融合后的专家方案，所以 label 显示为 outside；d6_plans 按签名匹配出它们是 tpsp 和 ulysses。）

- **不带 start 运行的失败**：T4 把胜出程序翻译到 case("C5", "small") 时，`check_family` 抛出 `Illegal: C2 elementwise48: q_b_proj_weight00 (32) does not split into [4, 4, 4]`。这次运行没有写出 JSON。
- d6_plans（只在带 start 的运行上跑）：
  - S1 第一名是 tpsp，14.009 ms fused（as written 14.799），没有超过 cm_asynctp 的 13.805 ms；
  - tpsp 就是去掉 collective-matmul 分块的 cm_asynctp；
  - o_d12_milp_optimum 就是 ulysses 的程序。

**结论**：时限 600 s 时 C5 实际上没有做搜索。start 处理加 presolve 就用掉 520–600 s，root LP 跑不完。

**留给 coordinator 的问题**（NOTES §20.6）：
- C5 的时限；
- small 实例放不下的程序上的 T4；
- 这条规则给出的松弛更弱（C2 LP 2367.660 → 2361.931 µs；C5 74 个 op 中 73 个 optional）。

D13 依次处理了这三项。

---

### C.7 D13：精确的 required-op 规则；C5 1,800 s 测量性运行（NOTES §21；`step3/d13/`；commit `fdb21c4`）

**任务**（coordinator 下达，对应 §20.6 的三个决定项）：
- 第 3 项：精确规则；
- 第 2 项：T4 不适用时记为 not applicable；
- 第 1 项：用 23 个 start 在 TimeLimit 1,800 s 下跑一次，测量求解过程。

#### C.7.1 改动

- `price.optional_ops`：op p 为 required，当且仅当在 G′ 语义下没有 p 就推不出 case 输出。
  - 初始可用的有：case 输入、权重、resident 参数类；
  - 若一个类有某个不同于 p 的生产者，且该生产者的输入类都可用，则这个类变为可用；重复直到不动点；
  - 要求每个 case 输出都变为可用。
  - 每个 op 做一遍前向传播。
- `d4_solve.py`：T4 先在 small 实例上对每个 family 跑 `check_family`。若抛出 Illegal，记为 `t4 = {applicable: false, reason}`，运行继续。

#### C.7.2 required 集合（`1_required/required.log`）

| case | ops | optional | required | G′ 选择组合数 | 暴力验证 |
|---|---|---|---|---|---|
| C2 | 34 | 8 | 26 | 16 | 已运行：16 种都合法，各组合 `lower.computed` 的交集 == required |
| C5 | 74 | 30 | 44 | 163,840 | 未运行（> 10^4） |

- C2 的 optional 集合恰好是 D11 的 8 个；D12 的 9 个 RMSNorm op 重新变回 required。
- C5 的 optional = D11 的 25 个 + elementwise48、einsum49、elementwise50、elementwise51、elementwise52。
- C5 的 required = 三条 RMSNorm 链 + einsum19 + elementwise21 + 两条 RoPE 链 + elementwise55。
- 所有 resident 类的生产者都是 optional。

#### C.7.3 模型、start、pool 程序

- C2 模型和 LP 松弛与 D11 相同，LP 值 2367.65980536064 µs 精确到最后一位，所以没有重跑 T3 / c_experts。
- C5 重建：866,692 变量（200,142 二元）、1,498,368 行、75,342,297 非零元。
  - 23 个 start 全部 status 2，MILP ≤ S1 resolved；
  - 各 MILP 值与 D12 相差不超过 2e-8 µs。
  - 两个吸收式 zigzag start 仍高于它们的 1/N S1（2835.963 对 2832.731 ms，2848.656 对 2846.855 ms），NOTES 记为“接受”。
- D9 的 13 个 pool 程序全部可行，MILP T 与 D12 相同。

#### C.7.4 C5 测量性运行：TimeLimit 1,800 s，23 个 start（`5_run/`）

- 参数：MIPFocus 1、MIPGap 0.01、Threads 8、PoolSearchMode 0、pool 200；机器上只跑这一项。
- 时间：21:48:17–22:05:53，共 17.6 min（load 22.5 s、build 205.2 s、solve 799.7 s、post 8.8 s）。
- 运行**在 1% gap 处停止**，没有撞到时限。

| 阶段（Gurobi runtime） | 内容 |
|---|---|
| 0–151 s | 处理 23 个 MIP start，用 150.7 s；incumbent tpsp 13.585 ms（7.1 s）、ulysses 12.795 ms（13.9 s） |
| 151–520 s | presolve 368.8 s；剩 715,883 行、839,089 列、52.75 M 非零元（175,048 二元） |
| 520–703 s | root LP（concurrent，barrier 胜出：76 次迭代，635–702 s；crossover 0.6 s）；bound 11.6947 ms |
| 703–782 s | root cut（Gomory、cover、MIR、flow cover 129、RLT …）：bound 11.6947 → 11.7035 ms |
| 730–794 s | 启发式 incumbent 11.977（730 s）、11.890（791 s）、11.791 ms（794 s） |
| 800 s | gap 0.745% < 1%：status 2，1 个节点，77,790 次 simplex 迭代；Gurobi 14.5 GB，RSS 17.5 GiB |

- Gurobi root 行原文："Root relaxation: objective 1.169472e+04, 39622 iterations, 82.04 seconds"。
- 轨迹（runtime s, incumbent ms, bound ms）：(621, 12.795, 0.382) → (703, 12.795, 11.695) → (736, 11.977, 11.695) → (782, 11.977, 11.704) → 结束 (800, 11.791, 11.704)。

pool 共 6 个解 → 5 个 assignment → 5 个 signature，按 S1 重排；胜出者 T4 ok（误差 3.6e-16）。完整表（`5_run/starts/d4_solve.log`）：

| S1 rank | MILP ms | S1 ms | MILP / S1 | signature | 来自专家 | CE / wait comm (ms) | launches |
|---|---|---|---|---|---|---|---|
| 1 | 13.585 | 14.009 | 0.970 | 7a59b3cd31 | tpsp | 0.812 / 0.421 | 17 |
| 2 | 12.795 | 14.312 | 0.894 | 815de7c4b1 | ulysses | 3.009 / 2.020 | 14 |
| 3 | 11.791 | 17.799 | 0.662 | 0f4a85e7cd | -（MILP 最优） | 5.617 / 6.131 | 35 |
| 4 | 11.977 | 18.419 | 0.650 | 37d9598e40 | - | 6.816 / 6.271 | 34 |
| 5 | 11.890 | 18.865 | 0.630 | 9d44f2018d | - | 5.969 / 6.588 | 33 |

- Spearman(MILP T, S1) = **−0.7**。
- S1 第一名是 tpsp（14.009 ms），没有超过 cm_asynctp（13.805 ms）。
- 最好的 outside 方案是 MILP 最优 0f4a85e7cd：S1 17.799 fused / 17.945 written，比 cm_asynctp 高 29%（17.799 / 13.805 = 1.289）。
- 0f4a85e7cd 相对 cm_asynctp 的结构变化：
  - q 侧多个 op 从 heads/8 改为 s/8；
  - attention53 为 heads 2 × s 4 zigzag，外加 heads 时间 digit 2；
  - einsum54 为 `[s 8 u, e 8 t0 (shifted), e 2 t1]`，o_proj 权重走 relay。
- MILP 给它的价比 ulysses 低 1.0 ms，S1 却比 ulysses 高 3.5 ms。差距来自通信：CE 5.6 ms、wait comm 6.1 ms，而 ulysses 为 3.0 / 2.0 ms。

**这次运行说明了什么**（NOTES §21.5）：
- **时间**：带 start、MIPGap 1% 时，每次运行约 17–18 min 墙钟（只测了一次）。不带 start 的运行没做；D12 的不带 start 运行要到 601 s 才出第一个 incumbent。
- **限制结果的不是时间**：
  - 在 1% gap 下，MILP 的最好方案在 S1 中比最好的专家高 29–37%；
  - 它们的 MILP / S1 只有 0.63–0.66，专家为 0.89–0.97；
  - 排序是反的（Spearman −0.7）；
  - S1 第一名是一个 start。
- 结论：在 C5 上，MILP 和在 C2 上一样，低估了它偏好的那些方案的通信。

**后续**：用户 / coordinator 提出 D14 的诊断问题。同时提出了吸收式 MLA 叶子的提案（C.10）。

---

### C.8 D14（只做诊断）：C5 的 0f4a85e7cd（o）对 ulysses（815de7c4b1）（NOTES §22；`step3/d14/`；commit `7048280`）

**问题**：o 的 MILP T 为 11.791 ms，S1 却为 17.799 ms；ulysses 为 12.795 / 14.312 ms。差距从哪里来？

约束：
- 不改规则、行或 S1；
- §22.6 的反事实行只加在固定模型的 scratch 副本上，用完即删。

NOTES 记录的分工：
- 分类 (a)/(b)/(c) 是用户给的；
- (c) 只做量化，这是 coordinator 划定的范围。

#### C.8.1 S1 的定义（common/cost.py）

- **资源**：
  - 一次 CE 拷贝占两个资源：("copy", 接收方) 和 ("copy_src", 发送方)（cost.py:622）；
  - 一次 launch 占 ("compute", 设备)。
- **调度**（cost.py:802-823）：每个资源一个按 `Node.order` 排序的有序队列。节点的开始时间 = 其依赖与队列前驱中最晚的完成时间；`Node.after` 记下最后完成的那个。
- **busy 与关键设备**：busy[d][engine] 是 (engine, d) 上所有节点的 dur 之和；d* 是最后一个节点完成最晚的设备。
- **compute / merge / nccl**：只统计 d* 上计算流节点的 dur。
- **wait_comm / wait_devices**（cost.py:756-768）：对 d* 上每个 launch，把它与上一个 launch 完成之间的空隙沿 `Node.after` 回溯：
  - 空隙中 CE / NCCL 节点运行的时间计入 wait_comm；
  - 其他节点计入 wait_devices；
  - 最后一个 launch 之后，从 makespan 开始同样回溯。
- **ce**：busy[d*]["copy"]，即拷进 d* 的全部 CE。
- 下文的拆分只对回溯链上的同一组 link 分类，所以各部分之和必然等于上述总数。

MILP 一侧，供阅读下文：
- dagp / dags 只对 whole-first reader 计 cu。whole-first 指每个设备只有一个 task（`milp.py:293-295`）。
- cu 是 pair 拷进各设备的 CE busy 在设备上的最小值。
- DAG 行只用 "copy" 和 "compute" 的 busy；copy_src 只出现在 `engine[copy_src, d]` 这一行（T ≥ 其和，`milp.py:148`）。

#### C.8.2 固定程序求解与组件对比（`1_diag/diag.log`、`derived.log`；模型值，单位 µs，d* = 0）

d14_diag.py 的做法：
- 固定每个程序（x、resident、权重 start、融合边），以 MIPGap 0 最小化 T；
- 再固定二元变量，在该 T 下最小化 Σ(S + F)，得到一个最早调度。

结果：ulysses MILP T 12,794.6，o 11,791.4，与 D13 一致。

| (µs；d* = 0) | ulysses S1 | ulysses MILP | o S1 | o MILP |
|---|---|---|---|---|
| compute（S1）/ d* 上 compute engine（MILP） | 12,291.4 | 12,287.3 | 11,667.9 | 11,663.8 |
| MILP options busy − fusion savings | - | 13,224.4 − 937.1 | - | 12,600.5 − 936.7 |
| merge / NCCL | 0 / 0 | - | 0 / 0 | - |
| 拷进 d* 的 CE（S1 ce）/ MILP copy engine | 3,009.2 | 3,009.2 | 5,617.4 | 5,429.8 |
| MILP copy_src engine | - | 3,009.2 | - | 4,785.7 |
| wait comm / wait devices（S1） | 2,020.2 / 0.0 | - | 6,131.4 / 0.0 | - |
| T − compute engine（MILP 空闲） | - | 507.3 | - | 127.6 |
| d* 上的 launch 数 | 14 | - | 35 | - |

- 两者的计算部分 S1 − MILP 都只有 4.1 µs。
- S1 − MILP T：ulysses 为 1,517.1 µs，o 为 **6,007.9 µs**。

o 解中的门控值：
- 三条边 pipe = 1：E_000065（elementwise51 → attention53）、E_000061（einsum49 → elementwise51）、E_000066（elementwise52 → attention53）。
- 非零 cu 只出现在权重和 E_000067（186.6）上。
- ulysses 的非零 cu 包括 E_000059 525.7、E_000065 376.9、E_000066 525.7。
- o 的固定程序上 pipe 二元变量不唯一：d14_pipe.py 对同一程序求解时 pipe 了 5 条边，S[attention53] = 1,214.0，而 `diag_o.json` 中为 1,370.7。

#### C.8.3 attention53 的 5,204.4 µs 等待及其排队链（`1_diag/waits.log`、`waits_o.csv`）

o 在 d* 上共有 8 次带等待的 launch，其中一次占主导：

| d* 上的 launch | 空隙 | 等待的对象 | 发出时刻 | 开始时刻 | 排队 | dur |
|---|---|---|---|---|---|---|
| attention53（launch 128） | **5,204.4**（1,862.8 → 7,067.2） | ce E_000059（Q）7→0 | 1,526.0 | 6,924.4 | 5,398.5 | 142.8 |
| einsum54（launch 164） | 373.5 | ce o_proj 权重 7→0 | 0.0 | 16,599.7 | 16,599.7 | 11.3 |
| einsum19（launch 48） | 116.1 | ce q_b_proj 权重 7→0 | 0.0 | 892.0 | 892.0 | 31.8 |
| elementwise51（launch 96） | 109.2 | ce E_000061 3→0 | 807.7 | 1,693.4 | 885.7 | 98.5 |
| einsum54（launch 156） | 97.9 | ce E_000067 4→0 | 16,064.6 | 16,064.6 | 0.0 | 97.9 |
| 三次权重 gather | 30.6、27.4、172.2 | norm、q_a、kv norm 权重 | 0.0 | | | |

**排队链**（`waits_o.csv` 的 `behind` 列）：
- attention53 的 Q 拷贝 7→0 在 copy_src:7 上排在 7→4 之后；
- 7→4 又在 copy:4 上排在 E_000065 的 3→4 拷贝之后；
- 再往前是一串 E_000065 / E_000066 拷贝：3→4..7、2→3..7、2→0、2→1、1→7、0→7，分布在 copy_src:2、copy_src:3 和 copy:4–7 上。

ulysses 在 d* 上有 5 次带等待的 launch：
- attention53 等 E_000059 7→0 共 1,428.2 µs：发出 1,320.7，开始 2,991.8，排队 1,671.1；
- einsum54 等 E_000067 共 361.7 µs；
- 三次权重 gather。

**MILP 在这些边上的 lag 与行**（"room" = 行的右端减左端，即 Gurobi 的 Slack 取负）：
- **o 的 Q 边 E_000059**：
  - pair 阻塞 lag 275.3，拷进 d* 的 CE busy 275.3，MILP S_c − F_p = 515.4；
  - dagp[attention53] 的 room 为 1,094.7，dags[elementwise48, attention53] 的 room 为 659.6；
  - 这两行都**没有** E_000059 / E_000065 / E_000066 的非零 cu 项，因为 attention53 的选项不是 whole-first（`pipe.log`："whole-first for attention53: False"）。
- **ulysses 的同一条边**：dagp[attention53] 的 room 为 0.0（紧），S[attention53] = 1,549.8 由它决定。
- **o 的 K / V 边**：
  - E_000066：n = 2，每 slot lag 963.4，pipe 起始行紧（S_c = 1,214.0 = S_p + task(p, 0) + 963.4），完成行 room 4,563.5；
  - E_000065：每 slot lag 502.8，起始行 room 147.6。

#### C.8.4 三类拆分与闭合（`waits.log`、`waits.json`）

两种拆分：
- **Split A**（用户的分类）：每条 link 按 launch 所等待传输的那条边分类。
  - (b) 被等待的边 pipe / overlap = 1（先判断这一条）；
  - (a) 进出注意力 op 的边；
  - (c) 经队列到达的另一个 tensor 的 link；
  - 其余为 residual。
- **Split B**：按实际运行的那次传输的边分类。

| µs | o：split A | o：split B | ulysses：split A | ulysses：split B |
|---|---|---|---|---|
| (a) 注意力进 / 出 | 383.4 | 631.8 | 887.4 | 1,790.0 |
| (b) pipe / overlap 边 | 109.2 | 5,028.1 | 0.0 | 0 |
| (c) 跨边排队 | **5,308.9** | - | 1,044.2 | - |
| residual / 权重 | 329.9 | 471.5（权重） | 88.6 | 230.3（权重） |
| 和（报告值 6,131.4 / 2,020.2） | 6,131.4（闭合误差 9.1e-13） | 6,131.4（9.1e-13） | 2,020.2（0.0） | 2,020.2（2.3e-13） |

o 的 (c) = 5,308.9 µs，可以按三种方式再分：
- 按实际运行的 tensor：E_000065 2,991.1、E_000066 1,927.8、E_000067 248.3、q_b_proj 权重 141.6；
- 按目的地：拷往其他设备 5,166.1、拷进 d* 142.8；
- 按队列：copy_src:2 1,747.1、copy_src:3 1,227.2、copy:7 371.9、copy:4 218.7。

拷进 d* 的 CE busy 按类分：
- o：a 481.3、b 3,711.6、权重 1,424.5，和 5,617.4（闭合 −1.0e-11）；
- ulysses：a 1,790.0、权重 1,219.3，和 3,009.2。

**由此**：按用户的分类，o 的 wait comm 由 (c) 主导：6,131.4 中有 5,308.9。其中 5,166.1 是两条 pipe 边（E_000065、E_000066）拷往其他设备的 K / V，这些拷贝在 copy_src:7 的队列里排在 Q 拷贝 7→0 前面。NOTES 写明：已按要求量化，但其在 MILP 中的成因**未被证明**（§22.7）。

#### C.8.5 whole-first 排除与反事实 CF1–CF3（`5_cf/cf.log`、`derived.log`）

**MILP 没有收取的部分（已证明）**：o 中注意力的输入不是 whole-first，所以 Q / K / V 的 cu 都没有进入 dagp[attention53] 或 dags[u, attention53]。

**反事实的做法**：在 o 固定模型的 scratch 副本里，只改动一处——把注意力的三条输入传输当作 whole-first 计入 dagp / dags（行用完即删），秒数取三种口径。
- 预测值在重新求解之前，由基准解算出：base T 11,791.4，S[attention53] 1,214.0，F[attention53] 10,528.1，各设备 dur 8,997.4–9,125.0。

| 反事实（计入的秒数） | 行数 | S[attention53] 的下界 | 预测 T 升幅 | 求解后 T | 实际升幅 |
|---|---|---|---|---|---|
| CF1：pair CE 在设备上的最小值（模型的 cu 规则） | 60 | 2,480.4 | 1,077.4 | 12,868.7 | +1,077.4 |
| CF2：pair 拷进每个设备的 CE，逐设备一行 | 480 | 4,212.5 | 2,809.5 | 14,600.8 | +2,809.5 |
| CF3：S1 实际拷进每个设备的 CE（timeline_o.csv） | 480 | 4,341.2 | 2,938.2 | 14,729.5 | +2,938.2 |

- 每次的升幅都与预测完全一致。
- 只加 CF1 时，o 的固定 T（12,868.7）比 ulysses（12,794.6）高 74.2 µs。ulysses 的注意力本来就是 whole-first，不受影响。这正是 S1 给出的排序。
- 输入秒数（pair 口径 / S1 口径）：
  - E_000059：275.3 / 550.5（S1 285.5 / 571.0）；
  - E_000066：1,101.0–1,926.8（S1 1,142.1–1,998.6）；
  - E_000065：828.2–1,459.2（S1 855.5–1,495.6）。
  - S1 的实际秒数比 pair 高 2.5–3.9%。
- 各级增量（`derived.log`）：
  - whole-first 排除：1,077.4 µs（CF1 − base）；
  - 设备最小值：再多 1,732.1（CF2 − CF1）；
  - pair 秒数对 S1 秒数：再多 128.7（CF3 − CF2）。
  - 1,077.4 + 1,732.1 + 128.7 = 2,938.2 = CF3 升幅。

**(b) 类，逐条 pipe 边拷进 d***：

| 边 | n | MILP last / n，tail / n | S1 每个 plan step 拷进 d*（拷贝数、µs、start − ready） |
|---|---|---|---|
| E_000066 elementwise52 → attention53 | 2 | 963.4，963.4 | step 24：7、999.3、621.5；step 25：7、999.3、2,587.0 |
| E_000065 elementwise51 → attention53 | 2 | 502.8，912.0 | step 25：2、373.9、1,816.4；step 26：4、747.8、3,635.2 |
| E_000061 einsum49 → elementwise51 | 2 | 281.5，281.5 | step 22：3、295.6、239.7；step 23：3、295.6、688.6 |

S1 中 attention53 在 d* 上的第一次 launch 开始于 7,067.2 µs。

#### C.8.6 剩下的 3,069.7 µs——UNVERIFIED（NOTES §22.7）

- o 的 S1 − MILP 差距为 6,007.9 µs。CF3 之后剩下 6,007.9 − 2,938.2 = **3,069.7 µs**（`derived.log`：o S1 − CF3 T = 3069.7 µs；NOTES §22.7 正文写成 3069.8，是舍入不一致）。
- **UNVERIFIED**：这部分是否就是跨设备的 copy_src / copy 引擎 FIFO（即 (c) 类）。
  - 没有做过在 attention53 开始之前收取 copy_src 或其他设备队列的反事实；coordinator 把 (c) 限定为只量化。
  - 代码事实只有两条：copy_src 只进入 T ≥ 和的那一行（`milp.py:148`）；DAG 行只用 "copy" / "compute" 的 busy（`milp.py:182, :190`）。
- **UNVERIFIED**：S1 的静态有序队列（`Node.order`，cost.py:811）是否与 H100 对这个方案的实际发出顺序一致。没有测过，因为没有 H100。

#### C.8.7 `merge_starts` 与合并后的表（NOTES §22.8；`2_merge/merge.log`）

**改动**：
- `milp.py`：`MILP.program` 改为通过模块函数 `assemble(S, x, fused, mat, z)` 构建程序，代码本身不变。
- `d4_solve.py`：取得 pool 之后，`merge_starts` 把 STARTS_JSON 中每个已映射的 start 也加进来：
  - 带上它固定求解的 MILP T 和 x / f / mat / z；
  - 按 signature 去重；与 pool 解重复时保留较低的 MILP T，并列出对应的 start；
  - re-rank 范围 = pool 前 20 名 + 全部 start。
- 重构后 T3 32 passed，与 D11 逐行相同（`3_t3/t3.log`）。

**用 D13 保存的文件合并**（没有新求解）：5 个 pool signature 加 23 个已映射 start，去重后为 19 个 signature。每个 start 在这里的 S1 都等于 d2_build 的 S1 resolved，最大差 0.0 µs。

| S1 rank | MILP ms | S1 ms | MILP / S1 | signature | 来源 |
|---|---|---|---|---|---|
| 1 | 13.039 | **13.805** | 0.945 | 5fc60ae786 | start: cm_asynctp |
| 2 | 13.585 | 14.009 | 0.970 | 7a59b3cd31 | pool 5；start: tpsp |
| 3 | 12.795 | 14.312 | 0.894 | 815de7c4b1 | pool 4；start: ulysses |
| 4 | 13.182 | 14.740 | 0.894 | 5db72cd4c0 | start: mercury |
| 5 | 14.524 | 15.458 | 0.940 | e046b9aa8e | start: column_split |
| 6 | 15.941 | 16.420 | 0.971 | 6f47b5d5b0 | start: aglatent、aglatent zigzag |
| 7 | 11.791 | 17.799 | 0.662 | 0f4a85e7cd | pool 0（o） |
| 8 | 16.432 | 18.140 | 0.906 | a6e9ea3c4c | start: ring_merged_qkv |
| 9 | 11.977 | 18.419 | 0.650 | 37d9598e40 | pool 3 |
| 10 | 16.327 | 18.732 | 0.872 | c98c9b88fd | start: ring、ring zigzag |
| 11 | 11.890 | 18.865 | 0.630 | 9d44f2018d | pool 2 |
| 12 | 15.001 | 19.956 | 0.752 | 5211d0349e | start: agkv、agkv zigzag |
| 13 | 49.904 | 51.964 | 0.960 | 8d85d6779f | start: split_kv |
| 14 | 2016.253 | 2016.458 | 1.000 | 8cf6087386 | start: tpsp[absorb] |
| 15 | 2020.707 | 2021.132 | 1.000 | 0221dd8fc2 | start: tpsp[absorb] precomputed（两种） |
| 16 | 2835.963 | 2836.720 | 1.000 | 543009f871 | start: agkv[absorb]、agkv[absorb] zigzag |
| 17 | 2840.437 | 2842.301 | 0.999 | 5cbdf5a068 | start: agkv[absorb] precomputed（两种） |
| 18 | 2848.656 | 2849.394 | 1.000 | 44db74f0c3 | start: ring[absorb]、ring[absorb] zigzag |
| 19 | 2865.438 | 2867.283 | 0.999 | b76835c4be | start: mercury[absorb] |

**结论**：并入 start 后，S1 第一名就是 cm_asynctp 本身（13.805 ms），排在 pool 最好的 tpsp（14.009）之前。

**后续**：用户经 coordinator 给出 D15 的修复（first-slot share），并明确两点：不再追查 D14 剩下的约 3.07 ms，也不改 S1。

---

### C.9 D15：dagp / dags 中的 first-slot share——检查 1 失败，已回滚（NOTES §23；`step3/d15/`；commit `85bd918`）

**用户的修复**（经 coordinator）：
- 用 reader 选项对每个输入的 first-slot share 替换全有或全无的 `_whole_first`，不增加二元变量；
- 依次做检查 1–5，遇到第一个失败即停。

#### C.9.1 改动（已回滚）

`milp.py` 的 `_share(t, c, r)` 按以下规则取值：

| 条件 | share |
|---|---|
| t 的路径是 hoist，或选项 r 没有任何时间 digit 切分 t 的轴 | 1 |
| t 走 relay | 0 |
| 切分的时间 digit 落在因果 op 的 query / key 轴上 | 0 |
| 其他情况 | 1/n，n 为切分 digit 的 extent 之积 |

- `_whole_first_ce` 改名为 `_first_ce`：按 (reader op, share) 分组，每组一行 `u ≥ share·expr − share·cap·(1 − Σx)`。
- `_whole_first` 和 FMILP 中对应的 override 都删除。

#### C.9.2 检查 1 失败：8 个违反行，全部未融合，全部在 T3 的随机程序上

`d15/1_rows/rows.log`、`gate.log`：在 D9 / D10 同一套 66 个程序上，用 rows2 方法检查。

| 类 | 行数 | 违反 | 最差（µs） | D10（`d10/1_rows/rows.log`） |
|---|---|---|---|---|
| dagp | 490 | **1** | −9.2 | 479，0 |
| dagp [fused] | 718 | 0 | 0 | 718，0 |
| dags | 2,199 | **7** | −261.6 | 1,851，0 |
| dags [fused] | 9,858 | 0 | 0 | 9,992，0 |

- 其余各类与 D10 相同。
- 链在这里停下（`d15/STOPPED`）：T3、c_experts、Spearman 和 C5 运行都没有做。

#### C.9.3 违反的成因，取自 S1 时间线（`d15/1_rows/viol.log`）

| 程序 | 行（差多少，µs） | 计入的 tensor 与 u | reader：share、路径、时间 digit |
|---|---|---|---|
| seed=1 | dags[elementwise16, 17]（−261.6） | E_000022，723.5 | elementwise17：1、hoist、s 2 t0 + kpw 2 t1 |
| seed=1 | dags[elementwise7, 8]（−89.9） | E_000008，151.2 | elementwise8：1、hoist、s 2 t0 |
| seed=0 | dags[elementwise8, einsum11]（−73.6） | E_000010，98.8 | einsum11：1、hoist、e 2 t0 shifted + s 4 t1 |
| seed=1 | dags[elementwise6, 8]（−55.3） | E_000008 151.2，E_000007 178.0 | ew8 / ew7：1、hoist、s 2 t0 / s 4 t0 |
| seed=0 | dags[elementwise18, attention26]（−22.0） | E_000025，58.7 | attention26：1、hoist、s_k 4 t0 sh + kpw 2 t1 |
| seed=1 | dags[elementwise7, einsum10]（−15.3） | E_000010 40.0，E_000008 151.2 | einsum10：1/8、stream；ew8：1、hoist |
| seed=1 | dags[elementwise24, 25]（−8.7） | E_000031，17.5 | elementwise25：1、hoist、kpw 8 t0 shifted + s 2 t1 |
| seed=2 | dagp[elementwise0]（−9.2） | X0，21.5 | elementwise0：1/8、stream、s 4 t0 + e 2 t1 |

（seed = T3 的 “random seed=k” 程序；kpw = k_proj_weight00。）

两种模式：
1. **带时间 digit 的 hoist（7 行）**：规则给 share 1，即“第一个 task 需要整个 box”。但 S1 在第一个 task 要读的 piece 就绪时就开始它，并不等整个 hoisted box。
   - 例：seed=0 中，einsum11 在设备 0 上的第一个 task 于 4,893.7 µs 开始，早于 E_000010 第一次拷进设备 0 的完成时刻 4,992.5。
2. **share 为 1/n 的 stream reader（1 行）**：seed=2 的 elementwise0，第一个 task 在 12.3 µs 开始，正好是 X0 第一次拷进设备 0 完成的时刻；而这一行收取了 21.5 µs。
   - 第一 slot 为什么所需不到传输秒数的 1/8：**UNVERIFIED**，没有检查 box。可能的原因是 first slot 的 box 有一部分本来就在设备上，而 CE 只计远端部分。

D10 的 whole-first 规则对这些 reader 一律不收取，在同一批程序上违反数为 0。

**UNVERIFIED**（未运行）：下面的变体 (a) 或 (b) 能否通过检查 1。

#### C.9.4 选项与用户的决定（NOTES §23.4–§23.5）

列出的三个选项（均未实现）：
- **(a)** hoist 按 stream 的方式取 share。能消除模式 1，但模式 2 仍在。
- **(b)** 由 piece 计算 share：first slot 远端 piece 的 CE 秒数。对两种模式都精确，但需要逐 slot 对 pair 定价，即改定价并重新定价。
- **(c)** 保留 D10 的 whole-first 规则（0 违反），o 的注意力输入照旧不收取。

**用户决定（2026-12-09）：回滚；静态 MILP 不再加 CE 队列行。**
- D15 的代码已还原：`milp.py` / `factored.py` 回到 `7048280` 的版本，即 D10 的 whole-first 规则。
- 差异文件和检查结果保留在 `step3/d15/`；`d15_gate.py`、`d15_viol.py`、`d15_fixed.py` 要在被还原的代码上才能运行。
- 用户给出的理由：
  - 对 pool 加全部已映射 start 做 S1 re-rank（D14 的 `merge_starts`）已经保住了专家中最好的方案（C2 是 d；C5 是 cm_asynctp 13.805 ms），所以不必强迫 op 级静态 MILP 去看动态的 copy-engine FIFO。
  - 如果以后要让搜索找到超出专家的方案，方向是换一个外层循环，而不是收紧严格下界。候选包括：
    - S1 驱动的局部邻域搜索；
    - MILP 的 skeleton 加 no-good cut；
    - heavy-CE 惩罚启发式。

---

### C.10 吸收式 MLA 库叶子 fa3_qv：提案、决定、实现、验证与 H100 实测（`PROPOSAL`；`mla_leaf/`；commits `616f0f3`、`94a32fe`、`a4fb016`、`668f792`）

#### C.10.1 起因

D10（C.4.6 a）发现：
- C5 吸收式专家的 S1 是 2,016–5,322 ms，比 naive 形式高 140–380 倍；
- 原因是表中吸收式形式只有 `impl:sdpa_math_parts` 的行，即物化 32768² score 的 math path；
- 是否测量融合 kernel，由用户决定。

`PROPOSAL` 对此给出分析，状态为“仅提案，未实现”，写于 HEAD `fdb21c4`。

#### C.10.2 提案的内容

**问题**（`PROPOSAL` §1）：
- 表中有 32 行 `sdpa_math_parts`，每次调用 45.3–22,632.7 ms，实际算力仅 4.6–14.3 TFLOP/s。
- 同样 s = 32768 下，cuDNN naive 因果行可达 452–620 TFLOP/s（`proposal_mla/forms.log` [3]）。这些都是此前打表的 H100 实测值。
- 落到 math path 的原因是 `dispatch.py:296-301`：flashinfer_mla 只接受非因果，而 C5 的四种形式都是因果的。

**四种形式**（`PROPOSAL` §2.3）：
- 来源：e-graph 的通用规则，对 score 的 nope 项 lowering（逐 head / latent）与 value 子集（逐 head 的 v / latent 的 c_kv）做两两组合。
- 32 行 = 4 个 op × 8 个 head extent，每行都是 s = s_k = 32768 的整段因果调用；与 C5 IR C 空间的全量枚举逐 key 相同。

| 形式 | op | score | value | FLOP /（可见对·head） | 库覆盖 |
|---|---|---|---|---|---|
| **A** 完全吸收 | `N_9d65473e956e3366` | q_lat·c_kv + q_pe·k_pe | c_kv（= 第一个 key part） | 2176 | **精确**：FA3 `qv`；也可用 FlashInfer MLA（h = 128 需把 query 切 2 段） |
| B | `N_1705ab9181c38fe6` | latent | 逐 head 的 v | 1408 | 无 |
| C | `N_32bde52c5310b992` | 逐 head nope + rope | latent | 1408 | 无 |
| D 拆开的 naive | `N_ff0c413e3c8cba84` | 逐 head nope + rope | 逐 head 的 v | 640 | 只能拼接 + cuDNN（与 G′ 中已有的 concat + attention53 是同一组 kernel） |

**为什么 A 可以映射到 FA3 qv**：
- FA3 的语义是 S = scale·(q·k + qv·v)，O = softmax(S)·v（`hopper/test_util.py#L287-L293`，c3d14b2）；
- 取 q := q_pe，k := k_pe（dim 64），v := c_kv（dim 512），qv := q_lat，即得形式 A；
- 条件：MQA、causal，scale 必须显式传入。

**被否决的候选**：
- FlashMLA：只有旧 commit 支持 Hopper，需要拼接拷贝，上游只测过 s_q ≤ 4；
- cuDNN、FROST、TE：都不覆盖 A–C 的 prefill。

**理论 FLOP 比**：即使用融合 kernel，形式 A 的 FLOP 仍是 naive 的 2176 / 640 = **3.4 倍**（理论值）。

**提案中的方案**：
- **L1**：新 impl `fa3_qv`。
- **L2**：可选，把 `flashinfer_mla` 扩展到 causal。
- **L3**：可选，形式 D 的 `concat_parts`，建议暂缓。
- **S1 选择**：`capable_impls` 追加可运行的 impl；新增 `Blocks.leaf_impl`，取测得最便宜的一行；`leaf_key(…, impl=)`；执行器显式传 impl。
- **测量**：每个 impl 8 行（h ∈ {1, …, 128}，s = s_k = 32768 因果）。

**时间估计**（`PROPOSAL` §5.3）：
- 8 行 fa3_qv 的 GPU 时间：最慢 rank 约 5.7 s（**理论值**），前提是达到 cuDNN naive 的速率。由此推出 h = 128 时约 249 ms / 次。
- FA3 带 HDIM64 / HDIMDIFF64 重编的时长：**UNVERIFIED**。

#### C.10.3 用户的决定 D1–D7

`PROPOSAL` §7 只列出了待决定的问题。用户 2026-12-09 在对话中逐项回答了全部 7 项（主会话据此下达实现任务）。commit `94a32fe` 的 body 写明 "Per PROPOSAL_mla_leaf.md with the user's D1-D7"，并点名了 D3 / D4 / D6 / D7。下表"实现中的体现"一列给出每项在代码或日志里的证据：

| 项 | 问题（`PROPOSAL` §7） | 用户的决定（对话记录） | 实现中的体现 |
|---|---|---|---|
| D1 | 只做 L1，还是 L1 + L2 | 只做 L1（fa3_qv）。FlashInfer 留作备选：fa3_qv 编译失败或长序列数值出错时再启用 | 只实现了 fa3_qv；`_flashinfer_mla` 未改成 causal，`capable_impls` 未追加 flashinfer_mla（`mla_leaf/box/code.diff`） |
| D2 | 形式 D 是否单独定价（L3） | 暂缓。G′ 中已有等价的 concat + attention53 路径 | 没有 `concat_parts`；D 仍按默认实现定价（D16 `impls.log`："default only"） |
| D3 | 表驱动取最便宜的 impl，还是静态顺序 | 表驱动（`capable_impls` + `Blocks.leaf_impl`）。以后接新 kernel 时不必再改分发逻辑 | `Blocks.leaf_impl`：在默认 impl（`op_time`）和其他 impl 各自的测量行之间取最便宜者；commit `94a32fe` 写明 "(D3 …)" |
| D4 | IR-0 多出的 roofline 候选 | 接受；不改 `leaf._op_time` 对非 None impl 的逻辑 | commit `94a32fe`："leaf._op_time unchanged, D4" |
| D5 | 非 regional（每个 impl 8 行），还是按 piece | 保持非 regional。先把吸收式从 math path 的假价拉回真实量级，看它有没有竞争力，再决定要不要细化 | 每个 impl 8 行；切序列轴的 form-A block 按整段 leaf × 因果可见对的占比定价（NOTES §24.1，`Blocks._causal`） |
| D6 | 数值验证放在哪里 | `calib_micro.py --check`，与计时走同一条 `_run_bound_op` 路径；补上 s=32768、h=1 的长序列点 | `leaf --check` 共 10 个 call，含 s=32768、h=1（`check/summary.log`） |
| D7 | 是否改 box_setup.sh 并重编 FA3 | 批准，并把 FA3 的 commit 和编译耗时写进 log | FA3 钉在 c3d14b2，编译 110 s（`env/box_init.log`：FA3_COMMIT、FA3_BUILD_SECONDS） |

用户同时说明了预期：形式 A 每个 (q, k) 对、每个 head 的 FLOP 是 naive 的 3.4 倍（2176 对 640），所以 32K prefill 上 naive 仍可能胜出；这一步的价值是拿到 absorbed 与 plain 的公平对比基线。

#### C.10.4 实现摘要（commit `94a32fe`；完整 diff 见 `mla_leaf/box/code.diff`）

- **`dispatch.fa3_qv_fits(g, op, machine)`**：只依据语义与库能力，不做模式匹配。条件为：
  - softmax 注意力，无 soft-cap，无 position 操作数；
  - 两个 score part，且第一个 key part 就是 value（`mla_dims`）；
  - kpe ≤ 64，256 ≤ ckv ≤ 512，两者都是 8 的倍数；
  - 全部 bf16；
  - 机器上有 FA3。
- **`dispatch.capable_impls`**：满足 `fa3_qv_fits` 时返回 `(默认 impl, "fa3_qv")`；`TAGGED` 加入 `"fa3_qv"`。
- **`leaf.leaf_key(…, impl=None)`** 与新的 **`leaf.measured_time(…, impl)`**：后者读指定 impl 的测量行，没有行时返回 None。
- **`lib._fa3_qv`**：把 q_pe、k_pe、c_kv、qv = q_lat 以 view 传入 `flash_attn_func(…, qv=…)`，scale 显式给出。
  - 有 q_ranges 时，每个连续 query 区间调用一次，key 截到区间末尾（依赖 bottom-right 因果对齐）。
  - `attention_fwd4` 新增对应分支。
- **`_attention_region`**：对 cudnn 和 fa3_qv 不再把 K / V / parts 扩展成 H 份。
- **S1 `Blocks.leaf_impl`**：在默认 impl 的 `op_time` 与其他 impl 的 `measured_time` 中取最小者，按块缓存；并列时取默认。
- **`execute.Executor.impl`**：执行时使用 S1 定价时选中的同一个 impl。
- **`calib_micro.py leaf`**：
  - call 可以带 `"impl"` 字段；
  - 新增 `--check`，用 `check_call` 做数值判定，走的是计时用的同一个 `_run_bound_op` 路径。
- **`tables.py`**：staging 的错误打印改为对 leaf call 也适用。
- **`scripts/box_setup.sh`**：从 disable 列表中去掉 HDIM64、HDIMDIFF64；打印 FA3 commit、编译 flag 和编译秒数。

#### C.10.5 无 GPU 回归：900 个数逐位相同（`mla_leaf/regression/compare.log`）

**方法**（`run_regression.sh`，在 pro6000 上）：
- 旧树 = `git archive 7048280`，新树 = `prototype/ir-c-mla-leaf` worktree；
- 都用**不含** fa3_qv 行的当前 h100 表；
- 对 C2 / C5 每个专家程序（d6_plans 的最佳 1/N 放置、fused），以及一个 solve JSON 的每一行（C5 用 D13 pool，C2 用 D10 带 start 的运行），做 S1 定价；
- 再跑覆盖 dispatch / leaf / cost 的测试。

| case | 比较项 | 个数 | 非逐位相同 | max \|new − old\| |
|---|---|---|---|---|
| C5 | experts / rows / written / best_expert | 253 / 75 / 28 / 1 | 0 | 0.0 |
| C2 | experts / rows / written / best_expert | 275 / 225 / 42 / 1 | 0 | 0.0 |
| 合计 | | **900** | **0** | 0.0 |

测试结果：
- 旧树、新树都是 **"7 failed, 123 passed"**，short-summary 行（状态、test id、失败信息）完全相同；
- 7 个失败都在 `test_cost.py` 中：`test_move_groups_equal_ir0`、`test_ring_steps_equal_ir0[C2/C5]`、`test_spmd_blocks_equal_ir0[C2/C5 × tpsp/ulysses]`；
- 也就是说，这 7 个失败在改动之前就存在，不是本改动引入的。

#### C.10.6 新 H100 box 的环境（`mla_leaf/env/`）

| 项 | 值 | 来源 |
|---|---|---|
| GPU | 8 × NVIDIA H100 80GB HBM3，driver 620.70.10，SM 最高 1980 MHz | `box_init.log` |
| torch / CUDA | 2.15.0+cu132 / 13.2 | `box_init.log` "VERSIONS" |
| cuDNN | 92600（nvidia-cudnn-cu13 9.26.0.51） | 同上 |
| NCCL | 2.30.7 | 同上 |
| flashinfer / transformers | 0.7.6.post1 / 5.22.2 | 同上 |
| FA3 | flash-attention `c3d14b2d2a112236824c13106848dbfb73d10087`（2026-12-08），wheel flash_attn_3 3.0.1 | `box_init.log` "FA3_COMMIT"、`fa3_build.log` |
| FA3 编译 | **110 s**（FA3_BUILD_SECONDS），FA3_OK | `box_init.log` |
| FA3 disable flag | APPENDKV BACKWARD CLUSTER FP16 FP8 HDIM192 HDIM256 HDIM96 HDIMDIFF192 LOCAL PAGEDKV SM80 SPLIT VARLEN（HDIM64 / HDIMDIFF64 已启用） | `box_init.log` "FA3_FLAGS" |
| box 初始化总时长 | 23:05:13Z → 23:08:01Z | `box_init.log` |

编译时长在提案中标为 UNVERIFIED，这里实测为 110 s。

另有一次冒烟测试（`env/qv_smoke.py`，注释写明“不是 D6 的验证”）：
- hdim 64 / dv 512 的 qv kernel，MQA + causal，形状 (1, 512, 16, 512)；
- 对 fp32 参考：max abs err 0.00985，rel 0.00185。

#### C.10.7 `--check`：数值验证（`mla_leaf/box/out/check/summary.log`；H100 实测）

**判据**（照搬库自己测试的规则）：
- out：max|lib − ref| ≤ 2·max|pt − ref| + fwd_atol，其中
  - ref = fp64 math path；
  - pt = bf16 math path（fp32 累加）。FA3 自己的 pt 全程 bf16，所以这里的 pt 更严；
  - fwd_atol = 2·max|bf16 舍入(ref) − ref|；
  - 规则来自 FA3 `test_flash_attn.py:256-257, :286`。
- lse：|lib − ref| ≤ 1e-3 + 1e-3·|ref|，规则来自 FlashInfer `test_deepseek_mla.py:195-196`。

**范围**：
- **10 个 call**（`calls/check_calls.json`）：
  - s = s_k ∈ {256, 1000, 4096} × h ∈ {1, 16, 128}；
  - 外加 s = 32768、h = 1。
- 每个 call 判两次：
  - whole：整段因果；
  - regional：取 query 的后半对全部 key，即一个 full piece 加一个 diagonal piece，再做 LSE merge；走 `lib._attention_region`，也就是执行器在切序列轴时调用的路径。
- 共 **20 项判定**，全部 ok。log 末行为 "calls 10, rows 10, failed / raised / missing 0"。

| s | heads | call | max abs | 上界 2 pt + fwd_atol | lib / pt | lse max abs | ok |
|---|---|---|---|---|---|---|---|
| 256 | 1 | whole / regional | 1.123e-03 / 2.380e-04 | 5.858e-03 / 2.435e-03 | 1.15 / 0.99 | 8.3e-07 / 7.1e-07 | True / True |
| 256 | 16 | whole / regional | 2.067e-03 / 2.772e-04 | 1.170e-02 / 2.441e-03 | 1.06 / 1.14 | 7.8e-07 / 8.4e-07 | True / True |
| 256 | 128 | whole / regional | 2.571e-03 / 3.142e-04 | 1.171e-02 / 2.441e-03 | 1.32 / 1.29 | 1.0e-06 / 9.1e-07 | True / True |
| 1000 | 1 | whole / regional | 2.288e-03 / 1.440e-04 | 1.105e-02 / 2.197e-03 | 1.41 / 1.18 | 1.1e-06 / 1.1e-06 | True / True |
| 1000 | 16 | whole / regional | 2.360e-03 / 1.630e-04 | 1.172e-02 / 2.197e-03 | 1.21 / 1.34 | 1.2e-06 / 1.2e-06 | True / True |
| 1000 | 128 | whole / regional | 2.421e-03 / 1.753e-04 | 1.170e-02 / 2.197e-03 | 1.25 / 1.44 | 1.4e-06 / 1.3e-06 | True / True |
| 4096 | 1 | whole / regional | 1.519e-03 / 7.946e-05 | 6.724e-03 / 2.075e-03 | 1.08 / 1.30 | 1.4e-06 / 1.5e-06 | True / True |
| 4096 | 16 | whole / regional | 2.109e-03 / 8.356e-05 | 7.770e-03 / 2.075e-03 | 1.09 / 1.37 | 1.8e-06 / 1.5e-06 | True / True |
| 4096 | 128 | whole / regional | 2.157e-03 / 8.833e-05 | 1.161e-02 / 2.075e-03 | 1.14 / 1.45 | 2.0e-06 / 1.6e-06 | True / True |
| 32768 | 1 | whole / regional | 1.510e-03 / 3.480e-05 | 1.013e-02 / 2.014e-03 | 1.31 / 1.14 | 3.5e-06 / 2.4e-06 | True / True |

- 所有判定中 lib / pt 的误差比在 0.99–1.45 之间，都远在 2 倍之内。
- 运行时间：batch 23:32:31–23:33:34，leaf 阶段 27 s。
- 没有覆盖的：真实激活的分布；h = 128 且 s = 32768 的数值（提案 §5.4 已说明）。

#### C.10.8 测量：8 行 fa3_qv 与同 GPU 配对的 naive 行（`mla_leaf/box/out/measure/summary.log`；H100 实测）

**方法**：
- `calib_micro.py leaf`，每个 call 带 `impl: fa3_qv`，形状为整段因果 s = s_k = 32768；
- 每行是 harness 的 5 个样本取中位数，reps 1；
- call i 跑在 rank i 上（`calls/prepare_calls.log`）；
- 配对的 naive cuDNN 行用 `calib_micro.py attention` 在同一个 rank、同一个 h 上紧接着测（naive call i：B = h，Hq = 1），用来检查漂移；
- batch 23:33:46–23:35:51，leaf 阶段 30 s，attention 阶段 26 s。

| heads | fa3_qv µs（中位数） | 样本 min–max | CV | TFLOP/s | 表中 math-path µs | math / fa3_qv |
|---|---|---|---|---|---|---|
| 1 | 1,630.9 | 1,629.4–1,632.4 | 0.06% | 716.3 | 81,871.6 | 50.2 |
| 2 | 3,254.6 | 3,250.3–3,255.5 | 0.07% | 717.9 | 166,945.3 | 51.3 |
| 4 | 6,892.9 | 6,537.3–6,955.4 | 2.19% | 678.0 | 354,918.5 | 51.5 |
| 8 | 14,092.0 | 13,865.8–14,193.5 | 0.79% | 663.2 | 799,604.4 | 56.7 |
| 16 | 28,216.8 | 28,056.3–28,293.7 | 0.33% | 662.5 | 2,012,035.6 | 71.3 |
| 32 | 56,757.2 | 55,360.5–67,956.1 | 7.84% | 658.7 | 5,715,482.4 | 100.7 |
| 64 | 115,451.0 | 113,898.6–117,374.1 | 0.97% | 647.6 | 11,356,252.9 | 98.4 |
| 128 | 231,768.1 | 229,771.0–236,537.0 | 1.05% | 645.2 | 22,632,654.3 | 97.7 |

| heads | naive µs（本次） | 样本 min–max | CV | 表中 µs | 漂移 | TFLOP/s | fa3_qv / naive（配对） | 实测速率比 fa3_qv / naive |
|---|---|---|---|---|---|---|---|---|
| 1 | 763.1 | 757.5–766.1 | 0.45% | 760.4 | +0.35% | 450.3 | 2.14 | 1.59 |
| 2 | 1,347.4 | 1,345.0–1,350.8 | 0.14% | 1,345.2 | +0.16% | 510.0 | 2.42 | 1.41 |
| 4 | 2,502.8 | 2,497.8–2,521.2 | 0.33% | 2,505.4 | −0.11% | 549.2 | 2.75 | 1.23 |
| 8 | 4,860.1 | 4,815.9–4,884.4 | 0.60% | 4,809.7 | +1.05% | 565.6 | 2.90 | 1.17 |
| 16 | 9,585.8 | 9,085.4–9,600.4 | 2.10% | 9,429.1 | +1.66% | 573.5 | 2.94 | 1.16 |
| 32 | 18,659.6 | 17,550.4–18,924.4 | 2.70% | 17,733.3 | +5.22% | 589.3 | 3.04 | 1.12 |
| 64 | 37,023.5 | 35,931.6–43,196.0 | 7.10% | 35,856.8 | +3.25% | 594.0 | 3.12 | 1.09 |
| 128 | 74,416.6 | 72,049.2–76,648.8 | 2.30% | 73,283.9 | +1.55% | 591.0 | 3.11 | 1.09 |

- **fa3_qv 对 math path**：快 50.2–100.7 倍；8 行为 1.63–231.8 ms。
- **配对 naive 对表的漂移**：−0.11% 到 +5.22%。最大的 +5.22% 出现在 h = 32，该行 CV 为 2.70%。
- **fa3_qv / naive（配对、同 GPU）**：2.14–3.12。commit `94a32fe` 写作 2.14–3.12，但 h = 64 时 115,451.0 / 37,023.5 = 3.118，见 C.12。比值低于理论 FLOP 比 3.4，原因是 fa3_qv 的实测速率是 naive 的 1.09–1.59 倍。
- **与提案的理论值对比**：h = 128 的实测为 231.8 ms / 次，提案按 cuDNN naive 速率推得 249 ms。
- 共 8 行，0 个 call 出错（`staging.log`）；先 staging 到 `box/out/measure/fa3_qv_rows.jsonl`。

#### C.10.9 用新行对 C5 专家重新做 S1 定价（`mla_leaf/reprice/out/expert_impls.log`；模型值）

做法：在 scratch 副本中把 8 行追加到 `leaf_measured.jsonl`，在 pro6000 上用 `b_baseline` 对比追加前后。

| 程序 | knobs | S1 前（ms） | S1 后（ms） | 注意力叶子（后） |
|---|---|---|---|---|
| tpsp[absorb] | {} | 2016.458 | **32.639** | heads 16：fa3_qv，28.217 ms / 次 |
| tpsp[absorb] | precomputed（两种） | 2021.132 | 37.313 | heads 16：fa3_qv |
| agkv[absorb] | {} | 5307.560 | 57.428 | heads 128：fa3_qv，231.768 ms / 次（8 个不同 block） |
| agkv[absorb] | zigzag | 2832.731 | **32.620** | heads 128：fa3_qv |
| agkv[absorb] | precomputed（两种） | 5313.142 | 63.009 | heads 128：fa3_qv |
| ring[absorb] | {} | 5321.679 | 71.546 | heads 128：fa3_qv |
| ring[absorb] | zigzag | 2846.855 | 46.744 | heads 128：fa3_qv（2 个不同 block） |
| mercury[absorb] | {} | 4295.786 | 51.785 | heads 32：fa3_qv，56.757 ms / 次 |
| 13 个 plain 专家 | | 不变（变化 +0.000） | | 只有 regional piece，没有一个块按单 leaf 定价 |

- 最佳专家前后都是 cm_asynctp {}，13.805 ms。
- 吸收式专家从 2.0–5.3 s 降到 32.6–71.5 ms，但仍是最佳 plain 专家的 2.4–5.2 倍（32.620 / 13.805 = 2.36；71.546 / 13.805 = 5.18）。

#### C.10.10 表的提交（commit `668f792`）

- `autokernel/data/tables/h100/leaf_measured.jsonl` 追加 8 行，key 为 `sdpa_math_parts` 的 key 但带 `impl:fa3_qv`；
- 没有改动任何已有行，总行数 57,440 → 57,448（在 `668f792^` 与 `668f792` 上用 `wc -l` 核对过）。

---

### C.11 D16：带 fa3_qv 叶子的 C5 flat 8 搜索（NOTES §24；`step3/d16/`；commit `c997961`）

**任务**（coordinator 下达）：
- fa3_qv 已合并（`a4fb016`），8 行已入表（`668f792`）；
- 重新为 C5 定价、build、映射 23 个 start；
- 跑一次带 start 的运行（TimeLimit 1800，D13 参数，对 pool 加全部 start 做 S1 re-rank），再出方案。
- MILP 用 D14 的版本（D15 已回滚，即 D10 的 whole-first 规则）。
- 代码为 HEAD `668f792` 不变；新增脚本 `d16_impls.py`、`d16_summary.py`、`d16_variant.py`。
- 一次 API 中断在 step 3 之后切断了会话。运行是之后用保存的 step-2 pickle 和 build 启动的；coordinator 确认过：没有进程残留，step 1–3 的输出完整。

#### C.11.1 专家与定价（`d16/1_price/`；模型值）

- **专家**（`b_baseline.log`，37 s）：
  - plain 专家与之前相同（cm_asynctp 13.805、tpsp 14.009、ulysses 14.312 ms …）；
  - 吸收式专家为 32.620（agkv[absorb] zigzag）到 71.546 ms（ring[absorb]），与 C.10.9 的重新定价一致。
- **定价**（`price.log`，16 进程）：
  - 1,188.3 s（options 428.2、dominance 31.2、pairs 714.2、save 9.7）；
  - 51,899 个 skeleton，933,867 个选项，dominance 后 199,043 个（D10 为 198,599）；
  - 只有 N_9d65473e956e3366 一个 op 的选项数变了：保留数 19,538 → 19,982（共 83,321 个）；
  - 348,327 个 pair，roofline attention piece 为 0。
- **哪个 impl 给注意力叶子定价**（`impls.log`；把每个选项的块用一个新的 Blocks 重新定价，并包装 leaf_impl 记录它的返回值；362 s）：

| 注意力 op（形式） | fa3_qv_fits | 选项数 | 叶子 |
|---|---|---|---|
| N_9d65473e956e3366（A） | True | 19,982 | **全部 fa3_qv**：961 个不同的 leaf call，head extent 1–128 |
| N_1705ab9181c38fe6（B） | False | 38,525 | 只有 default（897 个不同） |
| N_32bde52c5310b992（C） | False | 37,505 | 只有 default（897 个不同） |
| N_ff0c413e3c8cba84（D） | False | 36,936 | 只有 default（897 个不同） |
| attention53（plain） | False | 12,348 | 不经 leaf_impl（regional block：逐 piece 的行） |

- 每个 form-A 叶子都选了 fa3_qv，而不是 default（math path）那一行。
- 切序列轴的 form-A block 按整段 leaf 乘以其因果可见对占比定价（cost.py `Blocks._causal`），所以 961 个不同的 call 最终只用到 8 个实测 head 数。例如 128 heads 对任意序列 extent 都是 231,768.1 µs。

#### C.11.2 Build 与 23 个 start（`d16/2_build/`）

- 867,136 变量（200,586 二元）、1,500,144 行、75,422,257 非零元；load 22.5 s，build 205.6 s。
- `gate.log`：23 个 start 全部映射、status 2、MILP ≤ S1 resolved。

吸收式 start（ms；13 个 plain start 与 D13 相同）：

| expert | MILP | S1 1/N | MILP / S1 | S1 resolved | MILP / S1 resolved |
|---|---|---|---|---|---|
| tpsp[absorb] | 32.434 | 32.639 | 0.994 | 32.639 | 0.994 |
| agkv[absorb] / zigzag | 35.852 | 57.428 / 32.620 | 0.624 / **1.099** | 36.609 | 0.979 |
| ring[absorb] / zigzag | 48.545 | 71.546 / 46.744 | 0.679 / **1.039** | 49.283 | 0.985 |
| mercury[absorb] | 36.075 | 51.785 | 0.697 | 37.921 | 0.951 |
| tpsp[absorb] precomputed（两种） | 36.888 | 37.313 | 0.989 | 37.313 | 0.989 |
| agkv[absorb] precomputed（两种） | 40.327 | 63.009 | 0.640 | 42.190 | 0.956 |

**单位更正**：两个吸收式 zigzag start 超过其专家 1/N S1 的量为：
- agkv：35,851.839 对 32,619.868 µs，即 +3.232 ms；
- ring：48,544.870 对 46,743.773 µs，即 +1.801 ms。

这与加 fa3_qv 行之前完全一样（`d13/3_c5/gate.log` 以 ms 打印：2835.963 对 2832.731，2848.656 对 2846.855）。NOTES §20.3 和 D12 / D13 的报告曾称为 “+3.2 / +1.8 µs”，这是单位错误；§20.3 已改正，§21.3 本来就写 ms。对 S1 resolved 来说，两者仍低于 1（0.979、0.985）。

#### C.11.3 运行（`d16/3_run/`；模型值）

- d4_solve.py：23 个 start，TimeLimit 1800，MIPFocus 1，MIPGap 0.01，Threads 8，PoolSearchMode 0，pool 200。
- 时间（日志为 UTC 2026-12-10）：01:41:08 开始，01:58:20 结束；load 22.3 s，build 204.8 s，solve 774.2 s，post 11.0 s（`d16/derived.log`）。

求解过程（`C5_8_factored_gurobi.log`）：
- 23 个 MIP start 用 149.8 s；incumbent tpsp 13.585（7.1 s）、ulysses 12.795 ms（14.1 s）；
- presolve 364.1 s，剩 715,882 行、837,659 列、52.3 M 非零元；
- root barrier 在 698.4 s 完成，原文 "Root relaxation: objective 1.169472e+04, 29148 iterations, 86.65 seconds"，与 D13 的 root 目标值相同；
- 启发式 incumbent：12.533（714.2 s）→ 11.878（721.1 s）→ 11.791 ms（767.8 s）；
- 774.1 s 时 status 2：T 11.791381 / bound 11.703555 ms，gap 0.745%，1 个节点，6 个解。

**re-rank**（pool + 全部 start；`3_run/summary.log`）：
- pool 6 → 5 个 assignment；加上 start 共 19 个 signature；
- S1 胜出者 T4 ok（3.98e-16）；
- Spearman(MILP T, S1) 在 19 个上为 0.872。

| S1 rank | MILP ms | S1 ms | MILP / S1 | signature | 注意力（形式） | 来源 | CE / wait comm (ms) |
|---|---|---|---|---|---|---|---|
| 1 | 13.039 | **13.805** | 0.945 | 5fc60ae786 | attention53（plain） | start: cm_asynctp | 2.124 / 0.761 |
| 2 | 13.585 | 14.009 | 0.970 | 7a59b3cd31 | plain | pool；start: tpsp | 0.812 / 0.421 |
| 3 | 12.795 | 14.312 | 0.894 | 815de7c4b1 | plain | pool；start: ulysses | 3.009 / 2.020 |
| 4 | 13.182 | 14.740 | 0.894 | 5db72cd4c0 | plain | start: mercury | 4.071 / 2.203 |
| 5 | 14.524 | 15.458 | 0.940 | e046b9aa8e | plain | start: column_split | 1.929 / 1.571 |
| 6 | 11.791 | 15.934 | 0.740 | e3989221de | plain | pool（MILP 最优） | 3.678 / 3.996 |
| 7 | 11.878 | 15.950 | 0.745 | 64cae151dd | plain | pool | 3.726 / 3.926 |
| 8 | 12.533 | 16.402 | 0.764 | ea82a83356 | plain | pool | 4.752 / 4.649 |
| 9 | 15.941 | 16.420 | 0.971 | 6f47b5d5b0 | plain | start: aglatent、aglatent zigzag | 2.311 / 1.020 |
| 10 | 16.432 | 18.140 | 0.906 | a6e9ea3c4c | plain | start: ring_merged_qkv | 8.432 / 1.466 |
| 11 | 16.327 | 18.732 | 0.872 | c98c9b88fd | plain | start: ring、ring zigzag | 8.496 / 2.062 |
| 12 | 15.001 | 19.956 | 0.752 | 5211d0349e | plain | start: agkv、agkv zigzag | 6.681 / 7.969 |
| 13 | 32.434 | 32.639 | 0.994 | 8cf6087386 | N_9d65473e956e3366（A） | start: tpsp[absorb] | 0.812 / 0.411 |
| 14 | 35.852 | 36.609 | 0.979 | 543009f871 | A | start: agkv[absorb]、agkv[absorb] zigzag | 4.440 / 4.746 |
| 15 | 36.888 | 37.313 | 0.989 | 0221dd8fc2 | A | start: tpsp[absorb] precomputed（两种） | 0.812 / 0.421 |
| 16 | 36.075 | 37.921 | 0.951 | b76835c4be | A | start: mercury[absorb] | 8.577 / 5.964 |
| 17 | 40.327 | 42.190 | 0.956 | 5cbdf5a068 | A | start: agkv[absorb] precomputed（两种） | 6.486 / 5.947 |
| 18 | 48.545 | 49.283 | 0.985 | 44db74f0c3 | A | start: ring[absorb]、ring[absorb] zigzag | 4.470 / 4.190 |
| 19 | 49.904 | 51.964 | 0.960 | 8d85d6779f | plain | start: split_kv | 12.862 / 28.865 |

（数值取自 `3_run/starts/d4_solve.log` 的表；注意力形式与 absorbed 标记取自 `3_run/summary.log`。d4_solve 对所有行都标 "outside"，因为它的 C5 catalog key 对不上融合后的专家方案；“来源”一列用的是 summary.log 的 start 匹配。）

**结果**：
- **S1 第一名**：cm_asynctp 自己的程序，13.805 ms，没有变化。`m_d16_winner.json` 的 d6_plans 结论是 "no difference from the best expert's program"。
- **最好的吸收式方案**：tpsp[absorb] start，S1 32.639 ms（MILP 32.434）。所有吸收式行都是 start；**没有任何 pool 方案使用吸收式注意力**（summary.log："pool rows with an absorbed attention: 0"）。
- **MILP 最优是 e3989221de**：
  - S1 15.934 ms，比 cm_asynctp 高 15.4%（`derived.log`）；
  - 它的 MILP T 与 D13 的 0f4a85e7cd 相同，都是 11.791381 ms，但后者的 S1 为 17.799 ms；
  - 两者的差别（`4_diag/odiff.log`）只有两处：elementwise51 为 s 8 + heads 时间 2（原来是 s 2 × heads 4 + heads 时间 2）；o_proj 权重 start 为 e（原来是 heads）。
- **“outside 最好”的标签**：d6_plans 的 “best outside the experts”（`n_d16_best_outside.json`）是 5db72cd4c0，S1 14.740 ms。它是 mercury start 的代表程序：mercury 自己的 attention53 选项被 dominate，d2_build 从支配它的选项 8833 出发。所以这是一个 start，不是搜索得到的方案。搜索得到的、最好的 outside 方案是 MILP 最优 e3989221de（`o_d16_milp_optimum.json`）。

#### C.11.4 吸收式 zigzag start 的代表程序（`d16/4_diag/variant.log`、`variant.json`；d16_variant.py；模型值）

`derived.log`（D13 与 D16 相同）：

| | MILP − 专家 S1 | S1 resolved − 专家 S1 |
|---|---|---|
| agkv[absorb] zigzag | 3.232 ms | 3.989 ms |
| ring[absorb] zigzag | 1.801 ms | 2.539 ms |

**因子化规则为吸收式注意力挑的变体**：
- 对象是 N_9d65473e956e3366，空间 digit 为 s/8；
- 每个（局部 digit, zigzag）组合按 first slot 的注意力计算打分：先看设备上的最大值，再看总和，再看 knob；
- 选中的是 {s：无局部 digit，zigzag}（最大 28,974.3 µs，总和 231,792.1 µs），对两个专家都恰好是专家自己的变体；
- S1 中关键设备上的 compute 与专家相同：agkv 都是 31.765 ms；ring 为 31.768 对 31.775 ms。

**不同在哪里**：start 程序与专家程序对比（fused；agkv 差 51 行，ring 差 52 行）：
- 程序中其余每个 op（RMSNorm 链、各 projection、RoPE 链、einsum54、elementwise55 …）在 start 中是 `s 8`，在专家中是 `s 8 zigzag`；
- ring 的注意力时间 digit `s_k 8 t0` 也丢了 zigzag；
- 原因：因子化空间只在因果 op 上解析 zigzag，其他 op 都是 "the plain skeleton"（factored.py 模块 docstring）。所以代表程序让 zigzag 注意力夹在连续序列布局的邻居之间运行。

| S1 start − 专家（ms） | compute | merge | CE | wait comm | wait devices | launches | makespan |
|---|---|---|---|---|---|---|---|
| agkv[absorb] zigzag | +0.000 | +0.000 | **+2.678** | +3.892 | +0.097 | +0 | **+3.989** |
| ring[absorb] zigzag | −0.007 | −6.049 | +2.656 | +3.336 | +5.260 | −6 | +2.539 |

- 超出部分来自注意力与邻居之间 zigzag / 连续布局切换带来的 CE 与等待，而不是注意力变体本身。
- **UNVERIFIED**：+2.678 ms 的 CE 由哪些传输组成（两条时间线没有逐条回溯）。
- 这里只记为 finding，没有改动代码。

#### C.11.5 D16 的现状（NOTES §24.5）

- fa3_qv 为形式 A 定价后，吸收式专家为 32.6–71.5 ms（原来 2,016–5,322 ms），形式 A 的 19,982 个选项全部用 fa3_qv 叶子定价。
- 但搜索仍偏好 plain 注意力：pool 里没有吸收式方案，S1 第一名仍是 cm_asynctp（13.805 ms），最好的吸收式方案是一个 start（tpsp[absorb]，32.639 ms）。
- MILP 最优移到 e3989221de：MILP T 相同，S1 从 D13 的 17.799 降到 15.934 ms。
- NOTES 没有记录 D16 之后的决定。

---

### C.12 汇总、来源不一致与未核实项

**各次搜索的 S1 第一名**（模型值）：

| 步骤 | case | 方式 | S1 第一名 | MILP 最优的 S1 | 搜索方案是否超过最好专家 |
|---|---|---|---|---|---|
| D9 | C2 | 带 25 个 start | d（ulysses）2.807 ms | 137f9fcb0a 3.389 | 否 |
| D9 | C2 | 不带 start（重跑） | 322f33a485 3.229（+15.0%） | - | 否 |
| D10 | C2 | 带 start | d 2.807 | 6b5b594306 3.703 | 否 |
| D10 | C2 | 不带 start | fd9cfa37a0 3.090（+10.1%） | - | 否 |
| D12 | C5 | 带 start，600 s | tpsp 14.009 | ulysses 程序 14.312 | 否（root LP 都没到） |
| D13 | C5 | 带 start，1,800 s | tpsp 14.009（D14 合并后为 cm_asynctp 13.805） | 0f4a85e7cd 17.799 | 否 |
| D16 | C5 | 带 start，fa3_qv | cm_asynctp 13.805 | e3989221de 15.934 | 否 |

**来源之间的不一致**：
1. D14 剩余量：NOTES §22.6 和 `step3/d14/derived.log` 为 3069.7 µs，NOTES §22.7 写成 3069.8 µs。按 17,799.265 − 14,729.5 计算为 3,069.7。
2. fa3_qv / naive 配对比值：commit `94a32fe` 写作 "2.14-3.11"；`mla_leaf/box/out/measure/summary.log` 中 h = 64 为 3.12（115,451.0 / 37,023.5 = 3.118），实际范围是 2.14–3.12。
3. `--check` 的计数：commit `94a32fe` 写作 "passes all 20 calls"；`check/summary.log` 记为 "calls 10, rows 10"，每个 call 有 whole 和 regional 两项判定，共 20 项判定。
4. D12 两个吸收式 zigzag start 的超出量：commit `5cbf47b` 的 body 仍写 "3.2 / 1.8 us"。正确是 ms，已在 NOTES §20.3 和 commit `c997961` 中更正。
5. D1、D2、D5 三项决定在所读的来源里没有书面记录，本文按实现推断（C.10.3）。
6. 日期：NOTES §24 标题为 2026-12-10，commit `c997961` 的日期为 2026-12-09。前者是 UTC 日志时间，后者是 commit 本地时间（−0600），不是实质冲突。

**原文保留的 UNVERIFIED 项**：
- D14 剩下的 3,069.7 µs 是否为跨设备 copy_src / copy FIFO；
- S1 的静态队列顺序是否与 H100 实际发出顺序一致；
- D15 中 stream 1/n share 违反的原因（first slot 的 box 未检查），以及选项 (a) / (b) 能否通过检查 1；
- D16 中 +2.678 ms CE 由哪些传输组成；
- fa3_qv 叶子在真实激活上、以及 h = 128 × s = 32768 时的数值（`--check` 没有覆盖）。

---

## 5. 综合结论

1. **S1 在主体计划上能排对，在重通信的计划上偏乐观。** [H100]
   - 校准后，锚点 7 个计划的 Spearman 为 0.929–0.964，全部 12 个为 0.944，满足 ≥ 0.85 的目标。
   - held-out 子集只有 0.400（4 个计划）：passq zigzag（i）和 asynctp chunks4（k）的实测分别是 S1 的 1.41 倍和 1.37 倍。
   - 对 i 的诊断：多出的时间主要是 CE（约 0.6–0.7 ms）和节点之间的等待（约 0.37 ms）（HN §8.14）。
   - 源端有并发拷贝时，单个拷贝慢 1.65 倍（中位数），但每个源的总出带宽保持在约 320 GB/s。S1 用的是按固定顺序逐个服务的 FIFO 队列，模型与此不一致（B.21）。
   - 用户决定暂不改 S1。
2. **flat 8 上，搜索返回的是最好的专家，没有找到更好的计划。** [S1]
   - C2 的结果是 d，C5 是 cm_asynctp。
   - MILP 偏好的计划在 S1 里比它们慢（C.3、C.4.5、C.7.4、C.11.3）：
     - C2：+10.1%（D10 无 start 的最好计划，3.090 ms）到 +20.7%（D9 的 MILP 最优 137f9fcb0a，3.389 ms）；
     - C5：+15.4%（e3989221de，15.934 ms）到 +28.9%（0f4a85e7cd，17.799 ms）。
   - 唯一做过的硬件对照是 C2 的 n 和 o，它们实测也比 d 慢（[H100]，B.20）。
3. **原因在 MILP 的松弛结构，不在算力不够。**
   - **下界本身成立**：T3 32/32 通过，DAG 行在 66 个调度上 0 违反。
   - **但它看不到跨边的 copy 队列排队**：在 C5 的 o 上，这部分是 5.31 / 6.13 ms（D14，C.8.4）。
   - **还会把带时间位的读者排除在 whole-first 计费之外**：反事实 CF1 补回 +1077.4 µs 后，o 与 ulysses 的排序就和 S1 一致了（C.8.5）。
   - **"按首 slot 份额计费"不能修好这一点**：试过的规则不是有效下界（D15 检查失败，C.9）。
   - **所以现在结果正确，靠的是用 S1 对"池 ∪ 全部专家 start"重排**。用户已决定：要超过专家，应换外层搜索，比如 S1 驱动的邻域搜索，或者在 MILP 骨架上加 no-good cut 或重 CE 惩罚，而不是继续收紧严格下界（NS §23.5）。
4. **在 32K prefill 上，吸收式 MLA 输在计算量上。**
   - 有了真实的 fa3_qv 价格之后，同一放置下 tpsp[absorb] 和 tpsp 的通信完全相同，差别全在计算：30.98 对 12.35 ms [S1]。这与形式 A 3.4 倍的 FLOP 一致。
   - 同一块 GPU 上的配对实测：fa3_qv 比 naive 慢 2.14–3.12 倍 [H100]，算力利用率反而更高（C.10.8、C.11.1）。
5. **工程上，C5 规模的 MILP 可以在 20 分钟内解完一轮。**
   - presolve 约 365 s，root LP 在约 700 s 时完成，774 s 时 gap < 1%（D16）。
   - 只在 600 s 的时限下（D12），连 root LP 都跑不到。

---

## 6. 已知限制与未验证项（汇总，细节见 A.12、B.25、C.12）

**模型（S1）**
- **源端排队模型**：S1 按固定顺序逐个服务（FIFO）；实测是共享带宽（HN §8.14）。重 CE 的计划在 held-out 上被低估（i 为 1.41 倍）。
- **其余 S1 局限**：
  - elementwise 在 i 中约 0.2–0.3 ms，与其他计划量级相同（HN §8.14）；
  - einsum27（o_proj）每次调用比纯 GEMM 多 +41 / +52 µs 的 relayout，表里没有（HN §8.4）；
  - S1 中静态队列的顺序是否与 H100 一致，没有测过（UNVERIFIED，C.8.6）。
- **吸收式 attention 的定价**：沿序列切的块按"整段调用 × 因果可见比例"定价（D5 的决定）；运行时实际是分 piece 调用再做 LSE merge，这部分没有单独测过。

**搜索空间（factored）**
- **每个 skeleton 只保留一个 variant**（local digit、zigzag 取计算最好的那个）。
- **zigzag 只保留在因果 op 上**，所以 zigzag 专家在空间里的代表程序会多一次重排。agkv[absorb] zigzag 在 S1 中因此多出 +3.989 ms，plain 的 ring zigzag 专家是 16.884 ms，而它的代表程序是 18.732 ms（C.11.4）。
- **只在 flat 8 上搜过**；没有内存约束；权重起点为 1/N。

**MILP**
- **跨边 CE 队列**：无法表达（D14），剩余的 3,069.7 µs 是否全部来自这里没有核实（UNVERIFIED，C.8.6）。
- **保留的数据边 stream 行**：在非 zigzag 的因果计划上有 1,425 处违反（设备间负载倾斜）。这些行没有改，T3 仍然通过（C.2.2）。
- **MILP 平局但 S1 不同**：e3989221de 与 0f4a85e7cd 的 MILP T 相同（11.791 ms），S1 却分别是 15.934 和 17.799 ms（C.11.3）。

**执行与测试**
- **GPU 端到端执行**：
  - 没有在 GPU 上执行过任何 C5 计划（`execute.py` 的 main 只构建 C2）。
  - `q_ranges` 这条 CP 路径没有被 `--check` 覆盖。
  - D4 给 IR-0 带来的候选变化没有评估（C.10）。
- **测试套件**：
  - `common/test_cost.py` 有 7 个历史失败，它们在 7048280 上已经存在，fa3_qv 改动前后结果相同（C.10.5）：`test_move_groups_equal_ir0`、`test_ring_steps_equal_ir0[C2/C5]`、`test_spmd_blocks_equal_ir0[C2/C5 × tpsp/ulysses]`。
  - 其中 `test_ring_steps_equal_ir0[C5]` 不在 NS §13.5 的已知失败列表里，需要补记。
- **文档滞后**：COST_MODEL、NS §1、plan of record、IR C NOTES 以及若干 docstring 与当前代码不一致，以代码为准（清单见 A.13）。

---

## 7. 待决定事项与下一步

| 项 | 状态 | 来源 |
|---|---|---|
| 修 factored 空间对 zigzag 的表示（非因果 op 也保留 zigzag 布局） | D16 的新发现，要改空间设计，等用户决定 | C.11.4 |
| 换外层搜索，以便找出超过专家的计划（S1 驱动的邻域搜索，或 MILP 骨架 + no-good cut / 重 CE 惩罚） | 用户给出的方向，尚未开始 | NS §23.5 |
| 2-D mesh（2×4、4×2）上的 C2 / C5 搜索；整层 C4 / C6 / C7 | 原定计划，尚未开始 | plan of record |
| C5 计划的 GPU 端到端实测（例如 cm_asynctp 对 tpsp[absorb]），需要先让 `execute.py` 支持 C5 | 可选，等用户决定 | C.10 |
| S1 源端改为共享带宽模型（fan-out 表） | 用户：暂不改 S1 | HN §8.14 |
| lowering 里按需排序的 CE 发出顺序（D5 / D7） | 待决定 | NS §12、§15 |
| harness 的 signal stream 队头阻塞修复，并重测 i | 待决定 | HN §8.14 |
| einsum27 relayout 行（用现有 schema） | 待决定 | HN §8.4 |
| C7 decode 的 3-D query（`_attention_batched` 报 IndexError） | 待决定 | HN §8.12 |
| T3 在 S1 实现规则下的逐项相等检查（测试改动） | 待决定 | NS §13.4、§16.5 |
| `price(realized=)` 保留还是删除（还没批准，只给 `reprice.py` 用） | 待决定 | HN §8.6、§8.10 |
| 在 NS §13.5 补记 `test_ring_steps_equal_ir0[C5]`；按 A.13 更新过期文档 | 待做 | C.10.5、A.13 |
| H100 box `3.138.184.144`：空闲，结果已全部拉回本地 | 是否停机由用户决定 | C.10.6 |

---

## 附录 A：本分支的 commit（时间从早到晚）

| commit | 内容 |
|---|---|
| 760d195 | CP1–CP2b：全尺寸计划定价器、专家表、非因果消融 |
| 5638584 | CP3（部分）：精确 MILP 编码、T3、精确空间的规模、experts-space 流水线检查 |
| 1dc33cd | CP3b：修融合 kernel 的 lowering、融合版专家基线、MILP 中的串行计算流 |
| f3b179b | CP3c：op 级 MILP 时间线，线性 big-M 行，不用 indicator |
| a100e10 | Step 3（部分）：CE tie-breaker、1/N 权重、skeleton 级 factored 编码 |
| cb432af | Step 3 第二轮：min-T 目标、factored 编码中的单侧 partial merge |
| fc82c0e | Step 3 第三轮：partial-merge 规则对全部专家通过；D 的成本估计超过 1 h |
| c278900 | D2：16 进程给全空间定价并建模、专家 MIP start |
| db5963b | D3：全空间求解；S1 第 1 名没有超过 1/N 专家基线 |
| f318bd6 | D4：CE 区间下界行、按 slot 数的支配，带 / 不带 start 各解一次 |
| c08db05 | D5：诊断搜出计划的 MILP / S1 差距 |
| 909c70d | H100 锚点：7 个 C2 计划的 S1 排序与实测对比 |
| 29b5e5e | 文档：S1 定价器、IR-0 定价函数、机器表、MILP 近似、锚点的偏差 |
| e4a478a | 用 H100 库微基准校准 S1；修锚点 harness |
| 76397da | CE 优先的实现规则（S1 与 MILP 共用同一 option 集），MILP 加 copy_src 行 |
| 317c844 | h100 表：C2 / C5 全空间的 cuDNN attention 实测（57,405 个精确形状） |
| a592321 | D6：C2 flat 8 全空间搜索，S1 第 1 名是 ulysses 的 start |
| 14cf5a5 | C5 非 regional 的 attention 行；在 CE 优先规则下重测 |
| db5ee35 | D6：MILP 最优写成计划 o；更正 n 的 K 权重起点 |
| adb98a7 | 诊断 held-out 计划 i（实测为 S1 的 1.42 倍） |
| 09bfaa3 | D7：诊断 MILP 为什么把 o 排在 ulysses 前面 |
| d3e7fdd | D8：pair lag 改用 mini plan 的 S1 调度；CE 下界在读者起点 |
| aa7ebb4 | D9 step 1：多 slot 门控的前提检查（不成立） |
| 4c3bb50 | D9：DAG 偏序行；C2 flat 8 搜索；C9 lowering 检查 |
| 00f7669 | D10：(3′)、带 block 的 time class；C2 复跑；C5 停在 forest 行 |
| ddb3da1 | D11：精确的多商品流 forest 行；C5 建模；吸收式 start 不可行 |
| 5cbf47b | D12：不动点式可选 op 规则；C5 在 600 s 时限内没跑到 root LP |
| fdb21c4 | D13：精确的必需 op 规则；C5 的 1,800 s 测量运行 |
| 616f0f3 | 提案：吸收式 MLA 库叶子（FA3 qv） |
| 7048280 | D14：C5 上 o 与 ulysses 的诊断；重排纳入全部 start |
| 85bd918 | D15（已回滚）：first-slot share 规则检查失败 |
| 94a32fe | fa3_qv 叶子：实现、H100 检查与测量（在 `prototype/ir-c-mla-leaf` 分支） |
| a4fb016 | 合并 `prototype/ir-c-mla-leaf` |
| 668f792 | h100 表：追加 8 行 fa3_qv（57,440 → 57,448 行） |
| c997961 | D16：带 fa3_qv 的 C5 搜索；S1 第 1 名仍是 cm_asynctp |

## 附录 B：汇总时发现并更正的口径问题

| 问题 | 更正 | 依据 |
|---|---|---|
| 两个吸收式 zigzag start 超出各自专家 S1 的量，D12 / D13 的报告和 commit 5cbf47b 都写成 "+3.2 / +1.8 µs" | 实际是 **+3.232 / +1.801 ms**，自 D12 起没有变过；加入 fa3_qv 后仍然相同 | `step3/d13/3_c5/build.log`（该列单位是 ms：2835.963 对 2832.731）；NS §20.3 已改正 |
| "全 CE 的 Ulysses 3.599 ms" | v2 的 d 中，RMSNorm 权重组仍走 `nccl:all-to-all`。严格全 CE 的 d 实测为 3.640 / 3.655 ms | B.15.8、B.18、B.20 |
| "Spearman 0.929 → 0.964" | 两者用的是同一个 S1，只是 f、g 两次实测的先后互换了（两者相差 ≤ 0.004 ms），不是模型改进 | B.24；`realization_retime/summary13.log` |
| fa3_qv / naive 的范围 "2.14–3.11" | 应为 2.14–3.12：h=64 时 115,451.0 / 37,023.5 = 3.118 | `mla_leaf/box/out/measure/summary.log` |
| "`--check` 20/20" | 10 个 call，每个分别判 whole 和 regional，共 20 项，全部通过 | `mla_leaf/box/out/check/summary.log` |
| MLA 的 D1 / D2 / D5 在 commit 里没有逐项写出 | 用户在对话中逐项明确作出了这三项决定，C.10.3 已按对话记录写入 | C.10.3 |
| D14 剩余差距写成 3069.7 还是 3069.8 µs | 按算术为 3,069.7（NS §22.7 写成 3069.8） | `step3/d14/derived.log` |
| C2 的 MILP 规模用的是 D10 定价的 pickle | 两点证据表明 fa3_qv 改动不影响 C2 的 S1：C2 没有满足 `mla_dims` 的 op；fa3_qv 回归中 C2 的 S1 输出逐位相同。但 C2 的 pickle 没有在 HEAD 上重建 | A.8.5；`mla_leaf/regression/compare.log` |
