# 全层两阶段搜索（M0–M4）：工作记录、结果与系统现状

- **代码版本**：分支 `prototype/ir-c-search`，HEAD `360c322`。本报告覆盖 `80b5638`（上一份报告 `REPORT_ir_c_search.md`）之后的 16 个 commit（附录 A）。
- **时间**：2026-12-10（日志为 UTC，commit 为本地时间）。
- **范围**：
  - 用户 2026-12-10 在项目 CLAUDE.md 中加入 "Hard Scope Gate: Full-Layer Only"，并给出全层两阶段方案 M0–M4。
  - 随后用户设置目标"完成目前这一系列 plan"，本报告记录该目标期间的全部工作。目标已由用户清除。
  - 为保证完整，M0 中目标设置之前已完成的部分（拦截、GEMM 补表）也写在这里。
- **标记**：**[S1]** 是 S1 模型值；**[H100]** 是在 8×H100（3.138.184.144）上的实测；**[MILP]** 是求解器的值。
- **路径约定**：未写全的结果路径都相对于 `proto/ir_study/ir_c/results/search/`。
- **核对方式**：每一步完成后，主会话都抽查了关键数字和代码，再提交；commit 信息里记录了核对过的数字。少数后来发现的口径问题见 §5。

---

## 0. 摘要

- **做了什么**：
  - 把搜索从注意力子层（C2/C5）全部迁到整层，即 C4（Llama-3-8B 整层）和 C6（DeepSeek-V3 第 0 层整层），覆盖 flat 8 和 2×4。
  - 实现了用户设计的两阶段系统：
    1. 粗化：无收缩链折叠为 MacroOp；
    2. 纯空间选项空间 SpatialSpace，显式包含 zigzag；
    3. Stage 1：Pareto MILP，输出多样化骨架和静态 SPMD 基线；
    4. Stage 2：S1 驱动的 16 进程邻域搜索（LNS）；
    5. 在 H100 上实测闭环。
- **搜索结果 [S1]**（最终端到端运行，种子只来自 Stage 1，专家不进入搜索的任何环节）：

  | 配置 | 搜索 #1 | 专家最优 | 相对专家 | 静态 SPMD |
  |---|---|---|---|---|
  | C4 2×4 | 4.810 ms | 4.992 | −3.63% | 5.936 |
  | C4 8 | 4.842 | 4.993 | −3.02% | 6.001 |
  | C6 2×4 | 17.122 | 18.934 | −9.57% | 20.003 |
  | C6 8 | 17.059 | 18.934 | −9.91% | 19.950 |

- **硬件结果 [H100]**：同一批次、同一组 8 张卡，全部按未融合计划执行（执行器只能跑未融合计划），NVLS 关闭（原因见 §5）。
  - C4 2×4：搜索 #1 6.278 ms，1D 专家最优 ulysses|sp 6.577，静态 SPMD 7.443。
  - C6 2×4：搜索 #1 22.448 ms，1D 专家最优 tpsp|sp 23.231，静态 SPMD 23.910。
  - 搜索 #1 在两个 case 上都是实测最快：比专家快 4.6% 和 3.4%，比静态 SPMD 快 15.6% 和 6.1%。
  - C4 上搜索 #1 与专家的 p10–p90 区间有重叠。
- **验收（详见 §4）**：
  - M0、M3、M4：通过。
  - M2：通过。按 29.5 s 时限复核后，每次求解严格低于 30 s（M2d）。
  - M1：第 1 条"MacroOp 数"的计数口径有冲突，等用户决定（§6）；其余各条通过。

---

## 1. 背景与范围

### 1.1 用户的范围规定（项目 `CLAUDE.md`，2026-12-10）

- 搜索、定价、校准、profile、H100 实测一律在整层上做：C4、C6 或整层训练图；mesh 取 2×4、4×2 或 8。
- C2/C5 只允许跑现有的、未修改的单元测试。
- 遇到全层或 2D 的阻碍必须直接修，回退到 C2/C5 视为失败。
- 每份搜索报告必须给出三项对照：
  - (a) 不用专家热启动时的全层 S1 makespan；
  - (b) 与静态加性 SPMD 基线（slots == 1，无代数改写，同一 S1）比较；
  - (c) 与全层专家比较。

### 1.2 用户的方案与里程碑

| 里程碑 | 内容 | 用户的验收条件（摘要） |
|---|---|---|
| M0 | 门禁与表检查 | step3 脚本传 C2/C5 时直接报错；C4/C6 2×4 专家全集跑 S1 时 `Blocks.fallback == 0`，所有 MLP GEMM 命中精确 (N,K) 行 |
| M1 | coarsen.py + spatial.py | (1) MacroOp 数 C4 ≤ 16、C6 ≤ 28；(2) 专家 unpack 后 S1 误差 = 0，C4 small 的 T4 全部通过；(3) SpatialSpace 16 进程定价 < 2 min，fallback 0；(4) zigzag 专家映射后没有多余的重排 CE |
| M2 | Stage 1 Pareto MILP | (1) 单次求解 < 30 s，扫描 < 3 min，RSS < 4 GiB；(2) 骨架多样；(3) 静态 SPMD 基线分解表 |
| M3 | Stage 2 S1-LNS | (1) 不用专家热启动，C4 和 C6 上的 S1 #1 追平（≤ 0.5%）或击败全层专家，且击败静态 SPMD；(2) 完整分解、评估次数、轨迹、T4；(3) 严禁把专家放进种子或事后 merge_starts |
| M4 | H100 2×4 整层闭环 | execute.py 支持 C4/C6 和子组 NCCL；同批实测搜索最优、静态 SPMD、代表性 1D/2D 专家 |

### 1.3 用户在此期间做的决定

| 决定 | 内容 |
|---|---|
| 专家基线的 1/N 权重起点 | 采用 (D)：坐标下降，与 Stage 2 共用同一例程；aligned 初始化；在 JSON 里标注 |
| MLP 前的 fence | writer 保留 fence；Top-5 专家另跑一次去掉 fence 的版本，取两者中较快的作为 strict 基线 |
| 目标 | "完成目前这一系列 plan"（后由用户清除） |

其余决定由主会话在目标期间做出，每一项都写在对应小节里。

---

## 2. 系统现在如何工作

### 2.1 总流程

```mermaid
flowchart TD
  A["case(C4/C6,'full')<br/>trace 上游模型 + G' 备选"] --> B["coarsen.coarsen<br/>MacroOp 图"]
  B --> C["spatial.SpatialSpace<br/>纯空间选项 + pair 定价（16 进程）"]
  C --> D["Stage 1: spatial_milp.solve_pareto_skeletons<br/>λ 扫描 + 解池 → 骨架；static_spmd → 基线"]
  D --> E["Stage 2: lns.search_stage2<br/>beam LNS（M1–M6）+ 热点引导"]
  E --> F["定价流水线：unpack → milp.fuse → weight_coord_descent → S1"]
  F --> E
  E --> G["T4 小实例检查 + 契约报告<br/>run_twostage.py"]
  G --> H["未融合 plan JSON（顶层 case/mesh）"]
  H --> I["h100_anchor/execute.py<br/>8×H100，子组 NCCL，fp32 参考校验 + CUDA graph 计时"]
  X["专家（experts.py / programs.py）<br/>b_baseline：同一流水线"] -. 只用于对照列 (c) .-> G
```

### 2.2 Case、机器表与门禁

- **Case**：`common/cases.py` 中的 `case("C4", "full")`（53 个 op）和 `case("C6", "full")`（DeepSeek-V3 第 0 层整层），从上游模型 trace 得到。e-graph 的 G′ 备选（例如合并 QKV、合并 gate/up、MLA 吸收形式）都在图里。
- **门禁**（M0）：
  - `cases.full_layer_gate`、`add_target_args`、`MESH_NAMES`（`common/cases.py:29-58`）：5 个 step3 脚本必须显式传 `--case` 和 `--mesh`；C2/C5 不带 `--legacy-sublayer-override` 时报错 `Sub-layer C2/C5 frozen; use C4/C6 full layer.`。
  - `h100_anchor/execute.py` 的 `target_of`（`:1019`）从 plan JSON 顶层的 `case`/`mesh` 构造 Case；缺这两个字段的旧 JSON 会报错。
- **机器表**（`autokernel/data/tables/h100/`）：

  | 表 | 内容 | 本期变化 |
  |---|---|---|
  | `leaf_tables.jsonl` | cuBLAS GEMM，按 (M, N, K) 实测；S1 用 legacy 表：对已有的 (N, K) 在 M 方向上做 log-log 插值 | 833 → 6,027 行（+5,194 行；C4/C6 所需的 489 个 (N,K) 全部精确命中） |
  | `leaf_measured.jsonl` | cuDNN attention 调用 + 8 行 fa3_qv | 不变（57,448 行） |
  | `peer_ce_2d.jsonl` | 2D CE 拷贝 | 不变 |

  所有价格都来自库 kernel 的微基准，没有用我们自己计划的计时去拟合参数（硬约束 4）。

### 2.3 粗化：`ir_c/coarsen.py`（M1）

**结构**：
- `MacroOp`（`:45`）：name、ops、is_contracting、inputs、outputs、internal_edges、forbidden_spatial_axes、rep_op。
- `CoarseGraph`（`:58`）。
- `coarsen(case)`（`:102`）。

**折叠规则**：都是纯图规则，不看 op 名、轴名或形状。
- **收缩算子**：einsum 和 attention 各自成为一个 MacroOp。
- **无收缩算子**：沿边 (t, p, c) 合并，条件是以下五条同时成立：
  - (a) G′ 边界安全：t 只有 1 个生产者，不是常驻参数 class，也不是 case 输入或输出；p 与 c 同为必算，或在同一 G′ 分支里（"同一分支"由 `_branches`（`:70`）沿所需类做深度优先枚举得到）；
  - (b) 不外漏：内部 class 不被组外读取；
  - (c) 轴兼容；
  - (d) DAG 凸性；
  - (e) 归约轴记入 `forbidden_spatial_axes`，保证组内不产生 partial 和 Merge。
- **迭代**：规则反复应用直到不再合并（不动点）。原因是前面的边会因为后面的合并才变得合法。

**展开与映射**：
- `unpack`（`:215`）：单 op 的 MacroOp 原样透传其 family（kernel own）；多 op 的 MacroOp 把它的 digits 按各成员的轴过滤后分发给每个成员，kernel 为 `group:<macro>`。展开结果直接交给现有的 `lower.py` 和 `cost.py`。
- `macro_program`（`:225`）：把一个 IR C 程序（例如专家）映射成 macro 程序；不可表示时抛出 `NotRepresentable`。
- `macro_compute_price`（`:265`）：与 `cost.py` 的融合公式逐项一致，最大差 1.1e-19 s。

**规模（S1 无关的计数）**：

| case | 全部 G′ 合计 | 默认 G′ | 逐个 G′ |
|---|---|---|---|
| C4 | 24 | 15 | 15–19（105 个 G′） |
| C6 | 47 | 24 | 19–29（9,135 个 G′） |

超出默认 G′ 的部分全部来自合并投影的备选分支：权重拼接、合并后的 einsum、Q/K/V 或 gate/up 的 restrict 切片。规则 (a) 不让它们并入其他 MacroOp（`fullayer/m1/2_coarsen/coarsen_C4.log`）。

### 2.4 搜索空间：`ir_c/space.py` 与 `ir_c/spatial.py`（M1）

**`space.py` 的对称规范化**：
- 新增 `symmetric_dims=True`（`orders`，`:69`）。同一根轴被多个对称 mesh 维切分时，只保留按 mesh 维名排序的那一种顺序。
- 由于 `MESHES` 的维名本来就按 mesh 顺序，默认值下现有输出与 HEAD 逐项相同（C4 2×4 都是 201,425 个 skeleton）。
- **不是严格无损**（`fullayer/m1/1b_lost/`）：
  - 纯空间元组不丢。
  - 带时间 digit 的因果 attention 会丢 op 级条目：C4 2×4 丢 1,496 个，C6 2×4 丢 3,720 个。
  - 只有单个 op 使用非规范顺序的完整程序（混合顺序）会多出重排，变成另一个程序，因此也被丢掉。

**`SpatialSpace`（`spatial.py:125`）**：
- **选项**：每个 MacroOp 的纯空间选项 `SpatialOption`（`:37`），不含 t0/t1、routes、local。
- **zigzag**：对每一条被切分的因果轴，分别生成 zigzag 开、关两种选项（`zigzags`，`:51`），并写进接口键。这修复了 D16 发现的"zigzag 只保留在因果 op 上"的问题。
- **pair 定价**：复用 `price._Pair` 的 mini-plan 加 S1（CE 优先，归约类用 NCCL），16 进程。`price.pair` 允许消费者是一个融合组。
- **`compact`（`:98`）**：只保留 Stage 1 实际读取的字段（M2c），使 RSS 从 2.53 GiB 降到 1.35 GiB。
- **规模**（16 进程，fallback 0）：

  | 配置 | 选项 | pair | 定价耗时 |
  |---|---|---|---|
  | C4 2×4 | 1,249 | 83,676 | 46.4 s |
  | C6 2×4 | 2,098 | 125,968 | 67.9 s |
  | C4 8 | 467 | 12,042 | 14.1 s |
  | C6 8 | 816 | 20,592 | 15.5 s |

### 2.5 定价流水线与权重起点

**流水线**：所有参与比较的方案都按同一条流水线定价——专家基线、静态 SPMD、Stage 1 骨架、Stage 2 候选：

`unpack → milp.fuse（search 模式的通用融合规则）→ weights.weight_coord_descent → S1`

**融合一致性（M0c）**：
- 路径：专家 → `macro_program` → unpack → fuse → 坐标下降得到的起点 → S1。
- 结果与该专家基线的 S1 逐位相同：C4 2×4 163/163，C6 2×4 103/103（最大差 0）。融合后的程序结构也完全一致（`fullayer/m0c/out/6_parity/`）。

**`weights.weight_coord_descent`（`weights.py:105`，M0b）**：
- **候选**：`space.param_options` 给出的 1/N 放置。
- **aligned 初始化**：每个权重取"读者块需要的单边 gather 字节最少"的放置，平局取序号较小者（`gather_bytes`，`:56`）。
- **顺序**：按每个权重第一个读者在 `case.ops` 中的位置排序。
- **更新规则**：用完整的 S1 makespan 评估，只接受严格改进（相对 > 1e-9），平局保持不动，按放置组合记忆化。
- **地位**：结果是单权重移动意义下的局部最优，在基线 JSON 中如此标注。Stage 2 的 M4 使用同一例程。

### 2.6 Stage 1：`ir_c/spatial_milp.py`（M2、M2b、M2c）

**模型**：`SpatialMILP`（`:145`）通过 `MacroView`（`:82`）复用 `milp.py` 已验证的部件（G′、transfers、variants、edge、DAG 行）。不含 pipe、tg 和 forest 行。

- **变量**：
  - x[macro, r]：二元，选项选择；
  - use：可选 MacroOp，按 `price.optional_ops` 的精确规则提升到 MacroOp 级；
  - mat：常驻参数；
  - z：1/N 权重起点；
  - need / y / yr / w；
  - S、F、T、CE_max、Comm_sum。
- **行**：
  - G′ 覆盖与 avail；
  - `_needed`（M2c）：可选 MacroOp 只有在被某个已用 MacroOp 读取时才能用。这一行修正了 M2/M2b 原模型的一个错误：原模型允许把未被读取的可选 op 标为已用，C6 8 λ=2 时最优值偏乐观 0.2%（22,999.475 → 23,050.641）。
  - transfers 与 variants；
  - exclusive reader（M2c，无损）：若某个 need key 的读者在任何 G′ 中都不会同时被计算，它的视图变量直接取 y，删去 w。C6 2×4 删掉 135,285 个 w 中的 120,613 个。
  - `_pair_rows`：对每个读者精确线性化 producer 选择。
  - edge blocking：保留 overlap 项，保证仍是 S1 的下界。
  - 轻量 DAG 行（C4 有 220 个祖先对）；
  - engine 行：经由 DAG 的 group 变量 G；
  - T ≥ F，T ≥ 每设备计算量；CE_max ≥ 每设备的 copy / copy_src 量。
- **目标**：min T + λ·CE_max + 1e-3·Comm_sum。T 与 CE_max 的最大值，就是 milp.MILP 在这些行上的 T。

**求解**（`solve_pareto_skeletons`，`:477`）：
- λ 取 (0, 0.25, 0.6, 1.0, 2.0)，每个 λ 一次求解。
- 求解器设置：`Method=3`（确定性 concurrent）。在 C6 2×4 上，barrier 根 LP 要 53.5 s，dual simplex 只要 2.2 s。
- 解池：`PoolSearchMode 0`。模式 1 和 2 会禁用 presolve 约简，导致 C6 2×4 的根 LP 在 30 s 内解不完。
- MIP start：用我们自己的 `static_spmd` 解（G′ 自由版本），不是专家；每次都被 Gurobi 接受。
- 每个 λ 最多保留 5 个收缩投影互不相同的解，然后跨 λ 去重。
- no-good 补充求解默认关闭（`fallback=True` 可开），因为它只会产出 99% gap 的垃圾解。
- 返回值为三元组：(skeletons, baselines, stats)。

**静态 SPMD 基线**（`static_spmd`，`:541`）：
- 固定默认 G′，不用 zigzag，slots == 1。
- 目标为标准加性模型：min Σ Comp_max + Σ Comm_max。其中通信项取每个传输在所有（引擎, 设备）上的最大 busy，并在 CE 与 NCCL 两种实现中取较小者。
- 另记一个 G′ 自由的版本。
- 两者都按 §2.5 的流水线用 S1 定价。

### 2.7 Stage 2：`ir_c/lns.py`（M3）

**评估池 `S1Pool`（`:168`）**：
- 16 个 fork 出的 worker，各自持有 case、表和 Blocks。父进程先建好 case，worker 通过 fork 继承。
- 三个接口：`evaluate`、`evaluate_macro`（`:180`：unpack 在父进程做，fuse 和 S1 在 worker 里做）、`coordinate`（M4）。
- 按 canonical 元组记忆化，按签名去重；`Illegal` / `ValueError` 记为 illegal；全尺寸下断言 fallback 为 0。

**热点**：
- **blame 走法**（`blame`，`:224`）：逐行复刻 `cost.py:768-786` 的关键设备等待归因，把每段等待归到某个权重，或某条边 (tensor, producer, consumer)。按归属分桶求和后与 Report 逐位相等，闭合误差 ≤ 6.9e-18 s（`fullayer/m3_prep/`）。
- **代价热点**（M3b）：另外统计关键设备计算流上的忙碌时间——NCCL 和 merge 按边计，compute 按 op 计。
- **`hotspots`**（`:315`）：从三张表（blame、忙碌边、忙碌 op）各取 top-3。

**变异算子**（`Moves`，`:356`）：每个产出的 family 都要过 `ir.check_family`。

| 算子 | 作用 | 来源 |
|---|---|---|
| M1_TimeRoute | 收缩 MacroOp 的时间 digit（`space.time_options`，SPLITS (2,4)，MAX_TIME 2，包括带 shift 的错位分块和去掉时间 digit）、各输入的 route（stream / hoist / relay，relay 按 C7 规则）、partial 输出的 merge（consumer / chain） | 用户 M1 |
| M2_Propagate | 把时间 digit（连同 route、merge）搬到相邻的兼容 MacroOp | 用户 M2 |
| M3_Reanchor / M3_Zigzag / M3_Swap | 无收缩 MacroOp 对齐其生产者或消费者；整条因果链一起翻转 zigzag；收缩 MacroOp 换成另一个 SpatialSpace 选项 | 用户 M3 |
| M4_WeightCoord | `weight_coord_descent`：每 2 轮做一次，并对最终 Top-5 做 | 用户 M4 |
| M5_Fence | 把程序唯一的 fence 移到任一 MacroOp 边界，或移除。不识别"MLP"之类的块；遵守 IR C 空间"最多一个 fence"的边界 | M3b 新增 |
| M6_BlockReshard | 选一个 MacroOp 的另一个 SpatialSpace 选项，沿数据边向下游或上游广度优先扩散，覆盖最多 8 个 MacroOp 的区域：收缩成员取限制到自身轴后的同一选项，无收缩成员直接采用这组 digit | M3b 新增 |

**目标选择**：
- 80% 的变异作用在热点上：先在含有合格目标的表里均匀抽一张（blame / 忙碌边 / 忙碌 op，各取 top-3 并加上一跳邻居），再在表内均匀抽目标。
- 20% 的变异在全部合格目标中随机抽。

**`search_stage2`（`:704`）**：
- 每个 beam 成员每轮生成 50 个未见过的邻居；beam 宽 12；先按 canonical 元组去重、定价后再按签名去重。
- 每 2 轮做一次 M4。
- 停止条件：达到预算（240 s，按每个计划的实测耗时预测下一轮），或连续 8 轮改进 < 0.05%。
- 收尾：Top-5 做 M4，第 1 名做 T4（小实例检查；small 上抛出的 Illegal 记为"不适用"）。
- 返回 (candidates, trace)。
- `fused=False` 时目标改为未融合的 S1，供 M4 选出"可执行的最优"。

### 2.8 驱动：`twostage/run_twostage.py`（M3）

- **参数**：`--case`、`--mesh`、`--size`、`--budget 240`、`--procs 16`、`--seed`、`--objective {fused,unfused}`、`--stage1-json`（复用已存的 Stage 1 输出）、`--dev-seeds random`（仅开发用，会写进输出）。
- **流程**：
  1. 建 CoarseGraph 和 SpatialSpace；
  2. 现场求解 Stage 1；
  3. 只用 Stage 1 骨架作种子运行 Stage 2；
  4. 输出契约报告：
     - (a) S1 #1 及完整分解；
     - (b) 静态 SPMD（默认 G′ 与 G′ 自由两版）；
     - (c) M0c 专家最优和最佳 2D 专家；
     - 另附轨迹、评估次数、T4、fallback、各阶段墙钟时间。
- **与专家的重合**：逐项写明，不做隐藏——#1 是否与某个专家相同（按 macro 程序、按 M0c 起点下的签名、按 own_signature 三种方式比对），以及有多少种子与专家相同。
- **输出**：每个方案的未融合 plan JSON（顶层带 case / mesh），供 M4 使用。

### 2.9 专家与基线（M0、M0b、M0c）

- **`programs.py` 的 writer**：原来遍历 `w.R.attn or w.R.mlp`，在整层上只覆盖了 attention。现在 attention 和 MLP 都覆盖：
  - tpsp 类 family、cm_asynctp、column_split、head_chunked_ulysses 的规则都推广到 MLP 的 column/row 投影；
  - MLP 第一个 op 前加 fence，与 `program()` 组合 "attention|MLP" 时的做法一致。
- **`experts.knob_sets`**（`experts.py:50`）：组合名按 "|" 拆开，逐部分生成 knob——zigzag 用于 ZIGZAG 类 attention 部分，chunks 2/4 用于 asynctp / domino 部分。
- **专家数**：

  | 配置 | 修复前 | 修复后 |
  |---|---|---|
  | C4 2×4 | 84 | 163 |
  | C4 8 | 64 | 135 |
  | C6 | 53 | 104 |

  382 个新增程序在 C4/C6 small 的三种 mesh 上全部通过 check。
- **不适用的专家**（按定义）：heads_x_agkv 和 tp_x_sp 只适用于 2D mesh；head_chunked_ulysses 要求 GQA 头轴，C6 是 MLA，没有这个轴。
- **`b_baseline`**：
  - 对每个专家跑坐标下降；Top-5 再跑一次去掉 fence 的版本，strict 基线取较快者。
  - 旧的穷举只在 `--legacy-sublayer-override` 下保留：在整层上需要 544 万 / 441 万个计划，约 35 h / 47 h。

### 2.10 H100 执行：`h100_anchor/execute.py`（M4）

- **Case/mesh**：动态读取（`target_of`）。
- **子组 NCCL**：
  - `_process_group`（`:411`）按排序后的成员集合缓存 `dist.new_group`；所有 rank 以相同顺序集体创建；全体 8 卡用默认组。
  - all-gather、reduce-scatter、all-to-all 都改为组感知；新增 `nccl:all-reduce`（`:910`），在本组上就地规约。
- **校验与计时**：
  - 正确性：与 fp32 单卡参考比较相对误差。C6 整层的 fp32 参考放得进一张 GPU（58.7 GiB）。
  - 计时：CUDA graph，20 次 replay × 7 个 trial，取最慢 rank 的中位数，另报 p10 / p90。
  - 执行器只跑未融合计划（kernel 全部为 own）。

### 2.11 测试

- **`ir_c/test_twostage.py`**：Stage 2 的测试已合并进来，共 18 项全部通过，耗时 10:56（`fullayer/m3_final/tests/`）。覆盖：
  - 粗化的凸性与无损 unpack；
  - 对称去重（只断言实际成立的部分）；
  - SpatialSpace 的 lower 与定价；
  - Stage 1：MILP 下界 ≤ S1；静态基线的加性目标与直接重算一致（剪枝和不剪枝两种 view 下都成立）；
  - Stage 2：种子不是专家；变异合法且确定；M5 / M6 合法、确定，fence 最多 1 个；搜索可复现。
- **耗时最长的项**：`test_symmetric_dedupe` 原为平方复杂度，每个 mesh 从约 480 s 降到 4.6 s。
- **其他回归**：test_ir_c（91 项）、test_search（32 项）、test_egraph_v2（69 项）、test_noncausal（12 项）都通过。test_cost 有 8 个失败，见 §5。

---

## 3. 实验与结果（按时间）

### 3.1 M0：门禁、GEMM 表、全层专家（`0df4ec5`；`fullayer/m0_gate/`、`fullayer/m0_gemm/`）

**GEMM 覆盖**：
- 枚举范围：C4/C6 × 3 种 mesh，共 672,429 个 skeleton 加专家，穷举。
- 走 legacy 表定价的 GEMM 块共 4,153 个：
  - 3,596 个（87%）属于 (c) 类：表里没有这个 (N,K)，用最近形状按 FLOP 缩放；
  - 51 个属于 (b) 类：(N,K) 存在，但 M 方向的 sweep 不够长；
  - 506 个属于 (a) 类：精确命中。
- NK_transpose 网格只覆盖 M ≤ 32，整层 prefill 上完全用不到。

**H100 补表 [H100]**：
- 474 个 (N,K)、5,194 个 job，全部成功，没有出现 OOM 或 cuBLAS 报错（K = 4 的窄形状也正常）。
- 只占用锁 43 s；最初估计约 10 min，偏差来自 per-job 开销按 0.66 s 估，实际约 12 ms。
- 逐行 CV 的中位数为 0.32%。
- 在 S1 实际需要的形状上，新价 / 旧价的中位数为 1.148（范围 0.63–2.92）：旧的估法平均低估 GEMM 约 15%。

**全层专家**：
- writer 修复后，可 lower 的数量为 C4 2×4 84/84、C6 2×4 52/53。
- 在各专家自带的权重放置下：fallback 全为 0，稠密 GEMM 全部精确命中。

### 3.2 M0b / M0c：1/N 专家基线（`385dc5b`、`afaf7f7`；`fullayer/m0b_baseline/`、`fullayer/m0c/`）

| 配置 | strict 第 1 名（全部带 fence） | S1 ms | cm_asynctp |
|---|---|---|---|
| C4 2×4 / 8 | ulysses\|sp | 4.992 / 4.993 | 8.694 |
| C6 2×4 / 8 | tpsp\|sp | 18.934 | 20.578 |

- **坐标下降**：1–2 轮就收敛；从初始放置到最终的最大改进只有 0.0044 ms，说明 aligned 初始化已经接近局部最优。
- **fence 检查**：Top-5 去掉 fence 后要么更慢（4.992 → 5.846，18.934 → 20.925），要么持平。
- **名次**：改为 1/N 起点后，ulysses|sp、tpsp|sp 与 cm_asynctp 之间没有发生名次翻转。
- **M0c 新增的变体**：
  - 前几名不变；
  - 新变体中最好的是 C4 ulysses|asynctp chunks 4（5.605，+12.3%）和 C6 tpsp|asynctp chunks 4（19.694，+4.0%）；
  - 与 M0b 共有的条目，S1 完全相同。

### 3.3 M4 准备：子组 NCCL 与专家实测（`9dd1e48`；`fullayer/m4_prep/`）[H100]

计划均为未融合，NVLS 为默认值（开启）。

| 计划 | S1 ms | 实测 ms（p10 / p90） | 实测 / S1 |
|---|---|---|---|
| C4 2×4 ulysses\|sp | 5.379 | 6.245（6.107 / 6.656） | 1.161 |
| C4 2×4 tpsp\|sp | 6.653 | 7.665（7.620 / 7.820） | 1.152 |
| C4 2×4 tp_x_sp（强制 4 卡子组 all-gather） | 7.493 | 8.440（8.305 / 8.980） | 1.126 |
| C4 2×4 cm_asynctp | 9.149 | 9.567（9.550 / 9.570） | 1.046 |
| C6 2×4 tpsp\|sp | 20.184 | 23.062（22.658 / 23.481） | 1.143 |

- 正确性全部通过。C4 上 S1 与实测的排序一致。
- 这一批里没有任何专家计划用到子组的 reduce-scatter 或 all-reduce。

### 3.4 M1：粗化与 SpatialSpace（`b7dd03f`；`fullayer/m1/`）

1. **MacroOp 数**：见 §2.3。默认 G′ 下为 15 / 24，满足阈值；逐个 G′ 的最大值为 19 / 29，超过阈值（口径问题见 §6）。
2. **专家映射**：
   - 全部可表示：C4 84/84、C6 52/52。unpack 得到的 family 与专家逐项相同。
   - 与 kernel 分组相同的版本比，S1 误差为 0。
   - 与 M0b 经 `milp.fuse` 融合后的版本比，起初只有 C4 35/84、C6 3/52 相等，原因是融合分组不同。后来定价流水线统一加入 fuse，M0c 的一致性检查显示 163/163、103/103 全部相等。
   - C4 small 上的 T4：所有适用的专家都通过。
3. **SpatialSpace 定价**：C4 2×4 用时 46.4 s，C6 2×4 用时 67.9 s，fallback 为 0。
4. **zigzag 专家**：C4 30 个、C6 25 个全部可表示，没有多出重排 CE。

### 3.5 M3 准备：评估池吞吐（`3c217fd`；`fullayer/m3_prep/`）

| 配置 | 吞吐（plans/s，16 进程） | 加上 fuse 后（`evaluate_macro`） |
|---|---|---|
| C4 2×4 | 58.5–69.1 | 26.7 |
| C6 2×4 | 47.6–49.3 | 21.3 |

- 按这个吞吐，一轮 500–800 个计划只占 240 s 预算的一小部分。
- 专家的 S1 与 M0b 逐位相同；blame 的归因与 Report 逐位闭合。

### 3.6 M2：Stage 1（`76cfc9e` → `75df48a` → `f0ca5d0`；`fullayer/m2/`、`m2b/`、`m2c/`）

| 版本 | C4 2×4 | C4 8 | C6 8 | C6 2×4 |
|---|---|---|---|---|
| M2：λ × 5 个 no-good | 扫描 689 s ✗ | 122 s | 239 s ✗ | 根 LP 未解完，gap ≈ 99% ✗ |
| M2b：每个 λ 一次解池 + 静态 SPMD 作 MIP start | 150 s，2.74 GiB，21 个骨架 | 142 s，24 个 | 150 s，23 个 | gap 87–89%，6.46 GiB ✗ |
| M2c：无损化简 + Method=3 + 解池模式 0 | 124.7 s，2.29 GiB，15 个 | 17.9 s，13 个 | 24.7 s，11 个 | 134.8 s，3.09 GiB，14 个；λ=1 卡在 30 s 边缘 |

- **支配剪枝**：M2b 中一个选项都没删掉，因为每个选项的接口键都不同。
- **规模分解**（M2c）：C6 2×4 的变量数是 C6 8 的 5.8 倍，非零元是 4.8 倍。主要来源是选项数（2.6 倍）、pair 数（6.1 倍），以及 G′ 备选带来的 13.5 万个 w 变量。
- **静态 SPMD 基线**（S1 ms；compute / merge / NCCL / CE / wait comm / wait devices）：

  | 配置 | 默认 G′ | G′ 自由 |
  |---|---|---|
  | C4 2×4 | 5.936（4.457 / 0 / 0.363 / 1.112 / 1.116 / 0） | 5.936 |
  | C4 8 | 6.001（4.452 / 0.059 / 0 / 1.337 / 1.489 / 0） | 6.001 |
  | C6 2×4 | 20.003（16.967 / 0.204 / 0 / 3.029 / 2.472 / 0.360） | 19.939 |
  | C6 8 | 19.950 | 19.886 |

- **骨架质量**：Stage 1 最好的骨架仍比专家慢，C4 慢约 19–20%，C6 慢约 4.6%。MILP 的松弛值偏低：C4 上 λ=0 的 T ≈ 4.57 ms，而骨架的 S1 是 6.2 ms。这是设计内的分工：Stage 1 负责多样性，Stage 2 负责追近和超越。
- **专家最优与 Stage 1 骨架的差异（诊断）**：
  - ulysses|sp 与 Ulysses 型骨架之间有 9 个 MacroOp 不同，另外 ulysses|sp 在 MLP 前有 fence。
  - 仅 fence 一项就值 0.854 ms（`fullayer/m2b/2b_ulysses/`）。

### 3.7 M3：Stage 2（`af9ac2c`、`35e9846`、`b320aa7`、`107fd0a`、`0f413b9`；`fullayer/m3*/`）

| 运行 | 种子 | C4 2×4 | C4 8 | C6 8 | C6 2×4 |
|---|---|---|---|---|---|
| 冒烟（4 个随机非专家种子，60 s） | 随机 | 13.99 → 10.77 | | | |
| 早期（M1–M4 算子） | M2 骨架 | 5.475（+9.67%） | 5.400（+8.16%） | 18.440（−2.61%） | — |
| M3b（加 M5 / M6 / 代价热点） | M2 骨架 | 4.870（−2.45%） | 4.805（−3.76%） | 17.101（−9.68%） | — |
| **最终**（现场 Stage 1，干净快照 f0ca5d0） | Stage 1 | **4.810（−3.63%）** | **4.842（−3.02%）** | **17.059（−9.91%）** | **17.122（−9.57%）** |

百分比都是相对专家最优（C4 4.992 / 4.993，C6 18.934），均为 [S1]。

**早期运行的诊断**（`fullayer/m3/early/`）：
1. **专家的 MLP fence 没有任何算子能写出来**。给早期 #1 补上这个 fence 后：C4 2×4 为 5.304，C6 8 为 17.569。
2. **C4 的 MLP 需要 5 个 MacroOp 同时重切分**。逐个改时每一步都更差（+0.022 到 +0.460 ms），五个一起改正好到达 4.992。
3. **热点看不到关键流上 0.363 ms 的 NCCL 忙碌时间**。
4. **顺带修了一个 bug**：邻接表对同一 class 只记了一个 G′ 生产者，C4 漏 5 条边，C6 漏 15 条。

这三点分别对应 M3b 新增的 M5、M6 和代价热点。

**最终运行**（`fullayer/m3_final/summary.txt`）：
- **代码与参数**：干净快照 `f0ca5d0`（git archive）；Stage 1 现场求解；Stage 2 预算 240 s，16 进程，seed 0；四个配置共 26.7 min。
- **#1 的 S1 分解**（compute / merge / NCCL / CE / wait comm / wait devices）：
  - C4 2×4：4.467 / 0 / 0 / 1.897 / 0.344 / 0；
  - C6 2×4：16.488 / 0.122 / 0 / 3.212 / 0.512 / 0。
- **评估次数 / 轮数**：

  | 配置 | 评估次数 | 轮数 |
  |---|---|---|
  | C4 2×4 | 7,966 | 9 |
  | C4 8 | 7,674 | 12 |
  | C6 2×4 | 5,224 | 6 |
  | C6 8 | 4,699 | 7 |

  四次都是预算用尽才停，停的时候 best 仍在下降。
- **检查**：T4 全部通过（误差 ≤ 6e-17）；fallback 为 0。
- **与专家的重合**：#1 与 163 / 133 / 103 / 101 个专家（各自在 M0c 起点下）的签名都不相同，没有任何种子是专家程序。
- **未融合 S1**：#1 仍然最快。

  | 配置 | #1 | 专家最优 | 静态 SPMD |
  |---|---|---|---|
  | C4 2×4 | 5.201 | 5.379 | 6.354 |
  | C4 8 | 5.316 | 5.379 | 6.419 |
  | C6 2×4 | 18.491 | 20.184 | 21.071 |
  | C6 8 | 18.727 | 20.184 | 20.894 |

### 3.8 M4：H100 整层闭环（`360c322`；`fullayer/m4_final/`）[H100]

**环境**：
- box 3.138.184.144，与 CostModel 项目共用 `~/.gpu.lock`，每次等锁 0 s。
- box 在 06:08 UTC 发生了一次 fabric-manager 重启（不是我们触发的），之后 NVLS multicast 失效，NCCL 只能在 `NCCL_NVLS_ENABLE=0` 下工作。下面所有计划都在这个设置下跑。
- 所有计划都按未融合执行。

**第一批**（C4 2×4，M3b 的计划，`box/out/final_C4_2x4/`）：

| 计划 | S1 ms | 实测 ms |
|---|---|---|
| 融合目标搜出的 #1（M3b） | 5.457 | 6.414 |
| 未融合目标搜出的 #1 | 5.260 | 6.635 |
| ulysses\|sp | 5.379 | 6.505 |
| usp\|sp head_dim b | 6.181 | 7.356 |
| 静态 SPMD | 6.354 | 7.460 |

**合并的最终批次**（`box/out/consolidated/`，10:20:03–10:30:17 UTC，同一组 8 张卡，每个方案都重新测）：

| C4 2×4 | S1 ms | 实测 ms | p10–p90 |
|---|---|---|---|
| **最终 M3 的 #1** | 5.201 | **6.278** | 6.047–6.752 |
| ulysses\|sp（1D 专家最优） | 5.379 | 6.577 | 6.411–6.870 |
| 未融合目标搜出的 #1 | 5.260 | 6.645 | 6.423–7.377 |
| usp\|sp head_dim b（2D 专家） | 6.181 | 7.271 | 7.124–8.024 |
| 静态 SPMD | 6.354 | 7.443 | 7.421–7.496 |

| C6 2×4 | S1 ms | 实测 ms | p10–p90 |
|---|---|---|---|
| **最终 M3 的 #1** | 18.491 | **22.448** | 21.833–22.856 |
| tpsp\|sp（1D 专家最优） | 20.184 | 23.231 | 22.838–23.735 |
| 静态 SPMD | 21.071 | 23.910 | 23.896–24.142 |
| mercury（2D 专家） | 24.556 | 28.117 | 27.736–28.869 |

- **结论**：两个 case 上实测最快的都是搜索 #1。
  - C4：比 ulysses|sp 快 4.6%，比静态 SPMD 快 15.6%；但 #1 与 ulysses|sp 的 p10–p90 区间有重叠。
  - C6：比 tpsp|sp 快 3.4%，比静态 SPMD 快 6.1%；两者的区间基本不重叠。
- **排序**：
  - C6 的实测排序与 S1 完全一致。
  - C4 只有一处倒置：未融合目标搜出的 #1，S1 认为它比 ulysses|sp 快，实测却慢 1.0%。
- **正确性**：全部通过，相对误差在 bf16 参考自身的误差水平内（C4 约 1.68e-2，C6 约 4.1e-3）。
- **子组集合通信**：静态 SPMD 的计划用到了 2D 子组 reduce-scatter，这是这条路径第一次在 GPU 上运行。
- **批次间波动**：同一个 ulysses|sp，第一批测得 6.505，合并批次测得 6.577，相差约 1.1%。
- **实测 / 未融合 S1**：比值在 1.13–1.21 之间。

---

## 4. 验收对照表

| 里程碑 | 条款 | 结果 | 依据 |
|---|---|---|---|
| M0 | step3 脚本传 C2/C5 时报错 | ✓ 5 个脚本加 plans.py 都 exit 1 并输出规定信息 | `fullayer/m0_gate/1_gate/` |
| M0 | C4/C6 2×4 专家全集 fallback 0、GEMM 精确 | ✓（C6 中吸收路径的 32–72 个 batched einsum 按定义用 stream 定价，不算稠密 GEMM） | `m0_gate/2_probe/`、`m0b_baseline/4_gemm/` |
| M1 | (1) MacroOp 数 C4 ≤ 16、C6 ≤ 28 | **待定**：默认 G′ 为 15 / 24 ✓；逐个 G′ 的最大值为 19 / 29 ✗；整张图为 24 / 47 ✗（§6） | `m1/2_coarsen/` |
| M1 | (2) 专家 unpack 后 S1 误差 0，T4 通过 | ✓（融合流水线下为 163/163、103/103） | `m1/3_experts/`、`m0c/out/6_parity/` |
| M1 | (3) SpatialSpace < 2 min、fallback 0 | ✓ 46.4 s / 67.9 s | `m1/4_spatial/` |
| M1 | (4) zigzag 专家没有多余重排 CE | ✓ | `m1/5_zigzag/` |
| M2 | (1) 单次求解 < 30 s、扫描 < 3 min、RSS < 4 GiB | ✓（M2d 复核：`time_limit_per_solve=29.5`，四个配置的 Gurobi Runtime 和 wall 最大值分别为 29.586 / 4.908 / 29.572 / 6.088 s；扫描求解 125.9 / 19.2 / 132.3 / 24.8 s；Stage 1 峰值 RSS ≤ 2.91 GiB）。代价：C6 2×4 λ=1 未解完（gap 88%），骨架 16 → 14 个，最好骨架的 S1 不变，仍为 19.805；在这个时限下没有重跑 Stage 2。另：若把 SpatialSpace 定价也计入，C6 2×4 为 238.7 s | `m2d/summary_stage1.txt` |
| M2 | (2) 骨架多样 | ✓ | `m2c/summary.txt` |
| M2 | (3) 静态 SPMD 分解表 | ✓ | 同上 |
| M3 | (1) 不用热启动，追平或击败专家，并击败静态 SPMD | ✓ 四个配置都是 −3.0% 到 −9.9% | `m3_final/summary.txt` |
| M3 | (2) 分解、评估次数、轨迹、T4 | ✓ | 同上 |
| M3 | (3) 专家不进种子、不做事后兜底 | ✓（签名核对） | 同上 |
| M4 | execute.py 支持 C4/C6 和子组 NCCL | ✓（子组 reduce-scatter 已在 GPU 上运行） | `m4_prep/`、`m4_final/` |
| M4 | 同批实测搜索最优、静态 SPMD、1D/2D 专家 | ✓ | `m4_final/box/out/consolidated/` |

---

## 5. 偏差、问题与未验证项

**对用户规格的偏差**（均由主会话决定，并在相应 commit 中记录）：
- **M1**：
  - `macro_compute_price` 多了一个 `mesh` 参数；
  - 新增 `macro_program` / `NotRepresentable`；
  - `symmetric_dims` 只作用于 `skeletons` / `orders`；
  - zigzag 按每条因果轴分别开关；
  - SpatialSpace 不做支配剪枝，以保证专家能精确映射。
- **M2**：
  - edge 行保留 overlap 项；
  - 新增 `_pair_rows` 和 `_needed`；
  - `Method=3`；
  - 解池模式 0，而不是用户写的多样性 pool；
  - no-good 补充求解默认关闭；
  - 多样性来自每个 λ 的 incumbent 加跨 λ 去重。
- **M3**：
  - 新增 M5_Fence、M6_BlockReshard 和代价热点，都是通用的 IR C 动作；
  - 返回 (candidates, trace)；
  - 预算按每个计划的耗时预测；
  - T4 在 small 上抛出的 Illegal 记为不适用。
- **M4**：
  - 所有方案都按未融合执行（执行器的限制），因此 S1 中融合带来的节省在 GPU 上兑现不了；
  - 另跑了一次未融合目标的 Stage 2，作为对照。

**环境与测量**：
- **NVLS 关闭**：所有 M4 最终批次都在 `NCCL_NVLS_ENABLE=0` 下运行（fabric-manager 重启导致），而 NCCL 表是在 NVLS 开启时测的。批次内的对比是公平的，但用到 NCCL 的计划，其实测 / S1 的绝对比值受影响。
- **C4 的硬件优势**：中位数领先 4.6%，但 p10–p90 区间有重叠，且批次间波动约 1%。
- **执行器的限制**：只能执行未融合计划。

**已知的模型或空间局限**：
- `symmetric_dims` 不是严格无损（§2.4）。
- 坐标下降只保证单权重移动意义下的局部最优。
- Stage 1 MILP 对 S1 的排序不准（松弛偏低），依靠 Stage 2 修正。
- M3 的四次最终运行都是按预算停止，没有收敛。
- `milp.grouped` 会给未融合的多 op MacroOp 留下 `group:<macro>` 的 kernel 名；这在专家上从未发生，在搜索出的非专家程序上没有验证（M0c 的提示）。

**测试**：
- **test_cost 的 8 个失败**：
  - 其中 7 个在 7048280 之前就已存在；
  - 第 8 个 `test_spmd_blocks_equal_ir0[C5-tpsp[absorb]]` 由 668f792（fa3_qv 表行）引起：按 D3，S1 取 fa3_qv；按 D4，IR-0 的 `op_time` 仍走 math path。
  - 改测试需要用户批准，提议已在对话中给出，尚未答复。
- **`m1_mixed.py:29`**：遇到组合名 BASE 时可能抛 StopIteration（M0c 发现，未修）。

**口径更正**（本报告已采用更正后的数字）：
- fa3_qv / naive 的比值范围是 2.14–3.12。上一份报告附录 B 已记录这一点。

**未验证（UNVERIFIED）**：
- 4×2 mesh 上的搜索没有跑。
- 2D 专家里只有 C4 的 usp|sp 和 C6 的 mercury 在 H100 上实测过，其余 2D 专家只有 S1 值。
- 子组 all-reduce 和子组 all-to-all 没有在 GPU 上运行过。
- 各项新增算子单独的贡献没有做消融。
- full 尺寸上的确定性没有复验。

---

## 6. 待决定事项

1. **M1 第 1 条的计数口径**（用户表示要先澄清）：
   - 默认 G′：15 / 24，满足阈值；
   - 逐个 G′ 的最大值：19 / 29，要满足需要新增一条 sibling 合并规则，规格中没有，会降低表达能力，并需要重跑 M1–M4；
   - 整张图：24 / 47，只有删掉 G′ 备选才能满足，而这违反"不悄悄削减搜索空间"。
   - 逐个 G′ 的分布（`fullayer/m2d/3_gprime_regions/`）：
     - C4 共 105 个 G′，其中 94 个超过 16：MacroOp 数 15 / 16 / 17 / 18 / 19 对应的 G′ 个数为 1 / 10 / 31 / 42 / 21。
     - C6 共 9,135 个 G′，其中 21 个超过 28，都是 29 个 MacroOp。
     - 超出的部分都来自合并投影路径：merged einsum 加 1；weight concat 在运行时计算时再加 1；restrict 切片是一对一替换，不增加。
2. **M2 复核之后**：29.5 s 时限下，Stage 1 在 C6 2×4 上少了 2 个骨架，最好骨架不变。最终的 M3 和 M4 是用 30 s 时限的 Stage 1 跑的，要不要用 29.5 s 重跑，等用户决定。
3. **test_cost 的测试改动**：对有多个可用实现的 op，断言 S1 等于 IR-0 在 S1 所选实现下的定价。
4. **后续方向**：
   - 4×2 mesh；
   - 整层训练图；
   - 融合 kernel 在执行器中的实现，使 S1 的融合节省能在硬件上兑现；
   - H100 box（3.138.184.144）目前空闲，结果都已拉回本地。

---

## 附录 A：本期 commit

| commit | 内容 |
|---|---|
| 0df4ec5 | M0：C2/C5 门禁；在 H100 上补齐 C4/C6 的 GEMM 表；全层专家 writer |
| 385dc5b | M0b：用坐标下降得到 1/N 专家基线（`weights.weight_coord_descent`） |
| 9dd1e48 | M4 准备：execute.py 支持 2D 子组 NCCL；5 个专家计划实测 |
| 3c217fd | M3 准备：S1Pool 与 blame 热点；吞吐测量 |
| b7dd03f | M1：coarsen.py、对称维、spatial.py |
| afaf7f7 | M0c：专家变体修复、基线重跑、融合一致性 |
| af9ac2c | M3 核心：`search_stage2`；Stage 2 测试 |
| 35e9846 | 驱动 run_twostage.py 与 M4 批次脚本 |
| 76cfc9e | M2：spatial_milp.py（验收 1 未通过） |
| b320aa7 | M3 早期运行：C6 8 胜出，C4 落后 8–10% |
| 75df48a | M2b：解池加 MIP start；C6 2×4 仍未解出 |
| 107fd0a | M3b：M5 / M6 / 代价热点；三个配置都胜出 |
| f0ca5d0 | M2c：无损化简；C6 2×4 Stage 1 进入限内 |
| 0f413b9 | M3 最终：四个配置端到端都胜过专家 |
| 360c322 | M4 最终：H100 实测，搜索 #1 最快 |

## 附录 B：结果目录（`proto/ir_study/ir_c/results/search/fullayer/`）

| 目录 | 内容 |
|---|---|
| `m0_gate/`、`m0_gemm/` | 门禁检查、GEMM 枚举与补表（`box/`）、全层专家探针 |
| `m0b_baseline/`、`m0c/` | 1/N 专家基线、变体修复、融合一致性 |
| `m1/` | 计数、对称去重、粗化、专家映射、SpatialSpace、zigzag、测试 |
| `m2/`、`m2b/`、`m2c/`、`m2d/` | Stage 1 各版本，`m2d` 为严格时限复核和逐个 G′ 的 MacroOp 分布 |
| `m3_prep/`、`m3/dev/`、`m3/driver_dev/`、`m3/early/`、`m3b/`、`m3_final/` | Stage 2 的开发、早期运行、改进与最终运行 |
| `m4_prep/`、`m4_final/` | H100 子组 NCCL 准备与最终批次 |
| `../twostage/` | 驱动 `run_twostage.py`、`m4_final.sh`、`m4_summary.py` |
