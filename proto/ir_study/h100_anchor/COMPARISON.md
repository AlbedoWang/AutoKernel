# AutoKernel、Meta AutoParallel 与原生专家系统的五项对照实验

版本日期为 2026-12-22。本文是实验计划。当前已合入 fusion boundary 修复并完成 8B 首尾子图的 CPU 检查。五项同批 GPU 结果均待测。

## 1. 主问题与表格边界

每项只回答两个问题。在相同输入、精度、后端、常驻分片政策和同一组 8 张 H100 上，AutoKernel（AK）从零搜索的第一名相对 Meta AutoParallel（AP）和最快合规原生专家配置各快多少？8B 另有发布门槛，检查合入版能否保住历史拆分版的完整训练步性能和数值质量。旧 AK 只参与这个门槛。

主表按行给出结果，禁止把层时间和完整训练步放在一起求几何平均。先完成下表，不开展机制消融、微基准或按 GPU 结果重新选型。

| 工作负载 | 固定输入与范围 | 主指标 | 原生专家候选 | AK 入口状态 |
|---|---|---|---|---|
| Llama 3 8B 训练 | B1，S16384，全部 32 层 | 一次完整更新的 ms/step | TorchTitan 8B 官方 recipe，合规的同步 TP8 与 AsyncTP8 | 全图入口在 8B 归档，需联通当前搜索和执行代码 |
| Llama 3 70B 训练 | B1，S16384，前四个 decoder block | 四层 F+B、中央两层平均 F+B，分别判定 | TorchTitan 70B TP8、AsyncTP8，合规的 CP/FSDP 配置 | C8 正式入口，另需审核原生专家调用 |
| Llama 3 70B LoRA | 同一 70B 前四层，7 个投影，r=8，α=16 | 四层 F+B，另报中央两层 | TorchTitan 70B 官方 LoRA transform | 归档有 LoRA 图和验证接口，需替换旧的简化搜索流程 |
| DeepSeek-V3 MLA Decode | 第 0 个 dense 层，B8，每条 8191 个旧 token 加 1 个新 token | 完整层一次 8 请求 decode 的 ms | Megatron Core 动态推理，TP8 | C7 正式入口 |
| DeepSeek-V3 MLA Chunked Prefill | 同一 dense 层，B1，已有 65536 个 token，新增 512 个 | 完整层处理这个 chunk 的 ms | Megatron Core 原生 chunked prefill，TP8 | 归档的带前缀 C7 路径，需接入当前入口 |

LoRA 和 chunk 的规格沿用既有对照。LoRA 本轮覆盖四层和 adapter 梯度，不能外推到 80 层微调吞吐。512 是预注册主项。若另做 2048 或 8192，要独立冻结、独立成行，不能挑表现最好的长度。MLA 时间包括 cache 更新和 FFN，不含首个 64K 前缀构造、排队、采样或网络服务。

## 2. 哪些对照能上主表

### 2.1 原生专家的准入规则

1. 先锁定上游仓库、commit、未改动的安装源码、官方 recipe 或公开 API 示例、完整命令与展开后的配置。保存官方默认值和本次差异。只通过公开配置指定问题尺寸、数据、并行度、精度、重算和计量边界。把原生默认项与官方文档推荐的可选项分别标明。某个 flag 存在本身不能证明它是推荐配置。
2. 专家系统负责创建整个模型、应用并行化、选择实现、调用前反向或推理引擎。允许加载相同 checkpoint、验证逻辑权重、提供同一批输入、加非侵入计时标记和读取结果。禁止自建 attention、loss、优化器、通信排程、子类覆盖 forward、修改库源码、手工拼模型或改写引擎的 KV 页表。禁止关掉专家原有的合法优化来制造可比结果。
3. 四层和 MLA 的边界优先从官方配置构建的完整模型执行中截取。可以用上游文档支持的模型级接口指定层数和输入输出边界。不能用自写循环调用四个 block 或单独拼一个 attention 来充当专家系统。若只能从完整调用截取，先在非计时执行导出精确边界，再用相同输入在三方重放。确认边界采集前后原生计算路径和 kernel 序列不变。计时包含该段全部前置取数和末端写回。
4. 每项先登记合规的候选集合，再跑所有通过准入的默认或推荐配置。两批都列出所有配置，主表按每批同指标最快的合规专家作保守对照，注明配置名以及两批是否换人。不得根据 AK 结果删掉快的专家，或把不同配置的分段最小值拼成一次执行。
5. 无法做到同一后端、权重分片、输入、状态或计量边界时写明原因。可附原生系统独立结果，不报告不匹配的性能比。某一组缺席不阻塞另一组有效配对。未完成三方对齐的行单列，不能算作三方获胜。

### 2.2 TorchTitan 训练

从 [TorchTitan 官方启动说明](https://github.com/pytorch/torchtitan)、[Llama 3 recipes](https://github.com/pytorch/torchtitan/blob/main/torchtitan_recipes/models/llama3.py) 和 [配置指南](https://github.com/pytorch/torchtitan/blob/main/torchtitan/config/README.md) 锁定对应版本。下面是官方 8B 启动方式的定位示例，直接使用原默认参数不能算作已对齐的 B1/S16K 实验。

```sh
MODULE=torchtitan_recipes.models.llama3 CONFIG=llama3_8b ./run_train.sh
```

- **8B** 由官方 Trainer 执行真实训练步。检查 `Trainer.train_step` 经过原生 forward/backward、loss、梯度归约、优化器和步数推进。保留原生 loss 切块、局部编译、通信和 optimizer 实现。逐项确认默认模型变体、RoPE、重算、全局 token 数、优化器及调度器可经公开配置对齐。B1 不能被 DP8 偷换成 B8。若 DP 方案做不到，记录原因，继续测试符合 B1 的官方 TP8 和 AsyncTP8。旧 8B 实验给三方共用 AK Adam，仅可用来做 AK 自身回归。
- **70B** 以 `llama3_70b` 和其原生并行配置构建前四层。先验证 TP8 同步和文档中的 AsyncTP8，再核对 CP2×TP4 与 CP8 在同一节点按 CP 组分片权重的官方路径。检查 CP 与 FSDP 是否共享设备维，不能额外乘一次卡数。保留原生前后向预取。只接受官方 recipe 或文档推荐的预取选项。若官方模型无法在指定边界接收外部 X0、dY，使用原生四层执行捕获的共同 X0、dY，经同一份输入导出供三方使用。禁止对单臂替换梯度或计入额外的词表计算。
- **LoRA** 在完整的 70B 配置上应用官方 `LoRATransform`，列出每层的目标路径、shape、requires_grad 和初始化。优先核验同步 TP8 及原生 CP/FSDP。上游[模型配置变换说明](https://github.com/pytorch/torchtitan/blob/main/torchtitan/config/transform/README.md)明确说明同步 TP 可与 LoRA 组合，AsyncTP 与 LoRA 冲突。若同步 TP 复制了一侧 adapter，先按下文逐矩阵政策判定，再检查原生 FSDP 路径。旧 HF decoder 加 TorchTitan Ulysses 和手工 `fully_shard` 的组合排除。
- **版本审计** 对照归档的 `multiline-h100-20261221/deps/torchtitan/trainer.py` 第 342–421 行、`training_engine.py` 第 968–980 行及 `config/transform/README.md` 第 82–86 行。在实际固定版本重新记录对应调用点。当前 AK 的 [training.py](training.py#L152-L162) 调用 `titan._training_stack(...)`，第 237 行只启动 `async8`。现有输出不自动满足本次完整原生入口要求。

### 2.3 Megatron Core 推理

按 [NVIDIA 推理指南](https://docs.nvidia.com/megatron/mcore-inference-user-guide) 和 [Megatron-LM 官方推理入口](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/inference/README.md) 选择固定版本实际提供的动态推理引擎，优先官方离线调用。以现有版本 `4d0b5b50bcb0eb9e07cf677fbadd605a750faade` 为核验起点。若文档与版本不一致，以锁定源码及同期官方示例为准。

1. 让引擎负责模型、TP8、Transformer Engine、请求调度、KV 页分配与 cache 更新。核对 `cache_mla_latents=True`、页长 64 和官方融合 down projection 选项是否在该版本支持并符合推荐配置。把 Q-A 和 KV-A 从融合存储中分别还原检查。只核对总字节不能排除其中一张复制。
2. 对 Decode，原生请求先建立 8191 位置的有效前缀，再执行一个全为 decode 的批次。对 Chunk，调度日志必须显示同一请求在 65536 历史 token 后一次处理 512 个新 token，没有混入 decode 请求。保存有效和 padding token 数、位置、cache 长度、layer 输入、两份逻辑 cache 以及更新后的输出。padding 的实际工作计入时间。不能直接给 context 填写一个看似合法的位置。
3. 在不带计时的原生执行中取得共同输入。若切片无法装入历史随机缓存，则以这份原生状态为唯一数据源，重新导出给 AK 和 AP 并重新算 FP32 参考。每次样本从相同逻辑状态开始，不能连续向缓存追加后再除以次数。任何当前层需要的重排、临时展开、跨卡搬运、写回都必须在窗口中。
4. 记录实际 decode 是否走 absorb + FlashMLA、prefill 是否走 paged FlashAttention，以及 AK/AP 的自动选择和实际加载的 kernel。禁止把旧 `DenseFA3` 子类、手工 `build_module(spec)` 后设置 `DynamicInferenceContext` 的旧脚本当作正式专家。FlashMLA、FA3、cuDNN 分组报告。若原生推荐路径没有共同后端，保留原生结果并标出差异，禁止靠替换专家 component 生成同后端数字。vLLM/SGLang 只有在官方路径也满足低秩矩阵分片和相同边界时才可列入。

### 2.4 Meta AutoParallel

用 [Meta AutoParallel 的完整 API 流程](https://github.com/meta-pytorch/autoparallel/blob/main/docs/api_walkthrough.md)。先核对旧版本 `2bac0ef59652abf5204f3b72502398bff7ffcb54` 与当前环境的兼容性。在预检时固定能在公共环境运行的原版。保存 trace、约束、求解结果和实际编译图。

- 给同一逻辑模型及输入使用 `AutoParallel(...)`，经 `optimize_placement` 和 `apply_placement`，走其官方编译后端。训练启用原生重复子图识别，训练时不做 activation checkpointing。推理只运行前向。不得把训练联合图或额外的反向工作塞给推理。每次求解上限 120 秒，报告找到可行解的状态、bound 和 gap。
- 8B 给完整 32 层和 loss，保留真实更新。70B 与 LoRA 提交完整四层，优先直接求解原生重复层。只解一层后手工复制四份的旧脚本单列。MLA 必须包含 X1、latent cache 和 RoPE cache 三个输出，包括新增位置。使用官方支持且与其他臂同等级的融合 attention，审计头维、GQA 广播和 V 宽度。
- 只给共同边界、参数预算和精度等约束。允许时按逻辑张量约束分片。若接口只有参数总预算，使用 `(矩阵字节/8 + 可复制向量字节) / 总字节` 并在求解后逐矩阵检查。禁止强制内部采用 AK 或专家计划。先冻结 AP 自己的解，再检查实际分片。超时无解、OOM、编译失败、分片不符、精度不符分别登记。
- 旧 MLA 路径的 `metadata.patch`、`ap-meta.patch` 和 `ap-document.patch` 属于兼容性实验。优先找到上游已支持的版本。保留原版报错和修补差异，带本地补丁的 AP 只放附录。避免把错误的 V 宽度或复制所有 attention 头的异常调用当正常 AP。

## 3. 冻结五项工作的共同输入

先生成一次逻辑数据，逐臂还原全量并比对，再保存数据来源、定位信息、dtype、shape、内容摘要和分片。随机种子相同不足以证明输入相同。取数和校验在计时外执行。正式运行前保存各臂展开后的配置差异表，每一处差异都标注是否属于允许变化的分布式策略。

| 控制项 | 执行规则 |
|---|---|
| 硬件 | 同一节点 8×H100 80GB，独占同一组 GPU UUID，固定 rank 映射、NVLink 拓扑、功耗和时钟政策。记录驱动、温度、频率和占用。单机比较不外推 RDMA |
| 软件 | 一组配对共用同一 Python、PyTorch、CUDA、NCCL、cuDNN、FA3、TE、Triton 等环境与环境变量。优先核验已有 Torch 2.15.0+cu132 环境。某臂必须换 Torch 时，整组重新固定环境并重跑 |
| 计算 | BF16，训练 FA3，同一因果掩码、位置、RoPE、GQA、dropout 0、无量化、无重算，统一归约精度、TF32 和随机性政策。MLA 额外核查 scale、位置偏移、后端和 cache dtype |
| 权重 | 所有大矩阵每卡常驻恰好 1/8，包括 embedding、输出头、冻结底座和 Q/KV 低秩投影。LoRA 沿用历史四层实验，A/B 每张矩阵也各自常驻 1/8。小向量可复制，须核验内容一致。临时聚齐的成本在窗口内。检查初始化后、稳态和更新后的驻留，识别持久的全量副本 |
| 梯度 | 每个要更新的张量、其梯度及优化器状态按同一布局归位。dX 与输入布局对应。四层训练对外 X 和 dX 按序列八分，内部布局自由。8B tokens、labels 和 loss 统一复制。两种 MLA 的逻辑输入和三输出完整可用 |
| 计量 | 计时外只做输入准备、一次性编译、静态捕获和不依赖当前输入的初始化。所有逐步重复的准备、通信、重排、同步、清零与必要的输出恢复计入各自工作边界。断言前一次运行的异步工作已排空 |

**8B 整步。** 使用 `ak-8b-full-20261217/gpu/data.py` 的 seed 0、相邻两个 C4 next-token 窗口、同一 tokenizer 和 labels。hidden 4096，FFN 14336，Q/KV 头 32/8，head dim 128，词表 128256，输入输出不绑权，RMSNorm ε=1e−5，RoPE θ=500000。对齐 embedding、32 层、末端 norm、LM head、按有效 token 取平均的 FP32 交叉熵、完整反向及 291 份参数更新。Adam 用 FP32 master、m、v，lr=0.001，β=(0.9,0.95)，ε=1e−8，weight decay=0，恒定学习率，无裁剪，单次梯度累积。专家通过官方配置实现等价更新，核对两步实际 master、矩、步数和 BF16 写回。不能只凭 AdamW 的名字或 wd=0 判断状态等价。

**70B 四层。** hidden 8192，FFN 28672，Q/KV 头 64/8，head dim 128。四层不同权重、真实跨层激活与反向梯度。沿用 C8 的公共 RoPE、X0 和末端 dY，若须改用原生捕获边界，三方共同改用一次导出并记录原因。末端 dY 在第 4 层输出就绪前不得发起传输。包含前后向权重预取、重分片、dX0 和 36 个可训练张量的 dW，排除 embedding、LM head、loss 与 Adam。

**70B LoRA。** 与上一项同宽度、长度和四层边界。冻结全部底座和 norm，在 Q、K、V、O、gate、up、down 各自使用独立的 A/B，缩放 α/r=2，无 adapter dropout。沿用官方 A 初始化与零 B，分离输入、底座和 adapter 随机源。首步应有 28 份零 dA 和 28 份可检查的 dB。绝对零值单独核验，不能对零参考做相对除法。核对四层 dX、56 个 adapter 梯度和冻结权重无更新。禁止因初值为零而省略训练图中的梯度路径。本行只代表该初始状态。

**两项 MLA。** hidden 7168，dense FFN 18432，128 头，Q/KV 低秩 1536/512，QK 内容 128、RoPE 64、V 128，使用项目相同的普通 RoPE θ=10000。逐项核对未缩放位置、因果对齐、实际 attention scale。Decode 写入位置 8191，共 8192 个有效位置。Chunk 写入 [65536,66048)，第 j 个新 query 只能看前缀和截至自身的新增位置。主时间从该层输入就绪至 residual 输出与两份 cache 更新完成。按真实逻辑元素比较，不要求物理 cache 格式相同。

## 4. AK 从零搜索与 8B 性能保护

### 4.1 合入内容

`prototype/ir-c-nccl-overlap` 已从 `828b3b6` 快进至 `b1546a89b6800a820b84ad76eb033bba6cffc373`。此前工作区的七个未提交计价和执行文件仍独立保存，运行版本应明确含哪些 diff，不能只写一个 commit。

[coarsen.py 第 107–124 行](../ir_c/coarsen.py#L107-L124) 的关键逻辑为以下摘录。

```python
yield cg
# ...
remaining.difference_update(g.op_by_name(name).contract_axes)
# ...
if parts:
    yield _coarsen(cg.case, parts)
```

当不同轴上的连续归约耗尽最后一条可切分轴时，保留原分组，额外尝试在耗尽前切开。各处符合条件的切口合在一个替代分组内。规则不读取模型名、词表名、层号或历史表现。[训练入口](../ir_c/_refine.py#L192-L198) 让每种分组独立产生 shortlist，再调用一次 `_schedule(list(owners), layers, boundary)`。[推理入口](e2e.py#L85-L96) 跨分组按 S1 取胜并先检查后冻结。没有切口时沿用原流程。

8B 的收益位置在 decoder 外的输出投影和交叉熵区域。完整图还须使用 `ak-8b-split-20261218/ends.py` 第 58–82 行已有的 `for cg in _reduction_partitions(coarsen(part))` 路径，让首尾子图也能公平比较两种分组。该入口对各分组按原静态求解目标选首尾，decoder 则运行正式联合搜索。不能把原生 `--case C8` 当成 8B 整步。

### 4.2 完整流程

1. 在 pro6000 用全新输出目录，从真实模型、输入规格、硬件描述、通用库测点和声明约束建图。固定单节点一维 8 卡 mesh，与 AP 使用相同设备集合。禁止复用旧 plan、候选、排名、求解器状态或 GPU 表现。记录代码版本、工作树 diff、输入、机器表、求解日志与建图至冻结时长。
2. 训练抽取实际前反向图。8B 还要追踪 loss 和更新，自动识别 32 层重复结构、首尾与状态绑定。LoRA 保留 frozen 和 trainable 的差异。推理直接抽取 forward 与 cache 输出。五项都开启 e-graph、spatial 和 temporal，保留原图及不分块候选。记录生成、实际打分、入选三类计数，不要求某个特定优化入选。
3. 使用当前通用价格和合法的融合 attention。联合队列 MILP 最多 120 秒。记录候选数、求解器状态、gap、排程前后复评与冻结摘要。只允许本轮中间结果在阶段间传递。检查 lower、依赖、通信次序、无悬空等待、所有输出和写回。首选冻结后不以 GPU 结果改选。
4. 8B 将本轮 decoder 模板映射至 32 个不同参数集，接入本轮首尾计划，复核每条边的 dtype、shape、布局和 Adam 状态，再冻结全图。校验端点、层间转换、词表和最后一步梯度。若旧外部脚本仍使用快速候选器或缺少 e-graph/temporal 证据，先补齐接入再跑正式表。
5. 所有系统用相同物理设备执行。验证和计时读取同一个冻结产物，记录实际 kernel、分片和每步输出。仅在新首选冻结后，才允许隔离加载历史 8B 版本作回归对照。

### 4.3 已完成与尚待证明

本次在 pro6000 的 `archive/runs/compare-five-b1546a8-20261222/` 复跑了既有 `check8.sh`。`check8/full-graph.log` 和 `check8/ends.log` 第 40–60 行显示 32 个匹配、288 个层内更新权重、43 个首尾 op。原分组与拆分组分别通过 800 和 814 个任务的 CPU 回放，自动选中拆分组。冻结后 `cmp` 确认 `ends.json` 和历史拆分版逐字节相同。详见该目录 `REPORT.md` 和 `exterior-compare.log`。

历史拆分版的 `ak-8b-split-20261218/REPORT.md` 第 15–37、70–86 行同时记录了整步优势、反向变慢和首步末端 norm 梯度超限。新检查仅覆盖首尾。decoder、分布式数值和整步耗时都尚未验证。

**8B 发布门槛。** 使用同一批机器和同一份数据，独立重放历史拆分版与新版本。两批分别计算 `中位数(新 AK) / 中位数(旧拆分 AK) − 1`。目标是整步不慢，沿用 1% 非退化容差。整步、含 loss 前向、反向、Adam 分列，逐项检查两批上界，不能把不同方案的最优分段相加。95% 配对区间上界超过 1% 时该项未证明非退化，区间下界超过 1% 时记为明确回退。另对原分组已经暴露的反向风险保留标记，不将历史拆分版视为数值合格的金标准。旧版本若不能通过同样的校验，仅可做性能诊断，不能宣告保住最优。失败先核对布局与执行，不回填历史解。

## 5. 数值检查先于正式计时

| 阶段 | 具体检查 | 失败处置 |
|---|---|---|
| 输入和状态 | 逐张量还原权重、tokens、labels、X0、上游梯度、RoPE、cache、状态和逻辑位置。核对 shape、dtype、内容和分片，禁用无关随机项 | 任意不一致先停止该配对，重做共同导出 |
| 执行一致性 | eager 与计时路径从同一状态运行，核对所有 rank、输出、同步错误、梯度布局和状态变化。计时后再验一次 | 若捕获改变分支、丢失更新、梯度累积或 cache 不一致，整批作废 |
| 局部 FP32 | 各臂每层使用实际输入和实际上游梯度，对照独立 FP32 的 X1、dX0、全部 dW，逐张量相对 L2 ≤0.025。另在相同边界逐层交叉检查 | 保留逐项误差和失败退出，定位首个分歧。不能仅用总体平均掩盖单个失败 |
| 连续轨迹 | 连续 FP32、原生 BF16 和真实执行分列。8B 检查真实相邻两步的 loss、梯度、master 和 m/v，再从完全相同状态复核第二步 | 分开上游累积、归约顺序与执行错误。若原生 TT 也越界，报告双方原始误差与归因，未解释的超限不得记为通过 |
| 端点与缓存 | 8B 单验 embedding、末端 norm、输出投影、loss 及其梯度。LoRA 核对零 dA 和全部 dB。MLA 的 X1、两份整 cache 及新增区分别对 FP32 ≤0.025，旧前缀逐元素不变 | 新增区失败即失败，禁止让 64K 旧前缀稀释误差。梯度为零时直接核验绝对值 |

校验阶段允许额外读取张量和还原逻辑顺序。计时阶段只保留执行本身需要的转换。未经解释的越界保留诊断数据和原始状态，不进入正式加速比。一项未通过不影响其他独立工作的运行。

## 6. 计量、统计与性能归因

- **公平时间窗**。8B 从已在设备上的同一批 token 进入训练步开始，到优化器写回和步数推进完成。数据加载、初始化、搜索、编译和一次性捕获另记。保留真实 Trainer 调度。四层按首个必要的取数开始、最后一份 dX/dW 就绪结束。中央层用已有 output-ready 标记，第 2、3 层前后向增量之和除以 2，dX 和 dW 必须都就绪。不能因把通信推出中央窗口而忽略总时间。
- **计时工具**。公共主口径用 CUDA Events，起止覆盖必要的所有流，每个样本取 8 卡最大值。另记录同步墙钟界定主机调度开销。分段取整段最慢卡的同一样本，分段中位数不做加总。先确认三方能以同一测量方式执行默认或推荐路径。若原生系统不支持相同的整段 CUDA Graph 重放，三方统一计真实调用的同步墙钟，另列 GPU 时间。不得将某一方裸 graph replay 和另一方 Trainer 或引擎整轮作比。若原生系统无法提供完全相同的层窗口则不做比值。
- **两批顺序**。每批重新启动进程并恢复相同初始状态。A 批按 AK、AP、登记顺序的原生专家运行，B 批完全反序。8B 旧拆分版只用于同批回归，放在新 AK 相邻位置，随批次反转。每批保存原始顺序、rank 全量样本、GPU UUID、频率、温度及异常。禁止与其它 GPU 作业交叠。发生干扰整组重跑，保留失败记录，不删慢样本。
- **样本数**。8B 沿用每批每臂 3 对预热、9 对正式，两步一对。第 1 步更新后第 2 步消费新权重，只在对间复位。70B 和 LoRA 用 3 次预热、12 组，每组 8 次执行，记录每组均值。MLA 用 3 次预热、7 组，每组 20 次相同逻辑工作，状态复位不混入层耗时。不能复用同一状态时，以逐次独立有效样本组成同样大小的组。单独采集中央层与组件，禁用计时窗内的诊断 hook。
- **统计**。每批独立报告中位数、样本标准差、样本数量、绝对差、`100 × (1 − median(AK)/median(对照))` 和 `median(对照)/median(AK)`。配对单位为相同输入的两步对或同序号试验组。以对或组为整体做 10,000 次配对 bootstrap，重算中位数比值并取 95% 区间。与多项专家比较时每次重采样都重取合规专家最小中位数。两批都同向且降幅区间下界大于零才称稳定领先。两批分开列，不能给最快的一批单独下结论。若精度不足给出不确定，不追跑到显著为止。
- **归因**。只在完整对照结束后另采 Nsight Systems，核对真实 kernel 和等待。8B 按 embedding、decoder F/B、head 与 loss、Adam 分解。70B/LoRA 加入权重预取、激活交换、梯度归位和暴露等待。MLA 按低秩投影、attention、cache、O、FFN、重排和通信分解。区分 kernel 活动总量、重叠区间与关键路径，不能把重叠时长简单相加，也不能由 E2E 差值直接归因给 e-graph、Temporal 或 fusion。

## 7. 执行次序与交付

| 顺序 | 操作 | 退出条件 |
|---|---|---|
| 0 | 在 pro6000 固定 AK 和两类基线的版本、环境、命令、未提交差异及公开调用依据。预审五行的共同后端与实际模型配置 | 逐行列出可比、待核验和不适用的配置。核对每个专家均有原生入口 |
| 1 | 优先完成 8B 全图接入，独立跑正式 decoder 与首尾搜索、冻结、全图映射和数值验证 | 核实 32 层、291 份更新和两步轨迹。首尾 CPU 通过不足以进入性能结论 |
| 2 | 同时在 CPU 侧从零准备 C8、LoRA、C7 与 chunk 的 AK 和 AP 图。若 AP 依赖 GPU，留到同一节点在正式计时前求解 | 每行保存输入、约束、首选和求解状态，严禁用 GPU 结果挑候选 |
| 3 | 在同一空闲节点先做真实 8B 整步回归及三方对照，再依次执行 70B、LoRA、Decode、Chunk。每行先做原生路径预检与数值验证 | 每行完成正反序两批，或明确记录哪一项等价条件不成立 |
| 4 | 单独采集各行正式臂的时间线，复核工作量和排程，再生成汇总 | 报告可追溯到原始样本、配置、失败记录、版本差异和实际命令 |

### 现有命令与接入差距

以下命令仅覆盖已有的两个 AK 入口。CPU 侧使用 Linux 搜索环境和新的空输出目录。仅做搜索时不需要 GPU。

```sh
export PYTHONHASHSEED=0 AK_MACHINE=h100x8
python -m proto.ir_study.h100_anchor.e2e "$OUT/c8" --case C8 --mesh 8 --search-only
python -m proto.ir_study.h100_anchor.e2e "$OUT/c7" --case C7 --mesh 8 --search-only
```

按 [TRAINING.md 的输入准备与冻结计划执行方法](TRAINING.md) 准备同一批输入。以下为现有冻结计划的 AK 校验调用示例。直接运行 C8 会一并启动内置 AsyncTP8 对照，正式专家资格须另行核验。C7 原出口仅覆盖普通 decode。使用新路径保存结果，避免覆盖已经完成的批次。

```sh
torchrun --standalone --nproc-per-node=8 -m proto.ir_study.h100_anchor.execute \
  "$OUT/c8/results.jsonl" "$OUT/c8/winner.json" --rotary "$ROTARY" --trials 12 --replays 8
torchrun --standalone --nproc-per-node=8 -m proto.ir_study.h100_anchor.execute \
  "$OUT/c7/results.jsonl" "$OUT/c7/winner.json" --rotary "$DECODE_EXPORT" --trials 7 --replays 20
```

截至当前，[e2e.py 第 100–123 行](e2e.py#L100-L123) 的 `choices=("C4", "C6", "C7", "C8")` 没有 8B 全步、70B LoRA 或长前缀 chunk 的独立选项。正式运行前复用下面的现有工程入口，把数据准备、模型配置、全图绑定、执行与验证接入当前代码。禁止把 C4 当成训练、把 C6 无 cache prefill 当成 chunk、把 C8 普通全参训练当成 LoRA。也不能整包回放旧补丁覆盖新搜索器。

### 工程与证据索引

下表相对 pro6000 的 `$HOME/YK-Group/Projects/AutoKernel/archive/runs/`。旧目录可提供代码、形状和输入定义。历史计划只在当轮冻结后作独立回归参照。

| 目录 | 需要复用或审查的内容 |
|---|---|
| `compare-five-b1546a8-20261222/` | 本次融合修复的 CPU 证据、合入 diff、工作树补丁和检查命令 |
| `ak-8b-full-20261217/` 与 `ak-8b-split-20261218/` | `full_graph.py`、`binding.py`、`ends.py`、`compose.py`、`gpu/data.py`、`gpu/meta.py`、两步校验、`METHOD.md` 与两批 `gpu/{A,B}/events.csv` |
| `multiline-h100-20261221/` | `lora70/` 的实际图、`numeric/independent.py`、`numeric/REPORT.md`、`REPRODUCE.md`。`fast-train.py` 和手工 CP 对照不能直接用于主表 |
| `lora70-analysis-20261221/` 与 `lora-layout-20261221/` | 旧对照的构建方法、梯度风险和分片核验方法 |
| `ak-mla-mcore-tp8-20261216/` 与 `ak-mla-compare-20261216/` | C7 数据映射和三输出检查。隔离旧版自定义 attention 与 AP 元数据补丁 |
| `template-joint-828b3b6-20261222/` 与 `cost-fix-828b3b6-20261222/mla-512-e2e/` | 512 chunk 输入定义、`state.py` 与完整缓存检查。旧 `mcore.py` 第 83–110 行直接构造层和上下文，仅用于审核差异 |

每项新运行在 pro6000 独立目录保存完整报告。包含精确 commit 与相对主分支差异、所有未提交变更、软件与设备清单、命令、展开配置和准入判定、输入来源、冻结文件及耗时、全部数值检查、原始逐 rank 时延、异常和时间线。计算节点只上传必要代码与输入，必要数据直接归档至 pro6000。

每个工作负载的汇总按以下格式填两行。70B 的中央层和全栈分别填。另附 8B 回归表、配置信息和分段原始数据。空项必须写清缺失原因。

| 工作负载及窗口 | 批次与顺序 | AK ms | AP ms | 专家名称及 ms | 对 AP 降幅和区间 | 对专家降幅和区间 | 数值与分片门槛 | 原始样本 |
|---|---|---:|---:|---|---|---|---|---|
| 待测 | A 正序 | — | — | — | — | — | 待验 | — |
| 待测 | B 反序 | — | — | — | — | — | 待验 | — |
