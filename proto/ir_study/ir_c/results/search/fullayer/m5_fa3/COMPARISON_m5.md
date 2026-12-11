# M5 对比：我们的搜索计划（execute.py）与 TorchTitan / DeepSpeed-Ulysses，C4 / C6 整层 32K prefill

本文整理 M5 这一批对比的设置、两边的配置和完整结果。所有数字都出自已提交的原始记录，出处写在每处，路径相对 `proto/ir_study/ir_c/results/search/fullayer/`。代码版本 6bb7fc2（FA3 表已入库），结果提交为 1a390f6（M5）和 7cfcf4a（原因分析）。

**一句话结论**
- **C6（DeepSeek-V3 第 0 层）**：我们的新 #1 实测 17.087 ms，在所有原生基线里最快；比最快的原生 TorchTitan AsyncTP（FA3，19.208 ms）快 11.0%。
- **C4（Llama-3-8B）**：新 #1 实测 5.155 ms。它快于所有 1/N 口径的原生基线，比 DeepSpeed-Ulysses Replicated（每卡常驻全部权重，5.026 ms）慢 2.6%。
- **原因**：优势来自计划（逐算子的切分方式）和库的选择，不来自执行器本身。执行器在严格同策略下仍比原生慢 4%–10.5%（第 5.3 节）。

---

## 1. 共同设置（所有 arm 相同）

| 项 | 设置 | 出处 |
|---|---|---|
| 硬件 | 同一台 8×H100 80GB HBM3（NVSwitch，AWS），同一组 8 张卡，同一批次连续跑完；GPU 锁 02:15:12–02:33:36Z（2026-12-11） | `m5_fa3/box/out/h100/lock.txt` |
| NVLS | 开（未设 `NCCL_NVLS_ENABLE`，NCCL 默认） | `m5_fa3/box/box_m5.sh` |
| NCCL 设置 | 所有 arm 都用 `NCCL_GRAPH_REGISTER=0 NCCL_GRAPH_MIXING_SUPPORT=0`：execute.py 自己设（`autokernel/runtime/nccl_env.py:16`），原生基线用 `env` 传入。原生基线每条记录都存了 `nccl_env` | `box_m5.sh` 的 `EXEC_NCCL`；`natives.jsonl` |
| 软件 | torch 2.15.0+cu132，CUDA 13.2，cuDNN 9.26.0，NCCL 2.30.7，triton 3.9.0，transformers 5.22.2，驱动 620.70.10 | `m5_fa3/box/h100.version.txt` |
| FA3 | 两边是同一份二进制：c3d14b2，TorchTitan 构建（VARLEN + HDIM192 + HDIMDIFF192，只有前向）。ak_env 和 titan_env 中 `_C.abi3.so` 的 sha256 都是 1704bb7c… | `m5_fa3/box/out/h100/tables.txt` |
| 模型 | C4 = Llama-3-8B 第 0 层；C6 = DeepSeek-V3 第 0 层（dense MLP + MLA）；整层（attention + MLP + 两个 RMSNorm + 残差） | `common/cases.py` |
| 形状与精度 | S = 32768，B = 1，bf16，只做前向（prefill），`torch.inference_mode` | 各脚本 docstring |
| 输入与权重 | 同一组数值：`harness.seeded_values(seed=0)` 的 X0 和全部权重，由 `native_baselines/export.py` 按 HF 参数名导出，原生基线加载的就是这份（`~/p3_data/{C4,C6}_32768.pt`） | `native_baselines/export.py` |
| RoPE | 所有 arm 用上游 rotary 模块算出的真实 cos/sin 表；execute.py 通过 `--rotary` 读同一份 | `h100_anchor/execute.py` |
| 输入/输出布局 | 按序列切分：rank r 持有 token [r·S/8, (r+1)·S/8)，输入 X0 和输出 X1 都是这样（我们 plan 的 `inputs` / `outputs` 已核对） | plan JSON `plan.inputs/outputs` |
| 数值门禁 | 所有 arm 对同一个 fp32 参考（单卡 fp32 跑 trace 出的层）比相对误差；上限 C4 ≤ 2.5e-2，C6 ≤ 1.0e-2 | `native_baselines/gate.py` |
| 计时 | `autokernel/runtime/harness.time_graph`：外层 CUDA graph，3 次 warm replay，7 个 trial × 20 次背靠背 replay，每个 trial 取 8 个 rank 中最慢的，报中位数和最快–最慢 trial。所有 arm 都能被 CUDA graph 干净捕获，没有用 eager 计时的 arm | `native_baselines/gate.py:81-91`；各记录 `timing.method = cuda_graph` |
| 时钟 | 没有锁频；功耗上限 700 W（默认）。之前的批次测到 C6 计时阶段一直贴着软件功耗墙（SM 1170–1670 MHz） | `p4_native_audit/followup` item E |

## 2. 各方配置

### 2.1 我们：execute.py 执行搜索出的计划（ak_env）

| 项 | 配置 |
|---|---|
| 计划来源 | M5 两阶段搜索（Stage 1 MILP 骨架 + Stage 2 LNS），设置与 M3 final 相同：`--budget 240 --procs 16 --seed 0`，pro6000 上 Gurobi 13.0.3，S1 定价用新表（含 FA3 行）。另外还跑了三个对照 plan：M3 #1（用新表重新定价）、新表下的最好专家、static SPMD |
| 逻辑 mesh | 2×4（同样是这 8 张卡；a 维 2，b 维 4） |
| 权重 | 每个权重在迭代开始时按 1/8 切分常驻，迭代内按 plan 用 CE 收集需要的部分。每卡常驻：C4 27,264,000 个参数，C6 72,935,424 个参数，都正好是整层的 1/8（S1 `weight_bytes`：C4 54,528,000 B，C6 145,870,848 B） |
| GEMM | 每个 contraction 按块调用 torch matmul（cuBLAS / nvjet），不切 chunk |
| attention | 按块查表，选有实测行的最便宜实现（`cost.Blocks.attention_impl`）：C4 和 C6 的新 #1 都是 FA3 |
| 无收缩算子 | S1 的融合组由 Inductor 编译成一个函数：`fullgraph=True`、`dynamic=False`、`triton.cudagraphs=False`、`emulate_precision_casts=True`，每个成员输出按声明的 dtype 舍入 |
| 通信 | plan 里的搬运全部用 copy engine（CE）：接收方从对端的 symmetric memory 拷贝，连续块用 `cudaMemcpyAsync`，跨步块用 `cuMemcpy2DAsync`。新 #1 没有 NCCL 节点（S1 的 nccl = 0） |
| 同步 | 跨卡依赖用 symmetric memory 里的 flag：生产者写、消费者等，等待用 `cuStreamBatchMemOp`。同卡跨流依赖用 CUDA event |
| 每卡流 | 一条计算流加一条 copy 流，节点顺序与 S1 相同 |

**C6 新 #1 的逐算子切分**（`m5_fa3/C6_2x4/C6_2x4_a_searched_1_fused.json` 的 `program.families`；"seq/8" 表示 a×b 两维都切序列，每卡 S/8 个 token；"head/8" 表示两维都切 head）：

| 算子 | 切分 | 说明 |
|---|---|---|
| 输入 RMSNorm（融合组 elementwise0–8） | seq/8 | 一个 Inductor kernel |
| q_a_proj（einsum9）、kv_a_proj（einsum23/24） | seq/8 | 每卡只算自己的 4096 个 token，没有重复计算 |
| q_a / kv_a 的 RMSNorm（两个融合组） | seq/8 | |
| q_b_proj（einsum19） | head/8，序列方向 ×8 时间分块 | 需要完整序列的 q 隐向量（S×1536），搬的是隐向量，不是 x |
| q 的 RoPE / 拼接（elementwise20–40、48） | head/8 | |
| kv_b_proj（einsum49） | head/8 | |
| k_pe 的 RoPE（融合组 elementwise41–47） | seq/8 | |
| attention（attention53） | head/8（每卡 16 个 head），head 方向 ×2 时间分块 | 每卡 2 次整序列 FA3 调用，没有分区块，也没有 LSE 合并 |
| o_proj（einsum54） | seq/8 | attention 输出从 head/8 搬回 seq/8；o_proj 权重收集成完整的 |
| 残差 + post-attention RMSNorm（融合组 elementwise55–64） | seq/8 | |
| gate/up/down（einsum65/67/69） | a 维切序列 ×2；b 维切序列 ×2 × intermediate ×2 | 每卡 S/4 个 token × 一半 intermediate；down 的部分和在消费者处合并 |
| 输出残差（elementwise70） | seq/8，e ×2 时间分块 | |

**C4 新 #1 的逐算子切分**（`m5_fa3/C4_2x4/C4_2x4_a_searched_1_fused.json`）：
- 输入 RMSNorm、q_proj（einsum9）、两个 RoPE 组之一、o_proj（einsum27，e ×2 时间分块）、残差与 post-attention RMSNorm、gate/up（einsum38/40）、down（einsum42，e ×2 时间分块）：都是 seq/8。
- k_proj / v_proj（einsum10/11）：a 维切序列 ×2，b 维切序列 ×2 × KV head ×2。
- attention（attention26）：按 KV head 切 8 份（每卡 1 个 KV head 组，即 4 个 q head），整序列，1 次 FA3 调用。
- 整体是 Ulysses 型：序列并行，attention 按 head 并行，权重在迭代内收集。

### 2.2 TorchTitan TP+SP 与 AsyncTP（titan_env）

| 项 | 配置 | 出处 |
|---|---|---|
| 版本 | TorchTitan main 9b8c733（editable，`~/torchtitan`） | `native_baselines/env/` |
| 模型 | TorchTitan 自己的模型代码，只保留第一层：C4 = Llama-3 8B flavor（`llama3/flavors.py` `_8b`）；C6 = DeepSeek-V3 671B flavor（`deepseek_v3/flavors.py` `_671b`） | `native_baselines/titan.py:1-30` |
| 与 HF config 对齐 | RoPE 去掉 scaling，theta 取 HF 的值（flavor 默认分别带 Llama-3.1 scaling 和 YaRN）；context = S；C6 直接调用 `_671b`，绕过 flavor 的 16384 上限（已批准）；q_b / kv_a 的 rope 行转成 TorchTitan 的交错顺序 | `titan.py` `model_config` |
| 并行 | `ParallelismConfig(tensor_parallel_degree=8, enable_sequence_parallel=True, data_parallel_shard_degree=1)`，平铺 8 卡；用各模块的 sharding_config：wqkv / w13 / wq_b / wkv_b 列并行，wo / w2 行并行，残差流按序列切分 | `titan.py` docstring |
| C6 的 q_a / kv_a | 复制常驻，不切分：先把 x 用 NCCL all-gather 收成完整序列，再在每个 rank 上算完整 S 的 wq_a / wkv_a 和对应 norm（`deepseek_v3/attention.py:116`） | `p4_native_audit/followup/A_ours_tpsp_tpsp_layout.md` |
| AsyncTP | `AsyncTensorParallelTransform`：列并行换成 `symm_mem::fused_all_gather_matmul`，行并行换成 `symm_mem::fused_matmul_reduce_scatter`，按 rank 切 8 个 chunk，与通信重叠。C6 的 MLA 入口仍有一次普通的 NCCL all-gather | `natives.jsonl` 的 `comm_ops` |
| attention | `--attn varlen_default`：`VarlenInnerAttention`，优先级 cuDNN → FA3。实际运行的 kernel：C4 是 cuDNN，C6 是 FA3（varlen 的 cuDNN 前向在 SM90 上不支持 (192, 128) head dim） | `natives.jsonl` 的 `attention_kernels` |
| 编译 | 只编译 TorchTitan 命名的 local_compile region：C4 `fused_binary_activation, rope`；C6 另有 `fp32_to_bf16_split, moe_aux_loss, mla_qk, mla_kv`。其余是 eager 算子，外面套一层 CUDA graph | `natives.jsonl` 的 `local_compile_regions` |
| 权重 | 通过上游 `StateDictAdapter.from_hf` 加载导出的权重，每个 DTensor 取本地分片。每卡常驻：C4 27,271,168 个参数；C6 86,196,224 个参数（比 1/8 多 13,260,800 个，即 7/8 ×（q_a + kv_a + 4 个 norm）） | `natives.jsonl` 的 `resident_params_per_rank` |

### 2.3 DeepSpeed-Ulysses（ds_env）

| 项 | 配置 | 出处 |
|---|---|---|
| 版本 | deepspeed 0.20.2 | `native_baselines/env/` |
| 模型 | 上游 HF 层（transformers 5.22.2 的模块），整层 `torch.compile` | `native_baselines/ulysses.py:1-20` |
| 并行 | 序列并行，每卡 S/8。attention 由 `deepspeed.sequence.layer.DistributedAttention` 包住 transformers 的 `sdpa_attention_forward`（通过 `AttentionInterface` 注册）：all-to-all 把 head 打散、序列收齐，算本地 SDPA，再 all-to-all 回来 | 同上 |
| attention | `--backend default`：不指定后端，torch SDPA 自动分派，C4 和 C6 实际都是 cuDNN | `natives.jsonl` |
| 权重：Replicated | 每卡常驻全部权重（C4 218,112,000 个参数，C6 583,483,392 个参数），计时区内不搬权重 | 同上 |
| 权重：1/N | torch FSDP2 `fully_shard`，`reshard_after_forward=True`。每卡常驻 1/8（C4 27,264,000，C6 72,935,424），每次前向开头 all-gather 整层权重，算完释放 | 同上；`followup/item2_fsdp_start.out` |

## 3. 结果：H100 实测（同批，单位 ms）

出处：`m5_fa3/box/out/h100/h100_summary.log`、`ours.jsonl`、`natives.jsonl`。我们的 plan 都是 fused 版本；每个 plan 在同一进程里先跑 unfused 再跑 fused，用于数值门禁。

### 3.1 C4（Llama-3-8B，S = 32768）

| arm | S1（fused） | 实测中位数（最快–最慢 trial） | 相对 fp32 参考的误差 | 每卡常驻参数 |
|---|---|---|---|---|
| 我们：新 #1 | 4.486 | **5.155**（5.029–5.187） | 4.375e-3 | 27,264,000（1/8） |
| 我们：M3 #1（新表定价） | 4.472 | 5.113（5.077–5.194） | 4.375e-3 | 1/8 |
| 我们：新表下最好专家（head_chunked_ulysses） | 4.628 | 5.168（5.054–5.211） | 4.391e-3 | 1/8 |
| 我们：static SPMD | 5.597 | 6.234（6.200–6.265） | 4.446e-3 | 1/8 |
| DeepSpeed-Ulysses Replicated（cuDNN） | – | 5.026（4.877–5.045） | 3.667e-3 | 218,112,000（全部） |
| DeepSpeed-Ulysses 1/N（FSDP2，cuDNN） | – | 6.380（6.306–6.866） | 3.667e-3 | 27,264,000 |
| TorchTitan AsyncTP（cuDNN） | – | 6.780（6.719–7.326） | 4.076e-3 | 27,271,168 |
| TorchTitan TP+SP（cuDNN） | – | 7.742（7.714–7.773） | 4.225e-3 | 27,271,168 |

新 #1 相对各原生基线：Ulysses Replicated +2.6%，Ulysses 1/N −19.2%，AsyncTP −24.0%，TP+SP −33.4%。新 #1、M3 #1 和最好专家三者相差在 1.1% 以内，trial 区间重叠。

### 3.2 C6（DeepSeek-V3 第 0 层，S = 32768）

| arm | S1（fused） | 实测中位数（最快–最慢 trial） | 相对 fp32 参考的误差 | 每卡常驻参数 |
|---|---|---|---|---|
| 我们：新 #1 | 15.160 | **17.087**（16.750–19.379） | 3.682e-3 | 72,935,424（1/8） |
| 我们：M3 #1（新表定价） | 15.871 | 17.631（17.241–19.478） | 3.682e-3 | 1/8 |
| 我们：新表下最好专家（tpsp\|sp） | 16.848 | 18.261（18.006–20.230） | 3.627e-3 | 1/8 |
| 我们：static SPMD | 17.917 | 19.355（18.891–20.407） | 3.682e-3 | 1/8 |
| TorchTitan AsyncTP（FA3） | – | 19.208（18.702–21.016） | 3.513e-3 | 86,196,224 |
| DeepSpeed-Ulysses Replicated（cuDNN） | – | 19.488（18.916–20.929） | 3.008e-3 | 583,483,392（全部） |
| TorchTitan TP+SP（FA3） | – | 21.369（20.856–22.382） | 3.678e-3 | 86,196,224 |
| DeepSpeed-Ulysses 1/N（FSDP2，cuDNN） | – | 22.908（22.304–23.319） | 3.008e-3 | 72,935,424 |

新 #1 相对各原生基线：AsyncTP −11.0%，Ulysses Replicated −12.3%，TP+SP −20.0%，Ulysses 1/N −25.4%。按最快 trial 比，对 AsyncTP 是 16.750 vs 18.702（−10.4%）。C6 的 trial 区间都很宽（约 11%–14%），见第 6 节。

### 3.3 数值门禁
- 所有 arm 都通过：C4 ≤ 4.45e-3（上限 2.5e-2），C6 ≤ 3.83e-3（上限 1.0e-2）。
- 我们的 plan 中，fused 与 unfused 输出的相对差为 1.07e-3–1.54e-3，小于 2⁻⁸ = 3.9e-3（"在 bf16 舍入范围内"的判据）。
- 所有 fused 行的 spin err 都是 0。

### 3.4 显存（记录口径不同，仅供参考，不能直接比较）
- **我们**：symmetric arena（cuMem，不经过 caching allocator）加 caching allocator 的峰值。C6 新 #1 fused：arena 3.79 GiB（plan 自身）+ caching 峰值 0.98 GiB。C4 新 #1：1.58 + 0.56 GiB。
- **原生基线**：只记录了 caching allocator 峰值（`max_allocated_GiB`）。C6：AsyncTP 2.24 GiB，TP+SP 2.73 GiB，Ulysses 两种都是 5.72 GiB。C4：AsyncTP 1.13 GiB，TP+SP 1.18 GiB，Ulysses 2.80 GiB。
- AsyncTP 的 symm_mem 缓冲没有计入，因此两边的显存数字不可比。

## 4. 搜索结果：Hard Scope Gate 报告契约（S1，ms）

出处：`m5_fa3/m3f_summary_m5.log`。专家基线用新表重跑（M0c 原脚本），用来比较的专家排名也是新表下的。

| | (a) #1（无专家 warm start） | (b) static SPMD（默认 G′ / 自由 G′） | (c) 新表下最好专家 | 2-D 专家 | T4 |
|---|---|---|---|---|---|
| C4 2×4 | **4.486** | 5.597 / 5.597（#1 −19.8%） | head_chunked_ulysses 4.628（#1 −3.08%） | usp\|sp 5.492 | ok |
| C6 2×4 | **15.160** | 17.917 / 17.853（#1 −15.4%） | tpsp\|sp 16.848（#1 −10.02%） | mercury 22.957 | ok |

## 5. 原因分析

### 5.1 C6：新 #1 vs TorchTitan AsyncTP

出处：`m5_fa3/why/REPORT_why.md`。nsys 取同一次迭代（critical rank、wall 为中位数的那一次），按第一个和最后一个 attention kernel 把迭代分成三段，每段内严格互斥地切分，各段之和等于 wall。

| 阶段 | 我们 | TorchTitan | 差 |
|---|---|---|---|
| attention 之前（MLA 投影） | 2.014 | 3.823 | **−1.809** |
| attention | 7.096 | 6.966 | +0.130 |
| attention 之后（o_proj + MLP） | 7.505 | 7.161 | +0.344 |
| 整次迭代 | 16.614 | 17.950 | −1.336 |

**attention 之前，我们快 1.809 ms，来自计划层面的不同：**
1. **q_a / kv_a 是否重复计算（约 −1.11 ms）。** TorchTitan 在每个 rank 上都对完整序列算 q_a / kv_a，attention 前每卡 1,438.8 GFLOP；我们每卡算 1/8，为 570.8 GFLOP（逐算子核对：各卡之和 / 整算子 = 1.000）。它的 wq_a 0.947 ms、wkv_a 0.354 ms，我们是 0.119 / 0.041 ms。
2. **x 的收集方式（约 −0.87 ms）。** TorchTitan 一开始就用 NCCL all-gather 收集完整的 x（每卡收 392 MiB），用时 1.263 ms，全部暴露。我们用 83 次 CE 拷贝搬了 315.8 MiB 的隐向量等数据，与投影 GEMM 重叠，只暴露 0.395 ms。
3. **norm 在整个序列上算**：−0.18 ms。
4. **我们多出的开销**：relayout +0.19 ms，idle +0.12 ms。

**attention 之后，我们慢 0.344 ms：**
- 两边每卡的 GEMM 量相同，都是 4,209 GFLOP。我们用 13 次整块 GEMM，782 TFLOP/s；AsyncTP 用 24 个 chunk GEMM，716 TFLOP/s。这一项我们快 0.50 ms。
- 但执行器把这部分还回去了：attention 输出搬回 seq/8 时暴露约 0.73 ms 的 CE 拷贝；idle 多 0.53 ms（含 0.284 ms 的空隙）；relayout 多 0.27 ms。

**解释不了的部分：** 计时差是 2.121 ms，nsys 只解释了其中 1.336 ms，剩下 0.785 ms 无法归因。TorchTitan 被 profile 的迭代（17.67–17.95 ms）都比它最快的计时 trial（18.702）快；我们的落在自己的计时区间内。推测是长时间计时撞上功耗墙降频，**未验证**：M5 没有记录时钟。

**前提：** C6 的胜出很大程度上依赖 TorchTitan 的 DeepSeek-V3 TP 方案复制 q_a / kv_a。如果它改成按序列切分这两个投影，约 1.1 ms 的优势会消失。这是根据拆解推算的，没有实测。

### 5.2 C4：新 #1 vs 原生基线

M5 没有对 C4 新 #1 做 nsys。下面的依据来自 P4 follow-up 中同一类策略的 trace。
- **对 Ulysses 1/N（−19.2%）**：FSDP2 在 L = 1 时没有上一层可以预取，迭代一开始就阻塞式地 all-gather 整层权重（+0.04 到 +1.22 ms），之后还有 0.30 ms 的 copy-out（`followup/item2_fsdp_start.out`）。我们用 CE 收集权重，与计算重叠。多层时 FSDP2 能把这部分大半藏掉。
- **对 TorchTitan（−24.0% / −33.4%）**：原因是策略不同。TP 在每个 block 都要对 S×4096 的激活做 AG/RS，TP+SP 暴露的通信有 2.956 ms（followup 的 C4 分桶）。我们自己实现的 tpsp\|tpsp 反而比 TorchTitan 慢（8.553 vs 7.738）。
- **对 Ulysses Replicated（+2.6%）**：对方不搬权重，我们从 1/8 起点在迭代内收集。

### 5.3 执行器本身的税：严格同策略、同后端

出处：`p4_native_audit/AUDIT_native_vs_execute.md`（v2，followup 批次，cuDNN）和 `p4_native_audit/fa3/REPORT_fa3.md`（FA3 批次）。

| 配对（我们 − 原生）/ 原生 | C4 | C6 |
|---|---|---|
| tpsp\|tpsp vs TorchTitan TP+SP | 8.553 vs 7.738，**+10.5%**（两边都是 cuDNN） | 20.942 vs 21.691，**−3.5%**（两边都是 FA3；但我们的 tpsp\|tpsp 不复制 q_a/kv_a，所以不完全是同一策略） |
| ulysses\|sp（全复制权重）vs Ulysses Replicated | 5.225 vs 5.022，**+4.0%**（两边都是 cuDNN） | 20.403 vs 19.437，**+5.0%**（两边都是 cuDNN） |

主要的税在 relayout、flag 等待（idle），以及暴露在外的 CE 搬运。

## 6. 公平性与局限

- **mesh 不同**：我们用逻辑 2×4 mesh，原生用平铺 8。物理上是同一组 8 张 NVSwitch 全互联的卡；mesh 形状本身属于搜索空间。
- **权重口径**：
  - 我们和 Ulysses 1/N 都是每卡常驻 1/8，计时区内搬运权重。
  - TorchTitan 按 TP 分片常驻，不搬权重；C6 每卡多 1,326 万参数（复制的 q_a / kv_a / norm）。
  - Ulysses Replicated 常驻全部权重，是理想上界，不算同口径。
- **L = 1**：只跑单层，FSDP2 没有跨层预取，所以对 Ulysses 1/N 的比较是该基线开销的上界。
- **库**：C6 上我们和 TorchTitan 都用 FA3（同一份二进制），Ulysses 用 cuDNN；C4 上所有 arm 都用 cuDNN，只有我们用 FA3。C4 上 FA3 每个 plan 节省约 0.28–0.44 ms（FA3 批次的 cuDNN/FA3 配对）。所以 C4 对原生的比较含后端差异。
- **编译**：我们的无收缩融合组用 Inductor 编译；TorchTitan 只编译命名 region；Ulysses 编译整层。各自都是其默认或推荐的用法。
- **抖动**：时钟未锁，处在功耗墙下。C6 的 trial 区间宽 11%–14%，新 #1 与 AsyncTP 的区间在我们的慢端有重叠；按最快 trial 比仍是 −10.4%。
- **遗留问题**：unfused 路径上有若干行 spin err 被置位（C6 新 #1、最好专家、static SPMD），unfused 的输出仍与参考一致，fused 全部正常。本文所有结论只用 fused 计时。原因未查。
- **显存**：两边的记录口径不同（3.4 节），不做显存比较。

## 7. 复现

- **box 上的命令**：`m5_fa3/box/box_m5.sh`（由 `box/run_box.sh` 在 `nohup flock ~/.gpu.lock` 下启动），代码为 HEAD 6bb7fc2 的工作区（`box/h100.version.txt`、`box/h100.code.diff`）。
  - 我们：`torchrun --nproc_per_node=8 -m proto.ir_study.h100_anchor.execute OUT.jsonl <plan>_unfused.json <plan>_fused.json --rotary ~/p3_data/<case>_32768.pt`
  - TorchTitan：`env NCCL_GRAPH_REGISTER=0 NCCL_GRAPH_MIXING_SUPPORT=0 torchrun --nproc_per_node=8 native_baselines/titan.py OUT.jsonl ~/p3_data/<case>_32768.pt --mode {tp_sp,async_tp} --attn varlen_default --action time`
  - Ulysses：`env NCCL_GRAPH_REGISTER=0 NCCL_GRAPH_MIXING_SUPPORT=0 torchrun --nproc_per_node=8 native_baselines/ulysses.py OUT.jsonl ~/p3_data/<case>_32768.pt --weights {fsdp,replicated} --backend default --action time`
  - nsys：`nsys profile -t cuda,nvtx --cuda-graph-trace=node --capture-range=cudaProfilerApi`，然后 `nsys_split.py buckets`（sha256 18034f7d…）
- **搜索**：`m5_fa3/commands/run_m5.sh`（pro6000），专家基线重跑用 `m5_fa3/commands/run_m0c.sh`；替换的 4 个 M0c 数据文件见 `m5_fa3/commands/REPLACED_M0C.txt`。
- **原始结果**：`m5_fa3/box/out/h100/{ours,natives,profile_runs}.jsonl`、`*.log`、`nsys_*.nsys-rep`、`buckets_*.{txt,json}`；分析脚本与输出在 `m5_fa3/why/`。
