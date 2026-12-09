# 提案：C5 吸收式 MLA 注意力的库 kernel 叶子（H100 表）

状态：**仅提案，未实现**。没有改任何代码或表，没有用 GPU 机器，没有 commit。2026-12-09。

- 代码版本：worktree `/Users/wangkaijian/YK-Group/Projects/AutoKernel/ir-c-search`，branch `prototype/ir-c-search`，HEAD `fdb21c4`。
  本提案只新增三个文件：本文件、`/Users/wangkaijian/YK-Group/Projects/AutoKernel/ir-c-search/proto/ir_study/h100_anchor/proposal_mla/forms.py`
  和它的输出 `/Users/wangkaijian/YK-Group/Projects/AutoKernel/ir-c-search/proto/ir_study/h100_anchor/proposal_mla/forms.log`。
  工作区里另有别人未提交的改动（`proto/ir_study/ir_c/milp.py` 等，见 forms.log 开头），跟本提案无关。
- `forms.py` 只用 stdlib，只读仓库文件，不计时，也不跑 GPU 代码。下文的 “forms.log [n]” 指该输出的第 n 节；所有计数都出自这个脚本。
- 代码路径缩写：首次出现时写全路径，之后用文件名。对应关系如下（都在 `/Users/wangkaijian/YK-Group/Projects/AutoKernel/ir-c-search` 下）：
  `lib.py` = `autokernel/runtime/lib.py`，`dispatch.py` = `autokernel/runtime/dispatch.py`，`leaf.py` = `autokernel/price/leaf.py`，
  `cost.py` = `proto/ir_study/common/cost.py`，`classify.py` = `autokernel/mesh/classify.py`，`saturate.py` = `autokernel/mesh/saturate.py`，
  `cases.py` = `proto/ir_study/common/cases.py`，`calib_micro.py` / `tables.py` / `execute.py` = `proto/ir_study/h100_anchor/<名>`，
  `box_setup.sh` = `scripts/box_setup.sh`，`ops.log` = `proto/ir_study/ir_c/results/search/step3/d10/c5/diag/ops.log`。
- 库源码都在固定 commit 上读过（附录 A）。需要 GPU 才能确认的结论标为 **UNVERIFIED**，并写明怎样验证。

## 0. 摘要

1. C5 的 G′ 里有 **4 个** 5 输入的 score-part 因果注意力，外加 naive 的 `attention53`。那 32 行 = 4 个 op × 8 个 head extent（1, 2, 4, …, 128），每行都是
   s = s_k = 32768 的整段因果调用（forms.log [1]）。题目中的示例 key 属于 `N_1705ab9181c38fe6`：score 走 latent，value 是逐 head 的 v（形式 B）。
2. 只有**完全吸收式 A**（`N_9d65473e956e3366`：score = q_lat·c_kv + q_pe·k_pe，value = c_kv）能被库 kernel 精确计算：
   - **推荐 FlashAttention-3 的 `qv` 路径**（hdim 64 + hdim_v 512，MQA，causal，prefill kernel）。它不需要拷贝，所有操作数都能以存储布局的 view 传入。
   - **可选**的第二个 impl 是 FlashInfer `BatchMLAPagedAttentionWrapper`（causal）。h = 128 时它超出 16384 个 work item 的上限，必须把 query 切成 2 段。
   - 不推荐 FlashMLA：只有旧 commit 支持 Hopper，需要拼接拷贝，上游只测过 s_q ≤ 4。
3. 形式 B（`N_1705…`）和 C（`N_32bd…`）**没有库 kernel**，保留 math 价。形式 D（`N_ff0c…`，拆开的 naive）可以用 2 个 concat 拷贝 + cuDNN 精确计算，
   但这与 G′ 里已有的声明路径（concat 算子 + `attention53`）是同一套 kernel，所以列为可选（§4.5）。
4. S1 的选择方式：`capable_impls` 按 op 的语义（classify 角色）和库能力列出所有可运行的 impl；S1 取表中测得最便宜的那一行；执行器用同一个选择。整个过程没有模式匹配。
5. H100 时间：每个 impl 8 行。理论 GPU 计时约 6 s（最慢 rank），另加约 1 min 固定开销。FA3 需要带 HDIM64/HDIMDIFF64 重编，编译时长没有记录（**UNVERIFIED**）。
6. 待决定的事项见 §7。

## 1. 问题

- 表 `/Users/wangkaijian/YK-Group/Projects/AutoKernel/ir-c-search/autokernel/data/tables/h100/leaf_measured.jsonl` 里有 32 行 `"impl": "sdpa_math_parts"`，
  每次调用 45.3 ms–22,632.7 ms，实际算力只有 4.6–14.3 TFLOP/s。同一 s = 32768 下，cuDNN 的 naive 因果行能到 452–620 TFLOP/s（forms.log [3]）。
- `/Users/wangkaijian/YK-Group/Projects/AutoKernel/ir-c-search/proto/ir_study/ir_c/NOTES_search.md:3447-3453`：
  > "The absorbed forms are 140-380x the naive ones … one launch of the absorbed attention `N_9d65473e956e3366` takes 2012.036 ms per device … tpsp's naive attention53 9.523 ms"
- 慢的原因（math path）：
  - `/Users/wangkaijian/YK-Group/Projects/AutoKernel/ir-c-search/autokernel/runtime/lib.py:952-957` 用 fp32 计算，key 按 chunk 循环：
    ```python
    dt = torch.promote_types(qh.dtype, torch.float32)          # fp32 accumulation
    ...
    budget = float(1 << 30)
    chunk = int(max(64, min(chunk, budget // max(1, 4 * B * H * S * esz))))
    ```
    h ≥ 32 时每个 chunk 只有 64 个 key，共 512 个 chunk（forms.log [4c]）。
  - 计算之前还要先把 K/V 和 parts 扩展成 H 份（`lib.py:1094`）：`kh, vh = _gqa(qh, kh), _gqa(qh, vh)`。
- 吸收式因果为什么落到 math path：`/Users/wangkaijian/YK-Group/Projects/AutoKernel/ir-c-search/autokernel/runtime/dispatch.py:296-301`
  ```python
  if op.kind == "attention" and parts:
      dims = mla_dims(g, op)
      if dims and "flashinfer" in libs and flashinfer_mla_fits(*dims) and not op.spec.get("causal") and not cap \
              and norm == "softmax":
          return "flashinfer_mla"
      return "sdpa_math_parts"
  ```
  C5 的四个形式都是 causal，所以全部走 `sdpa_math_parts`。

## 2. C5 吸收式形式的精确语义

### 2.1 来源：e-graph 的通用规则

`/Users/wangkaijian/YK-Group/Projects/AutoKernel/ir-c-search/autokernel/mesh/saturate.py:18-26`（docstring）：
> "Each score term q . k is a network whose trees end in one contraction … a term over a direct sum is split into one term per component when some component is a network of its own (C4). The output is the network of the softmax P times the value's factors … P joins once, at the attention, with a subset holding every factor over the key axis, as an attention node per combination of the kept score lowerings."

对应的实现：
- `saturate.py:574-596`（`_terms`）：把 score 按 direct sum 拆开。
- `saturate.py:637-643`（`_attention_nodes`）：对 kept score lowering 的每个组合都生成一个 attention node。
  ```python
  for combo in itertools.product(*att["lowerings"]):
      ...
      root, lse = attention_root(score, value, kaxis, norm, bias, scale, cap, mask)
  ```

**推断**（依据：上面的规则 + 各 key 的形状）：

- 有两个维度可以选：
  - nope 那一项的 lowering：逐 head 的 q_nope·k_nope，或 latent 的 (q_nope·W_UK)·c_kv。
  - value 子集：逐 head 的 v = c_kv·W_UV，或 latent 的 c_kv（W_UV 留到后面再乘）。
- 两两组合得到 4 个形式。这是图规则的结果，不针对 MLA 做特化。

数学语义来自 `saturate.py:70-82`（`attention_root`）：
```python
s = add_chain([rsum(d, q * k) for q, k, d in parts]) * Const(scale)
...
return rsum(kaxis, p * value) * inv(total), peak + log(total)
```
也就是 o[s,h,:] = Σ_k softmax_k( scale·Σ_parts q_i·k_i ，在 key 位置 > query 位置处为 −∞ ) · v[k,(h),:]。另有一个 lse 统计量。

mask 的语义（`/Users/wangkaijian/YK-Group/Projects/AutoKernel/ir-c-search/autokernel/kernel/expr.py:111`）：
> "x where pos(row) >= pos(col) … else -inf"

库匹配只接受 block 映射、base 0 的 mask（`/Users/wangkaijian/YK-Group/Projects/AutoKernel/ir-c-search/autokernel/mesh/classify.py:121`）。在 s = s_k 上它就是标准因果。

### 2.2 库调用的绑定：输入顺序、score_parts、scale、shared_value

`/Users/wangkaijian/YK-Group/Projects/AutoKernel/ir-c-search/autokernel/mesh/classify.py:157-179`：
```python
parts.sort(key=lambda part: (_key(part[1]) != _key(value), part[2], part[0].name, part[1].name))   # :157
inputs = [q.name, k.name, value.name]                                                               # :167
    score_parts.append((len(inputs), len(inputs) + 1))                                              # :170
spec = dict(rename=rename, query_axis=qaxis, key_axis=kaxis, scale=scale, causal=mask is not None,  # :172
            ..., gqa=bool((set(q.axes) - set(k.axes)) & head_parts))                                # :174
            ... shared_value=any(_key(k) == _key(value) for _, k, _ in parts), ...                  # :179
```
由此：
- 输入 0、1 是第一个 score part（如果某个 part 的 key 就是 value，那个 part 排第一）。
- 输入 2 是 value，输入 3、4 是第二个 part。key 里的 `form:[[3, 4]]` 就是这么来的。
- scale 取自表达式，经 `/Users/wangkaijian/YK-Group/Projects/AutoKernel/ir-c-search/autokernel/runtime/lib.py:928-930` 传给库：
  ```python
  return float(op.spec["scale"]) if "scale" in op.spec else 1.0 / math.sqrt(d)
  ```

### 2.3 四个形式（C5 full：DeepSeek-V3 layer 0、prefill 32768、batch 1）

case 定义见 `/Users/wangkaijian/YK-Group/Projects/AutoKernel/ir-c-search/proto/ir_study/common/cases.py:31-32, 44-47`：
`"C5": ("deepseek_v3_prefill", "above")`，`"full": dict(max_position_embeddings=32768)`，`BATCH = {… "deepseek_v3_prefill": 1 …}`。

操作数名取自 `/Users/wangkaijian/YK-Group/Projects/AutoKernel/ir-c-search/proto/ir_study/ir_c/results/search/step3/d10/c5/diag/ops.log:86-89`。
形状和角色是对那 32 个 key 结构解析的结果（forms.log [1]）。表中 h 是 query head 轴 `q_b_proj_weight00` 的块 extent，取值 {1, 2, 4, 8, 16, 32, 64, 128}。

| 形式 | op | in0 = part1 q | in1 = part1 k | in2 = value | in3 = part2 q | in4 = part2 k | 输出 | FLOP / (可见对·head) |
|---|---|---|---|---|---|---|---|---|
| **A 完全吸收** | `N_9d65473e956e3366` | q_lat `E_000069` [32768, h, 512] | c_kv `E_000042` [32768, 512]（无 head） | **= in1**（同一 tensor，ops.log:88） | q_pe `E_000051` [h, 32768, 64] | k_pe `E_000058` [32768, 64]（无 head） | `E_000073`（每 head 512）+ lse `E_000068` | 2·(512+64+512) = 2176 |
| **B** latent score / 逐 head value（示例 key） | `N_1705ab9181c38fe6` | q_lat | c_kv | v `E_000065` [32768, h, 128] | q_pe | k_pe | `E_000067`（每 head 128）+ lse | 2·(512+64+128) = 1408 |
| **C** 逐 head score / latent value | `N_32bde52c5310b992` | q_nope `E_000026` [32768, h, 128] | k_nope `E_000063` [32768, h, 128] | c_kv [32768, 512] | q_pe | k_pe | `E_000073` + lse | 1408 |
| **D** 拆开的 naive | `N_ff0c413e3c8cba84` | q_nope | k_nope | v [32768, h, 128] | q_pe | k_pe | `E_000067` + lse | 2·(128+64+128) = 640 |

几点说明：
- 每个形式整段因果调用的 FLOP 见 forms.log [3]。h = 128 时：A 149.5、B/C 96.8、D 44.0 TFLOP；naive `attention53` 也是 44.0。
- 从 ops.log 能确认的生产者：
  - `E_000026` 由 `elementwise20`（切 q）产生，ops.log:65；
  - `E_000051` 由 `elementwise40`（q 的 RoPE add）产生，:74；
  - `E_000058` 由 `elementwise47`（k 的 RoPE add）产生，:81；
  - `E_000063` 由 `elementwise50`（restrict）产生，:83。
- `E_000069`、`E_000042`、`E_000065` 的生产者不在 ops.log 里。它们的角色按轴推断：latent 轴 `_att_kv_a_layernorm_weight0` = 512 INNER，见
  `/Users/wangkaijian/YK-Group/Projects/AutoKernel/ir-c-search/proto/ir_study/ir_a/NOTES.md:531-533`。
- C5 共有 5 个 attention op，见 `/Users/wangkaijian/YK-Group/Projects/AutoKernel/ir-c-search/proto/ir_study/ir_c/results/search/h100_calib/attention/c5_attention_ops.log:94`：
  > "C5 attention ops [('attention53', 3, True), ('N_ff0c413e3c8cba84', 5, True), ('N_1705ab9181c38fe6', 5, True), ('N_32bde52c5310b992', 5, True), ('N_9d65473e956e3366', 5, True)] regional ['attention53']"

### 2.4 S1 现在怎样取到这一行

1. score-part 形式不走 regional 定价，因为它有 5 个输入（`/Users/wangkaijian/YK-Group/Projects/AutoKernel/ir-c-search/proto/ir_study/common/cost.py:334-339`）：
   ```python
   return (not op.spec.get("position_mask") and len(op.inputs) == 3 ...
           and dispatch(g, op) in ("cudnn", "flash"))
   ```
2. 于是 S1 取“整段 leaf 价 × 可见对比例 + 每 piece 一次 launch”（`cost.py:192-195`）：
   ```python
   if not _regional(g, lop):
       whole = visible_pairs(((0, g.axes[qa].size),), ((0, g.axes[ka].size),))
       pairs = sum(q * (q + 1) // 2 if diagonal else q * k for _, q, _, k, diagonal in pieces)
       return self._leaf(op, ext, (qa, ka)) * (pairs / whole) + len(pieces) * self.launch
   ```
   这里 `_leaf` 会让两条序列轴保持完整（`cost.py:175-177`：`return op_time(gm, op, tiling, self.m, self.tab)`）。所以每个 head extent 只需要一行整段（32768 × 32768）因果行。
3. `/Users/wangkaijian/YK-Group/Projects/AutoKernel/ir-c-search/autokernel/price/leaf.py:290-303`：有测量行就用测量行，否则退回 `max(op_model, launch_floor)`：
   ```python
   if mm.t and impl is None:
       key = leaf_key(g, op, tiling)
       t = mm.t.get(key)
   ...
   return max(op_model(g, op, tiling, m, tab, impl=impl), mm.launch_floor)
   ```
4. key 格式（`leaf.py:158, 161, 174-175`）：
   ```python
   parts.append(f"form:{list(map(list, sp or ()))}:{cap}:{norm}")
   impl = leaf_dispatch(g, op, tiling)
   if impl in TAGGED:                                       # (the default implementations keep their earlier keys)
       parts.append(f"impl:{impl}")
   ```
   `MeasuredLeaves`（`leaf.py:179-193`）读的是 `{"probe": "leaf", "key", "us"}` 行，映射 key → 秒。
5. 结论：S1 只读 **dispatch 选中的那一个 impl** 的行。目前这个 impl 就是 `sdpa_math_parts`。

## 3. 候选 kernel 对比

“精确”的含义：库算的数学式与 §2 的语义相同（浮点误差除外）。

| kernel（固定版本） | A | B | C | D | 布局 / 额外拷贝 | causal、长 q | 我们环境里的状态 |
|---|---|---|---|---|---|---|---|
| **FA3 `qv`**（flash-attention `c3d14b2`，hopper 3.0.1） | **精确** | 否 | 否 | —（见 FA3 192/128 一行） | 只要求最后一维连续：q_pe、q_lat、k_pe、c_kv 都能以 view 传入，**无拷贝** | bottom-right causal；是 prefill kernel；上游 qv 测试做到 s = 4224 | box 上的 FA3 编译时关掉了 HDIM64 / HDIMDIFF64，**需重编**（UNVERIFIED） |
| **FlashInfer `BatchMLAPagedAttentionWrapper`** fa3/fa2 后端（v0.7.5 / v0.7.6 / v0.7.6.post1 相关文件一致） | **精确** | 否 | 否 | 否 | q_nope/q_pe 与 ckv/kpe 分开传；kernel 读取 q 的 n、h 两个 stride（head-major view 是否被接受：UNVERIFIED）；KV 以 page view 传 | 支持 causal；h = 128 时 work item 超上限，要切 **2 段** query；上游 paged MLA 测试 qo_len ≤ 17 | 已装（版本见 §6）；MLA 模块首次 plan 时 JIT 编译（UNVERIFIED） |
| FlashMLA dense decode（`ba89a34`，最后支持 Hopper 的 commit） | 精确 | 否 | 否 | 否 | 需拼 q [s, h, 576]（h = 128 时 4.5 GiB）和 kcache [s/64, 64, 1, 576]；fp32 out_accum 在 h = 128 时 16 GiB | bottom-right causal；上游只测 s_q ∈ {1, 2, 4} | 未安装；HEAD 已移除 Hopper |
| FlashMLA sparse prefill（`ba89a34`） | 只能借道 | 否 | 否 | 否 | 要一个 indices [s_q, 1, topk] 的 int32 张量；稠密因果时 topk = s_kv，即 32768² × 4 B = 4 GiB | 是稀疏 kernel，不是稠密因果 | 不考虑 |
| FlashMLA dense prefill | — | — | — | — | MHA 192/128 | — | 只支持 SM100 |
| cuDNN backend SDPA（文档以 9.18.1 为基线；环境是 9.26） | 否（d 576） | 否 | 否（d_v 512） | **精确**（拼成 192/128） | D：拼 q [s, h, 192]、k [s, h, 192]（k_pe 广播到 h 个 head） | 支持 | 已装（`attention53` 的行就是它测的） |
| cuDNN frontend FROST SM90（develop `7df9927`） | 只有 decode（1–8 个 query token） | 否 | 否 | — | — | 不覆盖 prefill | 未装（需要 cudnn-frontend python + CuTe DSL） |
| FA3 hdim 192 / hdim_v 128 | — | — | — | 精确（拼接后） | 同 cuDNN 一行 | 支持 | box 编译时关掉了 HDIM192 / HDIMDIFF192 |
| TransformerEngine v2.21.0 | 自身没有 kernel：只是 cuDNN / FA 的分发层，不暴露 qv | — | — | — | — | — | 不考虑 |

各项依据：

**FA3**（`https://github.com/Dao-AILab/flash-attention/blob/c3d14b2d2a112236824c13106848dbfb73d10087/hopper/…`）
- 头维约束，`flash_api.cpp#L782-L791`：
  > "(head_size > 128 && head_size <= 192 && head_size_v > 96 && head_size_v <= 128) || (head_size <= 64 && head_size_v <= 512)"
  
  同处还要求 `dprops->major == 9`，且 head_size_v > 256 时只能用 bf16/fp16。
- qv 的约束，`flash_api.cpp#L1028-L1037`：
  > "q_v is only supported for head_size <= 64" / "hdim_v >= 256" / "Hopper"
- 64×512 kernel 受两个编译开关保护，`flash_api.cpp#L259-L264`：
  ```
  #ifndef FLASHATTENTION_DISABLE_HDIM64 … #ifndef FLASHATTENTION_DISABLE_HDIMDIFF64 … if (params.dv > 256) run_mha_fwd_<…, 64, 512, …>
  ```
- 主循环把 Qv·V 累加进 S，`mainloop_fwd_sm90_tma_gmma_ws.hpp#L1176`：`flash::gemm</*zero_init=*/false…>(tiled_mma_qv, tSrQv, tSrV(…), tSrS)`。
- 参考语义，`test_util.py#L287-L293`：
  > "scores = torch.einsum('bthd,bshd->bhts', q * softmax_scale, k) … if qv is not None: scores = scores + torch.einsum('bthd,bshd->bhts', qv * softmax_scale, v)"
  
  也就是 S = scale·(q·k + qv·v)，O = softmax(S)·v，恰好是形式 A（q := q_pe，k := k_pe，v := c_kv，qv := q_lat）。
- 默认 scale 是 1/√head_size（`flash_api.cpp#L772`），**必须显式传 spec 里的 scale**。
- MQA：`flash_api.cpp#L781` 要求 num_heads % num_heads_k == 0；v 的 head 数必须等于 k 的，`flash_api.cpp#L816`。
- 布局：只检查最后一维连续（`flash_api.cpp#L726-L728`、`#L1037`）；对齐要求见 `#L854-L856`。
- causal 是 bottom-right 对齐，`flash_attn_interface.py#L832`；softmax_lse 是自然对数，`#L866-L868`。
- 调用签名：`flash_attn_func(q, k, v, softmax_scale, causal, qv=…)`，`#L809-L825`；底层 `_flash_attn_forward(…, qv, out_, …)`，`#L60-L95`。
- d = 64、d_v = 512 时 tile 是 64×64，`tile_size.h#L18-L19`；编译单元在 `setup.py#L609-L610`：`["64_256"]`、`["64_512"]`。
- 上游测试：
  - `test_flash_attn.py#L119-L121` 参数化 mha_type ∈ {mha, mqa, gqa} 与 has_qv；
  - `#L142-L166` 的 seqlen 最大到 (4224, 4224)；
  - `#L173-L174` 规定 qv 只在 d = 64 时测；`#L189-L190` 的 dv ∈ {256, 512}。
- 我们 box 的编译开关，`/Users/wangkaijian/YK-Group/Projects/AutoKernel/ir-c-search/scripts/box_setup.sh:30`：
  ```
  for f in BACKWARD FP16 FP8 SM80 HDIM64 HDIM96 HDIM192 HDIM256 HDIMDIFF64 HDIMDIFF192 LOCAL PAGEDKV SPLIT APPENDKV VARLEN CLUSTER; do
  ```
- 版本：FA3 3.0.1，见 `/Users/wangkaijian/YK-Group/Projects/AutoKernel/ir-c-search/proto/ir_study/h100_anchor/NOTES.md:234`。box 上 FA 的具体 commit 没有记录。

**FlashInfer**（v0.7.6 = `https://github.com/flashinfer-ai/flashinfer/blob/ebf047a43bf84a2d0a635d25c697b51f4addded9/…`）
- 定位，`flashinfer/mla/_batch_mla/_wrapper.py#L174-L176`：
  > "intended for decode and incremental prefill with the Matrix Absorption formulation of MLA"
  
  `plan(…, causal …)` 见 `#L425-L458`。
- SM90 上的优先顺序，`_auto_policy.py#L131-L133`：`_prefer("fa3", "fa2")`。
- fa3 的约束，`_backends/_fa_common.py#L185-L201`：ckv 必须是 128 的倍数、kpe 必须是 64 的倍数；fa3 要求 ckv ∈ {128, 256, 512}，并且 "fa3 MLA requires SM90 and CUDA >= 12.3"。
- 容量上限：
  - `_fa_common.py#L255` 定义 `_FA_MAX_WORK_ITEMS = 16384`；
  - tile 计数在 `#L270-L278`（cluster 2 时 tile 为 128 个 packed 行）；
  - `#L377` 拒绝超出的 plan；
  - native 侧对应 `include/flashinfer/attention/scheduler.cuh#L1799`：`int max_total_num_works = 16384;`。
  - 按 C5 计算：h ≤ 64 时一次调用最多 16384 项，可以；h = 128 时有 32768 个 tile，会被拒绝，必须切成 2 段 query（forms.log [4a]）。
- causal tile 边界检查：`_fa_common.py#L339` 是 `if tile_q % num_heads == 0: return`。h | 128 时总能通过。
- stride：`csrc/batch_mla_sm90_run.cu#L48-L57` 读取 q_nope、q_pe 的 stride(0)、stride(1)，以及 ckv/kpe 的 page/n stride。
- 编译：`_fa_common.py#L42-L61` 中 `gen_batch_mla_module(…).build_and_load()` 是 JIT。
- 上游 paged MLA 测试，`tests/attention/test_deepseek_mla.py#L360-L371`：
  > `"qo_len": [1, 3, 5, 7, 9, 11, 13, 15, 17], "causal": [False, True]`
- 跨版本一致性：v0.7.5（`9aa9206`）、v0.7.6、v0.7.6.post1（`f0f9df2`）中 `_fa_common.py`、`_auto_policy.py`、`batch_mla_sm90_run.cu` 的 sha256 完全相同。
  `scheduler.cuh` 有差异，但 v0.7.5 同样有 `max_total_num_works = 16384`（第 1783 行）。
- 我们已有的 runtime 叶子只对非因果成立。`/Users/wangkaijian/YK-Group/Projects/AutoKernel/ir-c-search/autokernel/runtime/lib.py:1062, 1072-1073` 把所有 query 行塞成单个 token 的 “head”，并传 `causal=False`：
  ```python
  B, Hq = batch * kv_heads, (heads // kv_heads) * rows
  w.plan(ar, ar * (N // page), …, Hq, ckv, dpe, page, False, float(scale), qh.dtype, kh.dtype)
  ```

**FlashMLA**（`https://github.com/deepseek-ai/FlashMLA/blob/ba89a3466e9470ad08ab39738d4e7bb66989e1e7/…`）
- HEAD `98cea92` 的 `README.md#L3`：
  > "removed support for the Hopper architecture … switch to this commit (ba89a34…)"
  
  HEAD 的要求是 SM100/103、CUDA 13.1+、torch 2.10+（`README.md#L85-L87`）。
- `ba89a34` 的 `README.md#L67-L69`：SM90/SM100、CUDA 12.8+、PyTorch 2.0+。`#L75`：Dense Decoding 只支持 SM90 / MQA；`#L77`：Dense Prefill 只支持 SM100。
- dense decode 的约束，`csrc/api/dense_decode.cpp`：
  - `#L24-L27`：只支持 SM90a；
  - `#L58-L59`：head_size_k ∈ {576, 512}，head_size_v == 512；
  - `#L65`：page_block_size == 64；
  - `#L74-L76`：q 被重排成 s_q·h_q 行，`num_sm_parts = max(num_sms / h_k / ceil(s_q·h_q/h_k / 64), 1)`；
  - `#L162-L164`：fp32 的 out_accum 为 `[b + num_sm_parts, h_k, s_q·h_q, 512]`（大小见 forms.log [4b]）。
- 因果是 bottom-right 对齐（`csrc/kernels/sm90/decode/dense/splitkv_mla.cuh#L948-L957`、`#L1036-L1061`）。
- 上游测试只覆盖 s_q ∈ {1, 2, 4}（`tests/test_flash_mla_dense_decoding.py#L204-L214`）；参考实现 `#L102-L112` 是 `output = attn_weight @ kv[..., :dv]`，即 v = k 的前 512 列。
- sparse prefill 要 `indices: [s_q, h_kv, topk]`（`README.md#L159-L181`）。

**cuDNN**（`https://github.com/NVIDIA/cudnn-frontend/blob/7df9927495c177f77d79e4cb34aed81d0d0bf381/…`）
- backend 支持矩阵，`docs/operations/Attention.md#L41`：
  > "based on cuDNN backend version 9.18.1"
  
  Hopper prefill 的头维是 `d <= 256 (d_qk = 192, d_vo = 128)`（`#L50`），并有脚注 `#L169`：
  > "d_qo should be equal to d_kv. (Except when d_qk == 192 and d_vo = 128 …)"
- 9.19–9.21 的版本历史里没有放宽 Hopper backend 头维。9.26 是否放宽：**UNVERIFIED**。
- FROST SM90，`python/cudnn/sdpa/frost/support/sm90.md#L88-L96`：
  > "Engine 20540 also accepts exact (D_QK,D_V) = (576,512) … Q is dense with 1–8 query tokens"
  
  只覆盖 decode。

**TE**（`https://github.com/NVIDIA/TransformerEngine/blob/v2.21.0/transformer_engine/pytorch/attention/dot_product_attention/utils.py#L1065-L1076`）
- `_is_fa3_supported` 照抄了 FA3 的头维条件，整个文件里没有 qv 参数（grep）。所以对 A–D 没有新增覆盖。

**B、C 为什么没有库能覆盖**
- B：value（逐 head 的 v）不等于任何一个 key part。FA3 qv、FlashInfer、FlashMLA 都要求 value 就是 latent key part；拼起来又是 d_qk = 576，超过 FA3/cuDNN 的 256。
- C：(d_qk, d_v) = (192, 512)，不在 FA3 的两类组合里，也违反 cuDNN 的 d_qo = d_kv 要求。另外 K 每 head 一份、V 全 head 共享，与 FA3 要求的“v 与 k 同 head 数”（`flash_api.cpp#L816`）冲突。

## 4. 推荐方案

每一项新名字或新行为都列出：名字、语义、输入、输出、兼容性影响、替代方案。

### 4.1 L1：impl `fa3_qv`（推荐，覆盖形式 A）

- **名字**：`fa3_qv`。它和已有的 `fa3_softcap` 同属一类：FA3 加上某个功能开关。
- **语义**：用 FA3 的 `qv` 计算 o = softmax(scale·(q2·k2 + q1·v))·v，其中 v 就是第一个 key part。适用条件：
  - 语义条件：`mla_dims(g, op)` 不为 None（`/Users/wangkaijian/YK-Group/Projects/AutoKernel/ir-c-search/autokernel/runtime/dispatch.py:253-266`，下引）。
  - 库能力条件（只依据 FA3 源码）：kpe ≤ 64，256 ≤ ckv ≤ 512，二者都是 8 的倍数，bf16/fp16，`"fa3"` 在 machine libs 中，norm = softmax，无 softcap。

  ```python
  if match is None or not match.roles.get("shared_value") or len(match.roles.get("scores", ())) != 2:
      return None
  ...
  if (query != attention_roles(g, op, second[0])[1:4] or key != attention_roles(g, op, second[1])[1:4]
          or query[0] != key[0] or query[1][:len(key[1])] != key[1]):
      return None
  ```
  这些条件全部来自 classify 角色（value 等于某个 key part、两个 part 的 query/key 角色组相同），不看 op 名、轴名或形状，所以**没有模式匹配**。
  `mla_dims` 按定义应接受 A、拒绝 B/C/D（后三者 shared_value 为 False）。这一点只是读代码得出的，没有在本机执行（Mac 上没有 torch 环境；见 README §5 的 rule），**UNVERIFIED**。
- **输入**：
  - q1 = q_lat、v = k1 = c_kv、q2 = q_pe、k2 = k_pe，即 `_to4` 给出的 (B, H, S, D) view，再 `transpose(1, 2)` 成 FA3 的 (B, S, H, D)。这和 `lib.py:994` 已有的 `_fa3_softcap` 做法相同。
  - causal 标志、spec 中的 scale。
  - query 位置是若干连续区间（CP）时，每个区间调用一次，key 截到区间末尾；这依赖 bottom-right 对齐。
- **输出**：(o (B, H, S, 512)，lse (B, H, S, 1) 自然对数)。与 `attention_fwd4` 的现有约定相同（`lib.py:1082-1084`）。
- **兼容性**：
  - `TAGGED`（`dispatch.py:16`）加入 `"fa3_qv"`。新 key 以 `|impl:fa3_qv` 结尾，与现有 key 不冲突。
  - dispatch 的默认值不变，`sdpa_math_parts` 仍是默认。只有通过 §4.3 的选择才会用到它。
  - box 上的 FA3 要去掉 HDIM64、HDIMDIFF64 两个 disable 后重编（§5.2 B1）。
- **替代方案**：FlashInfer（L2）、FlashMLA dense decode（§4.6）、保留 math path。

### 4.2 L2：扩展 `flashinfer_mla` 到 causal（可选，覆盖形式 A）

- **名字**：沿用 `flashinfer_mla`，不引入新名。
- **语义**：
  - plan 的参数改为 q_len = rows、num_heads = H、`causal=op.spec["causal"]`，每个连续 query 区间作为一个 request，kv_len = 区间末尾。
  - 每个 plan 的 work item 必须 ≤ 16384，超出就切 query（C5 只在 h = 128 时需要 2 段）。
  - 去掉 `dispatch.py:298` 中 `not op.spec.get("causal")` 这一条件，同时保持 `flashinfer_mla_fits` 的限制。
- **输入**：q_nope = q_lat (S, H, 512)、q_pe (S, H, 64) 的 view（head-major 的 stride 是否被接受：**UNVERIFIED**；不接受就做一次转置拷贝，h = 128 时 512 MiB，计入同一测量行）；ckv、kpe 以 page = 64 的 view 传入。
- **输出**：o、lse。lse 是 base 2，要乘 ln 2，与现有 `lib.py:1078-1079` 一致。
- **兼容性**：C7 的非因果用法改走 q_len/num_heads 的正确映射，那边的价可能变化（C7 目前跑不起来，见 `/Users/wangkaijian/YK-Group/Projects/AutoKernel/ir-c-search/proto/ir_study/h100_anchor/NOTES.md:513-517`）。
- **替代方案**：只做 L1。

### 4.3 S1 在多个 impl 之间的选择（无模式匹配）

需要四处改动。

(a) **扩展 `capable_impls`**（`dispatch.py:348-357`，已有 API，契约是“默认 impl 排第一”）：
```python
def capable_impls(g, op, tiling):
    """every library implementation able to run `op` under `tiling` (the dispatch default first) …"""
```
- 语义：对 `mla_dims` 非 None 的 op，在默认的 `sdpa_math_parts` 之后，按能力条件追加 `fa3_qv`、`flashinfer_mla`。
- 输入、输出：不变，仍是 (g, op, tiling) → impl 元组。
- 兼容性：IR-0 的 `/Users/wangkaijian/YK-Group/Projects/AutoKernel/ir-c-search/autokernel/search/mesh_problem.py:232-235` 会对每个额外 impl 加一个候选，价格是 `op_time(…, impl=other)`，走的是 op_model roofline，因为 `leaf.py:293` 在 impl 非 None 时不读测量行。结果是 MLA 图在 IR-0 中多出候选，见待决定 D4。
- 替代方案：只在 S1 内部枚举。这样不碰 IR-0，但“谁能跑这个 op”的判断会有两份。

(b) **`leaf_key(g, op, tiling, impl=None)`**（`leaf.py:97`）：
- 语义：给定 impl 时用它生成 `impl:` 标签，否则 `leaf_dispatch`。
- 输入、输出同前，多一个可选参数。
- 兼容性：默认调用下所有现有 key 都不变。
- 替代方案：在 S1 里自己替换 key 末尾。不推荐，那样会复制 key 的格式逻辑。

(c) **`Blocks.leaf_impl(op, ext)`**（`/Users/wangkaijian/YK-Group/Projects/AutoKernel/ir-c-search/proto/ir_study/common/cost.py`，新方法）：
- 语义：在 `capable_impls(gm, op, tiling)` 中，取 `measured(host).t.get(leaf_key(gm, op, tiling, impl))` 最小的 impl。没有任何行时退回 dispatch 默认，即今天的行为。`_leaf` 返回该 impl 的价格。按块缓存。
- 输入：op、块 extent。输出：(impl, 秒)。
- 兼容性：只有 `capable_impls` 长度大于 1 的 op 受影响，目前只有形式 A 和 aten_flash_prefix(_paged) 这两类。后者是 C7 的 position-mask decode 注意力，目前 H100 表里没有它们的行（`NOTES.md:513-517`），所以会退回默认，行为不变。
- 规则依据：
  - 选择只用每台机器预先打表的库 microbenchmark 行，符合硬约束 4，也不拟合我们自己 plan 的计时。
  - 价格就是将要运行的那个 impl 的价格。
  - dispatch 的 docstring（`dispatch.py:1-4`）要求决策“只依赖 op、本地形状、已装库”；这里多依赖一张本机表。pricing 和执行读的是同一个文件，所以决策仍然一致。这是对该原则的显式扩展，见 D3。
- 替代方案 S-a：dispatch 内用静态顺序（FA3 先于 FlashInfer 先于 math），不需要选择函数。代价是不能按测量值选最便宜的那个。

(d) **执行器和测量 harness 显式传 impl**：
- `/Users/wangkaijian/YK-Group/Projects/AutoKernel/ir-c-search/proto/ir_study/h100_anchor/execute.py:686, 699` 目前是 `meta=dict(impl=dispatch(g, op), …)`，改为 `Blocks.leaf_impl` 的选择。
- `_attention_batched` 已经优先使用 meta 中的 impl（`lib.py:1465`）：`impl = (meta or {}).get("impl") or dispatch(...)`。

**表 key 和行**：行的 schema 不变，仍是 `{probe, key, us, samples_us, impl, reps, source}`（`tables.py:87-88`），不加字段。h = 128 时的形式 A：
```
attention||True|32768x128x512:bf16:s,q_b_proj_weight00,_att_kv_a_layernorm_weight0|32768x512:bf16:s_k,_att_kv_a_layernorm_weight0|32768x512:bf16:s_k,_att_kv_a_layernorm_weight0|128x32768x64:bf16:q_b_proj_weight00,s,cat21|32768x64:bf16:s_k,cat21|form:[[3, 4]]:None:softmax|impl:fa3_qv
```
旧的 `impl:sdpa_math_parts` 行保留：key 不同，B、C、D 仍然要用；A 只要库行更便宜就不会再被选到。`tables.py` 只追加表里还没有的 key（`tables.py:7, 48`）。

### 4.4 runtime 必需的改动（保证“价 = 所跑之物”，测量也经过这些路径）

- **R1**：`attention_fwd4` 新增 `fa3_qv` 分支（`lib.py:1082` 起）。它接收 causal 和 q_pos，按连续区间分段调用。
  现有 flashinfer 分支在 `lib.py:1087-1088` 没有传 causal 和 q_pos，这是今天的安全前提（dispatch 不会把 causal 交给它），改动后必须补上。
- **R2**：`_flashinfer_mla` 改用 §4.2 的映射（仅当采纳 L2）。
- **R3**：`_attention_region` 对这两个 impl 不要把 K/V/parts 扩展成 H 份。当前除 cuDNN 外都会扩展（`lib.py:1388, 1412`）：
  ```python
  kh, vh = _gqa(qh, kh), _gqa(qh, vh)
  parts = [(_to4(…), _gqa(qh, _to4(…))) for a, b in op.spec.get("score_parts", ())]
  ```
  这两个库原生支持单个 KV head；扩展会把 c_kv 复制 H 份。
- **R4**：`dispatch.py` 中 `TAGGED`、能力判断、`capable_impls` 按 §4.3(a) 修改。

### 4.5 形式 D（可选 L3 `concat_parts`；建议暂缓）

- **名字**：`concat_parts`。
- **语义**：利用恒等式 Σ_i q_i·k_i = [q_1|q_2]·[k_1|k_2]，沿收缩轴把各 part 拼成一个 score 操作数。key part 缺的 head 轴要广播（拷贝），然后调用单 score 的库（cuDNN 192/128）。
- **输入、输出**：同 attention 叶子。拼接拷贝在同一个测量行内计时，都是 ATen copy，属于库操作。
- **兼容性**：新 impl 标签，加 8 行。
- **替代方案**：保持现状。G′ 里已有等价的声明路径，`elementwise48` / `elementwise52` 是 concat（ops.log:82, 84），再加 `attention53`，搜索可以直接选它。
  D 要单独定价，只是为了让“传 k_pe 不拼接”的通信模式可选。所以建议暂缓（D2）。

### 4.6 不推荐的方案

- FlashMLA dense decode（`ba89a34`）：
  - Hopper 支持只存在于旧 commit。
  - 要拼 q（h = 128 时 4.5 GiB）。
  - fp32 out_accum 在 h = 128 时 16 GiB（forms.log [4b]）。
  - 上游只测过 s_q ≤ 4。
- FlashMLA sparse prefill：不是稠密 kernel。
- cuDNN、FROST、TE：都不覆盖 A、B、C 的 prefill（§3）。

## 5. 测量计划

### 5.1 要测的形状，以及怎么数出来的

- 每个 impl 测 **8 行**：形式 A（`N_9d65…`）在 h ∈ {1, 2, 4, 8, 16, 32, 64, 128} 下 s = s_k = 32768 的整段因果调用。key 模板见 §4.3。
  采纳 L2 再加 8 行（`impl:flashinfer_mla`）；采纳 L3 再加 D 的 8 行。
- 计数依据（forms.log [1]、[2]）：
  - `/Users/wangkaijian/YK-Group/Projects/AutoKernel/ir-c-search/proto/ir_study/ir_c/results/search/h100_calib/attention/nonregional_calls.json` 是 `nonregional.py` 对 C5 IR C 空间的**全量枚举**：sample = 0，完成 11168/11168 个 chunk，三种 mesh 都包括。
  - 其中 C5 的调用共 32 个，key 去重后 32 个，与表中 32 行 `sdpa_math_parts` 的 key 集合**完全相同**，每个 op 8 个。
  - S1 对 score-part 形式只查整段行（§2.4 的 `cost.py:192-195`），所以没有额外的 piece 形状。
  - 如果以后把这些形式改成按 piece 定价（regional），要重新枚举 piece。这不在本提案范围内（D5）。

### 5.2 harness 改动（沿用 `calib_micro.py leaf` / `tables.py`，不新写测量脚本）

- **H1** `/Users/wangkaijian/YK-Group/Projects/AutoKernel/ir-c-search/proto/ir_study/h100_anchor/calib_micro.py:158-169`：
  - calls JSON 里每个 call 可以带一个可选字段 `"impl"`。
  - 有这个字段时，用 `leaf_key(gm, op, tiling, impl)` 生成 key，`row["impl"] = impl`，调用改为 `lib._run_bound_op(gm, lop, ins, outs, meta=dict(impl=impl))`。
  - 这样走到 `_attention_batched` 时 `_cp_ranges` 返回 None（`lib.py:1126-1146`，meta 中没有布局）。
  - 没有这个字段时行为不变。
  - 输入仍是 `torch.randn(shape) * 0.25` 转 bf16，与现有 harness 相同（`calib_micro.py:162-166`）。
- **H2** calls 文件的生成方式与 `nonregional_c5_calls.json` 相同（见其 log `/Users/wangkaijian/YK-Group/Projects/AutoKernel/ir-c-search/proto/ir_study/ir_c/results/search/h100_calib/attention/nonregional_c5_calls.log`）：
  - 从 `nonregional_calls.json` 中取 `N_9d65…` 的 8 个 call，每个 impl 复制一份，按 extent 乘积从大到小排序。
  - 生成命令保存成脚本，和输出放在一起。这只是数据准备，不是测量。
- **H3** `/Users/wangkaijian/YK-Group/Projects/AutoKernel/ir-c-search/proto/ir_study/h100_anchor/tables.py:90-92` 的 staging 错误列表读的是 attention-call 的字段（`r['B']`、`r['Hq']`…）。
  leaf 行没有这些字段，有 call 报错时会触发 KeyError。改成打印 op/ext。
- **B1** `/Users/wangkaijian/YK-Group/Projects/AutoKernel/ir-c-search/scripts/box_setup.sh:30`：从 disable 列表里去掉 `HDIM64`、`HDIMDIFF64` 后重编 FA3。
  记录 FA 的 commit，以及 `flashinfer-python` 和 torch/CUDA/cuDNN 的版本（box_setup 第 19 行会打印 ENV，但没有存进仓库）。

### 5.3 H100 时间估计

| 项 | 估计 | 依据 |
|---|---|---|
| FA3 重编（加 HDIM64 + HDIMDIFF64） | **未知（UNVERIFIED）** | 仓库里没有 FA3 编译时长记录；`box_setup.sh:27` 的注释提到 “~450 instantiations” |
| FlashInfer MLA JIT（仅 L2） | 未知（UNVERIFIED） | `_fa_common.py#L42-L61` 中的 `build_and_load()` |
| 数值验证（§5.4，小形状） | 约 1–2 min（估计） | 形状小，单次调用为毫秒级 |
| 8 行 `fa3_qv` | GPU 计时最慢的 rank 约 5.7 s，总计 11.4 s（**理论值**）；另加约 1 min 固定开销 | forms.log [5] |
| 8 行 `flashinfer_mla`（可选） | 同量级（假设） | 同上 |

依据说明：
- **理论值的前提假设**：形式 A 的 kernel 达到 cuDNN naive 行在同一 h 下的实测速率（h = 128 时 600 TFLOP/s，forms.log [3]）。由此推出 h = 128 时 249 ms/次。实际速率未知。
- 每行 23 次调用：按 harness 协议算出（`calib_micro.py:63-72`、`autokernel/probes/common.py:28-54`），并用已有 math 行的 wall/us 核对过，得 23.2–23.3（forms.log [5]）。
- 固定开销（case 构建 + torchrun）沿用 `nonregional_c5_calls.log` 中的估计 “(+ ~1 min fixed)”。

合计：不算编译，约 3–5 min 的 box 时间。编译时长未知，可能是主要部分。

### 5.4 数值验证计划（写测试前需批准；按 CLAUDE.md 的 User Gate）

- **验证什么**：每个候选 impl 的 runtime 叶子，即测量时走的同一条 `_run_bound_op` 路径，与 math path 在相同 bf16 输入上的数值一致性。属于组件级验证。
- **形状**：
  - 头维保持真实宽度（latent 512、rope 64），因为库对此有约束。small 实例（kv_lora 64、rope 8）达不到库的要求，不能用（`/Users/wangkaijian/YK-Group/Projects/AutoKernel/ir-c-search/proto/ir_study/common/cases.py:39-40`）。
  - 用 `Blocks._tiling` 把 s、s_k 切到 256、1000、4096；h ∈ {1, 16, 128}。
  - 两种调用方式：(i) 整段因果；(ii) query 区间不从 0 开始的 CP 块（`_attention_batched` 的 cp 路径），以及 regional 路径下的对角块和整块。
- **输入**：`randn × 0.25` 转 bf16，与测量 harness 一致（`calib_micro.py:165`）。真实激活的端到端检查要等 C5 能执行之后再做，目前 `execute.py` 主函数只构建 C2（`execute.py:975`）。
- **参考**：`lib.attention_chunked` 在 fp64 下，对同一组 bf16 输入计算（`lib.py:952`，fp64 时保持 fp64）。
- **报告**：out 的 `rel_error`（`execute.py:949-951`）和 max abs，lse 的 max abs；同时报告 bf16 math path 相对 fp64 的误差，作为对照。
- **判据**（照搬库自己的测试规则，不自创）：
  - out：max|lib − ref| ≤ 2·max|pt − ref| + fwd_atol。pt 是 FA3 测试用的同精度 PyTorch 参考（`attention_ref(…, upcast=False, reorder_ops=True)`，`test_flash_attn.py#L229-L242`），fwd_atol = 2·max|bf16 舍入(ref) − ref|，见 FA3 `test_flash_attn.py#L256-L257, #L286`。
  - lse：|Δlse| ≤ 1e-3（rtol 1e-3），见 FlashInfer `tests/attention/test_deepseek_mla.py#L195-L196`。
- **验证不到的**：真实激活分布、h = 128 且 s = 32768 时的数值（显存允许的话，可以额外跑一次 h = 1、s = 32768 的点）。

## 6. 风险与未验证项

| 项 | 状态 | 怎样验证 |
|---|---|---|
| FA3 qv 在 s = 32768、MQA、causal 下的数值 | **UNVERIFIED**（上游测到 4224） | §5.4 加一次 s = 32768、h = 1 的点 |
| FA3 qv 在我们形状下的吞吐 | **UNVERIFIED**；249 ms@h128 只是理论值 | §5.3 的测量本身 |
| FA3 带 HDIM64/HDIMDIFF64 在 CUDA 13.x + torch 2.15 上能否编译 | **UNVERIFIED**；同一工具链编其他 hdim 成功过（`/Users/wangkaijian/YK-Group/Projects/AutoKernel/autokernel/motiv/results/h100x8/libheadroom-20261207/box/headroom_setup.log:203` 为 `ENV 2.15.0+cu132 13.2 0.7.6.post1 8 92600`，随后 FA3_OK） | 在 box 上重编 |
| head-major 的 q_pe view 是否被 FA3 / FlashInfer 接受 | **UNVERIFIED**（源码只要求最后一维连续） | §5.4；不接受就加转置拷贝并计入行内 |
| FlashInfer causal 长 q：正确性、JIT、两段切分的开销 | **UNVERIFIED**（上游 qo_len ≤ 17） | §5.4 与测量 |
| `ak_env` 里的 flashinfer 具体版本 | 未记录（另一个 env 是 0.7.6.post1）；相关代码在 0.7.5–0.7.6.post1 之间一致 | `pip show flashinfer-python`，写进 log |
| `mla_dims` 是否接受 A、拒绝 B/C/D | 只读过代码，没执行过 | 在 CPU 环境上调用 `dispatch.mla_dims`（需批准使用 solve 主机） |
| S1 对序列切分块的定价仍是“整段 × 可见比例 + launch”，不含 regional 的 LSE merge 和区域清零 | 已有的建模假设；换成快 kernel 后，固定开销占比上升，可能低估 CP 块 | 端到端计时：C5 执行器出来以后 |
| 库输出写回 plan buffer 的拷贝没有计入 S1 的非 regional 分支 | 同上 | 同上 |
| 即使用了融合 kernel，形式 A 的 prefill 注意力 FLOP 仍是 naive 的 3.4 倍（2176 对 640 每对每 head） | 理论值；S1 是否会选 A 取决于它省下的通信 | S1 重跑 |
| **保留 math 价的形式** | **B（`N_1705…`，即示例 key）、C（`N_32bd…`）**，不采纳 L3 时还有 **D（`N_ff0c…`）** | 这些形式实际上仍不可选：这是库覆盖的结果，不是静默缩小空间 |

## 7. 待决定

- **D1**：只做 L1（FA3 qv），还是 L1 + L2（FlashInfer，按测量值选更便宜的）？
- **D2**：形式 D 要不要单独定价（L3），还是继续依赖 G′ 中的声明路径？
- **D3**：采用 §4.3 的“表驱动最便宜 impl”（扩展 dispatch 的原则），还是 S-a 的静态顺序？
- **D4**：`capable_impls` 扩展后 IR-0 会多出 roofline 价的候选。接受，还是让 `leaf._op_time` 在 impl 非 None 时也读测量行（这会影响 IR-0 的 aten_flash_prefix 候选价）？
- **D5**：score-part 形式继续按非 regional 定价（8 行/impl），还是以后改成按 piece 定价（需要重新枚举，行数会多得多）？
- **D6**：数值验证放在哪里：`calib_micro.py` 的 `--check` 模式（与测量同一调用路径），还是 GPU 标记的 pytest？两种都需要按 User Gate 先批准。
- **D7**：是否批准在 box 上改 `box_setup.sh` 并重编 FA3（时长未知）？

## 附录 A：读过的库源码（固定版本）

| 库 | 版本 / commit | 读过的文件 |
|---|---|---|
| flash-attention（FA3, hopper 3.0.1） | `c3d14b2d2a112236824c13106848dbfb73d10087`（2026-12-08 main） | `hopper/flash_api.cpp`、`flash_attn_interface.py`、`mainloop_fwd_sm90_tma_gmma_ws.hpp`、`tile_size.h`、`setup.py`、`test_flash_attn.py`、`test_util.py` |
| FlashInfer | v0.7.6 `ebf047a…`；对比过 v0.7.5 `9aa9206…`、v0.7.6.post1 `f0f9df2…` | `flashinfer/mla/_batch_mla/{_wrapper.py,_auto_policy.py,_backends/_fa_common.py,_backends/fa3_backend.py,_backends/_capabilities.py}`、`include/flashinfer/attention/scheduler.cuh`、`csrc/batch_mla_sm90_run.cu`、`tests/attention/test_deepseek_mla.py` |
| FlashMLA | `ba89a3466e9470ad08ab39738d4e7bb66989e1e7`（最后支持 Hopper）；HEAD `98cea9223f942d0dac14e19a7151da860207d169` | `README.md`、`setup.py`、`csrc/api/dense_decode.cpp`、`csrc/kernels/sm90/decode/dense/splitkv_mla.cuh`、`flash_mla/flash_mla_interface.py`、`tests/test_flash_mla_dense_decoding.py` |
| cudnn-frontend | develop `7df9927495c177f77d79e4cb34aed81d0d0bf381`（最新正式 tag v1.34.0） | `docs/operations/Attention.md`、`python/cudnn/sdpa/frost/support/sm90.md`、`pyproject.toml` |
| TransformerEngine | v2.21.0 | `transformer_engine/pytorch/attention/dot_product_attention/utils.py` |

本地副本在 scratchpad 里，只作临时只读用。复现时按上表的 commit 重新 fetch 即可。
