# FractalCurveViT 全链路 7 阶段架构重构与双轨对比闭环设计

- **Author:** Brra1n0
- **Status:** Draft
- **Date:** 2026-12-29

--------------------------------------------------------------------------------

## Overview

本文档定义 `FractalCurveViT` 从图像输入（Patchify / Stem）到损失与训练闭环（Stages 1–7）的不保留 V1 向后兼容架构重构方案、跨阶段解耦契约，以及面向对比实验的分批 TDD 落地计划。文中 `ρ = rope_phys_ratio` 表示物理 RoPE 维度占比，`L_cand` 表示候选四叉树最大深度（默认 `4`，候选节点总数 `N_cand = 340 = ∑_{l=1}^4 4^l`，内部可分裂节点数 `N_active = 84 = 4 + 16 + 64`）。

目标主链路由 7 个阶段构成：

1. **Stage 1（Patchify / Stem 与精确多尺度金字塔）**：使用无 BN/GN 的窄瓶颈二进重叠 DW-Stem 与单次 1D 精确黎曼矩阵投影金字塔。打分流提取树可消解二阶矩正交 ANOVA 统计，嵌入流通过可选共享残差卷积、`RMSNorm` 与 32 态 `FractalFrameFiLM` 输出 340 个候选表征。
2. **Stage 2（构造性四叉树划分与反事实 `STE-2c`）**：强制 `K = 4 + 3m` 不重叠前缀闭合划分（边界退化态 `m = 0` / `N_active` 短路），经低秩 `RegionScorer`、3 参数 2D $D_4$ 对称平滑、2 步 `LogMeanExp` 回传、解耦探索噪声与 6 步 Safeguarded Newton-Bisection-IFT 选叶。训练期通过只读 `Block[0]` 探测执行 `≤ 3` 跳望远镜反事实 `STE-2c`。
3. **Stage 3（序列前置混合插件清理）**：删除 `pattern_encoder.py`、`use_pattern_plugin` 与 Z-order `hilbert_index`，使 Hilbert 有序叶序列直入 `Block[0]`。
4. **Stage 4（8 态 $D_4$ Dual RoPE 与多根森林测地偏置）**：统一使用 `rope_phys_ratio`（`ρ`）配置物理与拓扑 RoPE 子空间，并在块外单次预计算 340 候选静态几何。拓扑 RoPE 采用 8 态完备 $D_4$ 状态机、零均值对称格雷码基角与乘性频率调制，并可选多根森林测地 ALiBi。
5. **Stage 5（Transformer 主干）**：采用全链路无偏置 `RMSNorm`、`bias=False` 投影与 `valid_mask (d ≥ 0)` 残差回写。配合分场无参 `QK-RMSNorm`、深度自适应通道级 `LayerScale`、`cls_std = 0.02` 注入与默认 `SwiGLU`。
6. **Stage 6（Pooling 与 FP32 分类头）**：删除 `pool="weighted"`、`pool="mean"`、`AlphaModulator` 与 `LogitsClamp(±10)`，收敛为 `pool ∈ {"cls", "measure"}`。`"measure"` 采用 4 组球面低秩 Radon-Nikodym 对数测度池化与同伦退火，过 `fc_norm` 后入 FP32 `Linear`。
7. **Stage 7（纯任务损失、三级参变量训练契约与双轨基准）**：移除旧 `R12AuxLoss`，`train_step` 仅优化纯任务损失。建立 `TrainConfig (T1)` → `derive_step_schedule (T2)` ← `constants.py (T3)` 调度闭环、完备 `build_param_groups` 二分、纯参数 `ModelEMA` 与 `eval_step` 硬树几何遥测。

实验评估采用**双轨对比架构**：**Track A** 在 `FractalCurveViT` 同壳内完成单变量可控消融（接口优先保障分形架构设计），**Track B** 在独立 `benchmarks/` 目录实现标准 `ViT-P16` 与 `ConvStem-ViT-P16` 做端到端对标。双尺度锚点为 `Tiny-ImageNet (64×64)` 与 `ImageNet-100 (224×224)`，按 Iso-Param 与 Accuracy vs（参数量、Token 预算 / FLOPs、BF16 吞吐、峰值显存）帕累托前沿评测，并固定 Iso-Token（`K=64` vs `8×8=64`）与标准 `ViT-P16 (196 tokens)` 两组对照锚点。

## The Problem

> **数值出处说明**：本节及 `Alternatives Considered` 中的原型数值来自重构前独立 `float64` 数值仿真复测，将在 Phase 0/1 完成后由归档仓库实测输出取代。

现有 25 个源码模块虽通过了重建基线单测与 Dynamo 图断裂检查，但逐阶段形式推导与 `float64` 数值复算暴露了以下阻断端到端闭环与公平对比实验的架构、数学与工程缺陷：

1. **Stage 1（Stem / FPN / Embed）**：
   - `SharedConv` 与未归一化的满通道 `9D²` `fpn_conv` 在 `D=384`、`224×224` 下 Stem 计算量过高（`2109.8M MACs`，较窄瓶颈 DW-Stem 高 `13×`），且 `BatchNorm2d` 在跨分辨率推理时发生统计漂移。
   - `2×2 grid_sample` 存在混叠与邻格串扰（`224×224 d=1` 相对黎曼真值误差达 `828.01%`，`64×64 d=4` 仍有 `47.42%` 串扰）；PyTorch `adaptive_avg_pool2d` 在 `56→16` 非整除边界重复计入像素（`224×224` 误差 `25.96%–47.58%`）。
   - 现行 DAFM（Depth-Aware Feature Modulation）置于 Pre-LN 之前，各向同性深度缩放被 `LayerNorm` 抵消（残差流响应比恒为 `1.0000`）；`use_embed_rope` 在 `QKV` 投影前施加分形旋转，破坏 P2 祖先抵消（内积差 `0.7745`）并造成四象限同特征首频对 `100%` 相消。
   - 若在 `64×64`（`H'=16`）直接计算亚叶级像素二阶矩，与 `224×224` 相比 `d=3` 内部节点的 `g_wit` 会出现 `-8.50` 对数单位悬崖偏移。

2. **Stage 2（候选划分与 STE 梯度流）**：
   - 扁平 Top-64 允许父子同时入选，与 A4 `L_tree`（`parent ≥ child`）冲突：选出 16 个分散 `d=4` 叶平均需绑定 29.06 个粗祖先，占据 `45.06 / 64` 槽位。
   - `HilbertScoreSmoother` 对 340 个跨尺度节点混排做 1D 卷积，跨尺度错配邻居占比 `100%`；即便是逐层 1D Hilbert `k=5` 仍存在 `52.02%` 的 `90°` 旋转 $D_4$ 等变误差。
   - `1.5-entmax` 含 `2D²` 参数（`D=384` 时 `295K`，违背 A6 `<10K`），且在 `N=84, m=20` 下支撑集坍缩至 `4.79–10.62` 个节点，全树 `87.4%–94.3%` 梯度为零。
   - Pre-Norm `tokens * sel_ste` 穿过 `Block[0].norm1` 后梯度衰减 `10⁻⁵`；基于 `p_leaf = p_parent * (1 - p_self)` 的乘性或 Attention Key/Value STE 会产生梯度反号，在合成偶极分类基准上目标分裂召回率从随机 `25.0%` 跌至 `1.0%`。

3. **Stage 3 & Stage 4（Pattern 插件、Dual RoPE 与树偏置）**：
   - `pattern_encoder.py`（`6D²` 参数，误用深度分桶 Z-order `hilbert_index`）在变深度四叉树下承受 `64×` 相邻面测度跨度；远处恒值背景 `1→4` 中性分裂会对未触碰前景引入 `21.08%` 扰动，并破坏 `STE-2c` 雅可比对齐。
   - `Cartesian2DRoPE` 的 `grid_scale=64.0, theta=1000.0` 在 `d=4` 单格位移相位跳变达 `4.0 rad > π`（Nyquist 混叠折返）；`L_cap=6` 在 `L_cand=4` 下导致 `25%` 注意力头维度永久闲置。
   - `core/constants.py` 中 `NEXT_DIR_TABLE` 与 `GEOM_MAP_TABLE` 混接了非同构的 $C_4$ 与 $V_4$ 群，与 `curve_hilbert.py` 不同构（`16×16` 步进中出现 15 次 `π` 反相跳变）。
   - 未激活子空间置 `R_l = I` 引发粗尺度伪高相似（对角异象限 `d=1` 根相似度高达 `+0.7463`）；按深度索引的加性 `delta_theta[d]` 令 `delta_theta[0]` 成为死参数并破坏跨深度 P2；改按层索引的加性 `delta_theta[l]` 在活跃 Patch-Patch 对上梯度恒为 `0`。
   - 对角线清零的 `lca_attention_bias` 引发自注意力抑制与 C3 尺度等变破缺；`vit_baseline_config()` 默认 `rope_mode="none"` 且无 `pos_embed`，基线退化为置换不变点集。

4. **Stage 5 & Stage 6（Transformer 主干、池化与分类头）**：
   - 主干 `LayerNorm(bias=True)` 与 `qkv/proj(bias=True)` 在 12 层后把零化 padding 污染至 `L2 = 1.9680`。
   - 联合 Pre-RoPE `nn.RMSNorm(dim_head)` 叠加 Haar 重标定后，在 `1/f` 低频谱下 `d=1` 能量峰值达 `3.0968×`，且逐元素权重破缺 $SO(2)$ 各向同性（`88.89%` 漂移）。
   - `_residual_gate` 离散深度表在 `K=196`（`m=64 > 63`，其中 `63 = 3 × (1 + 4 + 16)` 为至少保留一个未分裂 `d=1` 叶子的最大内部分裂数）时，由鸽巢原理必然令 `d=1` 叶数 `count(d=1) ≡ 0`，在 `DDP(find_unused_parameters=False)` 下确定性崩溃；`LayerScale` 若取 `1e-2` 会把第 12 层 CLS 图像敏感方差压至 `1.47%` 并将 `STE-2c` 梯度削弱 `15.1×`。
   - `AlphaModulator` 在 `K = 4 + 3m` 下 `H/H_max` 被固定在 `[0.750, 0.961]`（`K=196` 时 `[0.975, 0.990]`）且对推理 `argmax` 零影响；`LogitsClamp(±10)` 在 FP32 损失岛内制造零梯度死区；`token_mean` 在中性背景细分下漂移 `91.41%`，纯 `area_mean` 则令 `N_eff` 坍缩至 `5.30`。

5. **Stage 7（损失、训练闭环与诊断）**：
   - 旧 `R12AuxLoss` 的 `L_tree` 与构造性前缀闭合冲突，`L_skew` 存在 `min_level=0 vs 1` 错位且在固定预算 `K = 4 + 3m` 下失去前提。
   - 退火温度 `τ` 同时除进软符号链与 Newton 松弛，导致 `eval()` 确定性 Top-20 树在 `τ=1.0` vs `0.3` 之间发生 `98.0%` 翻转（违背 A2），且终态中位 IFT 权重衰减 `64.4×`。
   - `training.py` 的字符串子串 `no_decay` 规则遗漏 2D `nn.Embedding.weight`（如 `depth_bias`）；`dynamic_grad_clip_norm(lr, 3e-4)` 引入非公平裁剪阈值；朴素 EMA 平滑退火 buffer 导致终态 `measure_beta` 滞留 `0.8146 < 1.0`。
   - 软边际分裂熵无法区分零信号打分器（`45.38`）与健康自适应模型（`45.40`）；遗留 `shape_stabilizer.py`、`cls_attention.py` 与新架构失配；缺乏隔离的 Track B 对标脚本。

## Goals

### 核心库闭环目标（Batch 1–5）

- **G1（精确空间与拓扑代数）**：全分辨率（`64/224/384`）精确黎曼投影相对误差 `≤ 1e-15`；树可消解二阶矩消除 `224↔64` 的 `g_wit(d=3)` 悬崖偏移（`log1p` 配合 `torch.where(d_R < active_max_t - 1, g_wit, 0.0)` 归零误差）；8 态 $D_4$ 状态机与 `curve_hilbert.py` 在 `L=1..6` 下误差为 `0 / 4096`；零均值对称格雷码基角消除 CLS 左上角偏置与零角退化路径。
- **G2（构造性四叉树与 A1–A6 闭环）**：`K = 4 + 3m` 构造性满足前缀闭合违规率 `0.00%`、叶数恒等于 `K`、覆盖面积恒等于 `1.0`；自适应 Newton-IFT 合法域限定为 `m ∈ [1, N_active - 1]`（默认 `L_cand=4`、`N_active=84` 时覆盖 `K ∈ {64, 130, 196}` 等，上限 `K=253`），边界退化态 `m = 0 (K=4)` 与 `m = N_active (K=256，即 Uniform 16×16)` 短路跳过 Newton-IFT 直接输出全 `0` / 全 `1` 硬掩码；`RegionScorer` 满足 A6 参数预算（`< 6.5K` / `< 10K`）；前置单位标准差 Logistic 探索噪声 `noise_scale` 与 Newton 松弛温度 `newton_tau` 解耦，达成 `eval()` 跨温度 Top-`m` 树翻转率 `0.0%`（A2）；合成中心凹偶极基准下 `STE-2c` 目标分裂召回率 `> 90%`。
- **G3（主干稳定、池化统一与跨阶段解耦）**：分场活跃无参 `QK-RMSNorm` 在任意权重谱下达成逐向量确定性 P1 保范（`||q_hat||² / d_h = 1.0 ± 1e-6`），乘性 `Δω` 达成跨深度 P2 祖先零误差抵消；森林测地 ALiBi 达成含 CLS 下的 C3 尺度等变；`LayerScale` 初值 `γ_0(L) = 1 / √(2L)` 与有效 `cls_token` 注入标准差 `cls_std = 0.02` 成对绑定；全 12 层 Padding 范数保持 `0.0`；`pool="measure"` 在 `β=1.0` 下达成 `1→4` 中性背景分裂零漂移；`Block[0].probe_child_weights`（`@torch.no_grad()`、差分 `.detach()`、`pool="measure"` 使用 `Block[0]` 前置因果查询）与真实 Attention 前向误差 `< 1e-6`（FP32）/ `< 1e-14`（FP64）；`DDP(find_unused_parameters=False)` 下全参数均有非空梯度。
- **G4（工程硬约束与三级参变量契约）**：整模型与全热路径 `torch._dynamo.explain` 达成 `graph_break_count == 0` 且两轮多分辨率切换无新增重编译；热路径零 `.item()` / `.tolist()` / CUDA 同步；FP32 数值岛覆盖 ANOVA 二阶矩、条件对数链、Newton-IFT、Dual RoPE 旋转核与分类头/损失；维持 `core → models → utils → training` 单向分层 DAG 与 `T1 / T2 / T3` 契约（含 `TrainConfig`、`TrainStepSchedule` 与完备参数二分）。

### 双轨实验脚手架目标（Batch 6，隔离于 `benchmarks/`）

- **G5（双轨可复现对比与硬树诊断）**：在 `Tiny-ImageNet (64×64)` 与 `ImageNet-100 (224×224)` 上实现 Track A 同壳单变量消融（Iso-Token `K=64` vs `Uniform 8×8`、`ρ = rope_phys_ratio ∈ {0.0, 0.25, 0.50, 0.75, 1.0}`、各可选开关）与 Track B 独立标准 `ViT-P16` / `ConvStem-ViT-P16` 帕累托对标（Acc vs Params、Tokens/FLOPs、BF16 吞吐、VRAM）；提供 `Clean` / `Standard Mixup+CutMix` / `Dyadic-4×4 CutMix` 三档数据增强；`eval_step` 输出硬树 `Hard_Pairwise_IoU`、只读 `Depth-Stratified Spatial KL`、3 阶精确树背包 DP `η_bet`、`N_eff` 与剖分叠加可视化。
- **G6（跨分辨率与弹性预算专项）**：支持单权重 `224×224` 模型零样本跨分辨率推理 `64↔128↔224↔384`，并在与 Phase 2 紧致静态 `K` 帕累托主表隔离的 Phase 3 专项中支持 `K_max=196` Zero-Recompile Masked Elastic-`m` 训练与动态 `K` 评测。Phase 3 掩码训练仅汇报单权重动态预算精度曲线，吞吐与显存帕累托前沿严格以 Phase 2 紧致静态 `K`（无尾槽填充）口径为准，不混报 `O(196²)` 掩码延迟。

## Non-Goals

- **不保留 V1 向后兼容**：删除 `models/pattern_encoder.py`、`models/hilbert_entmax.py`、`models/alpha_modulator.py`、`core/measure_auxiliary_loss.py`、`utils/shape_stabilizer.py`、`utils/cls_attention.py`，同时移除 `use_embed_rope`、`embed_phys_dim`、满通道 `fpn_conv`、`forward(images, split_results)`、`forward_image`、`forward_image_adaptive`、`_dynamic_roi_align`、`_interpolated_pool`、`sampling_ratio`、`use_value_ste_gate`、`enable_grad_firewall`、`pool="weighted"`、`pool="mean"`、`split_probs`、`LogitsClamp`、`dynamic_grad_clip_norm` 及对应孤儿常量。
- **本轮对比实验不纳入非 2 幂分辨率基准**：精确黎曼投影与两级复合 `D4-PseudoHilbertCurve` 元数据交接 `(cx, cy, root_id, init_dir, chirality)` 在架构上保留非 2 幂兼容接口，但本轮对比主表暂缓非 2 幂多根输入评测。
- **不强行扭曲核心抽象以迎合单模块外嵌消融**：与四叉树/Hilbert 强耦合的模块在 Track A 按簇对照或在 Track B 端到端对标；存在接口兼容性冲突的单项外嵌消融一律暂缓。
- **核心库与基准脚本严格物理隔离**：Batch 1–5 仅修改 `src/fractal_curve_vit/`、`tests/` 与文档；Batch 6 的数据集加载器、Track B 标准 `ViT-P16`、`Dyadic-4×4 CutMix` 与实验运行脚本全部位于 `benchmarks/`，严禁被 `src/` 依赖。
- **不在训练步引入辅助损失**：`train_step` 固定为纯任务损失；Depth-Stratified Spatial KL 仅作为 `eval_step` 只读验证遥测，不进入反向传播。
- **当前设计文档阶段不直接修改源码**：本文件冻结前不修改任何 `.py` 文件。

## Open Questions

全部 7 阶段模型架构与跨阶段契约已在前期逐轮讨论中收敛；以下条目仅为**待实验阶段确认的经验性问题**：

- **Question 1（Phase 1 可选开关默认态）**：`DivisiveRMS2d`、金字塔共享残差卷积 `α_fpn`、32 态 `FractalFrameFiLM`（`off` / `depth_only` / `fractal_frame`）、多根森林测地 ALiBi（`use_tree_bias`）、注意力测度斜率 `μ_h` 与 `pool="cls"` vs `pool="measure"`（`p_homotopy=0.30`）各自在 `Tiny-ImageNet (64×64)` 上的真实精度与吞吐净收益尚待 Phase 1 消融实测确定。Phase 1 后裁剪准则：凡在 Tiny-ImageNet 上未能提升 Top-1 精度或改善效率帕累托前沿的可选开关，应予移除或默认保持关闭。
- **Question 2（Track A `SwiGLU vs GELU` 方差对齐口径）**：Phase 1 是否同时记录默认 Kaiming `GELU`（`align_gelu_variance=False`）与 `w_out` 按 `1/√3.5` 对齐步 0 输出方差的 `GELU`（`align_gelu_variance=True`）两组对照。
- **Question 3（V1 对照门禁退场结论）**：已确定在 Batch 5 退场 `tests/review/L2_math_equivalence/verify_v1_v2_equivalence.py`，由基于第一性原理的新 L2 数学不变性门禁替代。

## Critical User Journeys (CUJs)

### CUJ 1: Phase 0 开训前 CI 红线门禁

- **Given**: Batch 1–5 完成，工作区安装 `torch==2.12.1` 与 `pytest`。
- **When**: 运行全量 `uv run pytest`、L3 图完整性脚本与 L4 零同步审查脚本。
- **Then**: 所有数学不变性断言（黎曼 `≤ 1e-15`、ANOVA 正交分解、$D_4$ LUT `0/4096`、`eval()` `τ` 翻转率 `0.0%`、P1 逐向量确定性保范、P2 跨深度 `0.0`、Padding 全 12 层 `0.0`、参数二分完备性）、`test_ste2c_probe_contract.py` 4 条防漂移门禁（含 `STE-2c` 偶极召回 `> 90%` 与探测/前向等价 `< 1e-6`）、`DDP(find_unused_parameters=False)` 梯度检查、以及 `torch.compile` 双池化模式 `graph_break_count == 0` 全部通过。

### CUJ 2: Track A 同壳单变量消融（`Tiny-ImageNet 64×64`）

- **Given**: Phase 0 门禁全部通过，`Tiny-ImageNet` 数据就绪，`ViT-Tiny` 级配置（`D=192, H=3, d_h=64, L=12`）。
- **When**: 在统一 AdamW + Warmup-Cosine + RandAugment + Label Smoothing + 纯参数 EMA 配方下依次运行 `A0: Uniform(8×8=64, ρ=1.0)`、`A1: Fractal(K=64, ρ=1.0)`、`A2: Fractal(K=64, ρ ∈ {0.0, 0.25, 0.50, 0.75, 1.0})`（`ρ = rope_phys_ratio`）、`A3` 单变量开关消融与 `A4: Uniform(16×16=256, ρ=1.0)`。
- **Then**: 每组实验均由 `eval_step` 输出 Top-1/Top-5、硬分裂 `Hard_Pairwise_IoU`、只读 `Depth-Stratified Spatial KL`、3 阶精确树背包 DP `η_bet`、叶深度直方图、`N_eff`（`measure` 模式）及参数量/MACs/吞吐/显存，形成可归因的单变量消融表。

### CUJ 3: Track A + Track B 双轨帕累托主对标（`ImageNet-100 224×224`）

- **Given**: `benchmarks/` 内的独立标准 `ViT-P16` 与 `ConvStem-ViT-P16` 就绪，与 `FractalCurveViT` 共享完全相同的训练/增强（`Clean`、`Standard Mixup+CutMix`、`Dyadic-4×4 CutMix`）与评测引擎。
- **When**: 在 `ViT-Tiny` 与 `ViT-Small`（`D=384, H=6, d_h=64, L=12`）规格下运行紧致静态 `K ∈ {64, 130, 196}` 的 `FractalCurveViT`、`Uniform(64, 256)` 与 Track B `ViT-P16 (196 tokens)`。
- **Then**: 生成 Iso-Param 与 Accuracy vs（Params、Tokens/FLOPs、BF16 吞吐、VRAM）帕累托前沿报告，并导出一组验证集四叉树剖分框叠加可视化图像。

### CUJ 4: 单权重零样本跨分辨率与隔离式 `K_max=196` 弹性预算评测

- **Given**: Phase 2 产出的 `224×224 (K=64)` 权重，以及 Phase 3 专项训练的 `K_max=196` Masked Elastic-`m` 权重（与 Phase 2 主表严格隔离）。
- **When**: 将 `224×224` 权重零样本加载并在 `64×64 / 128×128 / 224×224 / 384×384` 上推理（同时在 `K ∈ {64, 130, 196}` 下测 `strict=True` 动态外推），并将 Masked Elastic-`m` 权重在 `m_eff ∈ {20, 42, 64}`（`K_eff ∈ {64, 130, 196}`）下推理。
- **Then**: 无形状错误，重编译次数为 0，输出跨分辨率零样本精度曲线与弹性预算单权重精度曲线，并验证 `measure` 池化模型在 `canonical_eval()`（`measure_beta=1.0, noise_scale=0.0`）下的中性分裂稳定性。

## Technical Plan (Architecture)

本节定义全链路 7 阶段的冻结数学契约、依赖倒置边界、数据流与三级参变量训练契约。

### 术语与公理速查

公理编号裁定权威见 [AXIOM_REFERENCE.md](file:///home/brra1n0/.gemini/antigravity/worktrees/fractal-curve-ViT/patchify_stem_ablation_plan/docs/AXIOM_REFERENCE.md)：

- **A1–A6**：实现公理（A2：评估态确定性；A4：`L_tree` 前缀单调；A6：`RegionScorer` 参数预算 `< 10K`）。
- **G1–G6**：几何树公理（严格四叉树不重叠前缀闭合覆盖、`K = 4 + 3m`、叶面积守恒 `∑ 4^{-d_v} = 1`）。
- **P1 / P2**：P1 为逐向量确定性保范（`||q_hat||² / d_h = 1.0`）；P2 为跨深度祖先子空间零误差抵消。
- **C3 / C4**：C3 为尺度等变性；C4 为拓扑子空间整除约束 `topo_dim % (2 * L_active) == 0`。
- **R12**：旧版 `R12AuxLoss` 辅助损失族（本方案移除）。
- **CLT**：中心极限定理（Central Limit Theorem），用于解释跨尺度池化方差差异。
- **`active_max_t`**：运行态有效最大深度，`clamp(min(L_cand, compute_max_level((H, W), 4)), 1, L_cand)`。
- **`N_active_eff` / `m_eff`**：`N_active_eff = sum(active_internal_mask)`；运行态预算 `m_eff = clamp(m_eff_in, 0, N_active_eff)`。
- **`DivisiveRMS2d(x)`**：局部均方根归一化，`x / sqrt(avg_pool2d(x², 3, 1, 1) + τ²)`，其中 `τ = softplus(τ_raw) + EPS`，初值 `DIVISIVE_RMS_TAU_INIT = 0.25`。
- **`q_loc` / `r_i`**：`q_loc` 为局部 Hilbert 象限路径序列；`r_i` 为节点所属根编号（单根 2 幂下恒为 `0`）。
- **中性分裂**：恒值区域发生的 `1→4` 细分分裂（理想情况下不改变前景表征或测量值）。

### 整体编排与依赖倒置架构

`FractalCurveViT` 作为 L4 唯一编排根，独占持有持久化 `0-D float32` buffer `measure_beta`（仅 `pool == "measure"`）与构造期预计算的 340 候选静态几何 `static_cand_geom`。`HilbertOptimalSplitter` 与 `RadonNikodymMeasurePool` 相互解耦，不持有 `Block[0]` 引用或双份 `measure_beta`。

统一前向入口签名：

```python
FractalCurveViT.forward(
    self,
    images: Tensor,
    *,
    m_eff: Tensor | None = None,
    return_diagnostics: bool = False,
) -> Tensor | tuple[Tensor, TrainingStats]
```

其中 `m_eff` 为可选 `0-D int64` 张量（默认静态 `m_budget`，内部夹紧至 `[0, N_active_eff]`，余槽自动沉底标记 `leaf_depths = -1`，由全 12 层 `valid_mask (d ≥ 0)` 零化隔离）。

```text
images [B, 3, H, W] (channels_last), m_eff: 0-D int64 | None = None
  │
  ▼
FractalCurveViT (L4 唯一编排根 & 唯一持有 0-D buffer `measure_beta`)
  ├─ 1. patch_embed(images, active_max_t)
  │       ├─ DW-Stem (无 BN/GN, 可选 DivisiveRMS2d) ──► shared_features [B, D, H/4, W/4]
  │       ├─ 单次 1D 精确黎曼投影 einsum(P_H, F, P_W) → 16×16 顶层 → 3× avg_pool2d(2, 2)
  │       ├─ [打分统计流, FP32 岛] 树可消解二阶矩 S_tree^(L_cand)=||μ^(L_cand)||² → (e_hat, g_bet, g_wit)
  │       └─ [语义嵌入流] 可选共享残差 DW-Sep Conv3×3 (α_fpn) → 340 节点 RMSNorm(D)
  │            → Post-RMSNorm 32 态 FractalFrameFiLM (nn.Embedding(32, D)) ──► x_all [B, 340, D]
  │
  ├─ 2. splitter(polar_stats, active_internal_mask, m_eff)
  │       (纯树决策模块：零 Block[0] 引用、零 measure_beta 引用)
  │       └─► SplitDecision(selected_idx [B, K], leaf_depths [B, K], p_split [B, 84], is_split [B, 84], l_split [B, 84])
  │
  ├─ 3. static_cand_geom (persistent=False 静态 buffer：340 节点 cx_cy, (cos_phi, sin_phi), q_loc, depths, root_id)
  │       ├─ 切片 84×4 子节点静态几何视图 ──► child_geom
  │       └─ .gather(selected_idx) ──────────► leaf_geom (12 层共享复用)
  │
  ├─ [if self.training and self.splitter_type != "uniform" and not boundary_short_circuit:]
  │   ├─ 4. blocks[0].probe_child_weights(x_ch.detach(), child_geom, probe_tokens.detach(), prior_w)
  │   │       (@torch.no_grad() 纯只读探测，复用 Attention 私有核 _head_tau / _prepare_qk)
  │   │       └─► w_ch [B, 84, 4] (逐头 softmax 后沿 H 维 mean(dim=1))
  │   │
  │   └─ 5. attach_ste2c_counterfactual(x_all, decision, w_ch)
  │           (纯张量无状态桥接，≤3 跳望远镜差分，差分向量 .detach())
  │           └─► x_tilde [B, K, D] (前向 ||x_tilde - x_leaves||_inf == 0.0)
  │  [else: x_tilde = x_leaves (零探测开销)]
  │
  ├─ 6. blocks[0..L-1](tokens, leaf_geom, valid_mask, tree_geodesic_bias)
  │       (标准主干前向，零 STE 侵入；全链路无偏置 RMSNorm + bias=False 投影)
  │       └─► hidden [B, S, D]  (pool="cls": S=1+K; pool="measure": S=K)
  │
  └─ 7. 分类头 (FP32 岛)
          ├─ pool="cls":     final_norm(RMSNorm) → hidden[:, 0] → FP32 Linear(D, C)
          └─ pool="measure": RadonNikodymMeasurePool(hidden, leaf_depths, beta=self.measure_beta)
                             → fc_norm(RMSNorm) → FP32 Linear(D, C)
```

### 跨阶段解耦契约与防漂移门禁

1. **`ManifoldNativeAttention` 私有核共享**：`forward` 与 `FractalTransformerBlock.probe_child_weights` 强制共用私有方法 `_head_tau()` 与 `_prepare_qk(u, geom, query_only=...)`，确保 `forward` 与探测路径复用同一 QK 计算核，降低两者实现漂移风险。
2. **`FractalTransformerBlock.probe_child_weights` 只读契约**：标注 `@torch.no_grad()`，接收已 `.detach()` 的 `x_children [B, 84, 4, D]`、切片 `child_geom`、`probe_tokens [B, 1|K, D]` 与可选 `probe_prior_weights [B, K]`。因 `ManifoldNativeAttention.qkv` 为 `bias=False` 严格线性（`∑_k w_k (W_Q u_k) ≡ W_Q(∑_k w_k u_k)`，FP64 误差 `8.88e-16`），`pool="measure"` 下先计算 `u_agg = einsum("bk,bkd->bd", prior_w, u_pr).unsqueeze(1)`，与 `pool="cls"` 共用同一 `_prepare_qk(u_agg, FractalGeometry.cls_sentinel(), query_only=True)` 路径（保持全局未旋转标架 `R_probe = I`，并省去 `K×` 次 Q 投影）。多头归约规则：逐头 `softmax(dim=-1)` 得 `[B, H, 84, 4]` 后沿 `H` 维取算术均值 `mean(dim=1)` 得 `[B, 84, 4]`。保留直接调用 `blocks[0].probe_child_weights`（不引入单实现 `Protocol`）；保证零参数梯度写入、零 buffer 变更、零 hook 触发、`graph_break_count == 0`。Phase 0/1 补充核验 `pool="measure"` 下 `R_probe = I` 探针梯度与 RoPE 旋转叶注意力梯度的相关性。
3. **`measure_beta` 根部 SSOT 与静态 340 候选几何复用**：仅 `FractalCurveViT` 在 `pool=="measure"` 时注册唯一持久化 `0-D` buffer `measure_beta`，由 `apply_step_schedule(schedule)` 唯一写入；340 候选 `(cx, cy)`、`(cos_phi, sin_phi)`、`q_loc` 与 `depths` 构造期一次注册为 `persistent=False` 静态 buffer，同时供给 `child_geom` 切片与 12 层 `leaf_geom` 聚集。
4. **4 条自动化 CI 门禁（`tests/math_invariance/test_ste2c_probe_contract.py`）**：
   - 同源精确微分等价门禁（误差 `< 1e-6` FP32 / `< 1e-14` FP64）：`pool="cls"` 下直接比对 `probe_child_weights` 与真实 `blocks[0].attention.forward` 中第 0 行（`CLS`, `d=0`, `R=I`）对 `[c_0, c_1, c_2, c_3]` 的条件 softmax 权重；`pool="measure"` 下将虚拟 `d=0 (R=I)` 聚合查询 `u_agg = ∑_k prior_w[k] · norm1(x_leaves)[k]`（绑定 `FractalGeometry.cls_sentinel()`）前置拼接至 `[u_{c_0}, u_{c_1}, u_{c_2}, u_{c_3}]` 后运行真实 `blocks[0].attention.forward`（4 兄弟同深度 `d_c = d_u + 1` 使 `-μ_h · d_c · ln 4` 在 softmax 中恒等抵消，`d_forest(d=0, c_q) ≡ 0`），比对第 0 行条件权重与 `probe_child_weights`。
   - 前向零扰动与 `Block[0]` 零伪梯度门禁（`||x_tilde - x_leaves||_inf == 0.0`，单独反传 `STE-2c` 分支时 `blocks[0]` 全参数梯度为 `None`/全 `0`）。
   - 2 跳孙代偶极根梯度门禁（拦截退化回逐跳差分）。
   - 双池化模式 `torch.compile` 单图零副作用门禁（`graph_break_count == 0` 且两轮多分辨率切换无重编译）。

### Stage 1：窄瓶颈二进重叠 DW-Stem 与精确黎曼金字塔

1. **DW-Stem（零 BN/GN、零跨分辨率统计漂移）**：
   - `H → H/2`: `Conv2d(C → D/4, k=3, s=2, p=1, bias=True) + GELU`，可选单层局部稳幅 `DivisiveRMS2d(τ_0=DIVISIVE_RMS_TAU_INIT)`（`τ` 可学习且受 `softplus` 下界保护）。
   - `H/2 → H/4`: `DWConv2d(D/4, k=3, s=2, p=1)` → `PWConv2d(D/4 → D, k=1)` + 残差 `DWConv2d(D, k=3, s=1, p=1)` → 输出保持线性幅值的 `shared_features [B, D, H/4, W/4]`。
2. **精确黎曼金字塔（Exact Dyadic Riemann Pyramid）**：
   - 构造 1D 精确分式重叠投影矩阵 `P_H ∈ R^{2^L_cand × H'}`、`P_W ∈ R^{2^L_cand × W'}`（满足每列单位分解常数守恒）。
   - 对 `shared_features` 执行**单次** `torch.einsum("ih,bdhw,jw->bdij", P_H, F, P_W)` 得顶层 `μ^(L_cand)`（`16×16`），再逐级 `F.avg_pool2d(..., 2, 2)` 递推得 `8×8, 4×4, 2×2`（全分辨率误差 `≤ 4e-16`）。
3. **打分统计流（FP32 岛，树可消解二阶矩 ANOVA）**：
   - 顶层二阶矩定义为 `S_tree^(L_cand) = ||μ^(L_cand)||_2^2`，向粗层 `avg_pool2d(2, 2)` 递推得 `S_tree^(l)`（省去对 `F.square()` 的第二次黎曼投影，消除 `224↔64` 的 `g_wit(d=3)` 悬崖）。
   - 正交方差分解（FP32，`clamp(min=0.0)` 防相消）：`σ²_between(l) = avg_pool2d(||μ^(l+1)||², 2) - ||μ^(l)||²`，`σ²_within(l) = avg_pool2d(S_tree^(l+1) - ||μ^(l+1)||², 2)`。
   - 单图根能量 `E_0 = mean_{d=1}(S_tree^(1)) / D + ε`，使用 T3 常量 `ANOVA_SNR_SCALE = 0.01` 构造尺度不变非负平滑特征：
     - `e_hat(R) = ln(1 + (||μ_R||² / D) / (ANOVA_SNR_SCALE · E_0))`
     - `g_bet(R) = ln(1 + (σ²_between(R) / D) / (ANOVA_SNR_SCALE · E_0))`
     - `g_wit(R) = torch.where(d_R < active_max_t - 1, ln(1 + (σ²_within(R) / D) / (ANOVA_SNR_SCALE · E_0)), 0.0)`（`< active_max_t - 1` 保证仅在至少还有一层细分统计时激活）。
4. **语义嵌入流（Post-RMSNorm 32 态 `FractalFrameFiLM`）**：
   - 可选跨层共享零初始化残差卷积 `F^(l) ← F^(l) + α_fpn · PWConv(DWConv3×3(F^(l)))`（`α_fpn` 初始 `0.0`）。
   - 整池 340 节点统一执行无偏置 `RMSNorm(D)`（消除跨尺度 `30×` CLT 方差差并严格保零）。
   - 按离散分形标架索引 `s_i = 8 * (d_i - 1) + d4_state_i ∈ [0..31]`（其中 `d4_state_i` 为下降 `d_i` 层后的 post-step $D_4$ 状态）查 `nn.Embedding(32, D)` 表（`film_delta_gamma` 与 `film_beta` 零初始化，由 `isinstance(mod, nn.Embedding)` 自动归入 `no_decay`），输出 `x_i = ((1 + Δγ_{s_i}) ⊙ RMSNorm(f_i) + β_{s_i}) · 1[d_i ≥ 1]`。单根 2 幂标准 Hilbert 曲线从 `init_state = e` 出发仅生成 4 元子群 $V_4 = \{e, \text{Ref}_{\text{main}}, R_{180}, \text{Ref}_{\text{anti}}\}$（`d=1` 触达 3/8 态，`d=2..4` 各触达 4/8 态，全树合计 `15 / 32` 行可达，其余 `17 / 32 = 53.12%` 行结构性零梯度）；详见 `Risks & Mitigations`。
   - 移除 `use_embed_rope`、`embed_phys_dim`、`fpn_conv` 满通道列表、遗留 `forward(images, split_results)`、`forward_image`、`_dynamic_roi_align`、`_interpolated_pool` 与 `sampling_ratio`。

### Stage 2：构造性严格四叉树划分（`K = 4 + 3m`）与 `STE-2c`

1. **预算契约与边界短路**：
   - 默认 `CAND_MAX_LEVEL_LIMIT = 4`（总候选 `N_cand = 340`，内部可分裂节点 `N_active = 4 + 16 + 64 = 84`）。构造期强制校验 `(K - 4) % 3 == 0`（`m = (K - 4) // 3`）。
   - Safeguarded Newton-IFT 仅在严格内部域 `0 < m_eff < N_active_eff` 求解（默认 `L_cand=4` 时覆盖 `K ∈ {64, 130, 196}` 等，上限 `K=253`）；边界退化态 `m_eff == 0 (K=4)` 与 `m_eff == N_active_eff (K=256，等价 Uniform 16×16)` 短路跳过 Newton-IFT，直接输出全 `0` / 全 `1` 硬掩码（避免 `λ* → -∞` 与 `∑w_u = 0` 下溢）。
   - 运行态小图由 `active_internal_mask = (d_int < active_max_t)` 屏蔽，余槽沉底标记 `leaf_depths = -1`。
2. **极坐标-ANOVA 低秩球面 `RegionScorer`（满足 A6 `< 10K`）**：
   - `z_raw(R) = W_2 · SiLU(W_1 · RMSNorm(μ_R)) + MLP_{3→16→1}(e_hat, g_bet, g_wit) + depth_bias(d_R)`，自适应瓶颈秩 `r = min(16, max(1, floor(SCORER_RANK_BUDGET / D)))`（`SCORER_RANK_BUDGET = 8192`，`D=384` 时 `< 6.5K` 参数）。
   - 冷启动先验：对率失真先验项 `g_bet - d_R · ln 4` 的线性标量权重初始化为 `+0.25`，其余标量 MLP 输出权重初始化为 `0.0`。
3. **2D $D_4$ 对称 3×3 分数平滑**：
   - 在 `d=1 (2×2), d=2 (4×4), d=3 (8×8)` 三个规则 2D 分数图上施加跨层共享的 3 参数对称核 `K = [[Δw_2, Δw_1, Δw_2], [Δw_1, 1 + Δw_0, Δw_1], [Δw_2, Δw_1, Δw_2]]`（`reflect` 填充，1D `nn.Parameter` 形状 `(3,)`，零初始化 `Δw_0 = Δw_1 = Δw_2 = 0`，`ndim < 2` 自动归入 `no_decay`）。
4. **幂等子树 `LogMeanExp` 回传 + 解耦条件对数链（FP32 岛）**：
   - 2 步自底向上展开（`d=3 → d=2 → d=1`，`TREE_DP_TAU = 0.25`）：`V(u) = τ_dp · log(1/5 · (exp(z_u/τ_dp) + ∑_{c∈ch(u)} exp(V(c)/τ_dp)))`。
   - 解耦前置探索项与平滑软符号：`x_u = V(u) + 1_train · noise_scale(p) · (√3 / π) · ln(U / (1 - U))`（`U ∈ [EPS, 1 - EPS]`，`noise_scale: 1.0 → 0.0`），`z_tilde(u) = 8 · x_u / sqrt(64 + x_u²)`。
   - 条件对数概率链：`ℓ_split(u) = ∑_{a ⪯ u} -softplus(-z_tilde(a))`，以概率 1 保证 `ℓ_split(child) < ℓ_split(parent)` 与前缀闭合。
5. **6 步 Safeguarded Newton-Bisection-IFT + 单算子 Hilbert 选叶**：
   - 纯张量区间夹逼 6 步迭代求解 `∑_u σ((ℓ_split(u) - λ*) / newton_tau(p)) = m_eff`（`newton_tau: 1.0 → 0.3`，`eval()` 下 `noise_scale=0` 故硬 Top-`m` 树与 `newton_tau` 无关，满足 A2）。初始括号 `[lo, hi] = [min(ℓ) - 10·tau, max(ℓ) + 10·tau]`，中点热启动 `λ_0 = 0.5 · (ℓ_(m_eff) + ℓ_(m_eff+1))`（第 `m_eff` 与 `m_eff+1` 大 `ℓ_split` 的中点）。
   - 自定义 `autograd.Function` 反向使用无量纲权重 `w_u = p_u · (1 - p_u)` 的精确隐函数雅可比 `∂L/∂ℓ_u = w_u · (g_u - ∑ w_v g_v / denom)`，其中 `denom = w.sum(-1, keepdim=True).clamp(min=1e-6)`。
   - 叶子掩码 `is_leaf[v] = (~is_split[v]) & ((d_v == 1) | is_split[parent(v)])`，单算子 `topk(where(is_leaf, N_cand - hilbert_rank, -1), K, sorted=True)` 一步输出严格 Hilbert 升序 `K` 叶。
   - 输出 `SplitDecision` dataclass：`selected_idx [B, K] (int64)`、`leaf_depths [B, K] (int64)`、`p_split [B, 84] (float32)`、`is_split [B, 84] (bool)`、`l_split [B, 84] (float32)`。
   - 预留两级复合 `D4-PseudoHilbertCurve` 元数据接口，向 Stage 4 透传 `(cx, cy, root_id, init_dir, chirality)`。
6. **多跳望远镜 `STE-2c`（纯张量无状态桥接，仅训练期启用）**：
   - 由 `if self.training and self.splitter_type != "uniform":` 门控（`eval()`、`uniform` 与边界短路态 `m_eff == 0` / `m_eff == N_active_eff` 零探测开销）。
   - 由 `blocks[0].probe_child_weights` 给出 4 兄弟单纯形权重 `w_ch [B, 84, 4]`。自底向上递推虚拟聚合表征：
     - `d = L_cand` 处令 $\Phi_v = x_v.\text{detach}()$；
     - `d = L_cand - 1 .. 1` 处令 $\Phi_u = \sum_{q=0}^3 w_{u,q} \Phi_{c_q(u)}$（差分向量全程 `.detach()`，零 340 节点激活图滞留）。
   - 对入选叶 $v$（深度 $d_v \in \{1..L_{\text{cand}}\}$，祖先链 $a_1(v), \dots, a_{d_v-1}(v)$，记 $a_{d_v}(v) := v$，定义 $\delta p_u := p_{\text{split}}(u) - p_{\text{split}}(u).\text{detach}()$）：
     $$\tilde{x}_v = x_v + \sum_{k=1}^{d_v-1} \delta p_{a_k(v)} \cdot (\Phi_{a_{k+1}(v)} - x_{a_k(v)}).\text{detach}() + \mathbb{1}[d_v < L_{\text{cand}}] \cdot \delta p_v \cdot (\Phi_v - x_v).\text{detach}()$$
   - 边界说明：`d_v = 1` 时无祖先求和项；`d_v = L_cand` 时无自身项。前向 `δp ≡ 0` 严格零扰动，反向同时覆盖全裂祖先与子叶。

### Stage 3：前置序列插件清理

- 删除 `models/pattern_encoder.py`、`FractalViTConfig.use_pattern_plugin` 与 `core/levels_info.py` 的伪 Hilbert Z-order 函数（`hilbert_index`、`normalize_hilbert_index` 与 `LevelsInfo.get_hilbert_indices()`）。Stage 2 输出的 Hilbert 有序叶序列直入 `Block[0]`。

### Stage 4：完备 8 态 $D_4$ Dual RoPE 与多根森林测地偏置

1. **统一配置参数 `rope_phys_ratio: float | None = 0.50`**（替代旧 `rope_mode` 与 `ROPE_PHYS_RATIO`）：
   - `None`：无 RoPE；`1.0`：纯 `Cartesian2DRoPE`（Track A `vit_baseline_config` 默认值）；`0.0`：纯 `DirectionAwareSubspacedRoPE`；`(0.0, 1.0)`：双场（默认 `0.50`，`dim_head=64` → `32 phys : 32 topo`）。
   - 活跃子空间深度派生：`l_active = uniform_grid_level if splitter_type == "uniform" else cand_max_capacity`。当 `topo_dim > 0` 时，构造期强制校验 `topo_dim % (2 * l_active) == 0`（C4 约束）。
2. **`Cartesian2DRoPE`**：读取归一化中心 `(cx, cy) ∈ [0, 1]²`，固定 `grid_scale = float(1 << cand_max_capacity)`（默认 `16.0`）、`theta = ROPE_CARTESIAN_THETA (100.0)`，零 Nyquist 混叠且 `64↔224` 跨分辨率零核漂移。
3. **`DirectionAwareSubspacedRoPE`（8 态 $D_4$ + 零均值基角 + 乘性微调）**：
   - `core/constants.py` 用 8 态完备表 `D4_NEXT_TABLE[8, 4]` 与 `D4_GEOM_TABLE[8, 4]` 替换原 $C_4 \times V_4$ 混接表（已按 Butz 2D Hilbert `L=1..6` 验证误差 `0/4096`，局部象限编码 `q = (y << 1) | x`）：
     - 状态编号与精确坐标映射：`0: e (x, y)`、`1: Ref_main (y, x)`、`2: R_180 (1-x, 1-y)`、`3: Ref_anti (1-y, 1-x)`、`4: R_90 (1-y, x)`、`5: Ref_x (x, 1-y)`、`6: R_270 (y, 1-x)`、`7: Ref_y (1-x, y)`。
     - `D4_GEOM_TABLE = ((0, 3, 1, 2), (0, 1, 3, 2), (2, 1, 3, 0), (2, 3, 1, 0), (1, 0, 2, 3), (1, 2, 0, 3), (3, 2, 0, 1), (3, 0, 2, 1))`
     - `D4_NEXT_TABLE = ((1, 3, 0, 0), (0, 1, 2, 1), (2, 2, 1, 3), (3, 0, 3, 2), (4, 7, 4, 5), (5, 5, 6, 4), (7, 6, 5, 6), (6, 4, 7, 7))`
   - 基角改为零均值对称格雷码 `θ_h = (h - 1.5) · π/2 ∈ {-3π/4, -π/4, +π/4, +3π/4}`（消除 CLS 左上角偏置与零角退化路径）。
   - 可学习参数改为乘性频率微调 `θ_i[l, k] = θ_base(q_loc[i, l]) · ω_k · (1 + Δω_{l, k})`（`Δω ∈ R^{l_active × K_f}` 零初始化，通过 `no_weight_decay_params()` 归入 `no_decay`）。
   - 在 FP32 岛内使用纯 `(cos, sin)` 复对旋转，无 `[2, 2]` 矩阵物化。
4. **多根森林测地 ALiBi（默认 `use_tree_bias=False`）**：
   - `d_forest(i, j) = d_i + d_j - 2 · LCA_local(i, j) · 1[r_i = r_j] + 2 · 1[r_i ≠ r_j]`（Patch-Patch `i, j ≥ 1`，CLS 行列与 padding 置 `0`）。
   - 偏置项 `-softplus(α_h) · d_forest(i, j)`，`α_h` 初始为 `TREE_BIAS_ALPHA_INIT = -4.0`（光滑无折点，作为 1D `nn.Parameter` 自动归入 `no_decay`）。

### Stage 5：无偏置主干、分场无参 `QK-RMSNorm` 与 `LayerScale`

1. **全链路零偏置保零不变量**：`Block.norm1`、`FFN.norm`、`final_norm` 全部采用无偏置 `nn.RMSNorm(dim)`；`qkv`、`proj`、`SwiGLUFFN` 统一 `bias=False`；残差回写前乘 `valid_mask (d ≥ 0)`，Padding 全 12 层保持 `0.0`。
2. **分场活跃子空间无参 `QK-RMSNorm`**：按构造期静态常量 `phys_dim > 0` 与 `topo_dim > 0` 分场执行无逐元素权重的参数自由 `RMSNorm`（拓扑场仅对活跃子空间 `(d == 0) | (l < d)` 归约并掩码零化未激活层，实现任意权重谱下的逐向量确定性 P1 保范与 $SO(2)$ 各向同性）。
3. **注意力分数与规范 CLS 面积锚定**：
   - `score_h(i, j) = (τ_h / √d_h) · <q_hat_i, k_hat_j> - μ_h · measure_bias(j) - γ_h · d_forest(i, j)`，其中 `τ_h = min(exp(log_tau_h), ATTN_TAU_MAX)`（`ATTN_TAU_MAX = 12.5`，`log_tau_h` 初始 `0.0`），`μ_h` 为每头可学习测度斜率。
   - 含 CLS 键（`j=0`）时，对 `j=0` 施加与 `K` 无关的规范面积锚定 `-μ_h · (d_ref · ln 4 - ln R_0) + b_cls_h`（`d_ref = L_cand - 1`，`R_0 = ∑_{j: d_j ≥ 1} 4^{-d_j}` 为有效叶覆盖面积之和，`b_cls_h` 初始 `0.0`）。
4. **深度自适应 `LayerScale` 与 `cls_token` 成对契约**：
   - 删除离散深度查找表 `_residual_gate`。每层配置独立逐通道 `γ_attn, γ_ffn ∈ R^D`，初值固定为 `γ_0(L) = 1 / √(2L)`（`L=12` 时为 `0.2041`）。
   - 仅 `pool == "cls"` 时实例化 `self.cls_token ~ N(0, 1.0)`（经 `no_weight_decay_params()` 归入 `no_decay`），前向以 `EMBEDDING_INIT_STD * self.cls_token`（`0.02`）注入槽位 `0`。
5. **FFN**：主模型与 Track A `Uniform` 基线默认共享 `SwiGLU(bias=False)`；保留 `ffn_type="gelu"` 作单变量消融，配合显式参数 `align_gelu_variance: bool = False`（默认 `False` 不缩放 `w_out`；开启时按 `1 / √3.5` 对齐步 0 输出方差）。

### Stage 6：Radon-Nikodym 统一测度池化与 FP32 分类头

- 删除 `pool="weighted"`、`pool="mean"`、`split_probs`、`AlphaModulator` 与 `LogitsClamp(±10)`。
- **`pool == "cls"`**：`final_norm(RMSNorm) → hidden[:, 0] → FP32 Linear(D, C)`。
- **`pool == "measure"`**：不实例化 `cls_token`（纯 `[B, K, D]`）；4 组球面低秩显著性头 `W_1: Linear(D, r_pool, bias=False)`（`r_pool = min(32, max(8, D // 8))`，`D=192 → 24`、`D=384 → 32`）与零初始化 `W_2: Linear(r_pool, 4, bias=False)` 计算 `s_{i,g} = W_{2,g} · SiLU(W_1 · h_i)`，权重 `w_{i,g} = softmax_i(s_{i,g} - measure_beta · d_i · ln 4)`（由根部 `self.measure_beta` 随 `progress` 同伦退火 `0.0 → 1.0`）。4 组池化输出 `[B, 4, D]` 取算术均值 `mean(dim=1)` 得到 `[B, D]`（不依赖 `D % 4 == 0`），再过 `fc_norm(RMSNorm(D))` → FP32 `Linear(D, C)`。

### Stage 7：纯任务损失、三级参变量训练契约与双轨基准

1. **纯任务损失**：删除 `core/measure_auxiliary_loss.py`；`train_step` 固定为纯任务损失（支持硬标签 CE/Label Smoothing 与软标签 `[B, C]` SoftTargetCE）。
2. **三级参变量训练契约**：
   - **T3（`core/constants.py`）**：`SPLITTER_TEMP_START=1.0`、`SPLITTER_TEMP_END=0.3`、`SPLITTER_NOISE_START=1.0`、`SPLITTER_NOISE_END=0.0`、`TREE_DP_TAU=0.25`、`MEASURE_HOMOTOPY_END=0.30`（`measure_beta` 完成 `0.0 → 1.0` 爬坡的归一化 `progress` 阈值，而非终态 `measure_beta`）、`ATTN_TAU_MAX=12.5`、`ROPE_CARTESIAN_THETA=100.0`、`ANOVA_SNR_SCALE=0.01`、`SCORER_RANK_BUDGET=8192`、`TREE_BIAS_ALPHA_INIT=-4.0`、`DIVISIVE_RMS_TAU_INIT=0.25`、`D4_SMOOTHER_KERNEL_PARAMS=3`、`DEFAULT_WEIGHT_DECAY=0.05`、`DEFAULT_MAX_GRAD_NORM=1.0`、`DEFAULT_MIN_LR_RATIO=0.01`。废除 `dynamic_grad_clip_norm` 与 `GRAD_CLIP_*`。
   - **T1（`core/contract.py::TrainConfig`）**：frozen dataclass，字段为 `total_steps: int`、`warmup_steps: int = 0`、`base_lr: float = 1e-3`、`min_lr_ratio: float = DEFAULT_MIN_LR_RATIO`、`weight_decay: float = DEFAULT_WEIGHT_DECAY`、`max_grad_norm: float = DEFAULT_MAX_GRAD_NORM`、`ema_decay: float = 0.9998`、`override_homotopy_end: float | None = None`。
   - **T2（`core/contract.py::TrainStepSchedule`）**：由 `derive_step_schedule(step, config)` 派生：
     - `progress = clamp(step / max(total_steps - 1, 1), 0.0, 1.0)`
     - `lr_scale`：线性 warmup `(step + 1) / warmup_steps`（`step < warmup_steps`），随后 cosine 衰减至 `min_lr_ratio`
     - `newton_tau`：线性 `SPLITTER_TEMP_START (1.0) → SPLITTER_TEMP_END (0.3)`
     - `noise_scale`：线性 `SPLITTER_NOISE_START (1.0) → SPLITTER_NOISE_END (0.0)`
     - `measure_beta = min(1.0, progress / homotopy_end)`（`homotopy_end` 取 `override_homotopy_end` 或 `MEASURE_HOMOTOPY_END = 0.30`）
     - 提供静态终态工厂 `TrainStepSchedule.canonical_eval()`（`newton_tau=0.3, noise_scale=0.0, measure_beta=1.0`），通过 `model.apply_step_schedule(schedule)` 单一汇点就地更新 buffer。
3. **结构化 `build_param_groups`、纯参数 `ModelEMA` 与 Checkpoint 契约**：
   - 按 `(nn.Embedding, nn.RMSNorm, nn.LayerNorm)` 类型下属全部参数 + `param.ndim < 2` + `.endswith(".bias")` + `mod.no_weight_decay_params()`（仅裸高维参数 `cls_token` 与 `delta_omega`）按 `id(param)` 严格二分，CI 断言 `decay ⊔ no_decay == trainable_params`。
   - `ModelEMA(model, decay)`：提供 `update(model)`、`state_dict()`、`load_state_dict(state)`、`eval_model()`；仅对 `requires_grad` 浮点参数做滑动平均，评估前对主模型与 EMA 统一调用 `apply_step_schedule(TrainStepSchedule.canonical_eval())`。
   - `save_checkpoint` / `load_checkpoint(weights_only=True)`：`persistent=False` 静态几何 buffer 在模型 `__init__` 时重建并忽略持久化；持久化 `measure_beta` 保存在 `model_state_dict`；EMA 存档仅包含可训练参数字典；加载或评估前统一调用 `apply_step_schedule(TrainStepSchedule.canonical_eval())`。
   - 固定 `max_grad_norm = 1.0`，默认 BF16 无 `GradScaler`（保留 FP16 + `GradScaler` 兼容）。
4. **`eval_step` 硬树几何遥测与 `benchmarks/` 双轨隔离**：
   - 删除 `utils/shape_stabilizer.py`、`utils/cls_attention.py`；保留 `nan_guard.py`、`gradient_monitor.py`、`lazy_diagnostics.py`。
   - `eval_step` 边界（零热路径同步）统计：
     - `Hard_Pairwise_IoU`：评估 batch 内所有不同图像对 `(i, j)` 在二值分裂掩码 `is_split ∈ {0, 1}^{B×84}` 上的平均成对 Jaccard IoU；
     - 只读 `Depth-Stratified Spatial KL`：`∑_l (m_l.detach() / m) · KL(q_hat_l ‖ U(4^l))`，其中 `m_l = ∑_{v∈V_l} p_bar_v`、`q_hat_l(u) = p_bar_u / (m_l + ε)`；
     - 3 阶精确树背包 DP `η_bet`：记节点收益 $r_u = 4^{-d_u}\sigma^2_{\text{between}}(u)$；
       - `d = 3`：$\text{dp}_u[0] = 0,\ \text{dp}_u[1] = r_u$（其余 $-\infty$）；
       - `d = 2, 1`：对 4 个子节点做 max-plus 卷积 $\text{comb}_u[k] = \max_{\sum k_q = k} \sum_{q=0}^3 \text{dp}_{c_q}[k_q]$（$k \in [0, m-1]$），再令 $\text{dp}_u[0] = 0,\ \text{dp}_u[k] = r_u + \text{comb}_u[k-1]$；
       - 根层：对 4 个 `d = 1` 节点再做一次 max-plus 卷积得 $\text{OPT}(m)$；
       - $\eta_{\text{bet}} = \sum_{u \in S_{\text{model}}} r_u / (\text{OPT}(m) + \epsilon)$；边界 `m == 0`、`OPT(m) == 0` 或 `m == N_active` 时定义为 `1.0`。
     - 叶深度分布、有效样本数 `N_eff = 1 / ∑ w_i²`、参数量 / MACs / BF16 吞吐 / 峰值显存与剖分可视化导出。
   - `benchmarks/` 独立承载 Track B 标准 `ViT-P16` / `ConvStem-ViT-P16`、三档增强（`Clean`、`Standard Mixup+CutMix`、`Dyadic-4×4 Snapped CutMix`——按 `15×15` 感受野仿真估计可消除约 `84%` 纯拼缝能量，待 Phase 1 实测确认）与 Phase 1–3 实验脚本：
     - **Phase 1**：Tiny-ImageNet `64×64` Track A 单变量消融；
     - **Phase 2**：ImageNet-100 `224×224` 紧致静态 `K` 双轨帕累托主表；
     - **Phase 3**：单权重跨分辨率 `64↔384` + 与主表隔离的 `K_max=196` Masked Elastic-`m` 专项（训练期每步在静态图容量 `K_max=196` 下均匀采样 `m_eff ∈ {20, 42, 64}`，对应 `K_eff ∈ {64, 130, 196}`；仅汇报单权重动态预算精度曲线）。

## Alternatives Considered

### Alternative A：4 层 FPN + `2×2 grid_sample` 或 `adaptive_avg_pool2d` 多尺度金字塔（Stage 1）

- **Pros**: `grid_sample` 原生支持任意非二进连续框；`adaptive_avg_pool2d` 为 PyTorch 内置算子，无需构造 1D 重叠矩阵。
- **Cons**:
  - `2×2 grid_sample` 在 `64×64 d=4` 上因 `offsets=[0.25, 0.75]` 产生 `43.75%` 邻格双线性串扰（相对黎曼真值误差 `47.42%`），在 `224×224 d=1` 误差仍达 `75.83%`（现行 2 层 FPN 为 `828.01%`）。
  - `adaptive_avg_pool2d` 在 `56 → 16` 非整除边界重复计入像素，`224×224` 下 `d=1..4` 误差达 `24.16%–47.58%`。
  - `grid_sample` 与打分池化割裂，需维护两套特征算子。
- **Reason for Rejection**: 1D 精确黎曼矩阵单次 `einsum` + `avg_pool2d(2, 2)` 望远镜递推在全分辨率与全深度下误差 `≤ 4e-16`，且同时供给打分流与嵌入流。

### Alternative B：保留 `use_embed_rope` 与 Pre-LN DAFM（Stage 1）

- **Pros**: 保留现有 `patch_embed.py` 开关与接口。
- **Cons**: `use_embed_rope` 置于 `LayerNorm` 与 `W_Q/W_K` 之前，破坏 Attention 层 P2 祖先抵消律（跨父象限内积差从 `0.0` 恶化至 `0.7745`），且四象限同特征均值首频对 `100%` 湮灭；Pre-LN DAFM 的各向同性深度缩放被 `LayerNorm` 抵消（残差流范数比恒为 `1.0000`）。
- **Reason for Rejection**: 与 Dual RoPE 及 C3 尺度等变性代数冲突，改由 Post-RMSNorm 32 态 `FractalFrameFiLM` 承担尺度与局部标架调制。

### Alternative C：扁平多尺度 Top-K + A4 `L_tree` 惩罚与 `1.5-Entmax` 分割器（Stage 2）

- **Pros**: 允许粗全局块与细局部块同时入选，不要求全图无重叠覆盖。
- **Cons**: 扁平 Top-64 叠加 `parent ≥ child` 软约束时，选出 16 个分散 `d=4` 叶子平均被迫绑定 `29.06` 个粗祖先（占用 `45.06 / 64` 槽位）；`hilbert_entmax.py` 含 `2D²` 参数（`D=384` 时 `295K`，违背 A6 `<10K`），且在 `N=84, m=20` 下支撑集坍缩至 `4.79–10.62` 节点（`87.4%–94.3%` 零梯度）。
- **Reason for Rejection**: 无法与 G1–G6 几何树公理闭环，改用 `K = 4 + 3m` 构造性严格四叉树划分与 Safeguarded Newton-IFT。

### Alternative D：硬 `min` 包络 / 后置 Gumbel / 逐层 1D Hilbert 分数平滑（Stage 2）

- **Pros**: 实现代码较短。
- **Cons**: 硬 `min` 造成 `49.5%–66.5%` 局部死梯度与 `65.6%` 兄弟平票；后置 Gumbel 在训练态 `100%` 破坏前缀闭合与静态形状 `K`；逐层 1D Hilbert `k=5` 对 2D 规则网格仍存在 `52.02%` 的 `90°` 旋转 $D_4$ 等变误差，且 `k=5` 与 `k=3` 捕获的 2D 四邻边相同（`56.2%`）。
- **Reason for Rejection**: 改用幂等子树 `LogMeanExp` + 前置单位方差 Logistic 探索噪声 + FP32 条件对数链与 3 参数 2D $D_4$ 对称 3×3 平滑核。

### Alternative E：Pre-Norm `tokens * sel_ste` 或 Attention `p_leaf` 乘性/Key-Logit STE（Stage 2）

- **Pros**: 不需要 `Block[0]` 只读探测与反事实特征差分。
- **Cons**: Pre-Norm 乘性缩放穿过 `Block[0].norm1` 后梯度衰减 `10⁻⁵`；`p_leaf = p_parent · (1 - p_self)` 对有用前景粗块产生梯度反号（将分裂 logit 压向负值），合成偶极基准下目标分裂召回率跌至 `0.8%–1.0%`。
- **Reason for Rejection**: 改用 `≤ 3` 跳望远镜 `STE-2c`（`Block[0]` 只读虚拟注意力探测，召回率 `93.8%`）。

### Alternative F：保留轻量化 `HilbertPatternEncoder`（Stage 3）

- **Pros**: 保留变尺度 1D Hilbert 序列局部混合的消融项。
- **Cons**: 在变深度四叉树下相邻索引面测度跨度达 `64×`；远处恒值背景 `1→4` 中性分裂对未触碰前景造成 `21.08%` 扰动；破坏 `STE-2c` 与 `Block[0]` 的雅可比对齐。
- **Reason for Rejection**: 删除 `pattern_encoder.py` 与 `hilbert_index`，由 Stage 1 局部卷积与 Dual RoPE 承担空间上下文。

### Alternative G：保留 `L_cap=6`、加性 `delta_theta[l]`、对角清零 `lca_attention_bias` 与正区间基角（Stage 4）

- **Pros**: 与旧测试套件及 `core/constants.py` 改动最小。
- **Cons**: `L_cap=6` 在 `L_cand=4` 下造成 `25%` 死维度；加性 `delta_theta[l]` 在活跃 Patch-Patch 对上恒等相消、梯度为 `0`；正区间基角 `{+π/4..+7π/4}` 使 CLS 初始化偏向左上象限 `h=0`；对角清零 `LCA` 抑制自注意力并违背 C3 尺度等变性。
- **Reason for Rejection**: 改用 `l_active` 动态派生、8 态完备 $D_4$ 状态机、零均值对称格雷码基角、乘性 `Δω` 与多根森林测地 ALiBi。

### Alternative H：联合 Pre-RoPE `nn.RMSNorm(dim_head)`、离散深度 `_residual_gate`、`pool="weighted"`、`AlphaModulator` 与 `LogitsClamp`（Stage 5 & 6）

- **Pros**: 沿用现行代码结构，减少主干重构量。
- **Cons**: 联合 `RMSNorm(64)` 叠加 Haar 重标定在 `1/f` 谱下造成 `d=1` 能量峰值 `3.0968×` 与 `88.89%` $SO(2)$ 各向异性漂移；`_residual_gate` 在 `K=196` 时 `count(d=1) ≡ 0` 必然触发 DDP 报错；`AlphaModulator` 的 `H/H_max` 固定在 `[0.75, 0.96]` 且对推理 `argmax` 零影响；`LogitsClamp(±10)` 在 FP32 损失岛内制造零梯度死区；`LayerScale = 1e-2` 压扁 CLS 图像敏感方差至 `1.47%`。
- **Reason for Rejection**: 改用分场无参 `QK-RMSNorm`、深度自适应 `LayerScale(1/√(2L))`（配 `cls_std=0.02`）与 FP32 分类头 + `cls`/`measure`（Radon-Nikodym 同伦池化）。

### Alternative I：保留 `R12AuxLoss` 或训练期边际二元熵互信息正则（Stage 7）

- **Pros**: 保留显式防模板坍缩辅助损失项。
- **Cons**: `L_tree` 与构造性前缀闭合正面冲突；边际二元熵对 `d=1`（`p_bar=0.8721 > 0.5`）产生 `+1.9194` 反向梯度主动压制根节点分裂；耦合温度 `τ` 引发 `98.0%` `eval()` 树翻转。
- **Reason for Rejection**: `train_step` 固定为纯任务损失；Depth-Stratified Spatial KL 仅保留为 `eval_step` 只读遥测。

### Alternative J：把 Track B 标准 `ViT-P16` 适配进 `FractalCurveViT`（双轨边界）

- **Pros**: 仅需维护一套模型类。
- **Cons**: 非 2 幂的 `14×14=196` 网格与四叉树 2 幂契约及 `D4` 状态机冲突，强行兼容会污染主架构接口。
- **Reason for Rejection**: Track A 同壳 Uniform 坚守 2 幂网格与共享 Stem；Track B 标准 `ViT-P16` / `ConvStem-ViT-P16` 独立实现于 `benchmarks/` 目录。

## Non-Functional Requirements

- **图完整性与零同步**：全热路径（含 `pool="cls"`、`pool="measure"`、`probe_child_weights`、`Newton-IFT`）须维持 `torch._dynamo.explain` 下 `graph_break_count == 0` 且两轮多分辨率切换无重编译；热路径零 `.item()` / `.tolist()` / CUDA 同步，host 同步仅允许出现在 `eval_step`、`train_step` 日志边界、`NaNGuard.is_healthy` 与显式诊断导出。
- **数值稳定性与 FP32 数值岛**：树可消解二阶矩与 ANOVA 正交分解、条件对数概率链、Safeguarded Newton-Bisection-IFT、Dual RoPE 复对旋转、分类头与任务损失强制在 FP32 下执行；主干默认 BF16（无 `GradScaler`），兼容 FP16 + `GradScaler`。
- **分布式兼容性（DDP）**：须通过 `DDP(find_unused_parameters=False)` 校验；`FractalFrameFiLM` 的 `nn.Embedding(32, D)` 作为单个稠密参数张量合法，禁止引入任何在某预算或分辨率下整张量无梯度的参数。
- **单向分层 DAG 与隔离边界**：保持 `core → models → utils → training`；`benchmarks/` 允许单向依赖 `fractal_curve_vit`，严禁反向依赖。
- **显存与计算预算**：`RegionScorer` 满足 A6 参数预算（`< 10K`，默认 `< 6.5K`）；`STE-2c` 通过 `@torch.no_grad()` 与差分 `.detach()` 避免保存 340 节点探测激活图；340 候选静态几何一次性预计算为 `persistent=False` buffer，避免 12 层重复超越函数与递推计算。

## Risks & Mitigations

1. **`L_cand > 4` 候选树指数膨胀**：候选节点按 $\sum_{l=1}^L 4^l$ 增长（`340 → 1364 → 5460`），增加精确黎曼投影、`STE-2c` 与探测显存/延迟。**缓解**：默认固定 `CAND_MAX_LEVEL_LIMIT = 4`，`override_cand_max_level = 5` 仅作可选消融。
2. **`newton_tau = 0.3` 下 IFT 分母下溢与残余质量误差**：低温度下权重 `w_u = p_u(1 - p_u)` 可能集中导致求和接近 `0`。**缓解**：反向强制 `denom = w.sum(-1, keepdim=True).clamp(min=1e-6)`，前向 6 步 Safeguarded Newton-Bisection 配合初始括号 `[min(ℓ) - 10·tau, max(ℓ) + 10·tau]` 与中点热启动 `λ_0 = 0.5 · (ℓ_(m_eff) + ℓ_(m_eff+1))` 保底收敛；边界 `m_eff == 0` / `N_active_eff` 短路跳过求解。
3. **`STE-2c` 336 节点探测训练期计算开销**：每步 `84 × 4 = 336` 子节点探测带来额外前向开销。**缓解**：由 `if self.training and self.splitter_type != "uniform":` 门控并标注 `@torch.no_grad()` + 差分 `.detach()`，评估期、`uniform` 与边界短路态零开销，训练期不滞留 340 节点激活图。
4. **`FractalFrameFiLM` 32 态 `17/32` 结构性零梯度行（前向兼容权衡）**：单根 2 幂标准 Hilbert 曲线从 `init_state = e` 出发仅生成 $V_4$ 子群（`15/32` 行可达，其余 `17/32 = 53.12%` 行结构性零梯度）。**缓解**：保留 `nn.Embedding(32, D)` 与 `(cx, cy, root_id, init_dir, chirality)`、`+2·1[r_i ≠ r_j]` 多根接口；未触达行保持零初始化，在未来迁移多根 `D4-PseudoHilbertCurve` 时安全退化为恒等映射；单张量 `nn.Embedding(32, D)` 不触发 `DDP(find_unused_parameters=False)` 报错，Phase 0 门禁做张量级 `grad is not None` 检查并断言 15 条可达行梯度非零。
5. **V1 Checkpoint 与 API 不兼容**：本重构不保留 V1 兼容层。**缓解**：通过 `FractalViTConfig` / Checkpoint 版本校验阻断误加载；历史 V1 基线可通过 `archive` remote 的 tag `pre-reconstruction-baseline-v1` 回滚。

## Detailed Implementation Plan

实施按 6 个依赖递增批次推进。**Batch 1–4** 为单分支渐进重构步（每批仅运行本层模块独立单测，不编写临时兼容 shim）；被下游消费的旧文件/符号（`measure_auxiliary_loss.py`、`hilbert_index` 与遗留常量）顺延至其最后一个消费者改造完成的 Batch（Batch 4/5）物理删除；**Batch 5** 作为全仓库 `uv run pytest` 全量通过收敛点。**Batch 6** 独立新增 `benchmarks/`。

### Batch 1：L1 地基与三级参变量契约

#### 1. `src/fractal_curve_vit/core/constants.py` (Modify)
- **Type / Scope**: L1 常量与静态拓扑表（SSOT）。
- **Proposed Changes**:
  - 用 8 态完备 $D_4$ Hilbert 状态机 `D4_NEXT_TABLE[8, 4]` 与 `D4_GEOM_TABLE[8, 4]` 替换原 `NEXT_DIR_TABLE` / `GEOM_MAP_TABLE`（精确矩阵与状态编号见 `Technical Plan → Stage 4`；将 `HilbertTopologyLUT` buffer 重命名为 `d4_next_table` 与 `d4_geom_table`，并从 `__all__` 移除旧名）。
  - 保留已达目标值的常量：`SPLITTER_TEMP_START = 1.0`、`SPLITTER_TEMP_END = 0.3`。
  - 新增/更新 T3 常量：`TREE_DP_TAU = 0.25`、`SPLITTER_NOISE_START = 1.0`、`SPLITTER_NOISE_END = 0.0`、`MEASURE_HOMOTOPY_END = 0.30`、`ATTN_TAU_MAX = 12.5`、`ROPE_CARTESIAN_THETA = 100.0`、`ANOVA_SNR_SCALE = 0.01`、`SCORER_RANK_BUDGET = 8192`、`TREE_BIAS_ALPHA_INIT = -4.0`、`DIVISIVE_RMS_TAU_INIT = 0.25`、`D4_SMOOTHER_KERNEL_PARAMS = 3`、`DEFAULT_WEIGHT_DECAY = 0.05`、`DEFAULT_MAX_GRAD_NORM = 1.0`、`DEFAULT_MIN_LR_RATIO = 0.01`。
  - 待下游消费者在 Batch 4/5 改造完成后移除的旧常量：`R12_LAMBDA_*`、`GRAD_CLIP_*`、`SHAPE_*_BUCKETS`、`DEPTH0_THRESHOLD`、`ENTMAX_DENOM_EPS`、`ROPE_PHYS_RATIO`、`LOGIT_CLAMP_BOUND`、`ROPE_DELTA_THETA_INIT`、`SPLITTER_TEMP_SCHEDULE`、`FPN_MAX_LEVELS`、`splitter_temperature`、`dynamic_grad_clip_norm`、`NEXT_DIR_TABLE`、`GEOM_MAP_TABLE`。

#### 2. `src/fractal_curve_vit/core/contract.py` (Modify)
- **Type / Scope**: L1 三级变量契约（`T1 / T2 / T3`）。
- **Proposed Changes**:

  | 符号 / 字段 | 处置 | 目标定义 / 说明 |
  | :--- | :--- | :--- |
  | `SplitterType` | 窄化 | `Literal["h1ss", "uniform"]`（移除 `"entmax"`） |
  | `PoolMode` | 窄化 | `Literal["cls", "measure"]`（移除 `"mean"` 与 `"weighted"`） |
  | `K_MIN_HARD_LIMIT` | 调整 | `4`（允许 `m = 0, K = 4` 短路通过 `derive_static_spec`） |
  | `override_uniform_grid_level` | **保留** | `int \| None = None`（用于 `"uniform"` 网格深度覆盖） |
  | `override_cand_max_level` | 保留 | `int \| None = None`（默认 `CAND_MAX_LEVEL_LIMIT = 4`，可选 `5`） |
  | `rope_phys_ratio` | 新增/替换 | `float \| None = 0.50`（替代 `rope_mode` / `RopeMode`） |
  | `use_divisive_rms` / `use_pyramid_conv` / `use_tree_bias` / `use_attn_measure_bias` | 新增 | `bool = False` |
  | `frame_film_mode` | 新增 | `Literal["off", "depth_only", "fractal_frame"] = "fractal_frame"` |
  | `align_gelu_variance` | 新增 | `bool = False`（仅 `ffn_type="gelu"` 消融生效） |
  | `l_active`（`StaticModelSpec`） | 替换 | 替代 `MAX_LEVEL_CAPACITY`：`uniform_grid_level` 或 `cand_max_capacity` |
  | `rope_grid_scale`（`StaticModelSpec`） | 派生 | `float(1 << cand_max_capacity)`；校验 `(K - 4) % 3 == 0`、`m_budget = (K - 4) // 3`（对 `"h1ss"` 与 `"uniform"` 均适用）；`topo_dim > 0` 时校验 `topo_dim % (2 * l_active) == 0` |
  | `RopeMode`、`use_batch_norm`、`use_dynamic_weight`、`conv_layers`、`use_final_norm`、`use_embed_rope`、`use_pattern_plugin`、`use_lca_bias`、`use_residual_gate`、`use_alpha_modulator`、`use_logit_clamp`、`use_value_ste_gate`、`enable_grad_firewall`、`embed_phys_dim`、`fpn_levels` | 移除 | 清理废弃开关与派生字段 |
  | `fractal_vit_config(...)` | 更新 | 接收 `rope_phys_ratio=0.50`、`pool="cls"`、`splitter_type="h1ss"`、`ffn_type="swiglu"` 与上述新开关，移除已删参数 |
  | `vit_baseline_config(...)` | 更新 | 默认 `splitter_type="uniform"`、`rope_phys_ratio=1.0`、`ffn_type="swiglu"`（Track A 同壳基准，带位置编码） |
  | `TrainConfig` / `TrainStepSchedule` / `derive_step_schedule` | 新增 | 完整字段与公式见 `Technical Plan → Stage 7` |

#### 3. `src/fractal_curve_vit/core/levels_info.py` (Modify → Batch 4 Delete)
- **Type / Scope**: L1 元数据容器。
- **Proposed Changes**: 移除 `hilbert_index`、`normalize_hilbert_index` 与依赖它的 `LevelsInfo.get_hilbert_indices()`；在 Batch 4 由 `FractalGeometry` 接管全部调用方后删除 `levels_info.py`。

#### 4. `src/fractal_curve_vit/core/measure_auxiliary_loss.py` (Delete in Batch 5)
- **Type / Scope**: 废弃辅助损失模块。
- **Proposed Changes**: 待 Batch 5 `training.py` 移除对其导入后物理删除该文件。

### Batch 2：Stage 1 窄瓶颈 DW-Stem、精确黎曼金字塔与 32 态 `FractalFrameFiLM`

#### 5. `src/fractal_curve_vit/models/patch_embed.py` (Modify)
- **Type / Scope**: L2 Patchify / Stem 与语义嵌入流。
- **Proposed Changes**: 实现无 BN/GN 窄瓶颈二进重叠 DW-Stem（可选 `DivisiveRMS2d(τ_0=DIVISIVE_RMS_TAU_INIT)`）、单次 1D 精确黎曼矩阵 `einsum(P_H, F, P_W)` 顶层投影与 `avg_pool2d(2, 2)` 望远镜金字塔、可选跨层共享零初始化残差 DW-Sep Conv3×3（`α_fpn`）、整池 340 节点无偏置 `RMSNorm(D)` 与 Post-RMSNorm 32 态 `FractalFrameFiLM`（`nn.Embedding(32, D)`，`film_delta_gamma` / `film_beta` 零初始化）；输出 `(x_all [B, 340, D], polar_stats)`。删除 `use_embed_rope`、`fpn_conv` 列表、遗留 `forward(images, split_results)`、`_dynamic_roi_align`、`_interpolated_pool`、`sampling_ratio`。

#### 6. `src/fractal_curve_vit/models/quadtree_candidates.py` (Modify)
- **Type / Scope**: L2 静态候选网格与树可消解极坐标-ANOVA 统计。
- **Proposed Changes**: 在 `QuadtreeCandidateGrid` 中预计算 340 节点 `norm_boxes`、`depths`、`paths`、`d4_post_states`、`hilbert_rank`、`parent_idx`、`child_idx[84, 4]`、`root_id`、`init_dir`、`chirality`（`persistent=False` buffer）；在 FP32 岛实现树可消解二阶矩 `S_tree^(L_cand) = ||μ^(L_cand)||²` 与正交 ANOVA 提取，输出 `e_hat`、`g_bet`、`g_wit = torch.where(d_R < active_max_t - 1, log1p_snr, 0.0)`；`RegionScorer` 升级为自适应低秩球面 MLP（`r = min(16, max(1, floor(SCORER_RANK_BUDGET / D)))`）+ `MLP_{3→16→1}` + `depth_bias(d_R)`，冷启动对 `g_bet - d_R · ln 4` 线性权重初始化为 `+0.25`（其余标量 MLP 输出权重 `0.0`）。

### Batch 3：Stage 2 构造性四叉树划分、Safeguarded Newton-IFT 与 `STE-2c`

#### 7. `src/fractal_curve_vit/models/hilbert_splitter.py` (Modify)
- **Type / Scope**: L2 构造性四叉树划分器（`K = 4 + 3m`）。
- **Proposed Changes**: 实现 3 参数 2D $D_4$ 对称 3×3 分数平滑（`reflect` 填充、1D `nn.Parameter` 形状 `(3,)` 零初始化 `Δw`）、2 步幂等子树 `LogMeanExp` 回传（`TREE_DP_TAU=0.25`）、解耦前置单位标准差 Logistic 探索噪声 `noise_scale · (√3/π) · ln(U/(1-U))` + 代数软符号 `8x / sqrt(64 + x²)` + FP32 条件对数链、6 步区间夹逼 Safeguarded Newton-Bisection（初始括号 `[min(ℓ)-10·tau, max(ℓ)+10·tau]`，中点热启动 `λ_0 = 0.5 · (ℓ_(m_eff) + ℓ_(m_eff+1))`）+ 无量纲 IFT `autograd.Function`（分母 `denom = w.sum(-1, keepdim=True).clamp(min=1e-6)`，仅在 `0 < m_eff < N_active_eff` 求解；`m_eff == 0` / `m_eff == N_active_eff` 短路输出全 `0` / 全 `1` 硬掩码）；单算子 `topk` 输出严格 Hilbert 升序 `SplitDecision`（字段见 `Technical Plan → Stage 2`）；持久化 `0-D` buffer `newton_tau` 与 `noise_scale` 由 `set_schedule(newton_tau: float | Tensor, noise_scale: float | Tensor) -> None` 更新；新增无状态纯张量函数 `attach_ste2c_counterfactual(x_all, decision, w_ch)`（公式见 `Stage 2` item 6）；同步更新 `UniformGridGenerator` 输出同一 `SplitDecision` 契约。删除旧扁平 Top-K、`HilbertScoreSmoother`、`gumbel_ste`、`selected_indices`、`split_results_from_mask` 与 `set_temperature`。

#### 8. `src/fractal_curve_vit/models/hilbert_entmax.py` (Delete)
- **Type / Scope**: 废弃分割器模块。
- **Proposed Changes**: 删除文件。

#### 9. `src/fractal_curve_vit/models/pattern_encoder.py` (Delete)
- **Type / Scope**: 废弃 Stage 3 序列混合插件。
- **Proposed Changes**: 删除文件。

### Batch 4：Stage 4–6 几何、Dual RoPE、无偏置主干与 Radon-Nikodym 池化

#### 10. `src/fractal_curve_vit/models/fractal_path.py` (Modify)
- **Type / Scope**: L2 静态几何视图与多根森林测地距离。
- **Proposed Changes**: 新增 `FractalGeometry` dataclass，字段为 `cx_cy [..., 2] (float32)`、`cos_phi [..., phys_dim//2] (float32)`、`sin_phi [..., phys_dim//2] (float32)`（`phys_dim == 0` 时为空张量 `[..., 0]`）、`q_loc [..., l_active] (int64)`、`depths [...] (int64)`、`root_id [...] (int64)`（单根恒 `0`），并提供 `cls_sentinel()`（零坐标、`cos_phi=1, sin_phi=0`、`q_loc=0`、`depths=0`、`root_id=0`）与静态 340 候选切片/gather 方法；将 `lca_attention_bias` 替换为多根森林测地距离 `tree_geodesic_distance(geom)`（直接消费 `FractalGeometry`，含虚拟超根项 `+2 · 1[r_i ≠ r_j]`，CLS 行列与 padding 置 `0`）。同步删除已完成接管的 `core/levels_info.py`。

#### 11. `src/fractal_curve_vit/models/fractal_rope.py` (Modify)
- **Type / Scope**: L2 物理与 8 态 $D_4$ 拓扑 RoPE。
- **Proposed Changes**: `Cartesian2DRoPE` 改用固定 `grid_scale = float(1 << cand_max_capacity)` 与 `theta = ROPE_CARTESIAN_THETA (100.0)`；`DirectionAwareSubspacedRoPE` 切换为 8 态 $D_4$ LUT、零均值对称格雷码基角 `{-3π/4, -π/4, +π/4, +3π/4}`、乘性频率微调 `(1 + Δω_{l,k})`（暴露 `no_weight_decay_params()`）与 FP32 纯 `(cos, sin)` 复对旋转。

#### 12. `src/fractal_curve_vit/models/manifold_attention.py` (Modify)
- **Type / Scope**: L2 注意力层与共享私有核。
- **Proposed Changes**: `qkv` / `proj` 改为 `bias=False`；实现静态守卫（`phys_dim > 0` / `topo_dim > 0`）的参数自由 Split-Field Active `QK-RMSNorm`；抽取私有方法 `_head_tau()` 与 `_prepare_qk(u, geom, query_only=...)`；增加逐头对数温度 `log_tau`、可选测度斜率 `μ_h`（含规范 CLS 面积锚定与 `b_cls_h`）及无折点森林测地斜率 `alpha_h`（`softplus(alpha_h)`，初始 `TREE_BIAS_ALPHA_INIT = -4.0`）。

#### 13. `src/fractal_curve_vit/models/swiglu.py` (Modify)
- **Type / Scope**: L2 前馈网络。
- **Proposed Changes**: `AdaptiveFractalFeedForward` 归一化切换为无偏置 `nn.RMSNorm(dim)`；保留默认 `SwiGLUFFN(bias=False)`，保留 `gelu` 单变量消融并新增显式开关 `align_gelu_variance: bool = False`。

#### 14. `src/fractal_curve_vit/models/transformer_block.py` (Modify)
- **Type / Scope**: L3 Transformer Block 与只读探测协议。
- **Proposed Changes**: `norm1` 切换为无偏置 `nn.RMSNorm(dim)`；移除 `_residual_gate`，改用深度自适应解耦逐通道 `LayerScale`（`γ_0(L) = 1 / √(2L)`）；残差回写显式乘 `valid_mask (d ≥ 0)`；实现 `@torch.no_grad()` 只读方法 `probe_child_weights(x_children_detached, child_geom, probe_tokens_detached, probe_prior_weights)`（`pool="measure"` 先线性加权聚合 `u_agg` 再单次调用 `_prepare_qk(..., cls_sentinel(), query_only=True)`，逐头 `softmax(dim=-1)` 后沿 `H` 维 `mean(dim=1)` 得 `[B, 84, 4]`）。

#### 15. `src/fractal_curve_vit/models/alpha_modulator.py` (Delete)
- **Type / Scope**: 废弃 logit 缩放模块。
- **Proposed Changes**: 删除文件。

#### 16. `src/fractal_curve_vit/models/fractal_vit.py` (Modify)
- **Type / Scope**: L4 唯一编排根与分类头。
- **Proposed Changes**: 按 Technical Plan 数据流实现统一入口 `forward(self, images: Tensor, *, m_eff: Tensor | None = None, return_diagnostics: bool = False)`（移除 `forward_image_adaptive`、`forward_image`、`forward_scored`）；步骤 4–5 使用 `if self.training and self.splitter_type != "uniform":` 门控；删除 `LogitsClamp`、`AlphaModulator`、`pool="weighted"`、`pool="mean"`、`split_probs`、`use_value_ste_gate`；仅 `pool == "cls"` 实例化 `cls_token ~ N(0, 1.0)`（前向乘 `0.02`，暴露 `no_weight_decay_params()`）；仅 `pool == "measure"` 注册根部唯一持久化 `0-D` buffer `measure_beta` 并实例化 `RadonNikodymMeasurePool`（`r_pool = min(32, max(8, D // 8))`，零初始化 `W_2: r_pool → 4`，4 组输出 `mean(dim=1)` 后入 `fc_norm`）；实现唯一调度汇点 `apply_step_schedule(schedule: TrainStepSchedule)`；分类头全程 FP32。`TrainingStats` 保留 `logits`、`num_tokens`、`depth_used`、`features`、`transformer_tokens`、`selected_depths`、`is_split`，并新增 `eval_step` 遥测输入字段：`sigma_between: Tensor | None`（`[B, N_active]`，`float32`，供 3 阶精确树背包 DP `η_bet` 使用，`"uniform"` 为 `None`）、`p_split: Tensor | None`（`[B, N_active]`，`float32`，供只读 Depth-Stratified Spatial KL 使用，`"uniform"` 为 `None`）、`pool_weights: Tensor | None`（`[B, 4, K]`，`float32`，仅 `pool="measure"` 非空，供 `N_eff = 1 / ∑ w_i²` 使用）；移除 `depth_distribution`、`shared_features`、`auxiliary_outputs`。

### Batch 5：Stage 7 训练闭环、死代码清理、契约文档与全量门禁

#### 17. `src/fractal_curve_vit/utils/shape_stabilizer.py` & `src/fractal_curve_vit/utils/cls_attention.py` (Delete)
- **Type / Scope**: 废弃工具模块。
- **Proposed Changes**: 删除两个文件并同步更新 `utils/README.md`。

#### 18. `src/fractal_curve_vit/training.py` (Modify)
- **Type / Scope**: 训练/评测闭环、纯参数 EMA 与 Checkpoint 契约。
- **Proposed Changes**: 移除 `measure_auxiliary_loss` 导入（并执行 Batch 1 Item 4 的文件物理删除）；纯任务损失 `train_step`（支持硬标签 CE/LS 与软标签 `[B, C]`）；结构化 `build_param_groups`（`(nn.Embedding, nn.RMSNorm, nn.LayerNorm)` + `ndim < 2` + `.bias` + `mod.no_weight_decay_params()`）；固定 `max_grad_norm = 1.0`；默认 BF16 无 `GradScaler`（保留 FP16 兼容）；调用 `model.apply_step_schedule(schedule)`（替代 `set_temperature`）；实现 `ModelEMA(model, decay)` 与 `save_checkpoint` / `load_checkpoint(weights_only=True)`（见 `Technical Plan → Stage 7`）；`eval_step` 输出 Top-1/Top-5、`Hard_Pairwise_IoU`、只读 `Depth-Stratified Spatial KL`、3 阶全批向量化精确树背包 DP `η_bet`、叶深度分布、`N_eff`。

#### 19. `tests/math_invariance/` 与 `tests/review/` (Create / Modify / Delete)
- **Type / Scope**: 数学不变性、防漂移契约与 L2/L3/L4 审查套件。
- **Proposed Changes**:
  - **Delete（退场旧模块单测）**：`test_alpha_modulator_v3.py`、`test_cls_attention_v3.py`、`test_entmax_v3.py`、`test_pattern_encoder_v3.py`、`test_pattern_plugin_v3.py`、`test_r12_aux_loss_v3.py`、`test_weighted_pool_v3.py`、`test_weighted_r7_integration_v3.py`、`test_shape_buckets_v3.py`、`test_grad_clip_v3.py`、`test_hilbert_index_v3.py`、`test_fpn_pyramid_v3.py`、`test_fpn_sampling_v3.py`、`test_interpolated_fpn_v3.py`、`tests/review/L2_math_equivalence/verify_shape_stabilizer_sync.py`、`tests/review/L2_math_equivalence/verify_v1_v2_equivalence.py`。
  - **Create（新核心契约门禁）**：`test_ste2c_probe_contract.py`（4 条防漂移门禁，含 `pool="cls"` 与 `pool="measure"` 虚拟 `d=0` 拼接对照）、`test_riemann_pyramid_anova_v3.py`（`≤ 1e-15` 与 `224↔64` 零悬崖）、`test_quadtree_newton_ift_v3.py`（前缀闭合、`m=0/N_active` 短路、`eval()` 0% 翻转、IFT `gradcheck`）、`test_radon_nikodym_pool_v3.py`（`β=1` 中性分裂零漂移、`N_eff` 与同伦退火）、`test_foveated_dipole_ste2c_v3.py`（偶极召回 `> 90%`）、`test_training_contract_v3.py`（`T1/T2/T3`、`decay ⊔ no_decay` 完备二分、EMA 不平滑 `measure_beta`、Checkpoint `weights_only=True`、`η_bet` 树背包 DP 校验）。
  - **Modify（同步更新既有门禁）**：`test_architecture_gates_v3.py`（新增 `benchmarks/` 非反向依赖 AST 检查）、`test_variable_contract_gates.py`、`test_multires_contract_v3.py`、`test_fractal_rope_v3.py`、`test_cartesian_rope_v3.py`、`test_manifold_attention_v3.py`、`test_transformer_block_v3.py`、`test_fractal_vit_v3.py`、`test_training_loop_closure_v3.py`、`test_public_api_v3.py`、`tests/review/L3_graph_integrity/verify_graph_breaks.py`。
  - **Docs**：同步更新 `src/fractal_curve_vit/README.md`、`src/fractal_curve_vit/core/README.md`、`src/fractal_curve_vit/models/README.md`、`src/fractal_curve_vit/utils/README.md`、`docs/AXIOM_REFERENCE.md`、`docs/ACCEPTANCE_AUDIT.md`、`AGENTS.md`（host-sync 白名单由 `split_results_from_mask` 更新为 `eval_step`）。

### Batch 6：独立双轨实验脚手架（`benchmarks/`，与核心库物理隔离）

#### 20. `benchmarks/models/standard_vit.py` (Create)
- **Type / Scope**: Track B 独立标准基准模型。
- **Proposed Changes**: 实现标准 `ViT-P16`（单层 Linear Patchify + 1D 可学习 `pos_embed` + Pre-LN MHSA + `GELU(bias=True)`）与 `ConvStem-ViT-P16`（采用与 Stage 1 同结构的 2 级 DW-Stem 输出池化/投影至 `14×14` 网格以隔离 Stem 贡献）。

#### 21. `benchmarks/data/augmentations.py` (Create)
- **Type / Scope**: 双轨共享数据增强管线。
- **Proposed Changes**: 实现 `Clean`（仅标准裁剪翻转 + RandAugment）、`Standard Mixup+CutMix` 与 `Dyadic-4×4 Snapped CutMix`（将裁剪框吸附至 `{0, 1/4, 2/4, 3/4, 1}`，空框回退夹紧 `x2 = max(x2, x1 + 1)`、`y2 = max(y2, y1 + 1)`；按 `15×15` 感受野仿真估计消除约 `84%` 纯拼缝能量，待 Phase 1 实测确认）。

#### 22. `benchmarks/run_phase1_ablation.py` / `run_phase2_pareto.py` / `run_phase3_multires_elastic.py` (Create)
- **Type / Scope**: Phase 1–3 可复现实验入口与效率/可视化导出。
- **Proposed Changes**:
  - 统一基线超参数配方：`AdamW(weight_decay=0.05, betas=(0.9, 0.999))`、`epochs=300 (Tiny-ImageNet) / 200 (ImageNet-100)`、`warmup=10%`、`label_smoothing=0.1`、`drop_path=0.1`、`ema_decay=0.9998`；统一 CLI 参数 `--dataset --config --aug {clean,std,dyadic}`。
  - 分别承载 Tiny-ImageNet `64×64` Track A 单变量消融（`A0–A4`）、ImageNet-100 `224×224` 紧致静态 `K` 双轨帕累托主表（`ViT-Tiny` / `ViT-Small`），以及单权重 `64↔384` 跨分辨率评测 + 与主表隔离的 `K_max=196` Masked Elastic-`m` 专项（训练期均匀采样 `m_eff ∈ {20, 42, 64}`，仅汇报单权重动态预算精度曲线）；导出参数量 / MACs / BF16 吞吐 / 峰值显存与四叉树剖分框叠加可视化。

### Verification Plan

- **空间与拓扑数学不变性**：`uv run pytest tests/math_invariance/`
  - 精确黎曼投影相对误差 `≤ 1e-15`；`224↔64` `g_wit(d=3)` 零悬崖偏移。
  - `D_4` 8×4 LUT 在 `L=1..6` 下误差 `0/4096`。
  - `FractalFrameFiLM`：`film_delta_gamma` / `film_beta` 张量级 `grad is not None`，且 15 条 $V_4$ 可达行梯度非零。
- **划分器与 `STE-2c` 契约**：
  - 前缀闭合违规率 `0%`；`m=0` / `m=N_active` 短路正确；`eval()` 跨 `newton_tau` 翻转率 `0%`；IFT `gradcheck` 通过。
  - `test_ste2c_probe_contract.py` 4 条防漂移门禁（含 `pool="cls"` 与 `pool="measure"` 虚拟 `d=0` 拼接对照误差 `< 1e-6` FP32 / `< 1e-14` FP64）。
  - 合成偶极基准 `STE-2c` 目标分裂召回率 `> 90%`。
- **主干、池化与训练闭环**：
  - P1 逐向量保范；P2 跨深度抵消误差 `0.0`；森林测地 C3 尺度等变；12 层 Padding 范数 `0.0`。
  - `DDP(find_unused_parameters=False)` 全参数梯度校验通过。
  - `decay ⊔ no_decay == trainable_params` 完备二分；纯参数 EMA 不平滑 `measure_beta` 且评估前注入 `canonical_eval()`；Checkpoint `weights_only=True` 往返校验；`η_bet` 精确 3 阶树背包 DP 校验。
- **Graph Integrity (L3)**: `.venv/bin/python tests/review/L3_graph_integrity/verify_graph_breaks.py`（断言 `pool="cls"`、`pool="measure"`、`probe_child_weights`、`Newton-IFT` 及两轮多分辨率切换均满足 `graph_break_count == 0`）。
- **Zero Hot-Path Sync (L4) & DAG/Contract Gates**: `uv run pytest -m review_l4_sync` 与 `test_architecture_gates_v3.py`、`test_variable_contract_gates.py` 全部通过（热路径零 `.item()`/`.tolist()`/CUDA 同步，`benchmarks/` 无反向依赖）。
- **Smoke E2E (Phase 0)**: 单 batch 过拟合闭环与 `benchmarks/` 前反向 smoke 测试（Tiny-ImageNet / ImageNet-100 合成小样本）。

--------------------------------------------------------------------------------

*Drafted with EGM*
