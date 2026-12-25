# FractalCurveViT 训练闭环与对比实验就绪度修复设计

*   **Author:** Brra1n0
*   **Status:** Proposed (Post-Review Revised)
*   **Date:** 2026-12-25

---

## Overview

本设计规划 `fractal-curve-ViT` 仓库（基线提交 `f84daa9`）从“单模块重构基线通过”升级为“端到端可训练、数值防御可靠、可编译、可公平消融”的架构与工程修复方案。

范围覆盖两类核心缺口：（1）打通从原始图像 `[B, 3, H, W]` 到反向参数更新的端到端训练闭环，修复混合精度崩溃、梯度防御致盲、Gumbel-STE 坍塌与辅助损失发散；（2）纠正几何位置编码、FPN 金字塔与 CLS/padding 隔离缺陷，消除完整模型热路径的 `torch.compile` 图断裂，并补齐标准均匀网格 ViT 基线与逐模块 Bottom-Up / Top-Down 消融开关矩阵。

## Terminology & Data Contracts

| 术语 / 符号 | 定义与契约 |
|---|---|
| `levels_info`（原始张量 vs 包装对象） | `PatchEmbed` 输出的原始形态为 3D `torch.long` 张量 `[B, 1+K, max_level+1]`，前 `max_level` 列存储象限路径（CLS 槽位 0 填 `-1`），末列存储有效深度（CLS 为 `0`，padding 为 `-1`）。传入 `ManifoldNativeAttention` 与 `FractalCurveViT.forward` 前，由 `core.levels_info.LevelsInfo(data, max_level)` 包装为数据类，暴露 `.paths: [B, 1+K, max_level]`（clamp 到 `[0, 3]`）与 `.depths: [B, 1+K]`。 |
| `DAFM` | Depth-Aware Feature Modulation（深度感知特征调制），在 `PatchEmbed` 中按 token 深度对池化特征做可学习仿射变换 `gamma(d) * x + beta(d)`。 |
| `H1SS` | 默认的 Hilbert 1D 平滑选择分割器 `HilbertOptimalSplitter`（沿 Hilbert 序 `k=5` 恒等初始化 1D 卷积平滑后做 Top-K STE）。 |
| `HMFT_K_HARD_GLOBAL_POOL` | 全局最小有效 token 下限常量（值 `8`，受 A5 公理与架构门禁锁定）。 |
| `C4` 约束 | 拓扑场子空间整除约束：当启用分形子空间 RoPE 时，要求 `dim_topo >= 2 * max_level` 且 `dim_topo % (2 * max_level) == 0`。 |
| `R7` / `AlphaModulator` | 基于 batch 有效 patch 平均深度 $H$ 对分类 logits 施加的有界缩放调制 $M = \operatorname{clamp}(1 + 2\tanh(\alpha/2)(H/H_{\max} - 0.5), \varepsilon, 2) \cdot \text{logit\_scale}$。 |
| `R12` / `R12AuxLoss` | 结合树单调性违约惩罚 $L_{\text{tree}}$ 与深度分布 KL 散度 $L_{\text{skew}}$ 的辅助损失。 |
| `LCA 偏置` | 最近公共祖先（Lowest Common Ancestor）深度注意力偏置 `lca_attention_bias`，仅比较双方有效深度前缀，对角线清零。 |
| `delta_theta` | `DirectionAwareSubspacedRoPE` 中按深度索引的可学习角度微扰参数 `[max_level + 1, num_freqs]`（初值 `1e-4`）；`depth == 0`（CLS）被掩码清零，故 `delta_theta[0]` 恒无梯度。 |
| `TrainingStats` | `FractalCurveViT` 统一前向输出数据类，包含 `logits`、`num_tokens`（有效 patch 数，不含 CLS）、`depth_used`、`features`、`transformer_tokens`、`shared_features` 与 `auxiliary_outputs`。 |
| `Stage 0` | 正式对比实验之前的单 batch 过拟合门禁测试（32×32，16–32 张图，100–200 步内 `task_loss < 0.05` 且准确率达 `100%`）。 |
| 分层标注 `L1`–`L4` vs 3 层 DAG | 仓库依赖门禁为 3 层单向 DAG：`core/` → `models/` / `utils/` → `training.py`。文中 `L1` 指 `core/`，`L2` 指 `models/` 基础算子，`L3` 指 `models/transformer_block.py`，`L4` 指 `models/fractal_vit.py`。 |
| 命名空间隔离 | 设计目标统一编号为 `Goal-1`–`Goal-7`；几何树公理 `G1–G6` 与实现公理 `A1–A7` 严格沿用 [AXIOM_REFERENCE.md](file:///home/brra1n0/.gemini/antigravity/worktrees/fractal-curve-ViT/audit_training_pipeline_readiness/docs/AXIOM_REFERENCE.md) 定义，互不混用。 |

## The Problem

当前仓库虽有 426 项单模块单元测试通过，但在端到端训练与对照实验评估下存在四类阻断或扭曲实验结果的问题：

1.  **端到端数据流与训练闭环断裂**：
    *   `FractalCurveViT.forward_image` 依赖外部 Python `split_results` 对象且绕过 `candidate_splitter`（导致分割器参数全程无梯度）；`forward_scored` 依赖外部传入候选 `boxes`、`depths` 与 `scores`，仓库缺少上游四叉树候选生成器与区域打分头。
    *   `HilbertOptimalSplitter` 硬编码 `k = HMFT_K_HARD_GLOBAL_POOL = 8`，`compute_k_bounds` 与 `compute_max_level` 未接入模型。在 `224×224` 输入下仅保留 8 个 token，相对标准 ViT 形成严重信息瓶颈。
    *   `R12AuxLoss`、`splitter_temperature`、`dynamic_grad_clip_norm`、`NaNGuard`、`ShapeStabilizer` 等符号在 `src/fractal_curve_vit/` 中处于孤立未接线状态，`training.py` 缺少参数分组与训练步编排。
2.  **数值防御、优化动力学与混合精度失效**：
    *   `FractalCurveViT` 与 `HilbertNativePatchEmbed` 构造期默认挂载全参数 `nan_to_num` backward hook，在反向完成前将 `NaN/Inf` 静默改写为 `0/±1`，同时致盲 `NaNGuard`（`is_healthy` 误判 `True`）与 `torch.amp.GradScaler`（`found_inf == 0`，永不退避 scale）。
    *   `forward_scored` 默认 `hard=True` 关闭训练期 Gumbel 噪声；`HilbertOptimalSplitter` 初温为 `0.3` 而非 `1.0`；单 1-hot `softmax` 近似 K-hot Top-K 在 $N=341, K=8, \tau=0.3$ 下导致第 1/第 8 槽位概率比达 `420.5×`、42.2% 样本单峰坍塌，其余选中 token 梯度衰减最高 `74.5×`。
    *   `R12AuxLoss` 对非负项施加无约束可学习权重 `alpha_tree`/`alpha_skew`，1 步 SGD 即跌为负值并将总损失推向 $-\infty$；`batch_depth_distribution` 基于离散计数，对分割器不可微。
    *   AMP BF16/FP16 在 `PatchEmbed.forward`、`_interpolated_pool_map` 与 DAFM 中因 `index_put` / `Linear` dtype 错配直接抛出 `RuntimeError`。
3.  **几何语义、特征金字塔与 Token 隔离缺陷污染消融归因**：
    *   `build_fpn_pyramid` 逐级 2× 上采样，而 `fpn_level` 将浅层粗块（`depth <= 2`）路由至最高分辨率层、深层细块（`depth > 4`）路由至最低分辨率层，方向完全倒置；`B=64, D=256, 224×224` 下仅 `pyramid[2]` 单张量即占 `3.06 GB` 显存，且浅/深层深度分布变化时导致 `fpn_conv.1/.2` 成为条件死参数。
    *   `Cartesian2DRoPE` 对 `coords_from_paths` 返回的左上角坐标取 `atan2(y, x)`，丢失径向距离 $r$（$L=4$ 下 256 格碰撞率 `43.4%`，原点/顶边/CLS 全折叠为 `0`），且存在多余 `cos/sin → atan2` 往返；`PatchEmbed` 与 `ManifoldNativeAttention` 对同一拓扑路径重复施加不兼容的 `DirectionAwareSubspacedRoPE`。
    *   `use_pattern_plugin=True` 将 CLS（`depth=0`）与 padding（`depth=-1`）混入空间 Hilbert 1D 卷积（基线实测扰动 padding 导致 CLS 偏移 `2.33`、有效 patch 偏移 `1.38`）；`pool='mean'`、`pool='weighted'` 与 `AlphaModulator` 的均深 $H$ 混入槽位 0（$K=8$ 时 $H$ 系统性低估 `11.11%`）；`forward_scored` 下 `pool='weighted'` 前向退化为均匀均值。
    *   Transformer 主干缺少池化前的 `final_norm` 与 `DropPath`。
4.  **编译断裂与消融开关缺失**：
    *   完整 `FractalCurveViT` 图像入口在基线实测中存在 **4–6 处 Dynamo 图断裂**（均源于 `PatchEmbed` 内的 `torch.nonzero` 动态形状操作与 `numel() == 0` 隐式同步），未达到 `graph_break_count == 0`。
    *   双 RoPE 模式/比例、`_residual_gate`、`AlphaModulator`、`LogitsClamp`、`PatchEmbed.rope_fractal`、Splitter 实现（`H1SS` / `H-Entmax` / 均匀网格）均被硬编码，无法仅通过配置切换运行公平基线与 Bottom-Up / Top-Down 消融。

## Goals

*   **Goal-1（端到端闭环可训）**：仅输入原始图像张量 `images: [B, 3, H, W]` 与分类标签 `targets: [B]`，即可完成候选生成 → 区域打分 → 分割选区 → Patch 嵌入 → Transformer → 分类与辅助损失 → 反向更新全链路；Stage 0 单 batch（32×32，16–32 张图）在 100–200 步内 `task_loss < 0.05` 且训练集准确率达到 `100%`，所有启用参数张量在首步存在非空梯度并在多步窗口内非零有限。
*   **Goal-2（数值防御与混合精度可靠）**：在 AMP BF16 与 FP16（配合 `fractal_grad_scaler`）下，支持入口前反向无 dtype 报错；人为注入反向 `Inf/NaN` 梯度时，`NaNGuard.is_healthy` 返回 `False` 并跳过该步更新（权重不变），`GradScaler` 检出非有限梯度并按 `backoff_factor=0.5` 下调 scale。
*   **Goal-3（分割梯度健康且辅助损失不发散）**：训练态默认开启探索，初温遵循 `SPLITTER_TEMP_START = 1.0` 并按 `splitter_temperature` 退火；分辨率可配置 $K$（自适应模式 $K \le N_{\text{cand}} // 2$）；中点阈值 Sigmoid STE 配合零均值中心化消除 400× 级单峰秩坍塌与偏置漂移；`R12AuxLoss` 在 FP32 下使用固定正权重（`0.10 / 0.10`），且 $L_{\text{skew}}$ 通过连续软深度分布向打分器/平滑核反传梯度。
*   **Goal-4（几何、金字塔与隔离语义自洽）**：FPN 改为 2× 下采样并按相对深度路由，消除 GB 级上采样显存爆炸；`Cartesian2DRoPE` 升级为 2D Axial 中心坐标编码并消除三角往返；默认关闭 `PatchEmbed` 重复 RoPE；CLS 与 padding 在 `pattern_encoder`、`pool='mean'`、`pool='weighted'` 与 `AlphaModulator` 中严格隔离（目标：扰动 padding 对有效输出偏移为 `0.0`）；补齐池化前 `final_norm` 与可配置 `DropPath`。
*   **Goal-5（端到端零图断裂）**：完整 `FractalCurveViT` 端到端图像入口在 `torch._dynamo.explain` 下应达成 `graph_break_count == 0` 且无隐式热路径 host sync。
*   **Goal-6（公平对比与消融实验就绪）**：通过统一配置对象 `FractalViTConfig` 显式控制全部核心消融开关（RoPE 模式/比例、Value 流 STE 门、`PatchEmbed` RoPE、`_residual_gate`、`AlphaModulator`、`LogitsClamp`、`use_pattern_plugin`、`use_lca_bias`、`DropPath`、Splitter 类型与 2 幂均匀网格基线），支持在同一代码库与训练步下完成公平对比。
*   **Goal-7（契约演进可追溯）**：对涉及推翻既有单测或历史裁定的变更（A5 `K=8` 默认下限、扁平多尺度层级池语义、NaN Hook 默认关闭、R12 固定正权重、FPN 下采样方向、2D Axial RoPE），在文档（`AXIOM_REFERENCE.md`、`ACCEPTANCE_AUDIT.md`、`README.md`、`models/README.md`）与原理单测中同步更新，保持测试套件与 AST 分层单向 DAG 门禁全绿。

## Non-Goals

*   **不引入完整训练框架、评测/Checkpoint 系统或分布式数据管线**：不开发 DDP/FSDP 启动器、WebDataset 加载器、实验管理平台，也不在本轮 `training.py` 中新增 `evaluate`、`save_checkpoint`、`load_checkpoint`（移入 `Future Improvements`）。
*   **不维护两套并行零断裂池化引擎**：`grid_sample` 作为 `forward_tensors` 唯一零图断裂池化引擎；不再把 `roi_align` 重写为第二套静态全层零断裂引擎（遗留 `forward(images, split_results)` 仅修正下采样缩放与 AMP FP32 包裹）。
*   **不支持非 2 幂 `14×14=196` 连续坐标兼容路径**：主对照基线锁定 2 幂精确四叉树网格（`16×16=256`、`4×4=16`），避免向 `ManifoldNativeAttention` 注入 `continuous_coords` 分支。
*   **不引入 `R12AuxLoss` 可学习不确定性加权与 `cls_only_gate` 特例**：固定 FP32 `lambda_tree / lambda_skew` 已满足消融需求；末层 `_residual_gate` 靠第 0 行 CLS 接收梯度，配合张量级梯度检查即可，无需破坏 block 同构。
*   **不修改分层单向 DAG 与 Dynamo 约束**：严格维持 `core/` → `models/` / `utils/` → `training.py` 单向依赖与零 `@torch._dynamo.disable` / 零 `lru_cache`。

## Open Questions

无未决阻塞问题（全部关键架构裁定与评审整改项已收敛至《Technical Plan》与《Alternatives Considered》）。

## Critical User Journeys (CUJs)

### CUJ 1: Stage 0 端到端单 Batch 过拟合验证

*   **Given**：使用 `fractal_vit_config` 构建标准 `FractalCurveViT`（启用 `QuadtreeCandidateGrid`、`RegionScorer`、`HilbertOptimalSplitter`、下采样 FPN、`ManifoldNativeAttention`、`final_norm` 与固定权重 `R12AuxLoss`），采样 `32×32` 图像 batch（`B=16`, `num_classes=10`），仅提供 `(images, targets)`。
*   **When**：通过 `training.py::train_step` 执行 150 步训练循环（含 AdamW 参数分组、`splitter_temperature` 线性退火 `1.0 → 0.3`、`dynamic_grad_clip_norm` 裁剪与 `NaNGuard` 检查）。
*   **Then**：无需外部构造 `boxes`/`scores`/`split_results` 即可运行；第 1 步反向后所有启用参数张量均满足 `param.grad is not None` 且有限；在 5 步窗口内所有启用参数张量均满足 `param.grad.abs().sum() > 0`（容忍单个 batch 未命中某层 `fpn_conv`）；150 步内 `task_loss < 0.05`、训练准确率达 `100%`；`R12AuxLoss` 权重严格保持正值。

### CUJ 2: AMP BF16/FP16 混合精度训练与数值溢出拦截

*   **Given**：在 `torch.amp.autocast(dtype=torch.bfloat16 | torch.float16)` 与 `fractal_grad_scaler()` 下运行完整 `FractalCurveViT`（覆盖 `forward_image_adaptive`、`forward_scored`、`forward_image` 及 DAFM 开关），并接入 `NaNGuard`（`cross_entropy` 与 `R12AuxLoss` 在 `autocast` 外以 FP32 计算）。
*   **When**：先执行正常前反向步；随后在独立验证中向反向计算图注入受控 `+inf` 梯度（保持前向 `loss` 有限）。
*   **Then**：正常步在全部支持组合下无任何 dtype `RuntimeError`，输出 `logits` 保持 `float32`；溢出注入步中 `NaNGuard.is_healthy` 返回 `False` 并阻止 `optimizer.step()`（权重逐元素不变），且显式断言 `scaler.get_scale()` 按 `backoff_factor=0.5` 减半（`2048.0 → 1024.0`）。

### CUJ 3: 完整图像模型 `torch.compile` 零图断裂验证

*   **Given**：构建包含 `PatchEmbed`、`QuadtreeCandidateGrid`、`RegionScorer`、`HilbertOptimalSplitter`、`use_lca_bias=True`、`use_pattern_plugin=True`、`use_dynamic_weight=True` 与 `FractalTransformerBlock` 的完整 `FractalCurveViT`。
*   **When**：分别在 `eval()` 与 `train()` 模式下对完整图像入口执行 `torch._dynamo.explain`。
*   **Then**：端到端 `graph_break_count == 0`、`graph_count == 1`，且模型热路径不存在隐式 `nonzero().numel()` / `.item()` / `.tolist()` host 同步。

### CUJ 4: 公平基线与逐模块 Bottom-Up / Top-Down 消融实验

*   **Given**：通过 `vit_baseline_config` 与 `fractal_vit_config` 创建的同一套 `FractalCurveViT` 模型类与 `training.py::train_step`，固定随机种子与分辨率。
*   **When**：仅通过 `FractalViTConfig` 切换：① 全部创新模块关闭 + 2 幂均匀网格（如 `16×16=256`）标准 ViT 基线；② 逐项开启 2D Axial RoPE、分形子空间 RoPE（保持 `dim_topo` 划分并将 `dim_phys` 恒等透传）、LCA 偏置、Hilbert 模式插件、`_residual_gate`、`AlphaModulator`、`LogitsClamp`、`H1SS`/`H-Entmax` 与 `R12AuxLoss`；③ 从完整模型逐项关闭单个模块。
*   **Then**：所有变体共享同一数据流与优化器分组，无 C4 `ValueError` 崩溃或死参数；CLS 与 padding 在变长或不同池化模式下零泄露。

---

## Technical Plan (Architecture)

所有改动遵循分层单向 DAG：`core/` → `models/` / `utils/` → `training.py`。具体签名、参数默认值与实现级 kwargs 统一收敛在《Detailed Implementation Plan》，本节聚焦架构边界、数学契约与数据流。

### 端到端数据流总览

```mermaid
flowchart TD
    IMG["images [B, 3, H, W]"] --> SC["SharedConv (channels_last)"]
    SC --> SF["shared_features [B, D, H/p, W/p]"]

    subgraph UP["上游候选生成与区域打分 (零图断裂, < 3K 参数)"]
        CG["QuadtreeCandidateGrid<br/>(归一化 [0,1] 静态 Buffer: norm_boxes/depths/paths/hilbert_order/parent/child)"]
        SF --> AP["多尺度 adaptive_avg_pool2d(2^d, 2^d)<br/>d in [cand_min_level, cand_max_level]"]
        AP -->|"cand_feats [B, N_cand, D]"| RS["RegionScorer (仅 h1ss)<br/>LayerNorm -> Linear(bias=False) + DepthBias"]
    end

    RS -->|"raw_scores [B, N_cand]"| SP["Splitter (h1ss | entmax | uniform)<br/>零均值中心化 + Midpoint Sigmoid STE"]
    AP -->|"cand_feats (仅 entmax)"| SP
    CG -->|"depths, hilbert_order"| SP

    subgraph EMB["下采样 FPN 与零断裂 PatchEmbed"]
        SF --> FPN["Downsampling FPN<br/>FPN_0(H/p) -> FPN_1(H/2p) -> FPN_2(H/4p)"]
        SF -.->|"reuse shared_features<br/>(防 BN 二次更新)"| EMB
        SP -->|"selected [B, K]"| GS["Batched F.grid_sample (S=2)<br/>+ 静态 one-hot FPN 层加权求和"]
        CG -->|"norm_boxes, paths"| GS
        FPN --> GS
        GS --> DAFM["Optional DAFM + LayerNorm<br/>+ Optional Embed RoPE (默认关闭)"]
    end

    DAFM --> CLS["注入 CLS (槽位 0) + 乘法 STE 桥<br/>patch * sel_ste"]
    SP -->|"sel_ste, soft_probs"| CLS

    CLS --> PAT["Optional HilbertPatternEncoder<br/>(仅掩码 patch [:, 1:], padding 排尾)"]
    PAT --> BLK["depth × FractalTransformerBlock<br/>RoPE + DropPath + Optional Depth Gate<br/>+ Optional Value 流 STE 门"]
    SP -->|"sel_ste (Value 门)"| BLK
    BLK --> FN["Optional final_norm (LayerNorm, 默认开启)"]
    FN --> POOL["CLS 隔离池化<br/>cls: [:, 0] | mean/weighted: 仅 [:, 1:]"]
    POOL --> HEAD["Linear Head -> Optional LogitsClamp(±10)<br/>-> Optional AlphaModulator (H 仅计 patch)"]
    HEAD --> LOGITS["FP32 logits [B, num_classes]"]

    RS -.->|"raw_scores (h1ss)"| R12["FP32 R12AuxLoss (autocast 外)<br/>固定 0.10/0.10 · L_tree + L_skew(P_soft)"]
    SP -->|"soft_probs"| R12
    CG -->|"parent_idx, child_idx, depths"| R12
    LOGITS --> TR["training.py::train_step<br/>AMP fwd -> FP32 loss -> backward -> unscale_ -> NaNGuard -> clip -> step"]
    R12 --> TR
```

---

### 1. 上游四叉树候选网格与区域打分头

*   **分辨率无关的静态候选几何（`models/quadtree_candidates.py`）**：构造期仅根据 `(cand_min_level, cand_max_level, max_level)` 预计算并注册归一化 `[0, 1]` 非持久化静态 buffer（`norm_boxes`、`depths`、`paths`、`hilbert_order`、`parent_idx`、`child_idx`），按行主序 `(gy, gx)` 枚举以与 PyTorch `adaptive_avg_pool2d` 展平序 1:1 对齐，并复用现有 `fractal_path.quadrant_paths` 与 `HilbertCurve.xy_to_d_batch`。避免运行期懒缓存 Python `dict` 导致的首次图断裂与设备漏迁。
*   **轻量区域打分头（`RegionScorer`，仅 `splitter_type == "h1ss"` 实例化）**：复用 `SharedConv` 产出的 `shared_features`，经静态层级 `adaptive_avg_pool2d(2^d, 2^d)` 提取特征（要求 $2^{\text{cand\_max\_level}} \le \min(H', W')$，防止静默上采样），再通过 `LayerNorm → Linear(bias=False)` 加活跃层 `depth_bias` 输出 `raw_scores: [B, N_cand]`。预计参数量 `< 3K`（ViT-B 下仅 `2,315`），满足 A6 上限（`< 10K`）。
*   **多尺度层级特征池语义（保留 A4 `child <= parent`）**：扁平 Top-K 允许父子节点共存与局部留白，定义为**“粗粒度上下文 + 细粒度细节共存的多尺度层级特征池”**，不强制严格 G1 Coverage / G3 Disjointness 互斥叶划分。保留 A4 `L_tree`（子超父惩罚），配合 `R12AuxLoss` 的活跃区间 `uniform` 先验实现多尺度均衡。该契约同步更新至 `docs/AXIOM_REFERENCE.md`。

### 2. 分割器重构：零均值中心化中点 Sigmoid STE 与 Value 流梯度桥

*   **零均值中心化 + 脱离计算图中点阈值 Sigmoid STE（`models/hilbert_splitter.py`）**：
    *   为同时消除原 1-hot Softmax 的 `420.5×` 秩坍塌、偏置单调漂移以及对 `t` 反传引发的 $O(K)$ 边界梯度尖峰，在平滑后首先执行零均值中心化：
        $$z_0 = \text{smoothed} - \operatorname{mean}(\text{smoothed})$$
        再缩放并按训练态叠加 Gumbel 噪声得到 $z = z_0 \cdot \gamma + g$，取脱离计算图的中点阈值 $t = \frac{1}{2}(z_{(K)} + z_{(K+1)}).\text{detach}()$：
        $$p_i = \sigma\!\left(\frac{z_i - t}{\tau}\right), \qquad m_i = \mathbb{1}[i \in \text{selected}], \qquad \text{ste}_i = (m_i - p_i).\text{detach}() + p_i$$
    *   常数平移 $c$ 在中心化步骤即满足 $\partial z_0 / \partial c \equiv 0$，补偿梯度 $-\frac{1}{N}\sum_j g_j$ 均匀分摊至全部 $N$ 个候选，零边界尖峰；当 `k_eff == N_cand` 时直接全选跳过 `topk(k+1)`。
*   **Value 流 STE 梯度桥（替代浮点 `attn_mask` 偏置）**：
    *   单路 `tokens[:, 1:] * sel_ste` 紧接尺度不变的 `blocks[0].norm1`，在 `depth=1, pool='cls'` 下梯度会衰减至 `1.4e-10`。
    *   方案改为在 `ManifoldNativeAttention` 投影后的 **Value 流**上施加层缩放乘法门控（单开关 `use_value_ste_gate: bool = True`）：
        $$V_{\text{patch}} \leftarrow V_{\text{patch}} \cdot \left(1.0 + \frac{\text{sel\_ste} - 1.0}{\max(\text{depth}, 1)}\right)$$
    *   前向恒等（`sel_ste == 1`），反向在 `depth=1, pool='cls'` 即可获得未衰减一阶梯度，同时**不向 SDPA 传入 `requires_grad=True` 的浮点 `attn_mask`**，保持 FlashAttention / cuDNN SDPA 100% 可用（规避 ViT-B 下 ~5–7 GB `MATH` 显存回退）；未做 softmax 中心化的全局均值项由上方的零均值中心化抵消。
*   **训练期默认探索、温度初始化与动态 $K$**：
    *   `HilbertOptimalSplitter` 默认初温改为 `SPLITTER_TEMP_START (1.0)`；`forward_scored` 与 `forward_image_adaptive` 默认 `hard=None`（自动跟随 `not self.training`）。
    *   保留 `HMFT_K_HARD_GLOBAL_POOL = 8` 作为默认最小下限；自适应模式下约定预算 $K \le N_{\text{cand}} // 2$（如 `[1, 4]` 下 $N_{\text{cand}}=340$ 时取 `K = 64 / 128`），`K = 256` 专用于 2 幂 `16×16` 均匀网格基线。
*   **统一 Splitter 注入**：支持 `"h1ss"`（默认）、`"entmax"`（复用 `HilbertOrderedEntmaxSplitter`，不创建 `RegionScorer`，其 `soft_probs` 写入 `auxiliary_outputs["candidate_scores"]`，`_EntmaxGradFirewall` 改为默认关闭的 `enable_grad_firewall: bool = False`）、`"uniform"`（2 幂精确网格，不创建打分与分割参数）。

### 3. 下采样 FPN 金字塔、单引擎 Batched `grid_sample` 与 `SharedConv` 复用

*   **2× 下采样 FPN 与相对深度路由（`models/patch_embed.py`）**：`FPN_0` 取 `SharedConv` 原始输出，后续层级逐级 2× 平均池化 + 3×3 卷积；`fpn_level` 改为相对映射 $\operatorname{clamp}(\text{ref\_max\_level} - d, 0, L_{\text{fpn}} - 1)$，使最细候选层路由至 `FPN_0`。`B=64, D=256, 224×224, p=4` 下三层总 FP32 激活由 `4,116 MB` 降至 `257 MB`（降幅 `93.8%`，峰值单张量 `196 MB`）。
*   **复用单次 `shared_features`**：`forward_image_adaptive` 先调用 `shared_conv(images)`，再将该张量传入 `forward_tensors(..., shared_features=shared_features)`，避免重复执行 stem 计算及训练态 `BatchNorm2d` 二次更新 `running_mean / running_var`。
*   **唯一零图断裂池化引擎**：`forward_tensors` 对全量框使用固定 $S \times S$（默认 `2×2`）归一化网格执行原生 batched `F.grid_sample`，按静态 one-hot FPN 层掩码加权求和，消除 `torch.nonzero`、`numel() == 0`、`for b in range(B)` 与 `index_put` dtype 崩溃。DAFM `depth_onehot` 与 `tokens` buffer 统一对齐 `pooled.dtype`。遗留 `forward(images, split_results)` 同步翻转框缩放为 `1 / 2^level` 并将 `roi_align` 包裹 FP32 `autocast(enabled=False)`。
*   **暂缓项**：`RegionScorer` 的 `adaptive_avg_pool2d` 与 `PatchEmbed` 的 `grid_sample` 本轮保持解耦，确保 `forward_image_adaptive` 与 `forward_scored` 特征提取语义一致（单次融合池化记入 `Future Improvements`）。

### 4. 2D Axial 中心坐标 RoPE、双 RoPE 解耦与 C4 合法配置

*   **格中心坐标与真 2D Axial RoPE**：`coords_from_paths` 支持 `center=True`（返回格中心 $(x_c, y_c)$，`depth <= 0` 返回 `(0, 0)`）。`Cartesian2DRoPE` 拆分为前/后半维独立旋转 $x$/$y$（直接返回 `(cos_phi, sin_phi)` 并在 FP32 下执行复数旋转），消除 `atan2` 径向丢失（$L=4$ 冲突率由 `43.4%` 降至 `0%`）与 `cos/sin → atan2` 往返。
*   **解除重复 RoPE**：`HilbertNativePatchEmbed` 新增 `use_embed_rope: bool = False`（默认关闭）。
*   **C4 合法性与 `rope_mode="fractal"` 兼容**：将 `resolve_c4_max_level` 置于 L2 `models/fractal_rope.py`（避免 L2 `dim_topo` 泄露进 L1 `core/constants.py`）。`rope_mode="fractal"` 消融默认保留 `dim_topo = int(dim_head * (1 - phys_ratio))` 并将 `dim_phys` 切片恒等透传，确保在 `dim_head=32/64, max_level=3/6` 推荐基线上不触发 C4 `ValueError`。未启用分支对应子模块置 `None`，杜绝消融死参数。

| 典型配置 | `dim` / `heads` / `dim_head` | `D_phys` / `D_topo` (`phys_ratio=0.25`) | 合法 `max_level` | 推荐实验配置 `(max_level, cand_range, K)` |
|---|---|---|---|---|
| Tiny / CIFAR | `192 / 6 / 32` | `8 / 24` | `{1, 2, 3, 4, 6, 12}` | `32×32` → `(3, [1,3], 16)`；`64×64` → `(4, [1,4], 32)` |
| Small / ViT-S | `384 / 6 / 64` | `16 / 48` | `{1, 2, 3, 4, 6, 8, 12}` | `224×224` / `256×256` → `uniform 16×16=256`；`h1ss` `[1,4]` `K=128 / 64` |
| Base / ViT-B | `768 / 12 / 64` | `16 / 48` | `{1, 2, 3, 4, 6, 8, 12}` | `224×224` / `256×256` → `uniform 16×16=256`；`h1ss` `[1,4]` `K=128 / 64` |

### 5. CLS 与 Padding 严格隔离

*   **`HilbertPatternEncoder`**：仅作用于 `hidden[:, 1:]`，卷积前后均乘以 `(patch_depths >= 0)` 掩码并改为残差更新；排序前将 padding（`patch_depths < 0`）的 `hilbert_index` 置为 `torch.iinfo(torch.long).max`，确保 padding 严格沉至序列尾部而不破坏有效 patch 邻接（验收目标：扰动 padding 对有效输出偏移为 `0.0`）。
*   **池化、`AlphaModulator` 与 `num_tokens`**：`pool='mean'`、`pool='weighted'`、`AlphaModulator` 的 $H$ 与 `stats.num_tokens` 均严格排除槽位 0（CLS）；`forward_scored` / `forward_image_adaptive` 的 `weighted` 池化传入连续软概率 `soft_probs.gather(1, selected)`。

### 6. Transformer 主干归一化、正则与同构门控

*   在池化前新增可选 `final_norm`（`nn.LayerNorm(dim)`，默认开启）；在 `FractalTransformerBlock` 新增零图断裂 `DropPath` 与 `use_residual_gate: bool = True` 开关。
*   **不引入 `cls_only_gate` 特例**：保持全部 block 结构和 `state_dict` 同构，末层 `_residual_gate` 依赖第 0 行 CLS 接收梯度，配合参数张量级梯度检查即可。

### 7. FP32 `R12AuxLoss`（固定正权重 + 活跃区间先验）

*   仅保留固定非负超参权重（默认 `lambda_tree = 0.10, lambda_skew = 0.10`，不进入优化器），移除易发散/易钳制陷阱的可学习不确定性分支。
*   `balanced_prior` 与新增的 `soft_depth_distribution` 均严格限定在活跃候选区间 `[cand_min_level, cand_max_level]`；默认 `prior_type = "uniform"`（避免 `4^{-d}` 在深层产生 $16^d$ 抑制偏置），保留 `"geometric"` 为可选。
*   `cross_entropy` 与 `R12AuxLoss` 强制在 `torch.amp.autocast` 上下文**外**以 `float32` 计算，杜绝 FP16 下 `eps` 下溢。

### 8. 数值防御时序与 `training.py` 闭环

*   `FractalCurveViT` 与 `HilbertNativePatchEmbed` 新增 `enable_nan_grad_hooks: bool = False`（默认关闭），确保非有限梯度原样保留至 `scaler.unscale_()` 与 `NaNGuard.is_healthy()`。
*   `training.py` 本轮聚焦 `build_param_groups`（排除 `ndim < 2`、`cls_token`、`delta_theta`、`_residual_gate`、`depth_bias` 与恒等核 `smoother.conv.weight` 的 weight decay）与 `train_step`（显式调用 `model.forward_image_adaptive(images)`；执行 `AMP forward → FP32 loss → backward → unscale_ → NaNGuard (False 则 zero_grad + scaler.update 早退) → dynamic_grad_clip_norm → step → update`）。
*   PyTorch `2.12.1+cu130` 实测确认：`unscale_ → zero_grad → update`（跳过 `step()`）与 `unscale_ → step → update` 均会触发 `GradScaler` 从 `2048.0` 退避至 `1024.0`。

### 9. 统一配置对象与消融开关矩阵

新增冻结数据类 `FractalViTConfig` 收敛全部开关与 `__post_init__` 校验（含预设工厂 `vit_baseline_config` 与 `fractal_vit_config`），避免 30+ 扁平 kwargs 散落在 `FractalCurveViT.__init__`：

| `FractalViTConfig` 字段 | `vit_baseline_config` | `fractal_vit_config` | 所属模块 |
|---|---|---|---|
| `splitter_type` | `"uniform"` | `"h1ss"` / `"entmax"` | `FractalCurveViT` |
| `num_tokens_k` | `256`（`16×16`）或 `16`（`4×4`） | `128` / `64` / `16` / `None`（默认 `8`） | `FractalCurveViT` / `Splitter` |
| `rope_mode` / `phys_ratio` | `"none"` 或 `"axial_2d"` / `0.25` | `"dual"` / `"fractal"` / `0.25` | `ManifoldNativeAttention` |
| `use_value_ste_gate` | `False` | `True` | `ManifoldNativeAttention` |
| `use_embed_rope` | `False` | `False`（可选 `True` 消融） | `HilbertNativePatchEmbed` |
| `use_residual_gate` | `False` | `True` | `FractalTransformerBlock` |
| `use_alpha_modulator` / `use_logit_clamp` | `False` / `False` | `True` / `True` | `FractalCurveViT` |
| `use_final_norm` / `drop_path_rate` | `True` / `0.1` | `True` / `0.1` | `FractalCurveViT` / `Block` |
| `use_lca_bias` / `use_pattern_plugin` | `False` / `False` | 独立开关 | `FractalCurveViT` |
| `use_dynamic_weight` | `False` | 独立开关 | `HilbertNativePatchEmbed` |
| `ffn_type` / `pool` | `"gelu"` / `"swiglu"`, `"cls"` | `"swiglu"`, `"cls"` / `"mean"` / `"weighted"` | `FractalCurveViT` |
| `enable_nan_grad_hooks` | `False` | `False` | `FractalCurveViT` & `PatchEmbed` |

---

## Alternatives Considered

### Alternative A: 自顶向下递归四叉树分裂打分

*   **Pros**: 天然满足严格的 G1 Coverage 与 G3 Disjointness 互斥叶划分。
*   **Cons**: 每张图像分裂深度与分支拓扑随内容变化，包含数据依赖控制流，必然触发 `torch.compile` 图断裂且难以在 batch 内对齐等 token 预算 $K$。
*   **Reason for Rejection**: 数据依赖递归控制流阻断全图编译与静态 batch 对齐，改用扁平预计算多尺度候选池 + A4 `L_tree` 软约束。

### Alternative B: 独立轻量 CNN 旁路打分头

*   **Pros**: 与主干 `SharedConv` 特征解耦，可独立调节通道数与感受野。
*   **Cons**: 引入额外骨干参数与前向 FLOPs，违背 A6 Simplicity 约束（`< 10K` 参数），污染与标准 ViT 的参数量对齐。
*   **Reason for Rejection**: 增加额外骨干开销且破坏基线对齐，改为复用 `shared_features` 的轻量 `RegionScorer`（预计 `< 3K` 参数）。

### Alternative C: 运行期按 `(H, W)` 懒缓存候选网格 Python `dict`

*   **Pros**: 支持任意非预期分辨率即时生成像素框。
*   **Cons**: 首次访问新分辨率写入 Python `dict` 触发 Dynamo 图断裂，无法被 `model.to(device)` 自动迁移，且 `lru_cache` 受 AST 门禁禁止。
*   **Reason for Rejection**: 存在图断裂与设备迁移隐患，改为构造期注册分辨率无关的归一化 `[0, 1]` 静态 `register_buffer`。

### Alternative D: 保留单 1-hot Softmax、直接对 `t` 反传或使用 Sinkhorn/SoftTopK

*   **Pros**: 理论形式简洁，Sinkhorn/SoftTopK 更逼近 K-hot 边际。
*   **Cons**: 单 1-hot Softmax 实测产生 `420.5×` 秩坍塌；直接对 `t = 0.5*(z_(K) + z_(K+1))` 反传会让第 $K$/$K+1$ 边界 token 承受 $O(K)$ 梯度尖峰（`K=128` 时暴涨两个数量级）；Sinkhorn/SoftTopK 多步迭代增加编译展开与显存成本。
*   **Reason for Rejection**: 采用“STE 前零均值中心化 + 脱离计算图 `t.detach()`”兼顾零偏置漂移与零边界尖峰。

### Alternative E: 保留上采样 FPN 或取消多层 FPN

*   **Pros**: 取消多层 FPN 可进一步简化结构。
*   **Cons**: 原 2× 上采样与 `fpn_level` 语义倒置且 `B=64, D=256, 224×224` 单张量占 `3.06 GB`；完全取消失去多尺度归纳偏置。
*   **Reason for Rejection**: 改为 2× 下采样 FPN + 相对深度路由，兼顾正确尺度与 `93.8%` 显存缩减。

### Alternative F: `R12AuxLoss` 使用 `softplus` 或 `log_var` 可学习权重

*   **Pros**: 表面上支持自适应调节辅助损失权重。
*   **Cons**: `softplus` 对非负损失单调衰减至 `0`；`log_var` 硬 `clamp` 存在负损失、权重尖峰与死梯度陷阱，并增加 `training.py` 参数组负担。
*   **Reason for Rejection**: 本轮固定 FP32 正权重（`0.10 / 0.10`），确保消融对比无隐性权重漂移。

### Alternative G: 3 模式 `ste_attn_bias_mode` 浮点注意力偏置

*   **Pros**: 理论梯度经过 softmax 中心化。
*   **Cons**: PyTorch SDPA 对 `requires_grad=True` 的浮点 `attn_mask` 无条件回退 `MATH` 后端，ViT-B 额外增加约 `5–7 GB` 显存并引入 3 模式膨胀。
*   **Reason for Rejection**: 替换为单开关 Value 流 STE 门（`V_patch * (1 + (sel_ste - 1) / depth)`），保持 FlashAttention / cuDNN SDPA 可用。

### Alternative H: 保留 `14×14=196` 连续坐标兼容分支或废除 `HMFT_K_HARD_GLOBAL_POOL = 8`

*   **Pros**: 形式上贴合 ViT-P16 的 `196` token。
*   **Cons**: `14×14` 非 2 幂导致四叉树量化抖动并引入 `continuous_coords` 跨层透传；废除常量破坏门禁测试。
*   **Reason for Rejection**: 锁定 2 幂 `16×16=256` 为均匀基线，自适应 `[1,4]` 使用 `K=128/64`，保留常量 `8` 为默认最小下限。

### Alternative I: 保留按桶 `torch.nonzero` 或维护双零断裂 `roi_align` 引擎

*   **Pros**: 理论上可跳过未命中桶计算。
*   **Cons**: `torch.nonzero` + `numel() == 0` 直接触发 Dynamo 图断裂与 host 同步；同时维护两套零断裂池化引擎属冗余设计。
*   **Reason for Rejection**: 统一以原生 batched `F.grid_sample` 作为唯一零图断裂池化引擎。

---

## Non-Functional Requirements

*   **Performance & Memory**: 下采样 FPN 在 `B=64, D=256, 224×224, p=4` 下三层总 FP32 激活应由 `4,116 MB` 降至 `257 MB`（降幅 `93.8%`，峰值单张量 `196 MB`）；完整 `forward_image_adaptive` 目标达成 `torch._dynamo.explain` 端到端 `graph_break_count == 0` 且零隐式 host 同步；Value 流 STE 门不触发 SDPA `MATH` 回退。
*   **Backward Compatibility**: `HMFT_K_HARD_GLOBAL_POOL = 8` 保持不变；保留 `forward(tokens, levels_info)`（纯 3D）、`forward_image(images, split_results)`、`forward_scored(...)` 既有入口；`enable_nan_grad_hooks`、`use_embed_rope`、`enable_grad_firewall` 默认均关闭以保障数值防御。
*   **Security & Privacy**: 无新增外部网络调用、凭证处理或敏感数据持久化。

## Risks & Mitigations

| 风险项 | 触发条件与影响 | 缓解措施 |
|---|---|---|
| **候选池规模指数增长** | 若 `cand_max_level >= 5`（如 `d=5` 时 `N_cand=1364`），打分与平滑开销上升。 | 默认限制 `cand_range=[1, 4]`（`N_cand=340`），并在构造期校验 $2^{\text{cand\_max\_level}} \le \min(H//p, W//p)$。 |
| **FPN `ceil_mode=True` 奇数尺寸偏移与 `S=2` 欠采样** | 输入特征图逐级下采样出现奇数边长（如 `14 → 7 → 4`）时，边缘网格可能出现最高 `12.5%` 空间偏移；`S=2` 对极粗 `depth=1` 框存在采样稀疏。 | 推荐实验使用 2 幂或 `16` 倍数分辨率；必要时可在 `grid_sample_size` 调高至 `3`/`4`。 |
| **CUDA `adaptive_avg_pool2d` 反向非确定性** | 当 `(H/p) % (2^d) != 0`（如 `224/4=56, d=4`）时，CUDA 原子累加反向存在微小数非确定性。 | Stage 0 门禁使用 `32×32` 整除尺寸；大规模实验在 `Risk` 中允许微小数浮动并记录随机种子。 |
| **Value 流 STE 门非中心化梯度** | `V_patch * sel_ste` 产生 $\sum_i A_{ij}\langle g_i, V_j \rangle$，未减去 softmax 均值项。 | 依赖 `HilbertOptimalSplitter` 的零均值中心化抵消全局均值漂移，并在 Stage 0 监控选区熵演化。 |
| **扁平 Top-K 与严格互斥树差异** | 允许父子共存与局部留白，可能占用部分 token 预算。 | 强制自适应 $K \le N_{\text{cand}} // 2$（如 `[1, 4]` 取 `64/128`）并保留 A4 `L_tree` 与 `uniform` 先验约束。 |
| **未入选候选再入选依赖** | `t.detach()` 后未入选候选不直接从 `sel_ste` 获任务梯度。 | 依赖 `HilbertScoreSmoother` 邻域耦合、训练期 Gumbel 探索、`L_tree`（覆盖全部父子边）与 `L_skew(P_soft)`（覆盖全部 $N_{\text{cand}}$）协同更新。 |

## Future Improvements

*   **评测与 Checkpoint 子系统**：在 Stage 0 通过后另行规划 `evaluate`、`save_checkpoint`、`load_checkpoint` 与学习率调度器。
*   **单次融合 FPN 池化**：若后续 GPU Profile 表明 `RegionScorer` 与 `PatchEmbed` 双池化成为瓶颈，再评估合并为单次 `FPN + adaptive_avg_pool2d + torch.gather` 以及 `"uniform"` 基线直达单层 FPN 优化。
*   **静态树乘积叶概率分解**：若实验表明扁平多尺度池的父子重叠显著损害精度，可在零图断裂前提下尝试 $p_{\text{leaf}}(u) = (1 - q_u)\prod_{a\in\text{anc}(u)} q_a$。

---

## Detailed Implementation Plan

以下按 4 个原子 Phase 组织全部新建/修改文件；每个 Phase 结束均附带可运行的 `pytest` 检查点，确保仓库在每阶段保持可测试状态。所有模块新增公共符号必须同步导出至各自 `__all__`。

### Phase 1: L1 辅助损失修复与测试

#### 1. `src/fractal_curve_vit/core/measure_auxiliary_loss.py` (Modify)
*   `balanced_prior(max_level: int, min_level: int = 0, prior_type: Literal["geometric", "uniform"] = "uniform", device: torch.device | None = None) -> Tensor`：仅在 `[min_level, max_level]` 活跃区间构建并重归一化；默认 `"uniform"`，可选 `"geometric"`。
*   新增 `soft_depth_distribution(soft_probs: Tensor, depths: Tensor, max_level: int, min_level: int = 0) -> Tensor`：按连续 `soft_probs` 对活跃区间深度加权归一化（分母 clamp 至 `EPS`）。
*   `R12AuxLoss.__init__(self, lambda_tree: float = R12_LAMBDA_TREE, lambda_skew: float = R12_LAMBDA_SKEW, min_level: int = 0, prior_type: Literal["geometric", "uniform"] = "uniform")`：仅保留固定非负 buffer（移除无约束 `nn.Parameter`），并暴露 `@property alpha_tree` / `@property alpha_skew` 返回当前固定正权重以兼容读取。

#### 2. `tests/math_invariance/test_r12_aux_loss_v3.py` (Modify)
*   更新断言：验证固定正权重（不进入 `parameters()`）、`alpha_tree`/`alpha_skew` 属性值、活跃区间 `[min_level, max_level]` 先验重归一化、`"uniform"`/`"geometric"` 模式以及 `soft_depth_distribution` 对 `soft_probs` 可微。

*   **Phase 1 Checkpoint**: `pytest -q tests/math_invariance/test_r12_aux_loss_v3.py tests/math_invariance/test_acceptance_l1_v3.py`

---

### Phase 2: L2 候选生成、分割器、2D Axial RoPE、下采样 FPN 与注意力

#### 3. `src/fractal_curve_vit/models/quadtree_candidates.py` (Create)
*   `QuadtreeCandidateGrid(nn.Module)`：构造期按 `(gy, gx)` 行主序预计算并注册归一化 `[0, 1]` 非持久化 buffer（`norm_boxes`、`depths`、`paths`、`hilbert_order`、`parent_idx`、`child_idx`），校验 $0 \le d_{\min} \le d_{\max} \le L_{\max}$，复用 `fractal_path.quadrant_paths` 与 `HilbertCurve.xy_to_d_batch`（`hilbert_order = argsort(distance, stable=True)`）。
*   `extract_candidate_features(shared_features: Tensor, cand_min_level: int, cand_max_level: int) -> Tensor`：校验 $2^{\text{cand\_max\_level}} \le \min(H', W')$，静态遍历层级执行 `F.adaptive_avg_pool2d` 并展平拼接为 `[B, N_cand, D]`。
*   `RegionScorer(nn.Module)`：`LayerNorm(dim) → Linear(dim, 1, bias=False)` + 活跃层偏置 `nn.Embedding(cand_max_level - cand_min_level + 1, 1)`（以 `depths - cand_min_level` 索引），输出 `raw_scores: [B, N_cand]`。
*   `UniformGridGenerator(nn.Module)`：仅支持 2 幂精确网格（如 `d=4` 对应 `16×16=256`、`d=2` 对应 `4×4=16`），复用相同 buffer 格式。

#### 4. `src/fractal_curve_vit/models/fractal_path.py` (Modify)
*   `coords_from_paths(paths, depths, max_level, center: bool = False)`：当 `center=True` 时对 `depths >= 1` 叠加半格中心偏移 $2^{-(d+1)}$，对 `depths <= 0` 返回 `(0.0, 0.0)`；`ManifoldNativeAttention` 调用处传入 `center=True`。

#### 5. `src/fractal_curve_vit/models/fractal_rope.py` (Modify)
*   重构 `Cartesian2DRoPE(dim: int, theta: float = 10000.0)` 为 2D Axial 坐标 RoPE（校验 `dim % 4 == 0`），`forward(coords, depths=None, grid_scale=1.0)` 直接返回 `(cos_phi, sin_phi)`（`depths <= 0` 掩零），`apply_rotation` 在 FP32 下旋转后回原 dtype，移除 `cos/sin → atan2` 往返。
*   新增 `resolve_c4_max_level(image_size, min_patch_size, dim_topo, max_level_limit=8) -> int`：起步 `max(1, compute_max_level(...))`，向上寻找整除 `dim_topo // 2` 的最近合法深度，无解抛出 `ValueError`。

#### 6. `src/fractal_curve_vit/models/hilbert_splitter.py` (Modify)
*   `HilbertOptimalSplitter.__init__(self, k: int | None = None, temperature: float = SPLITTER_TEMP_START)`：`k is None` 回退 `HMFT_K_HARD_GLOBAL_POOL`；默认初温 `1.0`。
*   在进入 Sigmoid STE 前对平滑后分数执行零均值中心化 `z = smoothed - smoothed.mean(dim=-1, keepdim=True)`；保留 `t.detach()` 的中点阈值 Sigmoid STE（含 `k_eff == N_cand` 全选跳过 `topk(k+1)` 保护）。
*   新增 `select_topk_ste_with_probs(scores, hard=None, uniform=None, hilbert_order=None) -> tuple[Tensor, Tensor, Tensor]`（`hard is None` 时取 `not self.training`），保留 `select_topk_ste` 返回二元组向后兼容。

#### 7. `src/fractal_curve_vit/models/hilbert_entmax.py` (Modify)
*   `HilbertOrderedEntmaxSplitter.__init__` 新增 `enable_grad_firewall: bool = False`（默认关闭，避免反向静默 `nan_to_num` 致盲 `NaNGuard`/`GradScaler`）。
*   新增 `select_topk_ste_with_probs(features, hilbert_order, depths, k) -> tuple[Tensor, Tensor, Tensor]`（使用 `entmax_1_5` 稀疏概率作为 `soft_probs`，`mask_ste = (hard_mask - soft_probs).detach() + soft_probs`，含 `k >= N_cand` 保护）。

#### 8. `src/fractal_curve_vit/models/patch_embed.py` (Modify)
*   `build_fpn_pyramid(features, convs)` 改为逐级 `F.avg_pool2d(current, kernel_size=2, stride=2, ceil_mode=True)` + `convs[l]`（`fpn_conv[0]` 维持 `nn.Identity()`）。
*   `fpn_level(depths, fpn_levels: int = 3, ref_max_level: int = 4)` 改为 `clamp(ref_max_level - depths, 0, fpn_levels - 1)`（类内部未传时传入 `self.max_level`）。
*   `HilbertNativePatchEmbed.__init__` 新增 `use_embed_rope: bool = False`、`enable_nan_grad_hooks: bool = False`、`grid_sample_size: int = 2`（保留 `use_interpolated_pooling: bool | None = None` 显式兼容参数；`None` 时按 `grid_sample` 主路径）。
*   重构 `forward_tensors(images, boxes, depths, normalized_boxes=False, precomputed_paths=None, ref_max_level=None, shared_features=None)`：传入 `shared_features` 时跳过 `self.shared_conv`；统一生成 `[B, K, S*S, 2]` 归一化网格，静态遍历 FPN 层执行原生 batched `F.grid_sample(..., padding_mode="border", align_corners=False)` + one-hot 静态层掩码加权求和；`normalized_boxes=True` 且 `precomputed_paths=None` 时按 `(W, H)` 缩回像素再编码路径。
*   遗留 `forward(images, split_results)` 同步更新：`_dynamic_roi_align` / `_interpolated_pool` 框缩放翻转为 `1.0 / (2 ** level)`，`roi_align` 包裹 `autocast(enabled=False)` FP32；`forward` 输出 `tokens` 缓冲对齐 `pooled.dtype`、DAFM `depth_onehot` 对齐 `pooled_features.dtype`、空 token 分支 `levels_info` 统一全 `-1` + 末列 `0`。

#### 9. `src/fractal_curve_vit/models/manifold_attention.py` (Modify)
*   `ManifoldNativeAttention.__init__` 新增 `rope_mode: Literal["dual", "axial_2d", "fractal", "none"] = "dual"`、`phys_ratio: float = 0.25`、`use_value_ste_gate: bool = False`（默认 `False` 便于单测，由 `FractalCurveViT` 透传）；按 `rope_mode` 条件实例化（未启用分支置 `None`）；`rope_mode="fractal"` 保留 `dim_topo = int(round(dim_head * (1 - phys_ratio)))` 并将 `dim_phys` 切片恒等透传（仅显式 `phys_ratio=0.0` 时全头维做分形旋转）。
*   `forward(x, levels_info=None, attention_mask=None, lca_bias=None, value_ste_gate=None)`：启用 2D Axial 时以 `center=True` 与 `grid_scale=float(1 << max_level)` 计算相位；若 `value_ste_gate is not None`，对投影后的 `v[:, :, 1:]` 执行逐元素乘法门控。

#### 10. Phase 2 对应单元测试 (Create / Modify)
*   **Create**: `tests/math_invariance/test_quadtree_candidates_v3.py`（验证行主序、`norm_boxes`、父子索引、`hilbert_order`、`RegionScorer` 参数量 `< 10K`）。
*   **Modify**: `tests/math_invariance/test_fpn_pyramid_v3.py`、`tests/math_invariance/test_interpolated_fpn_v3.py`、`tests/math_invariance/test_cartesian_rope_v3.py`、`tests/math_invariance/test_manifold_attention_v3.py`、`tests/math_invariance/test_hilbert_splitter_v3.py`、`tests/math_invariance/test_gumbel_ste_v3.py`、`tests/math_invariance/test_entmax_v3.py`。

*   **Phase 2 Checkpoint**: `pytest -q tests/math_invariance/test_quadtree_candidates_v3.py tests/math_invariance/test_fpn_pyramid_v3.py tests/math_invariance/test_interpolated_fpn_v3.py tests/math_invariance/test_cartesian_rope_v3.py tests/math_invariance/test_manifold_attention_v3.py tests/math_invariance/test_hilbert_splitter_v3.py tests/math_invariance/test_gumbel_ste_v3.py tests/math_invariance/test_entmax_v3.py`

---

### Phase 3: L3/L4 Transformer 主干与主模型集成

#### 11. `src/fractal_curve_vit/models/transformer_block.py` (Modify)
*   新增零图断裂 `DropPath(drop_prob)` 并接入注意力与 FFN 残差分支。
*   `FractalTransformerBlock.__init__` 新增 `drop_path: float = 0.0`、`use_residual_gate: bool = True`、`rope_mode: str = "dual"`、`phys_ratio: float = 0.25`、`use_value_ste_gate: bool = False`（不添加 `cls_only_gate` 特例）。
*   `forward(x, levels_info=None, attention_mask=None, lca_bias=None, value_ste_gate=None)` 透传 `value_ste_gate`。

#### 12. `src/fractal_curve_vit/models/fractal_vit.py` (Modify)
*   新增冻结数据类 `FractalViTConfig`（含 `__post_init__` 校验与 preset 工厂 `vit_baseline_config`、`fractal_vit_config`）。
*   `pool_tokens(tokens, depths, mode, split_probs=None)`：`mean`/`weighted` 严格排除槽位 0（`S == 1` 时安全回退 `tokens[:, 0]`），`weighted` 兼容 `[B, K]` 与 `[B, 1+K]`。
*   `FractalCurveViT.__init__` 保留既有位置参数兼容并支持 `config: FractalViTConfig | None = None` 及开关字段（默认 `use_final_norm=True`、`use_residual_gate=True`、`use_alpha_modulator=True`、`use_logit_clamp=True`、`use_value_ste_gate=True`、`enable_nan_grad_hooks=False`、`cand_min_level=1`、`cand_max_level=None`、`splitter_type="h1ss"`、`num_tokens_k=None`、`drop_path_rate=0.0`）。仅当 `patch_embed is not None` 时创建候选网格与对应分割器（`RegionScorer` 仅在 `splitter_type == "h1ss"` 时创建）；`depth == 0` 时跳过 RoPE 维度校验。
*   `forward(tokens, levels_info, attention_mask=None, split_probs=None, value_ste_gate=None)` 保持纯 3D token 语义：
    *   `pattern_encoder` 仅作用于掩码后的 `hidden[:, 1:]`（残差 + 二次掩零），padding 排序前 `hilbert_index` 置 `torch.iinfo(torch.long).max`。
    *   计算层缩放门控 `ste_v = 1.0 + (sel_ste - 1.0) / max(self.depth, 1)` 传入各层 block。
    *   池化前执行 `self.norm`（`final_norm`）。
    *   `AlphaModulator` 的 $H$ 与 `stats.num_tokens` 仅统计 `depths[:, 1:] >= 0` 的有效 patch。
*   新增 `forward_image_adaptive(images, hard=None) -> TrainingStats`：单次调用 `shared_conv` 并向 `forward_tensors` 传递 `shared_features`；`"entmax"` 分支将返回 `soft_probs` 写入 `auxiliary_outputs["candidate_scores"]`；`forward_scored` 默认 `hard=None` 并向 `weighted` 池化传入 `soft_probs.gather(1, selected)`。

#### 13. Phase 3 对应既有测试更新 (Modify)
*   `tests/math_invariance/test_fractal_vit_v3.py`（适配 `final_norm=True`、`num_tokens` 排除 CLS、`pool='mean'` 排除槽位 0）。
*   `tests/math_invariance/test_pattern_plugin_v3.py`（适配 patch-only 残差 `pattern_encoder`、`INT64_MAX` padding 沉底与 `final_norm`）。
*   `tests/math_invariance/test_weighted_pool_v3.py` & `tests/math_invariance/test_weighted_r7_integration_v3.py`（适配排除 CLS 的 `pool='weighted'` 与 `H`）。
*   `tests/math_invariance/test_image_forward_v3.py`、`tests/math_invariance/test_score_selection_v3.py`、`tests/math_invariance/test_default_model_v3.py`（适配 `num_tokens` 排除 CLS、`dim_head=8, depth=0`）。
*   `tests/math_invariance/test_model_grad_hooks_v3.py`（显式传 `enable_nan_grad_hooks=True`，并补充默认 `False` 下 `NaNGuard` 与 `GradScaler` 真实拦截断言）。
*   `tests/math_invariance/test_acceptance_l3_l4_model_v3.py`（适配 `grid_sample`、`len(_nan_grad_hooks) == 0` 默认值与 `num_tokens`）。

*   **Phase 3 Checkpoint**: `pytest -q tests/math_invariance/test_fractal_vit_v3.py tests/math_invariance/test_pattern_plugin_v3.py tests/math_invariance/test_weighted_pool_v3.py tests/math_invariance/test_weighted_r7_integration_v3.py tests/math_invariance/test_image_forward_v3.py tests/math_invariance/test_score_selection_v3.py tests/math_invariance/test_default_model_v3.py tests/math_invariance/test_model_grad_hooks_v3.py tests/math_invariance/test_acceptance_l3_l4_model_v3.py`

---

### Phase 4: 训练闭环、门禁更新、端到端测试与文档同步

#### 14. `src/fractal_curve_vit/training.py` (Modify)
*   `build_param_groups(model: nn.Module, weight_decay: float) -> list[dict]`: 将 `ndim < 2` 参数以及 `cls_token`、`delta_theta`、`_residual_gate`、`depth_bias`、`smoother.conv.weight` 归入 `weight_decay = 0.0` 组。
*   `train_step(model, optimizer, images, targets, *, criterion=F.cross_entropy, aux_loss: R12AuxLoss | None = None, scaler: torch.amp.GradScaler | None = None, nan_guard: NaNGuard | None = None, amp_dtype: torch.dtype | None = None, progress: float = 0.0, current_lr: float = GRAD_CLIP_BASE_LR, base_lr: float = GRAD_CLIP_BASE_LR) -> dict[str, float | bool]`:
    *   若 `hasattr(model.candidate_splitter, "set_temperature")`，先按 `splitter_temperature(progress)` 更新温度。
    *   `optimizer.zero_grad(set_to_none=True)` → 在 `autocast` 下调用 `model.forward_image_adaptive(images)` → 在 **`autocast` 外 FP32** 计算 `criterion(stats.logits.float(), targets)` 与可选 `aux_loss`（仅当 `aux_loss is not None and stats.auxiliary_outputs is not None`）。
    *   `backward` → `scaler.unscale_(optimizer)`（若启用）→ `nan_guard.is_healthy(loss, model)`（`False` 则 `zero_grad` + `scaler.update()` 早退返回 `skipped=True`）→ `dynamic_grad_clip_norm` 裁剪 → `scaler.step` + `scaler.update`。

#### 15. `tests/math_invariance/test_architecture_gates_v3.py` (Modify)
*   在 `_ALLOWED_SYNC_FUNCS` 显式白名单 `("training.py", "train_step")`（训练器边界允许返回 Python `float`/`bool` 指标）。

#### 16. `tests/math_invariance/test_graph_integrity_v3.py` (Modify) & `tests/math_invariance/test_training_loop_closure_v3.py` (Create)
*   `test_graph_integrity_v3.py` 新增完整图像入口 `forward_image_adaptive` 与 `forward_scored` 在 `eval()` / `train()`（含 `all_plugins`）下 `graph_break_count == 0` 断言。
*   新建 `test_training_loop_closure_v3.py` 覆盖 `CUJ 1`（`32×32` 单 batch 过拟合至 `task_loss < 0.05` & `acc == 100%`、首步 `grad is not None`、5 步窗口全部启用参数张量非零有限）、`CUJ 2`（AMP BF16/FP16 + `+inf` 注入断言权重不变且 `scaler.get_scale()` 减半）、`CUJ 4`（`vit_baseline_config` vs `fractal_vit_config` 全开关矩阵无崩溃、CLS/padding 零泄露）。

#### 17. 文档同步 (Modify)
*   `docs/AXIOM_REFERENCE.md`：更新 A5 默认最小下限语义、扁平多尺度层级池语义（保留 A4 `child <= parent`）及 R12 固定正权重裁定。
*   `docs/ACCEPTANCE_AUDIT.md`、`README.md`、`src/fractal_curve_vit/models/README.md`：同步默认关闭内置 NaN Hook、2D Axial RoPE、下采样 FPN 及更新后的验收基线。

*   **Phase 4 Checkpoint**: 执行下方全量 Verification Plan。

### Verification Plan

*   **Unit & Contract Tests**: `uv run pytest -q`（期望 0 失败）。
*   **Architecture Gates**: `uv run pytest tests/math_invariance/test_architecture_gates_v3.py`（分层单向 DAG、零 `_dynamo.disable`、零 `lru_cache`、热路径零 `.item()/.tolist()`、常量锁定全绿）。
*   **Full-Model Graph Integrity**: `uv run pytest tests/math_invariance/test_graph_integrity_v3.py`（断言完整 `FractalCurveViT` `graph_break_count == 0`）；并运行 `uv run python tests/review/L3_graph_integrity/verify_graph_breaks.py` 作为 L1/utils 回归检查（不覆盖整模型）。
*   **Stage 0 Overfit & AMP Gate**: `uv run pytest tests/math_invariance/test_training_loop_closure_v3.py`（核验 `task_loss < 0.05`、`acc == 100%`、AMP BF16/FP16 无 dtype 报错、`GradScaler` `2048.0 → 1024.0` 退避；CUDA 为可选增强环境，CPU 下跳过 DNNL 不支持的 Conv2d BF16/FP16 backward 时须在 GPU 环境补跑一次）。
*   **Static Analysis**: `ruff check src tests`（必需通过）；`ty check`（如环境已安装则执行，未安装允许跳过）。

---

<!-- Provenance: Indicates initial structural drafting via EGM. -->

*Drafted with EGM*
