# FractalCurveViT 逐模块数学架构验收报告

> **验收依据（权威顺序）**
> 1. `/home/brra1n0/myProject/fractal-curve-tokenizer/INVARIANTS_AND_AUDIT.md`
> 2. `/home/brra1n0/myProject/fractal-curve-tokenizer/docs/MODULE_REFACTOR_DECISIONS.md`
> 3. `/home/brra1n0/myProject/fractal-curve-tokenizer/docs/ARCHIVE_INDEX.md`
> 辅助裁定：`docs/AXIOM_REFERENCE.md`、`docs/SOURCE_PROVENANCE.md`、`docs/MIGRATION_AUDIT.md`
>
> **验收原则**：完全从数学架构与指导文档出发，不以旧仓库代码作为架构证据；所有缺陷均遵循 TDD（先写失败 pytest → 精准最小修复 → 回归验证）。

---

## 1. 全量验证摘要

| 检查项 | 结果 |
|---|---|
| 全量 pytest (`.venv/bin/pytest -q`) | **460 passed, 4 skipped**（4 skip 为 V1 对照基线缺失 `core.shape_stabilizer` / `HilbertTopologyLUT`） |
| 三级变量规范门禁 (`test_variable_contract_gates.py`, `test_multires_contract_v3.py`) | **PASS**（Gate 1 签名黑名单、Gate 3 SSOT/`Final`/语义汇点、Gate 4 `override_*`、多分辨率与两轮 `torch.compile`） |
| L3 图完整性审查 (`tests/review/L3_graph_integrity/verify_graph_breaks.py`) | **PASS**（exit 0，`graph_break_count == 0`） |
| L2 形状稳定器同步审查 (`tests/review/L2_math_equivalence/verify_shape_stabilizer_sync.py`) | **PASS**（exit 0，热路径 `.item()`/`.tolist()` == 0） |
| AST 层级单向 DAG 门禁 (`test_architecture_gates_v3.py`) | **PASS**（`core` → 无上层；`models` → `core`/`models`；`utils` → `core`/`utils`） |
| DISCARD 模块零残留 / `@torch._dynamo.disable` / `lru_cache` / 热路径同步 AST 门禁 | **PASS** |
| 全热路径 `torch._dynamo.explain` 零图断裂 (`test_graph_integrity_v3.py` 等) | **PASS** |

---

## 2. 25 个源码模块逐项验收矩阵

| 层级 | 模块 | 数学一致性 | 架构层级 | GPU 友好 / Dynamo | 状态 | 核心测试 |
|---|---|---|---|---|---|---|
| L4 入口 | `__init__.py` | 导出 `FractalCurveViT`, `TrainingStats` | PASS | PASS | PASS | `test_public_api_v3` |
| L1 | `core/constants.py` | 全部 T3 SSOT 边界与容量常量（`typing.Final[...]`）、LUT（Klein-4 群性质）、`quadtree_node_count`/`compute_max_level`/`compute_k_bounds` | PASS | 静态 buffer，零 `lru_cache` | **PASS (已修复)** | `test_acceptance_l1_v3`, `test_k_bounds_v3`, `test_geom_order_v3`, `test_variable_contract_gates` |
| L1 | `core/contract.py` | 三级变量契约：`FractalViTConfig`（T1 + Gate 4 `override_*`）、`StaticModelSpec`/`RuntimeDepthSpec`（T2）、`derive_static_spec`/`derive_runtime_depth`/`validate_c4_divisibility` | PASS | 纯函数派生、0-D `torch.long` 张量、`breaks=0` | **PASS (新增)** | `test_variable_contract_gates`, `test_multires_contract_v3` |
| L1 | `core/curve_hilbert.py` | 双射性、L1=1 ≤ √2 局部性、非 2 幂拒绝 | PASS | `breaks=0`, 零 sync | PASS | `test_curve_hilbert_v3`, `test_acceptance_l1_v3` |
| L1 | `core/levels_info.py` | base-4 前缀整数、`normalize_hilbert_index ∈ [0,1)`、compile 维度恢复 | PASS | `breaks=0`, 零 sync | PASS | `test_hilbert_index_v3`, `test_levels_recovery_v3`, `test_acceptance_l1_v3` |
| L1 | `core/measure_auxiliary_loss.py` | R12 §14.12：`L_tree` hinge² (`child-parent`)、`L_skew=KL(P‖Q)`、固定正 buffer `0.10/0.10`（`prior_type="uniform"`）、可微 `soft_depth_distribution` | PASS | 支持 `device` 直构、`breaks=0` | **PASS (已修复)** | `test_r12_aux_loss_v3`, `test_acceptance_l1_v3` |
| L1 | `core/numerical_stability.py` | `SafeSoftplus` 上界 `15.0`、极端值/`+inf` 梯度有限、计数器隔离 | PASS | `clamp` 前置、`breaks=0` | **PASS (已修复)** | `test_safe_softplus_v3`, `test_nan_fix_counter_v3`, `test_acceptance_l1_v3` |
| L2 | `models/alpha_modulator.py` | R7-A：`M = clamp(1+2tanh(α/2)(H/H_max−0.5), EPS, 2)·logit_scale` | PASS | `breaks=0`、BF16 安全 | **PASS (已修注释)** | `test_alpha_modulator_v3`, `test_acceptance_l2_splitters_v3` |
| L2 | `models/fractal_path.py` | 四叉树位运算、坐标逆变换、翻转饱和语义、变深度 LCA | PASS | 零 sync、CLS 对称 | **PASS (已修复)** | `test_fractal_path_v3`, `test_coords_from_paths_v3`, `test_lca_bias_v3`, `test_acceptance_l2_attn_rope_v3` |
| L2 | `models/fractal_rope.py` | 静态 `level_capacity`、C4 整除与偶子空间校验、格雷码相位、FP32 旋转 | PASS | `autocast(enabled=False)`、诊断去动态索引、`breaks=0` | **PASS (已修复)** | `test_fractal_rope_principle`, `test_cartesian_rope_v3`, `test_rotation_dtype_v3`, `test_acceptance_l2_attn_rope_v3` |
| L2 | `models/hilbert_entmax.py` | 精确 Tsallis 1.5-entmax、单调/平移不变/单纯形/gradcheck、`valid_mask` 下沉至 `entmax_1_5`/`_entmax15_tau`、`feature_proj(bias=False)`、`select_topk_ste_with_probs` 返回 4 元组、可选防火墙（默认 `enable_grad_firewall=False`） | PASS | `_EntmaxGradFirewall` 实现 `eval`+`train` **`breaks=0`**；`HilbertLocalComplexity` 复用 `compact_valid_order` | **PASS (已更新)** | `test_entmax_v3`, `test_acceptance_l2_splitters_v3` |
| L2 | `models/hilbert_splitter.py` | A1–A6 公理、Gumbel-STE、温度下界 `0.3`、双端 clamp `[EPS, 1-EPS]`、`HilbertScoreSmoother(bias=False)` + `compact_valid_order`、`temperature` 持久化 0-D `float32` buffer 就地更新 | PASS | `select_topk_ste` 零 sync、`breaks=0` | **PASS (已更新)** | `test_hilbert_splitter_v3`, `test_gumbel_ste_v3`, `test_gumbel_eps_v3`, `test_h1ss_param_budget_v3`, `test_acceptance_l2_splitters_v3` |
| L2 | `models/manifold_attention.py` | 接收 `StaticModelSpec`；1/4 物理 + 3/4 拓扑双 RoPE、SDPA、bool `ATTENTION_MASK_FILL` 与 float LCA 偏置叠加 | PASS | BF16 端到端通过、`contiguous()`、空序列安全、`breaks=0` | **PASS (已修复)** | `test_manifold_attention_v3`, `test_sdpa_attention_v3`, `test_attention_contiguous_v3`, `test_acceptance_l2_attn_rope_v3` |
| L2 | `models/patch_embed.py` | 接收 `(FractalViTConfig, StaticModelSpec)`；SharedConv + 下采样 FPN（无死参数）+ batched `F.grid_sample`/遗留 FP32 ROI-Align + DAFM + C+ RoPE | PASS | 去 `.tolist()`/`torch.unique`、GPU 原生 `forward_tensors` 支持 `shared_features` 与 0-D `ref_max_level` | **PASS (已修复)** | `test_patch_embed_v3`, `test_fpn_pyramid_v3`, `test_interpolated_fpn_v3`, `test_dafm_modulation_v3`, `test_acceptance_l3_l4_model_v3` |
| L2 | `models/quadtree_candidates.py` | `QuadtreeCandidateGrid`（`max_capacity`/`level_capacity`）、`extract_candidate_features`、`RegionScorer`（`LayerNorm(dim, bias=False)` + `Linear(bias=False)`）、`UniformGridGenerator` | PASS | 静态 `(gy, gx)` 非持久化 buffer、`extract_candidate_features` 不做分辨率抛错（超限层由 `depths <= active_max_t` 纯张量掩码屏蔽）、`breaks=0` | **PASS (已更新)** | `test_quadtree_candidates_v3`, `test_training_loop_closure_v3` |
| L2 | `models/pattern_encoder.py` | 多尺度 `(3,7,15)` Hilbert 序 depthwise separable Conv1d + scale | PASS | `breaks=0`、零 sync、BF16 forward 安全 | PASS | `test_pattern_encoder_v3`, `test_pattern_plugin_v3`, `test_acceptance_l2_splitters_v3` |
| L2 | `models/swiglu.py` | 构造期强制校验 `hidden_dim % TENSOR_CORE_ALIGNMENT == 0`、`W_out(SiLU(W_gate x) ⊙ W_value x)` | PASS | `breaks=0`、BF16 前反向安全 | **PASS (已修复)** | `test_swiglu_v3`, `test_mlp_ratio_v3`, `test_acceptance_l2_splitters_v3` |
| L3 | `models/transformer_block.py` | 接收 `StaticModelSpec`；注意力前 LN、FFN 自带 LN、深度 Sigmoid 残差门 | PASS | 空 `levels_info` 安全、BF16、`breaks=0` | **PASS (已修复)** | `test_transformer_block_v3`, `test_acceptance_l3_l4_model_v3` |
| L4 | `models/fractal_vit.py` | `FractalCurveViT(config: FractalViTConfig)` 自持 `patch_embed`；双秩 `forward` 分发（4D→`forward_image_adaptive`，3D→`forward_tokens`）、`uniform_grid_level > l_img_val` 快速失败、`TrainingStats.selected_depths`、`RuntimeDepthSpec` 动态掩码、可学习 `cls_token`、R7-A 有效深度均值、FP32 LogitsClamp×M | PASS | 零 `split_results_from_mask` 同步、`breaks=0` | **PASS (已更新)** | `test_fractal_vit_v3`, `test_image_forward_v3`, `test_score_selection_v3`, `test_weighted_r7_integration_v3`, `test_default_model_v3`, `test_acceptance_l3_l4_model_v3`, `test_multires_contract_v3` |
| Utils | `utils/cls_attention.py` | `A_depth(d)` 与 `core/constants.py:DEPTH0_THRESHOLD=0.20` | PASS | 最新槽位、batch 均值、`.detach()` | **PASS (已修复)** | `test_cls_attention_v3`, `test_acceptance_utils_v3` |
| Utils | `utils/gradient_monitor.py` | 无分支 `nan_to_num`、`attach_sanitize_hooks: bool = False` 默认只读观测、死节点 `<DEAD_GRAD_NORM`、`GRAD_CLAMP_BOUND=20` | PASS | 0-numel 安全、设备对齐、零 `.item()` | **PASS (已更新)** | `test_gradient_monitor_v3`, `test_acceptance_utils_v3` |
| Utils | `utils/lazy_diagnostics.py` | 惰性填充、零构造期 sync | PASS | `self._filled is False` 修复空 dict 重复触发 | **PASS (已修复)** | `test_acceptance_utils_v3` |
| Utils | `utils/nan_guard.py` | loss/grad 有限性检查与 skip 决策 | PASS | 健康步批量 `stack+all`（41→2 次 sync） | **PASS (已修复)** | `test_nan_guard_v3`, `test_acceptance_utils_v3` |
| Utils | `utils/shape_stabilizer.py` | 引用 `core/constants.py:SHAPE_*_BUCKETS` (`{128..8192}`) | PASS | `pad_coordinates` 保持输入 dtype、`breaks=0` | **PASS (已修复)** | `test_shape_buckets_v3`, `test_acceptance_utils_v3` |
| Train | `training.py` | 引用 `GRAD_SCALER_*` 构造 `GradScaler(2048, 500, 0.5)`、CUDA TF32/benchmark、`_unwrap_model`、`build_param_groups`、`build_warmup_cosine_scheduler`、FP32 损失/`NaNGuard` 互斥校验/自动 LR 裁剪/温度就地退火 `train_step`、`eval_step`、`save_checkpoint`/`load_checkpoint` | PASS | 无 CUDA 时安全 no-op | **PASS (已更新)** | `test_cuda_config_v3`, `test_training_numerics_v3`, `test_training_loop_closure_v3`, `test_acceptance_utils_v3` |

---

## 3. 本次验收发现并经 TDD 修复的缺陷清单

1. **`core/measure_auxiliary_loss.py` — CPU→GPU 隐式拷贝**：`balanced_prior` 原先在 CPU 创建 `torch.tensor(4.0)` 后再 `.to(device)`。已新增 `device` 参数并使用 `torch.exp2(-2.0 * depths)` 直接在目标设备构造。
2. **`core/numerical_stability.py` — `torch.where` 未选分支求导风险**：`SafeSoftplus.forward` 改为先 `values.clamp(max=self.threshold)` 再 `F.softplus`，从源头避免超大值/`+inf` 进入 `exp`。
3. **`core/constants.py` — 注释与类型注解不一致**：修正 `NEXT_DIR_TABLE` 第 2 行注释（值 `[0,1,2,3]` 对应 `q0→Up, q2→Down`）及 `compute_k_bounds.image_size` 类型注解支持 `Tuple[int, int]`。
4. **`models/fractal_path.py` — LCA 未考虑 token 有效深度**：原 `common_ancestor_depth` 仅做全路径比较，导致 `CLS (depth=0)` 对左上象限 `[0,0,...]` 产生虚假公共祖先。已增加可选 `depths` 参数（向后兼容 `depths=None`）。
5. **`models/fractal_rope.py` — C4 校验遗漏、AMP 精度、动态布尔索引**：补全 `max_level >= 1`、`dim % max_level == 0`、`dim_per_subspace >= 2` 校验；对 `DirectionAwareSubspacedRoPE` 与 `Cartesian2DRoPE` 旋转核包裹 `torch.amp.autocast(enabled=False)` 并在 FP32 计算后回原 dtype；将诊断 hook 中 `theta[nonzero_mask]` 替换为静态掩码算术。
6. **`models/manifold_attention.py` — BF16 + `lca_bias` dtype 崩溃与空序列越界**：`_additive_mask` 统一将浮点偏置转换到 `query.dtype`/`query.device`；`mixed.transpose(1,2).contiguous().reshape(...)`；`attention_mask_from_depths` 对 `S=0` 增加边界保护。
7. **`models/hilbert_splitter.py` — A2 `eval()` 仍可能注入噪声 + Gumbel 上界 `u=1.0` 产 `NaN`**：`clamp(min=EPS, max=1.0 - EPS)`；`use_hard = hard or (not self.training)`；新增零同步 `select_topk_ste`。
8. **`models/hilbert_entmax.py` — Dynamo 图断裂（`breaks=1`）**：原 `scores.register_hook` 闭包修改外部 buffer 触发 `HOP: Unsafe side effect`。已改用 `_EntmaxGradFirewall(Function)` 实现 `eval()` 与 `train(requires_grad=True)` 双 **`graph_break_count == 0`**，且 `LOGIT_BOUND` 统一引用 `LOGIT_CLAMP_BOUND`。
9. **`models/alpha_modulator.py` — docstring 与公式相反**：已修正说明为 `alpha>0 浅层缩小、深层放大`。
10. **`models/patch_embed.py` — 死参数、热路径 `.tolist()`、C4 整除崩溃、缺少纯张量入口**：`fpn_conv[0]` 改为 `nn.Identity()`；`_interpolated_pool_map` 去掉 `torch.unique().tolist()` 改用 `for b in range(B)`；补全 C4 整除判断；新增 GPU 原生 `forward_tensors(images, boxes, depths)`。
11. **`models/transformer_block.py` — 空 `levels_info` 防护**：`_gate` 增加 `levels_info.depths.numel() == 0` 回退至 `_residual_gate.weight[0]`。
12. **`models/fractal_vit.py` — R7-A padding 污染 `H`（实测 0.382 偏差）、缺少可学习 `cls_token`、`forward_scored` host sync 且 STE 断梯度**：
    - `H` 改为仅对 `depth >= 0` 的有效 token 求平均；
    - 新增可学习 `cls_token` `(1, 1, dim)` 并纳入 `_nan_grad_hooks`（`forward_image`/`forward_scored` 写入槽位 0，无 `torch.cat`）；
    - Logits 在 FP32 执行 `LogitsClamp` 与 `AlphaModulator` 调制（满足 `§2.2`）；
    - `forward_scored` 改用 `select_topk_ste` + `forward_tensors` + `sel_ste` 乘法桥接，消除 `split_results_from_mask` 同步并打通 STE 梯度到 `candidate_splitter`；
    - 构造期校验 `patch_embed.max_level == model.max_level`。
13. **`utils/cls_attention.py` — 总是读槽位 0、未 detach、未做 batch 均值**：已修复读取最新槽位 `(history_count - 1) % capacity`、写入 `depth_mass.detach().mean(dim=0)` 并对齐 buffer 设备。
14. **`utils/lazy_diagnostics.py` — 空字典 `{}` 重复触发填充**：改为 `if self._filled is False:`。
15. **`utils/shape_stabilizer.py` — `pad_coordinates` 硬编码 `float32` & docstring 过时**：保持 `dtype=coordinates.dtype` 并同步文档桶 `{128..8192}`；同步更新 `verify_graph_breaks.py`。
16. **`utils/gradient_monitor.py` — 0-numel 梯度崩溃 & buffer 设备未对齐**：跳过 `numel() == 0` 并对齐首个参数设备。
17. **`utils/nan_guard.py` — 健康步 `2N` 次 `.item()` 同步**：改为单次批量 `torch.stack([isfinite(g).all() ...]).all().item()`（10 层模型从 41 次降为 2 次）。

---

## 4. 明确保持未实现与已知风险记录

以下内容按权威文档与用户裁定保持现状，不臆造公式：
- `features_l` FPN 侧向连接：文档 §1.2.3 未定义且源实现未包含。
- DropPath：`transformer_block.py` 已实现 `DropPath`（默认 `drop_path_rate=0.0` 等价恒等），可通过 `FractalViTConfig.drop_path_rate` 配置。
- 区域打分头：`quadtree_candidates.py` 已实现轻量 `RegionScorer`（`LayerNorm -> Linear(bias=False) + active depth_bias`），接入 `forward_image_adaptive`。
- **数学与闭环更新**：
  - `R12AuxLoss` 已由无约束 `nn.Parameter` 收敛为固定正 buffer（默认 `0.10/0.10`，`prior_type="uniform"`），并新增可微 `soft_depth_distribution`。
  - `Cartesian2DRoPE` 已重构为 2D Axial 坐标 RoPE（消除 `atan2` 往返与原点退化），并新增 `resolve_c4_max_level`。
  - `HilbertNativePatchEmbed` 切换为下采样 FPN（`avg_pool2d(2, 2, ceil_mode=True)` + 相对 `fpn_level`）与 GPU 原生 `forward_tensors` batched `F.grid_sample`（支持 `shared_features` 复用）；遗留 `forward` 框缩放翻转为 `1/2**level` 且 `roi_align` 使用 FP32 保护。
  - `FractalCurveViT` / `HilbertNativePatchEmbed` / `HilbertOrderedEntmaxSplitter` 默认关闭内置 `nan_to_num` 反向 hook 与梯度防火墙（`enable_nan_grad_hooks=False`、`enable_grad_firewall=False`），确保异常梯度真实抵达 `NaNGuard` 与 `GradScaler`。
  - 新增 `QuadtreeCandidateGrid` / `RegionScorer` / `UniformGridGenerator`、`FractalViTConfig`、`forward_image_adaptive` 与 `training.py`（`build_param_groups` / `train_step`），达成端到端 `graph_break_count == 0` 与 Stage 0 单 batch 过拟合闭环。
