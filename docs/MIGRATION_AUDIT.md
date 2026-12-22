# Fractal Curve ViT 迁移审计

权威顺序（用户指定）：

1. `INVARIANTS_AND_AUDIT.md`
2. `docs/MODULE_REFACTOR_DECISIONS.md`
3. `docs/ARCHIVE_INDEX.md`

源仓库代码只作推断参考，不作架构证据。文档锚定的数学原理优先；
文档只给名字、不给公式的部分保持未实现，不从源码臆造。

验证命令：

```bash
UV_CACHE_DIR=.uv-cache UV_LINK_MODE=hardlink uv run pytest tests
```

当前：**426 passed, 4 skipped**（4 个 skip 是 V1 baseline 对照，只读文件系统无法创建 git worktree）。
逐块推导见 `tests/math_invariance/VERIFICATION_LOG.md`（56 节）；逐模块架构验收与 TDD 修复清单见 `docs/ACCEPTANCE_AUDIT.md`。

## 1. 决策矩阵模块映射

| 源模块 | 决策 | 目标文件 | 原理测试 |
|---|---|---|---|
| hilbert_optimal_splitter (H1SS) | KEEP | `models/hilbert_splitter.py` | test_hilbert_splitter_v3, test_gumbel_ste_v3, test_gumbel_eps_v3, test_h1ss_param_budget_v3 |
| hilbert_entmax (H-Entmax) | CONDITIONAL | `models/hilbert_entmax.py` | test_entmax_v3 |
| conditional_layernorm | DISCARD | 不存在 | — |
| dual_path_fractal_vit | DISCARD | 不存在 | — |
| pattern_encoder | MIGRATE | `models/pattern_encoder.py` | test_pattern_encoder_v3, test_pattern_plugin_v3 |
| gradient_monitor | MIGRATE | `utils/gradient_monitor.py` | test_gradient_monitor_v3 |
| cls_attention_tracker | MIGRATE | `utils/cls_attention.py` | test_cls_attention_v3 |

基础与模型层：`core/constants.py`、`core/curve_hilbert.py`、`core/levels_info.py`、
`core/numerical_stability.py`、`models/fractal_path.py`、`models/fractal_rope.py`、
`models/manifold_attention.py`、`models/patch_embed.py`、`models/swiglu.py`、
`models/transformer_block.py`、`models/fractal_vit.py`、`utils/shape_stabilizer.py`、
`utils/lazy_diagnostics.py`、`utils/nan_guard.py`、`training.py`。

公共入口 `fractal_curve_vit.FractalCurveViT` 导出模型本体（test_public_api_v3）。

## 2. §6.4 必须保留的不变量

| 不变量 | 证据 |
|---|---|
| C0–C4 几何约束 | test_depth_range_v3, test_fractal_path_v3, test_levels_recovery_v3, test_fractal_rope_principle |
| HMFT K=8 (A5) | test_hilbert_splitter_v3, test_score_selection_v3 |
| Logits Clamp ±10 | test_fractal_vit_v3, test_train_step_v3 |
| Gumbel Noise Clamp min=EPS | test_gumbel_eps_v3, test_gumbel_ste_v3 |
| FIFO 缓存 → 静态 LUT | HilbertTopologyLUT register_buffer（test_geom_order_v3）；决策文档禁热路径 lru_cache，故用静态表替代缓存 |
| 温度 Clamp max(t, 0.3) | test_temperature_schedule_v3, test_training_numerics_v3 |
| GRAD_CLAMP_BOUND ±20 | test_grad_clip_v3, test_gradient_monitor_v3 |
| NaN/Inf 梯度钳制 (0,1,-1) | test_gradient_monitor_v3, test_model_grad_hooks_v3 |

## 3. GPU 友好证据

- 注意力主路径用 `F.scaled_dot_product_attention`，不物化 `[B,H,N,N]`（test_sdpa_attention_v3）。
- QKV `permute` 后 `contiguous`（test_attention_contiguous_v3）。
- 旋转矩阵保持 FP32，低精度输入只在乘法后回原 dtype（test_rotation_dtype_v3）。
- SharedConv 输入 channels_last（test_patch_embed_v3）。
- 模型热路径无 `.item()` / `.tolist()` / `@torch._dynamo.disable`。
  唯一 host 同步在 `split_results_from_mask`（掩码→Python 候选列表）与
  `embed_output` 诊断属性，均在编译图之外。
- 端到端 forward_image → CrossEntropy → backward 梯度有限（test_train_step_v3）。
- RoPE / 注意力 / block / 整模型 token-forward 经 torch._dynamo.explain 验证零图断裂（test_graph_integrity_v3）。

## 4. 文档未给公式、保持未实现的部分

三份文档只给名字或常量，无可执行公式，按用户约束不臆造：

| 项 | 文档出处 | 现状 |
|---|---|---|
| `compute_max_level` | §1.2.2 命名 + 用户溯源裁定 | **已实现**（ceil 最终公式，test_compute_max_level_v3） |
| `weighted` 池化 | 源 `_apply_pooling` I30-11，用户确认 | **已实现**（split_probs 由调用方传入，test_weighted_pool_v3） |
| `alpha_M`（R7-A） | R7 设计文档，用户确认 | **已实现并接入模型**（test_alpha_modulator_v3） |
| `features_l` 侧向连接 | §1.2.3 `FPN_l = ... + features_l` | features_l 无定义；金字塔不加侧向项 |
| DropPath 比率 | §1.6.1 残差式含 drop_path | 未给比率；等价 rate=0 恒等，故省略 |
| 区域打分 | 全文无公式 | 分数由调用方传入 forward_scored |
| A4/R12 损失 | best-practice §14.12，用户裁定 | **已实现**（R12AuxLoss，系数可学习初值 0.10，test_r12_aux_loss_v3） |

这些是文档自身的省略，不是迁移遗漏。补全需要文档先给出公式。
