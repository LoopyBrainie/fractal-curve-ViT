# 公理命名空间对照（用户裁定：三套分离）

源项目存在三套独立编号的"A1–A6/A7"，同名不同义。本项目按下述命名空间区分。

## G1–G6 几何树公理（源 docs/02_data_structures.md §2.4.3）

| 编号 | 名称 | 含义 |
|---|---|---|
| G1 | Coverage | 根覆盖整幅图像 |
| G2 | Containment | 每个子区域 ⊆ 父区域 |
| G3 | Disjointness | 兄弟区域互不重叠 |
| G4 | Tree Depth | 最大深度 ≤ D_max |
| G5 | Monotonicity | 父被选 ⇒ 至少一子被选 |
| G6 | Continuity | 选中区域构成连通子图 |

## A1–A7 实现公理（源 best-practice 设计 §8.4 / §171-177）

| 编号 | 名称 | 含义 | 本项目测试 |
|---|---|---|---|
| A1 | Locality | Hilbert 序 Conv1D k=5 padding=2，恒等初始化 | test_hilbert_splitter_v3 |
| A2 | Determinism | hard=True 完全确定，Gumbel 仅训练态 | test_gumbel_ste_v3 |
| A3 | Gradient | Gumbel-STE 直通：forward=hard, backward=soft | test_gumbel_ste_v3 |
| A4 | Tree | 树一致性软约束（R12 L_tree hinge²） | test_r12_aux_loss_v3 |
| A5 | Consistency | 默认下限 `HMFT_K_HARD_GLOBAL_POOL=8`；`core/contract.py:derive_static_spec` 默认按 `min(K_DEFAULT_CAP=64, int(N_cap * K_COVERAGE_BASE))` 派生 `static_k`（`[1, 4]` 下 `num_candidates_cap=340` → `static_k=64`）；显式 `override_num_tokens_k` 在构造期强制校验 `[min(K_MIN_HARD_LIMIT, num_candidates_cap), min(K_MAX_HARD_LIMIT, num_candidates_cap)]` | test_hilbert_splitter_v3, test_score_selection_v3, test_variable_contract_gates |
| A6 | Simplicity |  splitter < 10K 参数；辅助损失是正则非新损失头 | test_h1ss_param_budget_v3 |
| A7 | Multi-Resolution Coherence | 多分辨率一致性（h=2^k 块） | INVARIANTS §1.7 遗漏，此处补回；块尺寸 2 幂由 HMFT_BLOCK_SIZES 与 Hilbert 2 幂约束承载 |

## INVARIANTS_AND_AUDIT.md §1.7 的 A1–A6 是改写

INVARIANTS（2026-08-03，untracked）把 best-practice A1–A7 改写成"H1SS 6 大公理"：
丢掉 A7，A3/A5/A6 名称被替换（Gradient→Gumbel-STE、Consistency→Entmax+K、Simplicity→<10K）。
本项目测试引用实现公理时以 best-practice A1–A7 为准，INVARIANTS 编号视作其别名。

## 扁平多尺度层级特征池语义

在 `forward_image_adaptive` 中，保留 A4 `child <= parent` 软约束（`L_tree` 惩罚子超父）；扁平 Top-K 选出的集合定义为“粗粒度上下文 + 细粒度细节共存的多尺度层级特征池”，父子同时入选属于预期语义而非缺陷。

## R12 系数裁定（已更新：固定正权重）

公式取 best-practice §14.12；`R12AuxLoss` 采用固定非负 buffer `_lambda_tree = 0.10`、`_lambda_skew = 0.10`（移除无约束 `nn.Parameter` 以防止反向传播推向负值），并暴露只读属性 `alpha_tree` / `alpha_skew`。
`balanced_prior` 默认 `prior_type="uniform"`（保留 `"geometric"` 可选），且仅在活跃深度区间 `[min_level, max_level]` 归一化；`soft_depth_distribution` 对连续 `soft_probs` 可微。
源 L_tree 的 parent−child 符号与 §14.12 相反，按 §14.12 的 child−parent 实现。
