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
| A5 | Consistency | K 硬约束 = HMFT_K_HARD_GLOBAL_POOL=8 | test_hilbert_splitter_v3, test_score_selection_v3 |
| A6 | Simplicity |  splitter < 10K 参数；辅助损失是正则非新损失头 | test_h1ss_param_budget_v3 |
| A7 | Multi-Resolution Coherence | 多分辨率一致性（h=2^k 块） | INVARIANTS §1.7 遗漏，此处补回；块尺寸 2 幂由 HMFT_BLOCK_SIZES 与 Hilbert 2 幂约束承载 |

## INVARIANTS_AND_AUDIT.md §1.7 的 A1–A6 是改写

INVARIANTS（2026-08-03，untracked）把 best-practice A1–A7 改写成"H1SS 6 大公理"：
丢掉 A7，A3/A5/A6 名称被替换（Gradient→Gumbel-STE、Consistency→Entmax+K、Simplicity→<10K）。
本项目测试引用实现公理时以 best-practice A1–A7 为准，INVARIANTS 编号视作其别名。

## R12 系数裁定（用户确认）

公式取 best-practice §14.12；系数初值取 INVARIANTS R12_LAMBDA_TREE/SKEW=0.10，
可学习（nn.Parameter）。设计 base 1.20/0.40（V13_ALPHA_*）作为备选初值记录，不采用。
源 L_tree 的 parent−child 符号与 §14.12 相反，按 §14.12 的 child−parent 实现。
