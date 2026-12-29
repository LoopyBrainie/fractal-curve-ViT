# AGENTS.md

fractal-curve-tokenizer 的重建仓库（V2/V3）：PyTorch 实现的 FractalCurveViT，包管理用 uv。

## 常用命令

```bash
uv sync                          # 安装依赖（含 dev 组 pytest）
uv run pytest                    # 全量测试
uv run pytest -m review_l2_math  # 按审查 marker 过滤（review_l2_math / review_l3_graph / review_l4_sync）
```

独立审查脚本（非 pytest，直接运行看 exit code）：

```bash
.venv/bin/python tests/review/L3_graph_integrity/verify_graph_breaks.py            # graph_break_count == 0
.venv/bin/python tests/review/L2_math_equivalence/verify_shape_stabilizer_sync.py  # 热路径零 .item()/.tolist()
```

`uv` 不在 PATH 时用 `.venv/bin/pytest` 等价替代。ruff 默认未安装，属可选工具。

## 架构

单向分层 DAG（AST 门禁 `tests/math_invariance/test_architecture_gates_v3.py` 强制）：

- `src/fractal_curve_vit/core/` — L1 基础层，只依赖 core 自身。
- `src/fractal_curve_vit/models/` — L2/L3/L4 模型层，只依赖 core + models。入口 `FractalCurveViT(config: FractalViTConfig)`（`fractal_vit.py`），端到端入口 `forward_image_adaptive`。
- `src/fractal_curve_vit/utils/` — 诊断与数值守卫，只依赖 core + utils。
- `src/fractal_curve_vit/training.py` — 训练闭环。

**三级变量契约**（`core/contract.py`，门禁 `test_variable_contract_gates.py`）：T1 外部输入 = `FractalViTConfig`（frozen dataclass，构造即验证）；T2 派生规格 = `StaticModelSpec`（构造期纯函数）与 `RuntimeDepthSpec`（前向期 0-D `torch.long` 张量）；T3 设计常量 = `core/constants.py`。下游禁止重定义/重导出 T3 常量，禁止把 (H,W) 相关的 Python 分支引入热路径。

各目录 `README.md` 是 EGM 契约（Interface / Invariants / Side Effects，逐条带 `[file:symbol]` 引用），修改代码后必须同步对应契约。

## 硬性约束（违反即回归）

- 零 `@torch._dynamo.disable`、零 `lru_cache`（src/ 内）；整模型与全热路径 `graph_break_count == 0`。
- 热路径零 `.item()`/`.tolist()`/cudaSync；host sync 只允许在显式诊断/host 边界：`NaNGuard.is_healthy`、`training.py:train_step`、`training.py:eval_step`（及 `_compute_hard_pairwise_iou` / `_compute_depth_stratified_spatial_kl`）。
- FP32 岛：双 RoPE 旋转在 `torch.amp.autocast(..., enabled=False)` 下以 float32 计算后回原 dtype；logits clamp×modulation、entmax backward、R12 损失均在 float32。
- 数值边界一律引用 `core/constants.py`，不得手写魔数。
- 已丢弃模块不得复活：`ConditionalLayerNorm`、`AdaptiveLayerNorm`、`ScaleAwareNorm`、`dual_path`/`DualPath`、`TrainingStatsV2`。
- 默认关闭的开关不要擅自打开：`enable_nan_grad_hooks=False`、`enable_grad_firewall=False`（让 GradScaler/NaNGuard 观察原始梯度）；`use_pattern_plugin`、`use_lca_bias` 默认 False。
- K 选择：`HilbertOptimalSplitter` 的 `k` 必填，模型传 `static_spec.static_k`（由 `K_COVERAGE_BASE` 派生）；`extract_candidate_features` 故意不做分辨率校验，超分辨率层由 `depths <= active_max_t` 纯张量掩码屏蔽（计算图分辨率不变）。

## 公理命名空间（易混淆）

三套同名编号，裁定权威是 `docs/AXIOM_REFERENCE.md`：G1–G6 几何树公理、A1–A7 实现公理（best-practice 原版，测试引用以此为准）、旧 INVARIANTS 的 A1–A6 改写版（视作别名）。

## 测试体系

- `tests/math_invariance/` — 主战场，含架构门禁、变量契约门禁、逐模块数学不变性、训练闭环 E2E；`_v2_baseline/` 保留 V2 参照实现。
- `tests/review/` — 三维审查门（L2 数学等价、L3 图完整、L4 零同步），协议与阈值见其 README。V1 oracle 缺失时优雅 skip。
- V1 对照 worktree 由 conftest 惰性挂载到 `$TMPDIR/fractal-curve-vit-v1-baseline`（tag `pre-reconstruction-baseline-v1`）。若报"丢失但已经注册"，先 `git worktree prune` 再跑测试。
- pytest 已配置 `pythonpath = [".", "src"]`：`import tests` 与包导入开箱即用，不要手工改 `sys.path`。

## Git 工作流

dev 严格线性（禁 merge commit）；模块迁移 + L2/L3/L4 全绿后 `dev → main`（`--no-ff`）存档；正式发版再 `dev → release` + tag；合并后立即 `git checkout dev`。旧代码存档在 `archive` remote 的 tag `pre-reconstruction-baseline-v1`（github.com/LoopyBrainie/fractal-curve-tokenizer）。

## 审计文档

`docs/ACCEPTANCE_AUDIT.md`（逐模块验收矩阵与 TDD 修复清单）、`docs/MIGRATION_AUDIT.md`、`docs/SOURCE_PROVENANCE.md`。验收原则：从数学架构与指导文档出发，不以旧仓库代码为架构证据；缺陷修复走 TDD（先红后绿）。
