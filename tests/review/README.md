# 新 Repo 三维审查测试套件 (3D Review Test Suite)

本目录是 `fractal-curve-ViT` v2 重写的**前瞻式验收门**。每个从 V1
(`pre-reconstruction-baseline-v1`) 迁移到 V2 的模块都必须跨过 L2 /
L3 / L4 三扇门,才能被 `dev -> main` 存档。

```
┌─────────────────────────────────────────────────────────────┐
│   L2 数学等价性   │   L3 图完整性   │   L4 算力与显存同步     │
├─────────────────────────────────────────────────────────────┤
│ FP32 abs ≤ 1e-5  │ Dynamo         │ 零 .item() / .tolist()  │
│ BF16 rel ≤ 1e-3  │ graph_break==0 │ 零 cudaStreamSync       │
│ vs V1 oracle     │ Single Graph   │ SDPA / Fused Kernels    │
└─────────────────────────────────────────────────────────────┘
```

## 目录结构

```
tests/review/
├── README.md                          ← 本文件 (3D 协议总览)
├── conftest.py                        ← 共享 fixtures
├── L2_math_equivalence/
│   ├── README.md
│   ├── conftest.py                    ← v1_v2_forward_pair fixture
│   └── test_template_math.py          ← 模板 (按模块复用)
├── L3_graph_integrity/
│   ├── README.md
│   ├── conftest.py                    ← dynamo_explain fixture
│   └── test_template_graph.py
└── L4_perf_sync/
    ├── README.md
    ├── conftest.py                    ← cpu_gpu_sync_detector fixture
    └── test_template_sync.py
```

## 阈值常量 (Threshold Constants)

| 维度 | 阈值 | 含义 |
|------|------|------|
| L2 FP32 | `1e-5` | V2 与 V1 在 FP32 下 forward logits / loss 最大绝对误差 |
| L2 BF16 | `1e-3` | V2 与 V1 在 BF16 下 forward logits / loss 最大相对误差 |
| L3 | `0`    | `torch._dynamo.explain()` 报告的 `graph_break_count` |
| L3 | `1`    | 捕获的 Full Graph 数量(应恰好 1) |
| L4 | `0`    | forward 路径内 `.item()` / `.tolist()` / `cudaStreamSynchronize` 命中次数 |

## 何时添加审查测试

每完成一个 V2 模块的迁移(从 V1 `pre-reconstruction-baseline-v1`
复制 + 重构完成),在对应 L2/L3/L4 子目录新增测试文件:

```python
# tests/review/L2_math_equivalence/test_<module_name>.py
"""L2 数学等价性 — <ModuleName> 迁移验收."""

from __future__ import annotations

import pytest


class TestL2MathEquivalence:
    def test_<module_name>_fp32_equivalence(self, v1_v2_module_pair) -> None:
        """FP32 下 V2 与 V1 forward 输出误差 ≤ 1e-5."""
        v1, v2, runner = v1_v2_module_pair("<module_dotted_path>")
        out_v1, out_v2 = runner(fp32_seed=42)
        torch.testing.assert_close(out_v2, out_v1, atol=1e-5, rtol=1e-5)

    def test_<module_name>_bf16_equivalence(self, v1_v2_module_pair) -> None:
        """BF16 下 V2 与 V1 forward 输出相对误差 ≤ 1e-3."""
        ...
```

## Skip 语义

由于 V2 重建是渐进的,审查测试在以下情况**优雅 skip**(不报错):

| 缺失对象 | 跳过原因 |
|----------|----------|
| `torch` 未安装 | `pyproject.toml` 暂未声明运行时依赖 |
| V1 oracle 未挂载 | `/tmp/legacy-fct` worktree 未创建 |
| V2 模块未迁移 | 该模块尚未从 V1 复制到 `src/fractal_curve_vit/` |

`conftest.py` 中的 `pytest.importorskip` 与 `pytest.skip()` 协同保证
CI 在骨架阶段不会因审查测试失败而中断。

## 与 git 离岸分支的协作

```
dev  ──┐
       ├── <module_name> 迁移 commit + L2/L3/L4 测试 commit
       ↓
main  ─┘── dev --no-ff 合并   ← 关键改动存档 (无须 tag)
       ↓
release ── dev --no-ff 合并 + tag vX.Y.Z   ← 正式发版(可选)
```

任何"模块迁移完成 + L2/L3/L4 全绿"的提交,都可以按 `dev -> main`
存档;若需正式发版,再走 `dev -> release` + tag。

## 不变量回顾 (3D 契约)

- **数学等价性**:V2 重构不能改变 forward 行为;任何数值差异必须有显式
  数学证明(写进模块 docstring),否则视为回归。
- **图完整性**:V2 路径必须可被 `torch.compile` 整图捕获;否则会触发
  `cudagraphs` 失败或图重编译,影响训练吞吐。
- **零同步**:任何 `.item()` / `.tolist()` 在 forward 路径中都会强制
  GPU→CPU 同步,破坏流水线并行;必须迁移到 Tensor-only 接口。