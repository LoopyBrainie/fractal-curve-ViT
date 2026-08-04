# L2 数学等价性 (Mathematical Equivalence)

## 目标

验证 V2 模块 forward 输出与 V1 baseline(`pre-reconstruction-baseline-v1`)
在同一输入、相同 dtype 下数值等价。

## 阈值

| dtype | 度量 | 阈值 | 来源 |
|-------|------|------|------|
| FP32  | 绝对误差 `\|v2 - v1\|_max` | `≤ 1e-5` | FP32 浮点精度边界 |
| BF16  | 相对误差 `\|v2 - v1\|_max / \|v1\|_max` | `≤ 1e-3` | BF16 mantissa 7-bit |

## Fixture 协议

`tests/review/L2_math_equivalence/conftest.py` 提供:

```python
@pytest.fixture
def v1_v2_module_pair(module_dotted_path: str):
    """返回 (v1_module_or_class, v2_module_or_class, runner_callable)。

    runner(fp32_seed=42, bf16_seed=42, **input_kwargs) -> (v1_out, v2_out)

    若 V1 oracle 或 V2 模块任一不可 import,自动 pytest.skip()。
    """
```

## 模板

参考 `test_template_math.py`,典型用法:

```python
def test_constants_fp32_equivalence(self, v1_v2_module_pair):
    """FP32: V2 HilbertTopologyLUT.forward 与 V1 等价。"""
    v1_mod, v2_mod, runner = v1_v2_module_pair("core.constants")
    out_v1, out_v2 = runner(fp32_seed=42)
    torch.testing.assert_close(out_v2, out_v1, atol=1e-5, rtol=1e-5)
```

## V1 Oracle 加载方式

`tests/review/conftest.py` 中的 `v1_worktree_path` fixture:

1. 检查 `/tmp/legacy-fct` 是否为 git worktree
2. 若否,执行 `git worktree add /tmp/legacy-fct pre-reconstruction-baseline-v1`
3. 把 `<worktree>/src` 加入 `sys.path`
4. V1 包名是 `vit_pytorch`,V2 是 `fractal_curve_vit` — fixture
   内部做路径翻译,测试代码只需写模块相对路径(如 `core.constants`)

## 已知差异处理

如果 V2 引入新模块(无 V1 对应),应当:

- 在 docstring 标注 `## Reconstruction Note` 说明新增原因
- 仍需在该模块的 L2 测试中验证自洽性(同一 V2 模块 forward 多次
  结果一致、padding / 边界处理与设计契约一致)
- 不视为 V2 回归,仅作 V2 内部一致性验证

## 当前已覆盖模块

| 模块 | 测试文件 | 状态 |
|------|----------|------|
| (待迁移) | — | — |

模板文件 `test_template_math.py` 是所有后续测试的样板。