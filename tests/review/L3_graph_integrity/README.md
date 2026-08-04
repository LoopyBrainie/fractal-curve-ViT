# L3 图完整性 (Graph Integrity — Zero Graph Breaks)

## 目标

验证 V2 模块 forward 路径在 `torch._dynamo.explain()` 下零图断裂,
捕获**单一** Full Graph(否则 Dynamo 重编译会破坏训练吞吐)。

## 阈值

| 指标 | 期望值 | 来源 |
|------|--------|------|
| `graph_break_count` | `== 0` | `torch._dynamo.explain().graph_break_count` |
| `graph_count` | `== 1` | 单一 Full Graph 捕获 |
| 内部触发算子 | 不含 Python 字典查找、`lru_cache` 命中、`for x in tensor.tolist()` | 既定契约 |

## Fixture 协议

`tests/review/L3_graph_integrity/conftest.py` 提供:

```python
@pytest.fixture
def dynamo_explain(module_under_test, sample_input_fn):
    """运行 torch._dynamo.explain() 并返回 Explain 对象。

    自动断言:
      - explain.graph_break_count == 0
      - explain.graph_count == 1
      - 不存在 graph_break_reason 含 "Python" / "Dict" 的子句
    """
```

## 模板

参考 `test_template_graph.py`,典型用法:

```python
def test_shape_stabilizer_no_graph_break(self, dynamo_explain):
    """shape_stabilizer 桶选择 Tensor 路径零图断裂。"""
    stabilizer = ShapeStabilizer()
    k = torch.tensor([100, 250])
    explain = dynamo_explain(stabilizer.get_nearest_bucket_tensor, k)
    assert explain.graph_break_count == 0
```

## 常见图断裂陷阱 (来自既有 shape_stabilizer.py 契约)

| 反模式 | 触发原因 | V2 修复方案 |
|--------|----------|-------------|
| `@lru_cache` 装饰前向函数 | Python 装饰器不可 trace | 删除装饰,改 `nn.Module` + buffer |
| `dict[dir, q]` 查找 | Python 字典索引 | 改 `tensor[dirs, quads]` (Tensor index) |
| `for b in tensor.tolist()` | Python 循环 + 隐式同步 | 改 `argmax(mask) → where` 路径 |
| `.item()` 在 forward 内 | CPU-GPU 同步 + 控制流依赖 | 改 `torch.where` / 早返,需 Python int 时前置计算 |
| `geom_map_table[dir, q]` | Python dict lookup | 改 `geom_map_table[dirs, quads]` tensor 索引 |

## 当前已覆盖模块

| 模块 | 测试文件 | 状态 |
|------|----------|------|
| (待迁移) | — | — |

模板文件 `test_template_graph.py` 是所有后续测试的样板。