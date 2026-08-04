# L4 算力与显存同步 (Compute & Sync Discipline)

## 目标

验证 V2 模块 forward 路径**零** CPU-GPU 隐式同步,SDPA / Fused
Kernel 在 Attention 路径全面激活。

## 阈值

| 指标 | 期望值 | 检测方式 |
|------|--------|----------|
| forward 路径内 `.item()` 命中 | `0` | 包装 `Tensor.item()` 计数器 / torch profiler |
| forward 路径内 `.tolist()` 命中 | `0` | 同上 |
| `cudaStreamSynchronize` 调用 | `0` | `torch.cuda.synchronize` 计数器 / CUDA profiler |
| Attention SDPA backend | 激活 | 检查 `torch.nn.functional.scaled_dot_product_attention` 被调用 |
| Kernel Launch 离散小核数 | 合并消除 | `torch.profiler` kernel count 比对 |

## Fixture 协议

`tests/review/L4_perf_sync/conftest.py` 提供:

```python
@pytest.fixture
def sync_detector():
    """进入上下文后,在 forward 调用期间追踪隐式同步。

    Returns:
        SyncReport: 包含 .item_count / .tolist_count /
                    .synchronize_count / .kernel_launches
    """


@pytest.fixture
def sdpa_backend_active(module_under_test, sample_input):
    """断言模块 forward 内部调用了 scaled_dot_product_attention。"""
```

## 模板

参考 `test_template_sync.py`,典型用法:

```python
def test_shape_stabilizer_zero_sync(self, sync_detector):
    """shape_stabilizer 桶选择路径零 .item()/.tolist()。"""
    stabilizer = ShapeStabilizer()
    k = torch.tensor([100, 250])

    with sync_detector as report:
        _ = stabilizer.get_nearest_bucket_tensor(k)

    assert report.item_count == 0
    assert report.tolist_count == 0
```

## Debug-only 例外

以下方法在 forward 路径之外,允许 `.tolist()` / `.cpu()` 调用:

- `def extra_repr(self) -> str:` (PyTorch Module 调试输出)
- `def __repr__(self) -> str:` (同上)
- 显式 `print(...)` 触发的方法
- pytest fixture 中的诊断 helper

`sync_detector` 通过**检查调用栈**(`inspect.stack`)判定 `.item()`
是否发生在 forward 路径中——非 forward 路径命中不计入。

## 当前已覆盖模块

| 模块 | 测试文件 | 状态 |
|------|----------|------|
| (待迁移) | — | — |

模板文件 `test_template_sync.py` 是所有后续测试的样板。