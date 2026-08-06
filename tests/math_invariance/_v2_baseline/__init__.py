"""V2 等价基准模块(仅测试用)。

V2 RoPE 与 V2 PatchEmbed 的"重构前"实现,作为 V3 重构验收的对照 oracle:
- V2 DirectionAwareSubspacedRoPE_V2:保留 `for level × for k` 双重 Python 循环
- V2 HilbertNativePatchEmbed_V2:保留 `torch.cat([cls_token, tokens], dim=1)` 拼接

**不得在 src/ 之外引用这些模块** — 仅 tests/math_invariance/ 内部使用。
"""