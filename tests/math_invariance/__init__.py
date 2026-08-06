"""数学等价性验收测试 (Mathematical Invariance Acceptance Tests).

承载 V3 重构验收:
- V3 (单次 einsum 向量化 RoPE) vs V2 (L×D_s/2 双重 Python 循环 RoPE)
- V3 (channels_last + CLS 切片预留) vs V2 (torch.cat 拼接) PatchEmbed

详见:
- tests/math_invariance/conftest.py — 共享 fixtures
- tests/math_invariance/_v2_baseline/ — V2 等价实现(仅测试用)
- tests/math_invariance/test_fractal_rope_v3.py
- tests/math_invariance/test_patch_embed_v3.py
- tests/math_invariance/test_edge_shapes.py
"""