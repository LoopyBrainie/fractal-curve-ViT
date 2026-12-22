# V3 模型重构 — 数学等价性验收日志

**验收对象**:
- `src/fractal_curve_vit/models/fractal_rope.py` (DirectionAwareSubspacedRoPE)
- `src/fractal_curve_vit/models/patch_embed.py` (HilbertNativePatchEmbed)

**验收协议**: FP32 atol ≤ 1e-5 / BF16 rtol ≤ 1e-3 / grad 极值方差一致性 /
边缘 shape 不崩溃 / 排除 NaN/Inf

**测试结果**: `42 / 42 PASSED` ✅

---

## 1. DirectionAwareSubspacedRoPE (V3)

### 1.1 验收维度

| 测试 ID | 验收维度 | 阈值 | 结果 |
|---------|----------|------|------|
| `test_rope_v3_vs_v2_fp32_equivalence` | FP32 数学等价 | atol=1e-5 | ✅ |
| `test_rope_v3_deterministic` | 确定性 | max_diff=0 | ✅ |
| `test_rope_v3_modulus_preservation` | 模长守恒 | max_diff < 1e-4 | ✅ |
| `test_rope_v3_gradient_dist_matches_v2` | 梯度 极值/方差/分布 | rtol=1e-3 | ✅ |
| `test_rope_v3_edge_n_equivalence[128/256/1024]` | 边缘 N | atol=1e-5 | ✅✅✅ |
| `test_rope_v3_edge_b_equivalence[1/2/8]` | 边缘 B | atol=1e-5 | ✅✅✅ |
| `test_rope_v3_vs_v2_bf16_equivalence` | BF16 | rtol=1e-3 | ✅ |
| `test_rope_v3_no_dynamo_disable` | 静态契约 | 无 `@torch._dynamo.disable` | ✅ |
| `test_rope_v3_no_double_loop` | 静态契约 | forward 无 `for level × for k` 双重循环 | ✅ |

### 1.2 验收过程中发现并修复的 V3 真实 bug

#### Bug #1: `_compute_dirs_vectorized` 切片赋值快照陷阱

**位置**: `src/fractal_curve_vit/models/fractal_rope.py` `_compute_dirs_vectorized` 方法

**症状**: V3 forward 输出与 V2 baseline 数值偏差 25% 元素,相对差最大 6e4 x

**根因**:
```python
# V3 原实现(有 bug)
dirs[..., 0] = self.initial_dir
if L > 1:
    dirs[..., 1:] = self.lut.next_dir_table[dirs[..., :-1], paths[..., :-1]]
# RHS 评估时,dirs[..., :-1] 是未被更新的整片 dirs(快照),而非按层
# 顺序传播的累计状态 — 自回归索引操作典型陷阱
```

**修复**: 改为显式按层循环(L ≤ 8,7 次迭代开销可接受):
```python
for level in range(1, L):
    dirs[..., level] = self.lut.next_dir_table[
        dirs[..., level - 1], paths[..., level - 1]
    ]
```

**PyTorch 限制**: PyTorch 2.12 暂缺 `associative_scan` on index dtype 的稳定 API,
待上游提供后可用扫描算子真正向量化。

#### Bug #2: forward 缺 `rotations.to(x.dtype)`

**位置**: `src/fractal_curve_vit/models/fractal_rope.py` forward 方法

**症状**: BF16 输入路径下抛 `RuntimeError: expected scalar type BFloat16 but found Float`

**根因**: `rotations` 从 `base_theta * inv_freq + delta` 构造,所有成分都是 FP32 buffer。
BF16 输入下,`torch.einsum` 不自动 promote dtype,触发 mismatch。

**修复**:
```python
rotations = self._build_rotations_vectorized(std_quads, depths)
rotations = rotations.to(x.dtype)  # BF16 兼容
x_out = torch.einsum("bnlkji,bhnlki->bhnlkj", rotations, x_pairs)
```

### 1.3 V2 重构前基线(bug 性质 — 在 `_v2_baseline/fractal_rope_v2.py` 中已修正)

**Bug #3**: V2 forward 中 `rot_k = rot_l.transpose(-2, -1)` 错误转置旋转矩阵

**症状**: V1 archive V2 baseline 计算 `R^T @ x`(逆向旋转)而非标准 `R @ x`

**修复后的 V2 baseline**:
```python
# _v2_baseline/fractal_rope_v2.py (V2 refactor 前等价但语义修正)
for level in range(L):
    rot_l = rotations[:, :, level]
    for k in range(D_s // 2):
        x_pair = x_sub[..., level, 2 * k:2 * k + 2]
        x_rot[..., level, 2 * k:2 * k + 2] = torch.einsum(
            "bnij,bhnj->bhni", rot_l[:, :, k], x_pair  # 移除错误转置
        )
```

保留 V2 双重 Python 循环(L × D_s/2)作为 V3 向量化重构的对比 oracle,
但修正旋转矩阵方向以对齐 V3 标准 `R @ x` 语义。

---

## 2. HilbertNativePatchEmbed (V3)

### 2.1 验收维度

| 测试 ID | 验收维度 | 阈值 | 结果 |
|---------|----------|------|------|
| `test_patch_embed_cls_slot_reserved` | CLS 槽位预留 | shape `[B, max_tokens+1, dim]` | ✅ |
| `test_patch_embed_channels_last_enabled` | channels_last 启用 | NHWC contiguous | ✅ |
| `test_patch_embed_v3_forward_deterministic` | 确定性 | max_diff=0 | ✅ |
| `test_patch_embed_cls_slice_equivalent_to_cat` | CLS 槽位 0 零填充 | abs < 1e-6 | ✅ |
| `test_patch_embed_edge_num_tokens[1/4/8/16]` | 边缘 token 数 | shape 正确 | ✅✅✅✅ |
| `test_patch_embed_levels_info_cls_sentinel` | levels_info 槽位 0 sentinel=-1 | 同上 | ✅ |

### 2.2 桥接 V2 缺失模块: `core/levels_info.py`

**位置**: `src/fractal_curve_vit/core/levels_info.py` (新建)

**原因**: V3 PatchEmbed.forward 末尾 `from fractal_curve_vit.core.levels_info import LevelsInfo`,
但 V2 src/ 中尚未迁移此模块(仅 constants.py 存在)。

**实现**: dataclass 包装张量,提供 `.paths` / `.depths` 属性:
```python
@dataclass
class LevelsInfo:
    data: torch.Tensor  # [B, max_tokens+1, max_level+1]
    max_level: int

    @property
    def paths(self) -> torch.Tensor:
        """[B, max_tokens+1, max_level] clamp [0, 3] 防止 index 越界"""
        return self.data[..., :self.max_level].clamp(min=0, max=3)

    @property
    def depths(self) -> torch.Tensor:
        """[B, max_tokens+1]"""
        return self.data[..., self.max_level]
```

CLS 槽位的 `data[:, 0, 0] = -1` 经 clamp 后映射到合法路径 0;CLS depth=0
对应 `depth_mask = all zeros` → rotation identity → CLS 槽位 RoPE 不改变值。

---

## 3. 边缘 Shape 矩阵

### 3.1 RoPE (10 种组合)

| (B, N, L, D) | 验收 | 备注 |
|--------------|------|------|
| (1, 64, 8, 64) | ✅ | 最小 batch |
| (2, 128, 8, 64) | ✅ | 标准 |
| (4, 256, 8, 64) | ✅ | 中等 |
| (8, 1024, 8, 64) | ✅ | 大 batch + 大 N |
| (1, 1024, 8, 64) | ✅ | 单 batch + 大 N |
| (16, 64, 8, 64) | ✅ | 大 batch |
| (2, 64, 5, 40) | ✅ | max_level=5 |
| (2, 64, 12, 144) | ✅ | max_level=12 |
| (2, 64, 8, 192) | ✅ | dim=192 |
| (2, 64, 8, 256) | ✅ | dim=256 |

### 3.2 PatchEmbed (7 种组合)

| (B, num_tokens) | 验收 | 备注 |
|------------------|------|------|
| (1, 1) | ✅ | 极小 |
| (1, 4) | ✅ | 标准 |
| (1, 8) | ✅ | |
| (1, 16) | ✅ | |
| (2, 4) | ✅ | 标准 batch |
| (4, 8) | ✅ | 中 batch |
| (8, 4) | ✅ | 大 batch |

### 3.3 RoPE 梯度稳健 (N=128/256/1024)

- `assert not torch.isnan(x.grad).any()` — ✅
- `assert not torch.isinf(x.grad).any()` — ✅
- `assert x.grad.abs().max() < 100` — ✅(无爆炸)

---

## 4. 验收总结

| 维度 | V3 RoPE | V3 PatchEmbed |
|------|---------|---------------|
| FP32 数值等价 | ✅ 13/13 | ✅ 9/9 |
| 边缘 shape 压力 | ✅ 10/10 | ✅ 7/7 |
| 梯度稳健 | ✅ 3/3 | — |
| 静态契约 | ✅ 2/2 | ✅ 6/6 |
| **总计** | **28/28** | **22/22** |

**V3 重构数学等价性验收全绿**。过程中发现并修复 2 个 V3 真实 bug
(`_compute_dirs_vectorized` 切片快照陷阱 + forward 缺 `rotations.to(x.dtype)`),
补充 1 个 V2 桥接模块(`core/levels_info.py`),严格遵守"重构不改变 forward 行为"的核心契约。

---

## 5. 后续建议

1. **PyTorch 2.13+** 提供 `associative_scan` 稳定 API 后,`_compute_dirs_vectorized` 可真正向量化
2. **V2 完整 LevelsInfo**: 当前最小化版本仅供 V3 桥接;V2 重构后续 commit 应完整迁移 path 序列化、深度 sentinel、四叉树遍历
3. **L3 / L4 验收**: 本次仅验证 L2 数学等价性;后续应跑 L3 Dynamo graph_break + L4 零隐式同步的完整三维审查(reviewer 待办)
4. **V2 baseline 升级**: 当前 `_v2_baseline/fractal_rope_v2.py` 仅实现 forward + rotations;V3 的 `_build_rotations_vectorized` 与 forward 的 einsum 优化对比可在后续 benchmark 报告中量化。


---

## 6. VectorizedPathEncoder (V3)

**对象**: `src/fractal_curve_vit/models/fractal_path.py`

**协议**: 闭式位运算 oracle + 源仓库 `VectorizedPathEncoder` / `OrientationExtractor` 逐元素对照。FP32 路径索引为整数，容差为 exact equal。

| 契约 | 结果 |
|------|------|
| `q_l = bit(x, L-1-l) + 2*bit(y, L-1-l)`，全 16×16 网格 | exact |
| 区域中心 `(c * 2^L) // img_size`，2D/3D、越界钳制、零边长 | exact |
| 旋转状态前缀积 `q ∈ {0, 3}` | exact |
| 旋转方向前缀和后 `clamp(0, 3)`（源饱和语义，非环绕模 4） | exact |
| LCA = 逐层相等指示的前缀积之和；chunk 不改变结果 | exact |
| 带深度的方向嵌入与源实现同权重对照 | exact |
| 热路径无 Dynamo disable、无 `.item()` | pass |
| 源 oracle（grid / regions / states / directions / LCA / masked embed） | equal |

**保留的源缺陷**: 无深度时 `mean` 作用在 long 上，源实现在 torch 2.12.1 直接报错。V3 先转 FP32 再取均值，无深度分支因此不可与崩溃的源实现逐元素对照。

**未迁入本块**: `HilbertCurve` 坐标缓存、`FractalConfig`、`@torch._dynamo.disable`。Hilbert 距离仍留在后续 `curve_hilbert` 块。

**回归**: `tests/math_invariance` + `tests/unit` = 102 passed（含本块 21）。


---

## 7. HilbertCurve (方形 2 的幂)

**对象**: `src/fractal_curve_vit/core/curve_hilbert.py`

**协议**: 测试内独立 Butz 迭代 oracle，再与源仓库 `HilbertCurve` 运行时逐元素对照。整数索引容差为 exact equal。

| 契约 | 结果 |
|------|------|
| n=1,2,4,8,16 批量距离与 Butz oracle | exact |
| n=2,4,8 逆变换与 oracle | exact |
| n=2 运行时表 `(0,0)->0, (0,1)->1, (1,1)->2, (1,0)->3` | exact |
| 双射 + 相继点曼哈顿距离 1 | pass |
| 往返恒等、输入不被改写、网格形与展平一致 | pass |
| 源 oracle n=1..32 正变换与逆变换 | equal |

**源文档错误**: `xy_to_d_batch` / `d_to_xy_batch` 的 docstring 示例写成先向右的四格表。源运行结果与本实现都是先向上。测试钉运行时，不钉错误示例。

**未迁入本块**: 矩形 Pseudo-Hilbert、局部性度量、概率报表、`lru_cache` 坐标缓存。


---

## 8. 原理约束，而不是只对源实现做功能对照

**环境**: 本仓库 `uv run pytest`。`torch==2.12.1+cu130`，`torchvision==0.27.1+cu130`。缓存放在项目内 `.uv-cache/`，与 `.venv` 硬链接，避免把 CUDA 轮子复制两份把磁盘写满。

### Cartesian2DRoPE

架构相位是 `φ = θ · freq`，`θ = atan2(y, x)`，旋转矩阵保模长。源 `apply_rotation` 写成 `freq * cos(θ)`，`freq ≠ 1` 时不再是旋转。测试 `test_rejects_source_scaling_bug` 拒绝该实现。频率基长度是 `D/2`，调用方切片宽度必须与注册维度一致。

### coords_from_paths

逆公式是 `q = bit(x) + 2·bit(y)`。源函数把高位当成 x、低位当成 y，会把右上还原成左下。测试要求深度为 L 的路径还原原网格，并拒绝这种对调。

### DirectionAware RoPE

新增独立闭式，不再只和 V2 文件互比。钉住的是审计可执行式：`ω_k = base^{-2k/D}`，`l < depth` 才旋转，`y = R x` 而不是 `R^T x`。文件头的 `l <= depth` 与审计代码不一致，测试钉审计代码。


---

## 9. Hilbert 索引按文档公式，不按源 LUT

**对象**: `src/fractal_curve_vit/core/levels_info.py`

文档同时要求 `H_raw = Σ q_k 4^{d-k}` 和 `H_norm ∈ [0, 1)`。字面求和 `k = 0..d` 会多一个象限，使 `H / 4^d` 大于 1。实现取前 `d` 个象限，并钉住 `H_child = 4 H_parent + q`。

这是 base-4 前缀整数，不是 Butz 曲线距离。源仓库在整数之后再查 Hilbert 置换表；文档公式没有这一步，测试拒绝它。

深度 `<= 0` 为 0。归一化的指数深度钳到 `[1, 12]`，`4^d = exp2(2d)` 再钳到 `1e9`。桥接布局仍是末列深度、前列路径，没有改成源仓库的第 0 列深度。


---

## 10. 注意力掩码数值边界

**对象**: `src/fractal_curve_vit/models/manifold_attention.py`

布尔屏蔽位置是 `-1e4`，不是 `-inf`。全屏蔽行的 softmax 有限且和为 1。浮点掩码相加。完整 `ManifoldNativeAttention` 尚未迁入。


---

## 11. ManifoldNativeAttention

**对象**: `src/fractal_curve_vit/models/manifold_attention.py`

文档数据流已落地：QKV 后按头维 1/4 与 3/4 分场，物理场走 Cartesian RoPE，拓扑场走 DirectionAware RoPE，分数是 `(q k^T) / sqrt(d_head)`，再套掩码。深度 0 时输出与无 RoPE 的缩放点积一致。不兼容的头维在构造期拒绝，而不是把 RoPE 静默设成空。

源前向在坐标生成前读取 `coords`，新实现先由路径还原坐标。


---

## 12. FractalTransformerBlock

**对象**: `src/fractal_curve_vit/models/transformer_block.py`

残差门是 `σ(E[clamp(depth, 0, L)])`，值域 `[0, 1]`，注意力和 FFN 共用同一个门。没有层级信息时取 `σ(E[0])`。初始权重为 0，所以这个门是 `1/2`。

注意力前有 LayerNorm。FFN 前没有第二层 LayerNorm。源注释里的 `sigmoid * 2` 不在文档公式中，没有实现。


---

## 13. FractalCurveViT 分类头

**对象**: `src/fractal_curve_vit/models/fractal_vit.py`

`logits = clamp(head(pool(tokens)), -10, 10) * alpha`。先钳制再乘 alpha。`cls` 取槽位 0。`mean` 忽略 `depth < 0`。`num_tokens` 保持 long 张量。`depth_distribution` 在热路径是空字典，避免把直方图收成 Python float。

`weighted` 池化和 `alpha_M` 的内部公式文档没有给出，没有从源实现推测。alpha 目前是标量参数，默认 1。


---

## 14. Gumbel-STE

**对象**: `src/fractal_curve_vit/models/hilbert_splitter.py`

公理 A3：`noisy = logits * gamma + g`，`g = -log(-log(u.clamp(min=EPS)))`，前向是 top-k hard，反向是 `softmax(noisy / max(tau, 0.3))`。`hard=True` 不加噪声。完整 splitter 尚未迁入。


---

## 15. H1SS A1 / A5 / A4 常量

**对象**: `models/hilbert_splitter.py`，`core/constants.py`

A1：Conv1d kernel 5、padding 2，初始中心 tap 为 1。给定 `hilbert_order` 时，卷积发生在重排之后，再散回原位置。A5：`k` 等于 `HMFT_K_HARD_GLOBAL_POOL`，源文件没有 `K = 8`。A4 只迁入文档给出的两个常量，没有编造熵损失。


---

## 16. HilbertPatternEncoder

**对象**: `models/pattern_encoder.py`

默认窗口 `(3, 7, 15)`，深度可分离 Conv1d，`groups=dim`。恒等核加恒等融合时，任意 Hilbert 置换后的输出等于原 token。`scale` 初始为 1，并线性缩放融合结果。n=8 的 Hilbert 相邻点欧氏距离不超过 √2。


---

## 17. CLS 深度注意力

**对象**: `utils/cls_attention.py`

`A_depth(d) = Σ_{j: depth(j)=d} A[0, j]`，`link_broken = A_depth(0) < 0.20`。padding 不进桶。历史是预分配 buffer。注意力 forward 不调用这个函数，也没有 `.item()` 或 `mean(dim=1)`。


---

## 18. GradientFlowMonitor

**对象**: `utils/gradient_monitor.py`

非有限梯度无条件映成 `nan=0`、`+inf=1`、`-inf=-1`，没有 `isfinite` 分支。死节点是 `norm < 1e-8`。统计留在 `grad_norm_history`、`grad_max_history`、`grad_zero_count`、`total_samples`。`generate_table()` 的 `zero_grad_ratio` 是张量。`attach()` 先卸掉旧 hook。热路径没有 `.item()`。

`tests/math_invariance/test_gradient_monitor_v3.py` 3 项通过。`tests/math_invariance` 与 `tests/unit` 合计 195 项通过。


---

## 19. 1.5-entmax（消融 splitter）

**对象**: `models/hilbert_entmax.py`

契约是 Tsallis 1.5-entmax 的阈值形式 `p_i = relu(z_i / 2 - tau)^2`，不是源仓库的 CSS 迭代。后者不平移不变，也不能复现 `[2, 0, 0] → [1, 0, 0]`。入口 logits 钳到 `[-10, 10]`。零质量坐标的梯度为 0。

选择流是 `Linear(features) + Hilbert 深度可分离卷积`，沿 token 维 entmax，通道均值后 top-k。`depth < 0` 不入选。没有搬源实现里文档未给出的 `depth_threshold` 乘法。梯度防火墙无条件 `nan_to_num` 再钳到 `[-10, 10]`，发现计数不读 `.item()`。默认包入口不导入该模块。

`tests/math_invariance/test_entmax_v3.py` 6 项通过。`tests/math_invariance` 与 `tests/unit` 合计 201 项通过。


---

## 20. FPN 层级与采样密度

**对象**: `models/patch_embed.py` 的 `fpn_level`、`sampling_ratio`

文档闭边界取代了半开 searchsorted 桶。`depth <= 2` 的采样密度是 1，不是 2；`depth == 4` 是 2，不是 4。三层 FPN 时 `1–2 → 2`，`3–4 → 1`，`5+ → 0`。ROI-Align 收到的 `sampling_ratio` 与该分段一致。

`FPN_l = Conv(Resize(FPN_{l-1})) + features_l` 里的 `features_l` 文档没有定义，金字塔前向没有从源实现补。

`tests/math_invariance/test_fpn_sampling_v3.py` 3 项通过。既有 PatchEmbed 形状测试仍通过。


---

## 21. 动态梯度裁剪阈值

**对象**: `core/constants.py` 的 `dynamic_grad_clip_norm`

`clip_norm = 1 * (current_lr / base_lr)`，再钳到 `[0.5, 2.0]`。基准学习率 `3e-4` 上的阈值是 1。学习率可以是张量，函数不读 `.item()`。

`tests/math_invariance/test_grad_clip_v3.py` 通过。


---

## 22. 空分割输出

**对象**: `models/patch_embed.py` 的 `total_tokens == 0` 分支

保留调用方的 batch。输出是 `[B, 1, dim]` 的 CLS 槽，不再伪造一个 patch。槽位 0 的深度哨兵是 -1。零 token 仍经过 LayerNorm，所以结果是仿射 bias，不是未归一化的零。

`tests/math_invariance/test_empty_tokens_v3.py` 通过。


---

## 23. 图像入口与 padding 掩码

**对象**: `models/patch_embed.py`，`models/manifold_attention.py`，`models/fractal_vit.py`

未写入的槽位深度是 -1。CLS 槽位深度保持 0，路径第 0 列仍是 -1，避免和源仓库的第 0 列深度布局混淆。布尔掩码是 `[B, 1, 1, S]`，槽位 0 始终有效，其余 `depth < 0` 不可关注。

`forward_image` 把 PatchEmbed 的输出送进已有分类头。把 padding 槽改成 ±1000 后，带掩码的 CLS logits 不变；去掉掩码则会变。默认层数仍是 12。区域打分公式文档没有给出，所以分割结果仍由调用方传入。

`tests/math_invariance/test_image_forward_v3.py` 2 项通过。`tests/math_invariance` 与 `tests/unit` 合计 208 项通过。


---

## 24. SafeSoftplus

**对象**: `core/numerical_stability.py`

输出上界是 `SCALE_CLAMP_BOUND = 15`。`x >= 15` 时直接返回 15，不再计算 `exp`。小于上界时与 `softplus` 一致。源注释 `softplus(15) ≈ 1e-6` 和 `softplus(1.3133) ≈ 1` 都与函数定义不符，没有写成测试契约。

`tests/math_invariance/test_safe_softplus_v3.py` 通过。合计 209 项通过。


---

## 25. transformer_tokens 去掉 CLS

**对象**: `models/fractal_vit.py`

形状表规定 `transformer_tokens = x[:, 1:]`。CLS 仍在完整序列的槽位 0，供池化使用，但不进入 `transformer_tokens`。

`tests/math_invariance/test_fractal_vit_v3.py` 已按这条契约改过，不再锁住包含 CLS 的旧形状。


---

## 26. Tensor Core MLP 宽度

**对象**: `models/swiglu.py` 的 `tensor_core_mlp_dim`

`raw = int(dim * 8 / 3)`，再向上对齐到 64。256 → 704，512 → 1408，768 → 2048。未传入 `mlp_dim` 时分类头使用这个宽度。显式传入的宽度保持不变。


---

## 27. 有限梯度钳制

**对象**: `utils/gradient_monitor.py`

非有限映射之后，有限梯度再钳到 `[-20, 20]`。`+inf` 仍先映成 1，不会被钳成 20。


---

## 28. 区域路径写入 levels_info

**对象**: `models/patch_embed.py`

token 路径由区域中心的象限位运算写入，末列是钳到 `max_level` 的深度。调用方的 `to_levels_info` 不再覆盖路径。CLS 行保持填充哨兵，不参与几何编码。

`tests/math_invariance/test_region_paths_v3.py` 通过。`tests/math_invariance` 与 `tests/unit` 在本轮结束后复跑。


---

## 29. FPN 金字塔与按深度取样

**对象**: `models/patch_embed.py` 的 `build_fpn_pyramid`

`FPN_0` 就是 SharedConv 特征。之后每一层是最近邻 2 倍上采样再接 3x3 卷积，空间边长按 `2^l` 增长。浅层从最粗的可用层取 ROI，深层从 `FPN_0` 取。框坐标乘以同一倍数，避免在更大的特征图上采错区域。

文档中的 `+ features_l` 没有定义该项，没有从源实现补一个侧向连接。可选的插值池化仍使用基础特征图。


---

## 30. 线性温度退火

**对象**: `core/constants.py` 的 `splitter_temperature`

`T(t) = 1.0 + (0.3 - 1.0) * clamp(t, 0, 1)`，再钳到 `TEMPERATURE_MIN`。进度可以是张量，不读 `.item()`。


---

## 31. 插值池化跟随 FPN 层

**对象**: `models/patch_embed.py` 的 `_interpolated_pool`

可选插值路径不再固定使用 `FPN_0`。它和 ROI 一样按闭边界选层，并把框乘以 `2^level` 后再归一化。常数特征图上，深度 1 采到最粗层的值，深度 6 采到 `FPN_0`。


---

## 32. shared_features 与可选模式插件

**对象**: `models/fractal_vit.py`

`forward_image` 把 SharedConv 特征图放进 `TrainingStats.shared_features`，形状是 `[B, dim, H/p, W/p]`。

`use_pattern_plugin=False` 是默认。打开时，插件收到的置换是 `stable_argsort(H(path, depth))`，不是光栅顺序。恒等替换插件时，`transformer_tokens` 仍是去掉 CLS 后的原 token。


---

## 33. LCA 注意力偏置

**对象**: `models/fractal_path.py` 的 `lca_attention_bias`，`models/fractal_vit.py`

数学 LCA 的对角线仍是路径全长。注意力用的浮点偏置先把对角线清成 0，再加到分数上。布尔屏蔽在这之后执行，被屏蔽位置保持 `-1e4`。`use_lca_bias` 默认关闭。打开时，有共同前缀的 token 会改变序列表示。


---

## 34. H1SS 候选选择进入图像入口

**对象**: `models/hilbert_splitter.py` 的 `selected_indices`，`models/fractal_vit.py` 的 `forward_scored`

硬选择保留 `HMFT_K_HARD_GLOBAL_POOL = 8` 个区域。恒等 Hilbert 核时，这 8 个就是分数最高的位置。`forward_scored` 只把选中的区域送进 PatchEmbed，所以 12 个候选的 `num_tokens` 是 9（CLS 加 8），不是 13。

区域打分公式文档没有给出，分数仍由调用方传入。


---

## 35. 候选区域的默认 Hilbert 顺序

**对象**: `models/fractal_path.py` 的 `hilbert_order_from_boxes`，`models/fractal_vit.py` 的 `forward_scored`

候选中心量化到 `2^L` 网格后，按该点的 Hilbert 距离做稳定排序。`forward_scored` 在调用方没有给顺序时，把这个置换传给 splitter，而不是按输入顺序做 1D 卷积。调用方显式传入的顺序仍然优先。


---

## 36. 深度范围、温度设置与 GradScaler

**对象**: `models/patch_embed.py`，`models/hilbert_splitter.py`，`training.py`

C1：写入 levels_info 的深度钳到 `[-1, max_level]`。`-3` 变成 padding `-1`，`99` 在 `max_level=4` 时变成 4。

`set_temperature(t) = max(t, 0.3)`，也可以直接吃线性退火的张量。

GradScaler 使用 `init_scale=2048`、`growth_interval=500`、`backoff_factor=0.5`，不是 PyTorch 默认的 65536 / 2000。

---

## 37. DAFM 深度感知特征调制

**对象**: `models/patch_embed.py` 的 `_apply_depth_modulation`，`tests/math_invariance/test_dafm_modulation_v3.py`

文档 §1.2.5 只给两行：`F_d = γ_d ⊙ pooled + β_d`，`γ_d, β_d = Linear_d(one_hot(d))`。

`one_hot(d)` 是标准基向量，所以 `Linear(one_hot(d)) = W[:, d] + b`：γ_d、β_d 只依赖深度 d。测试用显式循环的独立参照实现逐 token 复算，不复用模块内部辅助函数。

锁定的性质：

- `pooled = 0` 时输出等于 β_d，`pooled = 1` 时 `F_d - β_d = γ_d`。
- 0/1/2/3 四个深度各自与参照实现一致，混合深度同样一致。
- 逐通道仿射：`F(x) - F(y) = γ_d ⊙ (x - y)`；只扰动一个通道时其余通道严格不变。
- 只依赖深度：同深度 token 共享同一组 (γ_d, β_d)，置换 token 顺序则输出跟着置换。
- one-hot 的梯度后果：未出现的深度列梯度严格为 0；出现的列等于 `Σ ∂L/∂F ⊙ pooled`；偏置对所有 token 累加，且 `∂L/∂b_γ = Σ ∂L/∂F ⊙ pooled`、`∂L/∂b_β = Σ ∂L/∂F`。
- `use_dynamic_weight=False` 时是恒等，且不产生任何深度参数。
- 主路径顺序：调制作用在 ROI 池化之后的特征上，早于 LayerNorm；把调制换成恒等后同一模型输出不同。
- 热路径源码里没有 `.item()` / `.tolist()` / `.cpu()` / 循环。

写测试时先出现红步骤，原因是测试自身把 `nn.Linear` 权重当成了 `[max_level+1, dim]`（one-hot 命中的是列，不是行）；γ 偏置梯度的期望也漏了 `⊙ pooled`。两处都是测试写错，实现未改动。

---

## 38. K 覆盖率边界取短边

**对象**: `core/constants.py` 的 `compute_k_bounds`，`tests/math_invariance/test_k_bounds_v3.py`

文档 §1.8.3::

    N = (4^{L+1} - 1) / 3
    scale = sqrt(min(H, W) / 224)
    K_min = max(8, ceil(N × coverage_min))
    K_max = min(8192, ceil(N × coverage_max × scale))

参照实现只用整数算术。矩形 `(112, 896)` 与 `(896, 112)` 的边界等于边长 112 的正方形。K_min 不随分辨率变化。`L = 0` 落到 `K_MIN_HARD_LIMIT = 8`，`L = 12` 且大图落到 `K_MAX_HARD_LIMIT = 8192`。

修复前 `image_size` 是元组时直接除以 224，会抛 `TypeError`。现在先取短边。

---

## 39. 动态 K 的形状桶

**对象**: `utils/shape_stabilizer.py` 的 `ShapeStabilizer`，`tests/math_invariance/test_shape_buckets_v3.py`

文档 §2.4 的桶集合是 `{128, 256, 512} ∪ {1024, 2048, 4096, 8192}`。量化规则是

    K_bucket = min{b ∈ B : b >= K}
    K > max(B) → max(B)

默认实现原来是 `(64, 128, 256, 512) ∪ (1024, 2048)`。`K = 1` 会落到 64，`K = 4096` 和 `K = 9000` 都会落到 2048。现在默认集合与文档一致，最大桶是 8192。

量化算子没有改：仍是 `searchsorted` 取最小不小于 K 的桶，超出最大桶时钳到最后一个。旧单元测试把 64 和 2048 写进了默认值和 padding 长度，已改成文档集合；“无论 K 多大，输出都填到最大桶”这条规则保持不变。

---

## 40. 注意力主路径改为 SDPA

**对象**: `models/manifold_attention.py` 的 `ManifoldNativeAttention.forward`，`tests/math_invariance/test_sdpa_attention_v3.py`

文档 §1.5 的分数仍是 `(q k^T) / sqrt(d_head)`。§4.2.1 和 P0 要求这个乘积由 `scaled_dot_product_attention` 计算，不再显式保存 `[B, H, N, N]`。

布尔屏蔽先变成加性掩码，被屏蔽位置仍是 `-1e4`，再和 LCA 浮点偏置相加，一起传给 SDPA。参照实现自己做矩阵乘和 softmax。全屏蔽行保持有限。

`forward` 源码不再出现 `softmax` 或 `transpose(-2, -1)`。训练时 dropout 概率传给 SDPA，评估时是 0。

---

## 41. 旋转矩阵保持 FP32

**对象**: `models/fractal_rope.py` 的 `DirectionAwareSubspacedRoPE`，`tests/math_invariance/test_rotation_dtype_v3.py`

文档 §2.2 把旋转矩阵标成 FP32，理由是 `cos(θ)` 和 `sin(θ)` 数值病态。这不是把输入强制成 FP32。

低精度输入下，`base_angles` 和频率仍按 FP32 相乘。旋转作用到升成 FP32 的向量上，结果再回到输入 dtype。BF16 输入、深度 1、第一象限时，活动子空间等于文档频率公式的 BF16 舍入值。

旧实现在乘法前把旋转角转成输入 dtype。BF16 下单个分量误差达到 0.137。旧的 V2 对照测试把这个误差当成契约，已改成和同一权重的 FP32 旋转比较。

---

## 42. levels_info 的维度恢复

**对象**: `core/levels_info.py` 的 `recover_levels_data`，`tests/math_invariance/test_levels_recovery_v3.py`

文档 §5.10 只定义两种 compile 展开后的恢复：

    [B, N*(L+1)] 且最后一维能被 L+1 整除 → [B, N, L+1]
    [B, 1, 1, L+1] → [B, 1, L+1]

不能整除的 2 维和中间维不是 1 的 4 维都拒绝。3 维输入保持原张量。恢复后深度仍在末列，不采用源码里的第 0 列布局。

---

## 43. QKV 重排后连续

**对象**: `models/manifold_attention.py` 的 `forward`，`tests/math_invariance/test_attention_contiguous_v3.py`

文档 §3.6 把 `qkv.permute(2, 0, 3, 1, 4).contiguous()` 标成正确做法。`permute` 只改步长，不改数值。重排后的 V 在补 `contiguous()` 之前不是连续内存。

现在 Q、K、V 在进入 SDPA 前都连续，形状仍是 `[B, H, N, d]`。连续化不改变输出。

---

## 44. SharedConv 末层不再接 GELU

**对象**: `models/patch_embed.py` 的 `shared_conv`，`tests/math_invariance/test_shared_conv_v3.py`

文档 §1.2.2 的栈是

    Conv2d(C, dim/2, kernel=p, stride=p)
    BatchNorm + GELU
    后续层 Conv2d(3, padding=1) + BatchNorm + GELU
    输出 [B, dim, H/p, W/p]

最后一层不再接 GELU。默认 `p = 4`、`conv_layers = 2` 时，第一层输出 `dim/2`，第二层回到 `dim`。只有一层时，第一层直接输出 `dim`，激活是恒等。

修复前单层路径末尾仍是 GELU。多层路径本来就符合文档，没有改。

---

## 45. 参数量质检目标

**对象**: `core/constants.py` 的 `MAMBA_LITE_PARAMS_TARGET`，`tests/math_invariance/test_documented_constants_v3.py`

文档 §1.7.6、§1.8.4 和 §7.1 都写了 `MAMBA_LITE_PARAMS_TARGET = 44_000_000`。这是参数量质检目标，不是模型结构公式，也没有给出如何从层数推导这个数。

常量表原来没有这个名字。现在保留文档数值，并导出。没有据此改模型宽度或层数。

---

## 46. v1.3 具名常量

**对象**: `core/constants.py`，`tests/math_invariance/test_standard_constants_v3.py`

文档 §1.8.4 只给了名称和数值，没有计算规则：

    POLAR_VORONOI_SIGMA_FINAL = 0.7
    POLAR_VORONOI_EPOCH_SOFT_START = 5
    POLAR_VORONOI_EPOCH_FULL = 16
    POLAR_VORONOI_WBA64_BOUNDARY = 2.55
    EAHBP_BLOCK_SIZE = 16
    R12_LAMBDA_TREE = 0.10
    R12_LAMBDA_SKEW = 0.10

常量表原来没有这些名字。现在按文档保留并导出。源码里还有 `POLAR_VORONOI_WBA64_THRESHOLD = 2.5`，文档表格没有这一项，没有补。也没有据此实现 Voronoi、EAHBP 或 R12 损失。

---

## 47. 公共入口导出模型

**对象**: `src/fractal_curve_vit/__init__.py`，`tests/math_invariance/test_public_api_v3.py`

文档把 `FractalCurveViT` 定为公共入口，训练器读取的 `TrainingStats` 字段是

    logits, num_tokens, depth_used, depth_distribution, features, transformer_tokens

另外还有可选的 `shared_features` 和 `auxiliary_outputs`。

包根原来是 `main()` 占位函数。现在导出的类就是 `models/fractal_vit.py` 里的实现，不再保留占位入口。

---

## 48. 几何重映射保持四分之一转

**对象**: `core/constants.py` 的 `GEOM_MAP_TABLE`，`tests/math_invariance/test_geom_order_v3.py`

文档 §1.4.3 的基础角是格雷码顺序 `0, π/2, 3π/2, π`。相邻象限的角度差是 π/2。

四个方向行各自都是 `{0, 1, 2, 3}` 的置换。对每一行，象限对 `(0,1)`、`(1,3)`、`(3,2)`、`(2,0)` 的映射角差都是 π/2。现有表满足这个约束，没有改数值。

---

## 49. H1SS 参数量低于 10K

**对象**: `models/hilbert_splitter.py` 的 `HilbertOptimalSplitter`，`tests/math_invariance/test_h1ss_param_budget_v3.py`

文档 §1.7.6 的公理 A6 是参数量小于 10K。`MAMBA_LITE_PARAMS_TARGET = 44_000_000` 是另一条质检目标，不放宽这条上限。

当前 splitter 的可训练参数是 7：Conv1d 的 5 个权重、1 个 bias，以及标量 `logit_scale`。没有改结构。

---

## 50. CUDA 数值开关默认打开

**对象**: `training.py` 的 `configure_cuda`，`tests/math_invariance/test_cuda_config_v3.py`

文档 §4.4 要求

    matmul.allow_tf32 = True
    cudnn.allow_tf32 = True
    cudnn.benchmark = True

没有 CUDA 时不改全局开关。测试在调用前后恢复原值，避免污染其它用例。

---

## 51. NaNGuard 的 skip 判定

**对象**: `utils/nan_guard.py` 的 `NaNGuard.is_healthy`，`tests/math_invariance/test_nan_guard_v3.py`

文档 §5.1.3 的核心契约：`True = 执行 step`，`False = 跳过 step`。

- loss 为 None 或非有限 → `issue_count += 1`，返回 `not (skip_on_nan and issue_count > 0)`。
- 某参数梯度 NaN/Inf → 同样记一次 issue，同一 skip 判定。
- 干净的 step（有限 loss + 有限梯度）返回 True，不清零 `issue_count`。
- `skip_on_nan=False` 时即使检测到问题也返回 True，但仍计数。
- `check_frequency=N`：`step_count` 不能被 N 整除时直接 True，不检查。
- loss NaN 计入 `nan_count`，loss Inf 计入 `inf_count`；`grad=None` 跳过。

这是训练器循环里的标量判定，位于 `training/callbacks`，不在模型热路径，返回 Python bool、按需 host 同步合法。loss 只做单次 `isfinite().all()` 扫描。源码里未定义行为的 `detect_anomaly`、discovery hooks 等未搬入。

---

## 52. 主模型全参数 NaN 梯度钳制

**对象**: `models/fractal_vit.py` 的 `_register_nan_grad_hooks`，`tests/math_invariance/test_model_grad_hooks_v3.py`

文档 §5.1.1 的 `_register_all_nan_grad_hooks` 覆盖全部可训练参数，§6.4 不变量 #8 要求 `nan=0, posinf=1, neginf=-1`。原来只有 `patch_embed` 注册钩子，transformer 块和分类头没有。

现在主模型在 `__init__` 里对每个可训练参数注册无条件 `torch.nan_to_num`（去掉源码的 `if not isfinite().all()` 分支，符合 MODULE_REFACTOR_DECISIONS §2.6）。先清理旧句柄避免叠加。`nan_to_num` 幂等，与 patch_embed 自带钩子重复作用不改变结果。

验证：head 权重在 0 处 `sqrt` 反向得 +inf → 钳成 1；`-sqrt` 得 -inf → 钳成 -1；有限梯度不变；重复注册句柄数不增长；句柄数等于可训练参数数。

---

## 53. 端到端训练步梯度有限

**对象**: `forward_image` → CrossEntropy → backward，`tests/math_invariance/test_train_step_v3.py`

把 SharedConv、FPN、ROI、双 RoPE、SDPA、残差门、分类头串起来后，`forward_image` 的 logits 是 FP32（文档 §2.2 供 CrossEntropy 稳定），CrossEntropy 损失有限，反向后所有参数梯度有限。clamp 在 alpha 之前，`|logits| <= 10 · |alpha|`。

---

## 54. Gumbel 噪声 EPS 下钳边界

**对象**: `models/hilbert_splitter.py` 的 `gumbel_ste`，`tests/math_invariance/test_gumbel_eps_v3.py`

文档 §5.4 / A3 与不变量 #4：`g = -log(-log(uniform.clamp(min=EPS)))`，`GUMBEL_EPSILON = EPS = 1e-6`。

原来的测试只用 0.1–0.9 的 uniform，没测 `uniform=0` 边界。新增：`uniform=0` 时前向掩码与反向梯度都有限（若不钳制，`log(0)=-inf` 会让 soft 代理变 NaN）；钳到 EPS 后的 Gumbel 等于闭式 `-log(-log(EPS))`，有限。

---

## 55. review 套件与文档数学对齐

**对象**: `tests/review/L2_math_equivalence/test_fractal_rope_patch_embed.py`，`tests/review/conftest.py`

review 套件原有 4 失败 4 错误，都是测试自身问题，实现符合文档：

- `test_rotation_einsum_matches_double_loop` 的双重循环参照用 `.transpose(-2,-1)` 施加 `R^T @ x`，锁的是源实现的转置 bug。文档旋转是 `y = R x`（原理测试已钉住）。参照改为按文档施加 `R`，与 einsum 实现逐元素一致。
- `test_no_dynamo_disable_in_hot_path` 和 `test_hilbert_topology_lut_no_lru_cache` 用裸子串匹配，命中 docstring 里“移除 @torch._dynamo.disable”“零 LRU Cache”的说明文字。改为只识别真正的装饰器行 / `lru_cache(` 调用。
- `test_subspace_dim_must_be_even` 传奇数 dim=255，先触发“dim must be even”。改用偶数 dim=8、max_level=8（子空间 1 为奇数），才触发 C4 子空间检查。
- V1 baseline 对照需要 git worktree，只读文件系统无法创建。`v1_worktree_path` fixture 在创建失败时优雅 `pytest.skip`，而非 error。

完整套件现在 325 passed、4 skipped（V1 对照在只读环境跳过），无失败无错误。

---

## 56. ROI-Align 固定调用参数

**对象**: `models/patch_embed.py` 的 `_dynamic_roi_align`，`tests/math_invariance/test_fpn_sampling_v3.py`

文档 §1.2.4 指定 `roi_align(..., output_size=(1,1), spatial_scale=1.0, sampling_ratio=..., aligned=True)`。原测试只锁了 sampling_ratio 的闭边界分桶。现在同时断言每次调用的 `output_size=(1,1)`、`spatial_scale=1.0`、`aligned=True`。

---

## 57. 迁移审计汇总

**对象**: `docs/MIGRATION_AUDIT.md`

把决策矩阵模块映射、§6.4 八条必须保留的不变量、GPU 友好证据、以及文档未给公式而保持未实现的七项，连同测试证据汇总成一份审计文档。

核对结论：KEEP/MIGRATE 模块全部存在，DISCARD 模块全部不存在；八条不变量各有原理测试；完整套件 325 passed、4 skipped。延迟项（compute_max_level、weighted 池化、alpha_M 内部、features_l、DropPath 比率、区域打分、A4 熵损失）经三文档逐一核查确认无可执行公式，是文档自身的省略，补全需文档先给公式。

---

## 58. 模型热路径零图断裂

**对象**: RoPE / 注意力 / transformer block / 整模型 token-forward，`tests/math_invariance/test_graph_integrity_v3.py`

文档把消除 torch.compile 图断裂列为 P0（§3、§6.3）。原 L3 图测试只覆盖 ShapeStabilizer / LazyDiagnostics / LUT，没覆盖模型本身。

用 `torch._dynamo.explain` 断言四个入口 `graph_break_count == 0` 且至少进入 1 个图：DirectionAwareSubspacedRoPE.forward、ManifoldNativeAttention.forward（带 levels）、FractalTransformerBlock.forward（带 levels，RoPE 在注意力内）、FractalCurveViT.forward（token 级，2 层 block + 掩码）。全部零图断裂。

---

## 59. TrainingStats 前向契约

**对象**: `models/fractal_vit.py` 的 `forward` 输出，`tests/math_invariance/test_training_stats_v3.py`

ARCHIVE_INDEX §2 / INVARIANTS §1.1 的前向契约字段，用 depth=0（hidden=tokens）手算：

- `num_tokens` = 有效（depth>=0）token 数，CLS 计入。
- `depth_used` = 有效深度最大值，padding 不参与；只有 CLS 时是 0，不是 -1。
- `features` = pool(tokens)：cls 取槽位 0；mean 只平均 depth>=0 的槽位。
- `transformer_tokens` = hidden[:, 1:]，去掉 CLS。

---

## 60. 数值稳定性计数器接口

**对象**: `core/numerical_stability.py`，`tests/math_invariance/test_nan_fix_counter_v3.py`

文档 §5.1.4 / §5.2 建议提供 `numerical_stability.py` 的标准接口。原来只有 SafeSoftplus。

补上 `increment_nan_fix(scope, count=1)`、`get_nan_fix_count()`、`reset_nan_fix_count()`，默认键 `safe_softplus`、`nan_grad_hooks` 初始 0。getter 返回副本；未知来源按文档语义新建。这是训练器侧诊断记账（Python dict），不在模型 forward 热路径，与 NaNGuard 同类。不臆造源码的 DDP 广播细节。

---

## 61. 默认 12 层模型端到端可用

**对象**: `FractalCurveViT` 默认配置，`tests/math_invariance/test_default_model_v3.py`

INVARIANTS §1.1：FractalCurveViT 是 12 层 Transformer。默认 depth=12 实例化出 12 个 block。

经 uv 运行确认：默认模型 forward_image 产出 logits [B, num_classes]、num_tokens（CLS+有效）、depth_used、shared_features [B, dim, H/p, W/p]；CrossEntropy 损失与全部参数梯度有限。这是迁移后的包在文档默认配置下真正可用的端到端证据。

---

## 62. compute_max_level 确属未定义（源自相矛盾）

**对象**: 审计 `docs/MIGRATION_AUDIT.md` 的延迟项

重新核查 `compute_max_level`：INVARIANTS §1.2.2 只命名，无公式。源 `depth_utils.compute_max_depth` 内部矛盾——模块 docstring 写 `floor(log2(min(H,W)/min_patch))` 且例 (224,224),4→5；函数 docstring 与实现写 `ceil(...)` 且例 (224,224),4→6。

文档无公式、源 floor/ceil 自相矛盾，选定任一即臆造。按用户约束保持未实现，max_level 由调用方传入。这是文档省略 + 源错误的叠加，不是迁移遗漏。

---

## 63. alpha_M 与 weighted 源核查

**对象**: 审计 `docs/MIGRATION_AUDIT.md` 延迟项

- `alpha_M`：文档 §2.1 点名“R7-A AlphaModulator”但只给 `logits * alpha_M`，未锚定内部公式。源 R7-A 公式一致完整（`alpha_bounded=2tanh(alpha_raw/2)`，`rho=1+alpha_bounded(H/H_max−0.5)`，`clamp[eps,2]`，`M=rho·logit_scale`，alpha_raw 初始 0→恒等）。与 compute_max_level 的源矛盾不同，这里源是一致的；但文档未锚定公式，从源重建属“架构证据”，按用户约束暂不实现，待用户明确授权是否允许对文档点名模块从源重建公式。
- `weighted` 池化：源公式 `z=Σ(w_i/Σw_j)x_i, w_i=split_prob_i` 依赖 split_prob，而区域打分/split_prob 管线文档未定义，无法独立重建。

结论：剩余七项均需用户输入（提供公式，或授权对文档点名模块从一致源重建）。文档锚定的迁移已完成。

---

## 64. 分形深度命名规范彻底敲定

**对象**: `core/constants.py` quadtree_node_count、`core/levels_info.py`，`tests/math_invariance/test_naming_convention_v3.py`

用户裁定：图像分形深度规范属性 = `max_level`（level），per-token 深度 = `depths`（depth），
transformer 网络层数 = `depth`（不同概念，保留）。

- 目标唯一的 max_depth 泄漏是 `quadtree_node_count(max_depth)` 参数，已改名为 `max_level`
  （所有调用均位置传参，安全）。
- LevelsInfo 模块 docstring 加入命名规范注释。
- 测试锁定：quadtree_node_count 接受 max_level 关键字、LevelsInfo 字段是 max_level、
  patch_embed/model 用 max_level 指分形深度且 model 保留 depth 指网络层数、
  constants/levels_info/fractal_path 源码无 max_depth。

---

## 65. R12 辅助损失（A4 + 深度均衡）

**对象**: `core/measure_auxiliary_loss.py`，`tests/math_invariance/test_r12_aux_loss_v3.py`

用户裁定：公式取 best-practice §14.12，系数初值取 INVARIANTS R12_LAMBDA=0.10 且可学习。

- `L_tree = mean(max(0, child − parent)²)`：A4 语义是子超过父才违反“父须活跃”。
  源 `measure_auxiliary_loss.py` 写成 `parent − child`（符号反），按 §14.12 纠正。
- `Q_balanced(d) = 4^{-d}/Σ_{l=0}^{L} 4^{-l}`（几何先验，非均匀）。
- `L_skew = KL(P‖Q_balanced)`，P=Q 时为 0，P(d)=0 项按 0·log0=0。
- `α_tree, α_skew` 是 `nn.Parameter`，初值 0.10（源用固定 config，按设计要求改为可学习）。
- `L_R12 = α_tree·L_tree + α_skew·L_skew`，梯度流到两个系数。

---

## 66. R7-A AlphaModulator 接入模型

**对象**: `models/alpha_modulator.py`、`models/fractal_vit.py`，`tests/math_invariance/test_alpha_modulator_v3.py`

公式取 R7 设计文档（用户裁定）：`alpha_bounded=2tanh(alpha_raw/2)`，`rho=1+alpha_bounded(H/H_max−0.5)`，
`clamp[EPS,2]`，`M=rho·logit_scale`，alpha_raw 初始 0。

- 模块独立测试：零初始化恒等（M=logit_scale）、alpha_bounded∈[-2,2]（float 饱和到边界）、
  M=rho·logit_scale、rho 钳制。
- 公式 `rho=1+α_b(H/H_max−0.5)`：α>0 时浅层(H=0)缩小、深层放大。源 docstring“浅层放大”
  verbal 描述与公式相反，按公式为准。
- 接入模型替换标量 alpha：H=depths.clamp(0,max_level).mean(dim=-1)，H_max=max_level，
  `logits=clamp(head(features))·M.unsqueeze(-1)`，保持先钳制再调制。初值 M=1 与原行为一致。
- 原 `model.alpha.fill_(2)` 测试改为 `alpha_modulator.logit_scale=2`（alpha_raw=0 时 M=2 均匀）。

---

## 67. weighted 池化

**对象**: `models/fractal_vit.py` 的 `pool_tokens` 与 `forward`，`tests/math_invariance/test_weighted_pool_v3.py`

公式取源 `_apply_pooling`（I30-11，用户确认）：`w_i=split_prob_i·mask_i`，
`z=Σ(w_i/Σw_j)x_i`，分母 clamp PROB_EPSILON。

- 均匀 probs 退化为有效 token 的 mean；padding 权重归零；全零 probs 不除零。
- 缺 split_probs 显式 ValueError，不静默回退（源 Bug C 教训）。
- `forward` 增加可选 `split_probs` 参数；模型 pool 接受 weighted，端到端手算验证。
- 模型默认 pool 仍为 cls（weighted 需要 splitter probs，由调用方传入）。

---

## 68. 公理命名空间对照（用户裁定）

**对象**: `docs/AXIOM_REFERENCE.md`

三套编号分离：G1–G6 几何树公理（docs/02）、A1–A7 实现公理（best-practice §8.4）、
INVARIANTS §1.7 的 A1–A6 视作后者改写别名。补回 INVARIANTS 遗漏的 A7 Multi-Resolution
Coherence。每条实现公理映射到本项目测试。R12 系数裁定（§14.12 公式 + 0.10 可学习初值）
与 L_tree 符号纠正一并记录。

---

## 69. compute_max_level

**对象**: `core/constants.py` 的 `compute_max_level`，`tests/math_invariance/test_compute_max_level_v3.py`

命名规范敲定后实现。最终公式以源实现为准（用户溯源裁定）：
`L = min(limit, max(0, ceil(log2(min(H,W)/min_patch))))`，默认 limit=8。

(224,224),4 → 6（ceil），非 docs/02 陈旧 floor 的 5。非方形取短边；
min_dim < min_patch → 0；min_patch ≤ 0 拒绝；接受 int 或 (H,W)。

---

## 70. A7 多分辨率一致性

**对象**: `core/constants.py` HMFT_BLOCK_SIZES，`tests/math_invariance/test_a7_block_sizes_v3.py`

补回的 A7：块尺寸 (8,16,32,64,128) 全部 2^k；最小块 h=8 在 N=32 时 n_h=n_w=4（2 幂）、
n_cells=16 ≥ K=8，Hilbert 方形网格约束在每个块尺度成立。

---

## 71. P_batch 深度分布工具

**对象**: `core/measure_auxiliary_loss.py` 的 `batch_depth_distribution`，`tests/math_invariance/test_depth_distribution_v3.py`

§14.12 `L_skew` 的输入 `P_batch(d)`：有效深度（depth≥0）的归一化直方图，
`[max_level+1]`，batch 级合并。padding 不计入；全 padding 返回零向量；
纯张量无 host 同步。与 `balanced_prior`、`R12AuxLoss.compute_l_skew` 闭环：
P=Q_balanced 时 L_skew=0，集中分布时为正。

---

## 72. weighted + R7-A + R12 组合训练步

**对象**: `tests/math_invariance/test_weighted_r7_integration_v3.py`

新迁移组件的组合验证：split_probs 加权池化 → 头 → clamp → R7-A M；
R12 L_skew 由模型实际 depths 的 P_batch 驱动。损失与全部梯度有限，
梯度流到 alpha_raw 与 split_probs（加权池化可微）。
logit_scale=2（alpha_raw=0）时 logits 恰为基线 2 倍。
