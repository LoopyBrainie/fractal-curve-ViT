"""shape_stabilizer

FractalCurveViT Utilities Layer — Dynamic Shape Stabilizer (PyTorch 2.12 Native)

数学形式化
============

将动态 Token 数量 K 映射到固定桶中，解决 torch.compile 的形状动态性问题。

定义
----
    B = B_low ∪ B_high
      = {128, 256, 512} ∪ {1024, 2048, 4096, 8192}
      = {128, 256, 512, 1024, 2048, 4096, 8192}  (7 个桶)

    K ∈ [K_MIN_HARD_LIMIT, K_MAX_HARD_LIMIT] → K_bucket ∈ B
    max_bucket = max(B) = 8192

    压缩效果: |S|: 8185 → 7 (从 O(N) 降至 O(1))

重构核心契约（Goal 2.0 收尾 + L3 Graph Break 归零）
---------------------------------------------------
- 升级为 nn.Module：桶索引通过 register_buffer 注册，自动 .to(device) 迁移
- 零 lru_cache 装饰参与热路径（详 MODULE_REFACTOR_DECISIONS.md）
- Tensor-only API：所有方法签名接受/返回 Tensor（除非 caller 显式提供 Python int）
- 零 Python for b in self.buckets.tolist() 循环 — 改用 torch.searchsorted
- **零图断裂（graph_break_count == 0）**:输出形状固定为 [B, max_bucket, ...],
  消除动态 shape 控制流（Dynamo 无法 trace `if pad_len > 0: F.pad(..., pad_len)`）
- 零 Attention 手动展开（attn mask 通过 SDPA 兼容的 [B, max_bucket] bool 路径）
- **Memory trade-off**:总是分配 max_bucket=2048 的 buffer（即使 K=100），
  对换来 cudagraphs 全图捕获兼容性。attn_mask 标识有效位置,
  注意力计算前必须应用 mask（标准 ViT 模式,BERT/LLaMA 同构）。

为什么不保留 nearest-bucket 输出
--------------------------------
torch.compile 在 PyTorch 2.12 下无法 trace"shape 由 Tensor 值决定"的 Python
控制流:`int(bucket.item())` 后跟 `if pad_len > 0: F.pad(..., pad_len)` 是
2 个 graph break 的硬来源（`_local_scalar_dense.default` × 2,即便开启
`capture_scalar_outputs=True` 仍 break,因为 break 来自 data-dependent **shape**
而非 data-dependent scalar value）。

唯一可行方案:固定输出 shape = max_bucket,通过 attn_mask 标识有效位置。
此为 Dynamo 兼容的业界标准模式（BERT 512、LLaMA 4096 同构）。
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn


class ShapeStabilizer(nn.Module):
    """形状稳定器：将动态 K 映射到固定桶中（支持非线性桶）。

    架构升级 vs 旧仓库 plain class
    -------------------------------
    - 旧实现：self.buckets = torch.tensor(...) 普通属性，.to(device) 需手动迁移
    - 新实现：register_buffer("buckets", ...) 自动跟随父模块迁移

    设计原理
    --------
    - 低频区（小形状，Level 0-3）：步长小（64→128→256→512），减少计算浪费
    - 高频区（大形状，Level 4-5）：步长指数增长（1024→2048），适应深层扩张
    - 非线性桶：避免线性桶在大尺寸下的 OOM 风险与浪费

    数学契约
    --------
    get_nearest_bucket(k) 返回 min{b ∈ B : b >= k}，若 k > max(B) 则回退到 max(B)。

    Examples:
        >>> stabilizer = ShapeStabilizer()
        >>> stabilizer.get_nearest_bucket(100)
        128
        >>> stabilizer.get_nearest_bucket(4096)
        4096
        >>> stabilizer.get_nearest_bucket(9000)
        8192
    """

    # 缺省桶配置 — 与 INVARIANTS_AND_AUDIT §2.4 保持一致
    DEFAULT_LOW_FREQ_BUCKETS: Tuple[int, ...] = (128, 256, 512)
    DEFAULT_HIGH_FREQ_BUCKETS: Tuple[int, ...] = (1024, 2048, 4096, 8192)

    def __init__(
        self,
        low_frequency_buckets: Tuple[int, ...] = DEFAULT_LOW_FREQ_BUCKETS,
        high_frequency_buckets: Tuple[int, ...] = DEFAULT_HIGH_FREQ_BUCKETS,
    ) -> None:
        """初始化非线性桶集合。

        Args:
            low_frequency_buckets: 低频区桶集合（小形状，必须升序）
            high_frequency_buckets: 高频区桶集合（大形状，必须升序）
        """
        super().__init__()

        # 强约束：桶序列必须升序 — AssertionError 比 silent sort 更安全
        low = tuple(sorted(low_frequency_buckets))
        high = tuple(sorted(high_frequency_buckets))
        if low != low_frequency_buckets or high != high_frequency_buckets:
            raise ValueError(
                f"Bucket sequences must be ascending: "
                f"low={low_frequency_buckets}, high={high_frequency_buckets}"
            )

        # I-OOM FIX: 显式 register_buffer — model.to(device) 自动迁移
        # 替代旧实现的 self.buckets = torch.cat(...) 普通属性
        self.register_buffer(
            "low_freq_buckets",
            torch.tensor(low, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "high_freq_buckets",
            torch.tensor(high, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "buckets",
            torch.cat([self.low_freq_buckets, self.high_freq_buckets]),
            persistent=False,
        )

        # 预计算 Python int 边界（直接读取 Python tuple，零 Tensor 同步）
        self._num_buckets: int = len(low) + len(high)
        self._max_bucket: int = high[-1] if high else low[-1]

    # ==================================================================
    # 桶选择 API（Tensor-only 路径 — torch.searchsorted 原生）
    # ==================================================================

    def get_nearest_bucket(self, k: torch.Tensor) -> torch.Tensor:
        """桶选择的 Tensor 路径（用于 torch.compile 兼容的图内计算）。

        数学契约
        ----------
            K_bucket = min{b ∈ B : b >= k}
            边界回退: k > max(B) → max(B)

        关键设计
        --------
        - torch.searchsorted 原生算子：完全支持 torch.compile / CUDA Graph
        - 零 Python 循环：纯 Tensor op
        - 零 .item() 同步（除 pad_to_bucket / pad_coordinates 末位 sync 外）
        - 零图断裂：合法 Tensor 索引处理边界

        Args:
            k: 原始 token 数量 [B] 或 scalar Tensor，长度 k.numel() >= 1

        Returns:
            最近的桶大小，shape 与 k 广播一致
        """
        buckets = self.buckets.to(k.device)  # 兼容跨设备输入

        # searchsorted 返回 right-most insertion point 的索引
        # right=False 时：sorted[i-1] < values <= sorted[i]
        # 对于 k == buckets[i]，返回 i（与"smallest b >= k"语义对齐）
        idx = torch.searchsorted(buckets, k)  # [...]

        # 边界保护：k > max_bucket 时 searchsorted 返回 len(buckets)
        # 必须 clamp 到最后一个桶索引
        idx = idx.clamp(max=self._num_buckets - 1)  # [...]

        return buckets[idx]  # [...]

    # ==================================================================
    # 核心 Padding 接口
    # ==================================================================

    def pad_to_bucket(
        self,
        tokens: torch.Tensor,
        levels: torch.Tensor,
        lengths: torch.Tensor,
        max_len: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """将动态形状 padding 或截断到固定 max_bucket，同时生成 attention mask。

        数学变换（L3 重构后）
        ---------------------
            tokens ∈ R^{B × K × D}   → tokens' ∈ R^{B × max_bucket × D}
            levels ∈ Z^{B × K}        → levels' ∈ Z^{B × max_bucket}
            lengths ∈ Z^B             → lengths（不变）
            mask   ∈ Bool^{B × max_bucket}  (True = attend, False = pad)

        **Fixed-shape 输出契约（graph_break_count == 0 必需）**:
        输出形状在编译期固定 = `self._max_bucket` (默认 2048),无论 K 多大。
        K > max_bucket 时截断(取前 max_bucket 个);K < max_bucket 时右侧 padding 0 / -1。

        **Attn mask 语义**:caller 必须在 attention 计算前应用 mask,例如:
            attn_output = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        标准 ViT 模式(BERT 512、LLaMA 4096 同构)。

        **max_len 参数**:为向后兼容保留。不再决定输出形状,仅作为 mask 推导辅助。
        输出形状仍为 max_bucket。

        **Defensive K 兜底**:内部仍计算 k = max(max_len or lengths.max(), K)
        用于 attn_mask 长度兜底,但**不**影响输出形状。

        **零图断裂（torch.compile 兼容）**:所有 shape 由 Python int 静态决定
        (self._max_bucket 在 __init__ 时锁定),F.pad / torch.arange / 切片均无
        data-dependent shape。Dynamo 全图捕获。

        Args:
            tokens: [B, K, D] 输入 tokens
            levels: [B, K] 对应深度（padding 时填 -1，截断时丢弃超出部分）
            lengths: [B] 有效长度（用于生成 mask）
            max_len: 已弃用,保留仅为向后兼容;输出形状固定为 max_bucket

        Returns:
            (tokens_padded, levels_padded, lengths, attn_mask) 四元组,
            tokens_padded / levels_padded 形状均为 [B, max_bucket, ...]
        """
        B, K, D = tokens.shape
        pad_to = self._max_bucket  # Python int,编译期已知
        device = tokens.device

        # 1. K > max_bucket 时截断到 max_bucket;否则保留全部 token
        #    两路都返回 [B, max_bucket, D] 静态形状
        if K >= pad_to:
            tokens_p = tokens[:, :pad_to, :]
            levels_p = levels[:, :pad_to]
        else:
            # 2. K < max_bucket 时右侧 padding 到 max_bucket
            pad_len = pad_to - K  # Python int,编译期已知
            tokens_p = torch.nn.functional.pad(tokens, (0, 0, 0, pad_len))
            levels_p = torch.nn.functional.pad(levels, (0, pad_len), value=-1)

        # 3. Attention mask: [B, max_bucket] bool
        #    positions < lengths[:, None];positions 在 Python int 范围构造
        positions = torch.arange(pad_to, device=device, dtype=lengths.dtype)
        attn_mask = positions < lengths.unsqueeze(1)  # [B, max_bucket]

        return tokens_p, levels_p, lengths, attn_mask

    # ==================================================================
    # Hilbert 坐标 Padding（与 pad_to_bucket 一致的单点 .item() 模式）
    # ==================================================================

    def pad_coordinates(
        self,
        coordinates: torch.Tensor,
        levels: torch.Tensor,
        k_bucket: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """对 Hilbert 坐标和深度进行 Padding 或截断（fixed max_bucket 输出）。

        关键约束
        --------
        - 坐标 padding = (0, 0)：防止 RoPE 在无效位置产生 NaN 频率
        - 深度 padding = -1：作为无效深度 sentinel（与 LevelsInfo 约定一致）
        - 输出形状固定为 `[B, max_bucket, C]` / `[B, max_bucket]`(与 pad_to_bucket 对齐)

        **L3 重构后契约**:与 pad_to_bucket 一致,总是输出 max_bucket 大小,
        k_bucket 参数为向后兼容保留(不再决定 shape)。零图断裂。

        **Memory trade-off**:与 pad_to_bucket 相同,分配 max_bucket=2048 buffer,
        attn_mask 在 caller 侧标识有效位置。

        Args:
            coordinates: [B, K, C] Hilbert 坐标（典型 C=2 for 2D）
            levels: [B, K] 对应深度
            k_bucket: 已弃用,保留仅为向后兼容;输出形状固定为 max_bucket

        Returns:
            (coords_padded, levels_padded) 二元组,形状均为 [B, max_bucket, ...]
        """
        B, K, C = coordinates.shape
        pad_to = self._max_bucket  # Python int,编译期已知
        device = coordinates.device

        # K > max_bucket 时截断;K < max_bucket 时右侧 padding
        if K >= pad_to:
            coords_padded = coordinates[:, :pad_to, :]
            levels_padded = levels[:, :pad_to]
        else:
            pad_len = pad_to - K  # Python int,编译期已知
            # 坐标 padding 使用原点 (0, 0)，保持输入 dtype
            coord_padding = torch.zeros((B, pad_len, C), device=device, dtype=coordinates.dtype)
            coords_padded = torch.cat([coordinates, coord_padding], dim=1)
            # 深度 padding 使用 -1
            depth_padding = torch.full(
                (B, pad_len), -1, device=device, dtype=levels.dtype
            )
            levels_padded = torch.cat([levels, depth_padding], dim=1)

        return coords_padded, levels_padded

    # ==================================================================
    # 调试接口
    # ==================================================================

    def extra_repr(self) -> str:
        """nn.Module 调试输出，用于 print(stabilizer)。

        Debug-only sync: 仅在 print(stabilizer) 显式调用时触发；
        不在 forward 路径或注册流程中。
        """
        return (
            f"low_freq={self.low_freq_buckets.tolist()}, "  # Debug-only sync
            f"high_freq={self.high_freq_buckets.tolist()}, "  # Debug-only sync
            f"num_buckets={self._num_buckets}, "
            f"max_bucket={self._max_bucket}"
        )


__all__ = ["ShapeStabilizer"]
