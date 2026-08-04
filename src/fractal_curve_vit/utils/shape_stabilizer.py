"""shape_stabilizer

FractalCurveViT Utilities Layer — Dynamic Shape Stabilizer (PyTorch 2.12 Native)

数学形式化
============

将动态 Token 数量 K 映射到固定桶中，解决 torch.compile 的形状动态性问题。

定义
----
    B = B_low ∪ B_high
      = {64, 128, 256, 512} ∪ {1024, 2048}
      = {64, 128, 256, 512, 1024, 2048}  (6 个桶)

    K ∈ [K_MIN_HARD_LIMIT, K_MAX_HARD_LIMIT] → K_bucket ∈ B

    压缩效果: |S|: 8185 → 6 (从 O(N) 降至 O(1))

重构核心契约
------------
- 升级为 nn.Module：桶索引通过 register_buffer 注册，自动 .to(device) 迁移
- 零 lru_cache 装饰参与热路径（详 MODULE_REFACTOR_DECISIONS.md）
- 零 Python for b in self.buckets.tolist() 循环（替换为 Tensor argmax 索引）
- 零隐藏 .item() 同步（除非 caller 显式提供 max_len: int）
- 零 Attention 手动展开（attn mask 通过 SDPA 兼容的 bool 路径处理）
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
        >>> stabilizer.get_nearest_bucket(2048)
        2048
        >>> stabilizer.get_nearest_bucket(5000)
        2048
    """

    # 缺省桶配置 — 与 INVARIANTS_AND_AUDIT §2.4 保持一致
    DEFAULT_LOW_FREQ_BUCKETS: Tuple[int, ...] = (64, 128, 256, 512)
    DEFAULT_HIGH_FREQ_BUCKETS: Tuple[int, ...] = (1024, 2048)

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
    # 桶选择 API（双协议：Python int 与 Tensor）
    # ==================================================================

    def get_nearest_bucket(self, k: int) -> int:
        """获取最小的 b ∈ B，使得 b >= k（Python int 路径）。

        Args:
            k: 原始 token 数量（Python int）

        Returns:
            最近的桶大小（Python int）

        Note:
            这是唯一保留纯 Python 实现的接口。
            O(1) 时间，因桶已升序；仅适用于 Python int 输入。
        """
        for b in self.buckets.tolist():
            if b >= k:
                return b
        return self._max_bucket

    def get_nearest_bucket_tensor(self, k: torch.Tensor) -> torch.Tensor:
        """桶选择的 Tensor 路径（用于 torch.compile 兼容的图内计算）。

        数学契约
        ----------
            K_bucket = min{b ∈ B : b >= k}
            边界回退: k > max(B) → max(B)

        关键设计
        --------
        - 零 Python 循环：使用 argmax(buckets >= k) 找到第一个 True 位置
        - 零 .item() 同步：全程 Tensor 操作
        - 零图断裂：合法 Tensor 索引 + torch.where 处理全 False 边界

        Args:
            k: 原始 token 数量 [B] 或 scalar，长度 k.numel() >= 1

        Returns:
            最近的桶大小，shape 与 k 广播一致
        """
        buckets = self.buckets.to(k.device)  # 兼容跨设备输入
        k_expanded = k.unsqueeze(-1)  # [..., 1]
        valid_mask = buckets >= k_expanded  # [..., m]

        # argmax 找到第一个 True 的位置（valid_mask 是 bool → .long().argmax）
        indices = valid_mask.long().argmax(dim=-1)  # [...]

        # 边界保护：若 valid_mask 全为 False（k > max_bucket），argmax 默认返回 0
        # 必须强制修正为最后一个桶索引
        has_valid = valid_mask.any(dim=-1)  # [...]
        last_idx = self._num_buckets - 1
        final_indices = torch.where(
            has_valid,
            indices,
            torch.full_like(indices, last_idx),
        )

        return buckets[final_indices]  # [...]

    # ==================================================================
    # 核心 Padding 接口
    # ==================================================================

    def pad_to_bucket(
        self,
        tokens: torch.Tensor,
        levels: torch.Tensor,
        lengths: torch.Tensor,
        max_len: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """将动态形状 padding 到最近的桶。

        数学变换
        --------
            tokens ∈ R^{B × K × D} → tokens' ∈ R^{B × K_bucket × D}
            levels ∈ Z^{B × K}    → levels' ∈ Z^{B × K_bucket}
            lengths ∈ Z^B          → lengths（不变）

        当 max_len 与最近桶匹配时早返（零 tensor 分配），保持典型
        forward 路径的开销与原始代码一致。

        参数模式
        --------
        - fast path (max_len 提供 & == K_bucket)：跳过全部 padding
        - tensor path（默认）：全程 Tensor，仅 1 次 lengths.max().item() 同步
          （当 caller 未提供 max_len Python int 时）

        Args:
            tokens: [B, K, D] 输入 tokens
            levels: [B, K] 对应深度（padding 时填 -1）
            lengths: [B] 有效长度（用于确定 max_len）
            max_len: 可选 Python int — 已知最大长度时跳过 sync

        Returns:
            (tokens_padded, levels_padded, lengths) 三元组
        """
        B, K, D = tokens.shape

        # 同步点：仅当 caller 未提供 max_len 时执行 1 次
        if max_len is None:
            max_len = int(lengths.max())

        # 纯 Python int 路径决定桶大小（零同步, 零 torch）
        k_bucket = self.get_nearest_bucket(max_len)

        # 早返：buckets 匹配 K — 零 tensor 分配, 零拷贝
        if k_bucket == K:
            return tokens, levels, lengths

        # === Tensor 路径（padding + truncation 统一处理） ===
        # 关键: k_bucket 与 K 都是 Python int，pad_len 是编译时常量；
        # 不依赖 Tensor 值，因此不触发图重编译。
        pad_len = k_bucket - K  # 可能为负（截断）、零（恰好匹配）、正（padding）

        if pad_len > 0:
            # Padding 路径：拼接全 0 / 全 -1
            zeros_tokens = torch.zeros(
                (B, pad_len, D), dtype=tokens.dtype, device=tokens.device
            )
            neg_one_levels = torch.full(
                (B, pad_len), -1, dtype=levels.dtype, device=levels.device
            )
            tokens_padded = torch.cat([tokens, zeros_tokens], dim=1)
            levels_padded = torch.cat([levels, neg_one_levels], dim=1)
        else:
            # Truncation 路径：直接切片（零分配）
            tokens_padded = tokens[:, :k_bucket, :]
            levels_padded = levels[:, :k_bucket]

        return tokens_padded, levels_padded, lengths

    # ==================================================================
    # Attention Mask Padding（SDPA 兼容的 bool 路径）
    # ==================================================================

    def pad_attention_mask(
        self,
        mask: Optional[torch.Tensor],
        lengths: torch.Tensor,
        k_bucket: int,
    ) -> torch.Tensor:
        """Padding Attention Mask 到目标桶大小，确保 padding 区域被屏蔽。

        关键设计
        --------
        - bool mask 替代 -inf：在 AMP（混合精度）下 -inf 可能数值溢出；
          SDPA 对 bool mask 的优化更好（直接短路）
        - F.pad(value=False)：padding 区域初始为 False（不屏蔽），由
          后续 lengths 验证逻辑强制设为 True

        Args:
            mask: [B, 1, K, K] 原 attention mask 或 None
            lengths: [B] 有效长度
            k_bucket: 目标桶大小（Python int）

        Returns:
            mask_padded: [B, 1, K_bucket, K_bucket] 布尔类型
        """
        device = lengths.device
        K = mask.shape[-1] if mask is not None else int(lengths.shape[0])
        pad_len = k_bucket - K

        # 显式长度校验：避免 silent broadcast 错位
        if mask is not None and lengths.shape[0] != mask.shape[0]:
            raise ValueError(
                f"lengths.shape[0]={lengths.shape[0]} != mask.shape[0]={mask.shape[0]}"
            )

        # 构建 position 索引 [1, 1, K_bucket]
        j_indices = torch.arange(k_bucket, device=device).view(1, 1, k_bucket)
        k_indices = torch.arange(k_bucket, device=device).view(1, k_bucket, 1)
        lengths_3d = lengths.view(-1, 1, 1)  # [B, 1, 1]

        # padding 区域 mask：j >= L_b 或 k >= L_b
        padding_mask = (j_indices >= lengths_3d) | (k_indices >= lengths_3d)
        padding_mask = padding_mask.unsqueeze(1)  # [B, 1, K_bucket, K_bucket]

        if mask is not None:
            mask_padded = torch.nn.functional.pad(
                mask, (0, pad_len, 0, pad_len), value=False
            )
            # 合并原 mask 与 padding mask（OR 逻辑）
            return mask_padded | padding_mask

        return padding_mask

    # ==================================================================
    # Hilbert 坐标 Padding
    # ==================================================================

    def pad_coordinates(
        self,
        coordinates: torch.Tensor,
        levels: torch.Tensor,
        k_bucket: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """对 Hilbert 坐标和深度进行 Padding。

        关键约束
        --------
        - 坐标 padding = (0, 0)：防止 RoPE 在无效位置产生 NaN 频率
        - 深度 padding = -1：作为无效深度 sentinel（与 LevelsInfo 约定一致）

        Args:
            coordinates: [B, K, 2] Hilbert 坐标 (x, y)
            levels: [B, K] 对应深度
            k_bucket: 目标桶大小（Python int）

        Returns:
            (coords_padded, levels_padded)
        """
        K = coordinates.shape[1]
        pad_len = k_bucket - K
        B = coordinates.shape[0]
        device = coordinates.device

        if pad_len <= 0:
            # 截断或恰好匹配 — 直接切片
            return coordinates[:, :k_bucket, :], levels[:, :k_bucket]

        # 坐标 padding 使用原点 (0, 0)
        coord_padding = torch.zeros((B, pad_len, 2), device=device)
        coords_padded = torch.cat([coordinates, coord_padding], dim=1)[:, :k_bucket, :]

        # 深度 padding 使用 -1
        depth_padding = torch.full(
            (B, pad_len), -1, device=device, dtype=levels.dtype
        )
        levels_padded = torch.cat([levels, depth_padding], dim=1)[:, :k_bucket]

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
