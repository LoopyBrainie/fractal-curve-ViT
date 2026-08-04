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

重构核心契约（Goal 2.0 收尾 — 解决残留 tolist 同步）
------------------------------------------------------
- 升级为 nn.Module：桶索引通过 register_buffer 注册，自动 .to(device) 迁移
- 零 lru_cache 装饰参与热路径（详 MODULE_REFACTOR_DECISIONS.md）
- Tensor-only API：所有方法签名接受/返回 Tensor（除非 caller 显式提供 Python int）
- 零 Python for b in self.buckets.tolist() 循环 — 改用 torch.searchsorted
- 单点 .item()：仅 pad_to_bucket / pad_coordinates 末位内存分配前 1 次 sync
- 零 Attention 手动展开（attn mask 通过 SDPA 兼容的 [B, bucket] bool 路径）
- K > bucket 截断支持（target_len = current_len + pad_len 负切片）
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
        """将动态形状 padding 或截断到最近的桶，同时生成 attention mask。

        数学变换
        --------
            tokens ∈ R^{B × K × D} → tokens' ∈ R^{B × K_bucket × D}
            levels ∈ Z^{B × K}    → levels' ∈ Z^{B × K_bucket}
            lengths ∈ Z^B          → lengths（不变）
            mask   ∈ Bool^{B × K_bucket}  (True = attend, False = pad)

        参数模式
        --------
        - caller 提供 max_len (Tensor)：跳过 lengths.max() 计算，但仍做 K 兜底
        - caller 不提供：内部 max(lengths.max(), K)（纯 Tensor，零 sync）

        **Defensive K 兜底**：bucket 永远 >= K = tokens.shape[1]。
        即使 caller 误传 max_len < K，bucket 也会被 max(.) 提升到 K 以上的
        最近桶，避免静默截断有效 token（分布式训练中难以调试的 footgun）。

        **单点 .item() 策略**：bucket_int = int(bucket.item()) 是函数内唯一
        D2H sync。所有 F.pad / torch.arange / 切片索引都复用 bucket_int，
        不触发额外 sync。这是「分配期 sync」而非「控制流 sync」。

        **截断语义（仅 auto-clamp 触发）**：当 K > max_bucket (2048) 时，
        searchsorted clamp 到 max_bucket，pad_len 变负，沿 dim=1 截断到
        max_bucket 大小。利用 Python 负切片语义：target_len = current_len + pad_len
        （pad_len < 0），无需额外 .item()。

        Args:
            tokens: [B, K, D] 输入 tokens
            levels: [B, K] 对应深度（padding 时填 -1，截断时丢弃超出部分）
            lengths: [B] 有效长度（用于生成 mask 与默认 max_len 推导）
            max_len: 可选 scalar Tensor — 已知最大长度时跳过 lengths.max()

        Returns:
            (tokens_padded, levels_padded, lengths, attn_mask) 四元组
        """
        # 1. 确定目标 bucket（Tensor-only 路径）
        # 默认行为：当 caller 不传 max_len 时，使用 max(lengths.max(), K) 而非 lengths.max()
        # 这样保证 bucket >= K（tokens 实际长度），避免 lengths < K 时静默截断有效 token。
        # 当 caller 显式传 max_len，假定其已知 K <= max_len，使用其值。
        # 后处理 (torch.maximum with K) 仍然对 caller 显式输入做兜底。
        if max_len is None:
            # lengths 是 Tensor；tokens.shape[1] 是 Python int，需要 wrap
            k_default = torch.maximum(
                lengths.max(),
                torch.tensor(
                    tokens.shape[1], device=lengths.device, dtype=lengths.dtype
                ),
            )
            k = k_default
        else:
            # caller 显式提供 max_len，仍做 max(.) 兜底（防御性）
            k = torch.maximum(
                max_len,
                torch.tensor(
                    tokens.shape[1], device=max_len.device, dtype=max_len.dtype
                ),
            )
        bucket = self.get_nearest_bucket(k)  # scalar Tensor

        # 2. 唯一 D2H sync：bucket → Python int 用于所有后续内存分配
        bucket_int = int(bucket.item())
        current_len = tokens.shape[1]
        pad_len = bucket_int - current_len  # Python int (正/零/负)

        # 3. 三向分支：pad / truncate / no-op
        if pad_len > 0:
            # Padding：F.pad 在最后两维 (L, D) 上右侧补零
            tokens_p = torch.nn.functional.pad(tokens, (0, 0, 0, pad_len))
            levels_p = torch.nn.functional.pad(levels, (0, pad_len), value=-1)
        elif pad_len < 0:
            # 截断：target_len = current_len + pad_len 复用已计算的 pad_len
            target_len = current_len + pad_len  # == bucket_int
            tokens_p = tokens[:, :target_len]
            levels_p = levels[:, :target_len]
        else:
            tokens_p, levels_p = tokens, levels

        # 4. Attention mask: [B, bucket] bool
        #    positions < lengths[:, None]，避免显式 .item() 触发 arange sync
        positions = torch.arange(bucket_int, device=lengths.device, dtype=lengths.dtype)
        attn_mask = positions < lengths.unsqueeze(1)  # [B, bucket_int]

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
        """对 Hilbert 坐标和深度进行 Padding 或截断。

        关键约束
        --------
        - 坐标 padding = (0, 0)：防止 RoPE 在无效位置产生 NaN 频率
        - 深度 padding = -1：作为无效深度 sentinel（与 LevelsInfo 约定一致）
        - 截断语义与 pad_to_bucket 一致：target_len = current_len + pad_len

        **单点 .item() 策略**：bucket_int = int(k_bucket.item()) 是函数内
        唯一 D2H sync（与 pad_to_bucket 同模式）。后续所有内存分配复用
        bucket_int，零额外 sync。

        **未来扩展点**：与 pad_to_bucket 的 bucket 复用时，caller 可直接
        传入 `get_nearest_bucket` 返回的 Tensor，避免重复 .item()。

        Args:
            coordinates: [B, K, C] Hilbert 坐标（典型 C=2 for 2D）
            levels: [B, K] 对应深度
            k_bucket: scalar Tensor，目标桶大小（来自 get_nearest_bucket）

        Returns:
            (coords_padded, levels_padded) 二元组
        """
        # 唯一 D2H sync
        bucket_int = int(k_bucket.item())
        current_len = coordinates.shape[1]
        pad_len = bucket_int - current_len  # Python int (正/零/负)
        B = coordinates.shape[0]
        device = coordinates.device

        # 三向分支：pad / truncate / no-op
        if pad_len > 0:
            # 坐标 padding 使用原点 (0, 0)，维度 (B, pad_len, C)
            coord_padding = torch.zeros((B, pad_len, coordinates.shape[-1]), device=device)
            coords_padded = torch.cat([coordinates, coord_padding], dim=1)[:, :bucket_int, :]
            # 深度 padding 使用 -1
            depth_padding = torch.full(
                (B, pad_len), -1, device=device, dtype=levels.dtype
            )
            levels_padded = torch.cat([levels, depth_padding], dim=1)[:, :bucket_int]
        elif pad_len < 0:
            # 截断：复用已计算的 pad_len
            target_len = current_len + pad_len  # == bucket_int
            coords_padded = coordinates[:, :target_len, :]
            levels_padded = levels[:, :target_len]
        else:
            coords_padded, levels_padded = coordinates, levels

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
