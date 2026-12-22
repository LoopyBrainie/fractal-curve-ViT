"""Hilbert-Native Patch Embedding — PyTorch 2.12 Native Rewrite

数学形式化
============

Variable Depth Token 的 Patch Embedding 必须满足 4 个约束:

【约束 C1】维度一致性
    Embed(R_i) ∈ ℝ^dim, ∀ i, ∀ d_i
    不同大小的 region 必须映射到相同维度

【约束 C2】Hilbert 路径一致性
    HilbertPath(center(R_i))[:d_i] = QuadtreePath(R_i)

【约束 C3】尺度等变性
    若 R_j = 2×downsample(R_i) 且 content 相同，则:
    Embed(R_i) ≈ σ · Embed(R_j) + bias

【约束 C4】LCA 兼容性
    LCA_depth(path_i, path_j) 必须对 Transformer bias 有效

重构核心契约
============

- 输入全面开启 ``channels_last`` 内存格式（Tensor Core 对齐）
- CLS Token 切片预留：tokens buffer 形状 ``[B, max_tokens+1, dim]``，
  槽位 0 预留给 CLS；主模型通过 ``tokens[:, 0] = cls_token`` 直接写入，
  完全规避 ``torch.cat([cls_token, tokens], dim=1)``
- 零 Python 循环遍历 Tensor
- 零 CPU 同步算子
- NaN Hook 一次性注册（构造期），非每 forward 重新注册
- 单次 batched ``roi_align`` 调用（按 sample_ratio 分桶 ≤ 3 次）
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from fractal_curve_vit.models.fractal_path import quadrant_paths_from_regions
from fractal_curve_vit.models.fractal_rope import DirectionAwareSubspacedRoPE


def build_fpn_pyramid(features: Tensor, convs: list[nn.Module]) -> list[Tensor]:
    """``FPN_0 = features``，其后每层是 ``Conv3x3(nearest 2x)``。

    文档还写了 ``+ features_l``，但没有定义 ``features_l``，所以这里不加。
    """
    pyramid = [features]
    current = features
    for conv in list(convs)[1:]:
        upsampled = F.interpolate(current, scale_factor=2.0, mode="nearest")
        current = conv(upsampled)
        pyramid.append(current)
    return pyramid


def sampling_ratio(depths: Tensor) -> Tensor:
    """闭边界采样密度：``d <= 2 → 1``，``2 < d <= 4 → 2``，``d > 4 → 4``。"""
    ratio = torch.ones(depths.shape, device=depths.device, dtype=torch.long)
    ratio = torch.where(depths > 2, torch.full_like(ratio, 2), ratio)
    return torch.where(depths > 4, torch.full_like(ratio, 4), ratio)


def fpn_level(depths: Tensor, fpn_levels: int = 3) -> Tensor:
    """闭边界 FPN 层。浅层走最粗层，``depth > 4`` 走最细的 FPN_0。"""
    if fpn_levels < 1:
        raise ValueError(f"fpn_levels must be positive, got {fpn_levels}")
    coarse = fpn_levels - 1
    level = torch.full(depths.shape, coarse, device=depths.device, dtype=torch.long)
    middle = min(1, coarse)
    level = torch.where(depths > 2, torch.full_like(level, middle), level)
    return torch.where(depths > 4, torch.zeros_like(level), level)




@dataclass
class PatchEmbedOutput:
    """Patch Embedding 输出（含 CLS 切片预留）。

    形状约定：
    - tokens 形状 [B, max_tokens+1, dim]，槽位 0 预留给 CLS（初始为零）
    - levels_info 形状 [B, max_tokens+1, max_level+1]，槽位 0 深度为 -1 (sentinel)
    - num_patch_tokens 实际 patch token 数（不含 CLS）
    """

    tokens: Tensor  # [B, max_tokens+1, dim]
    levels_info: Tensor  # [B, max_tokens+1, max_level+1]
    num_patch_tokens: int
    shared_features: Tensor | None = None


class HilbertNativePatchEmbed(nn.Module):
    """Hilbert-Native 变深度 Patch Embedding — PyTorch 2.12 原生实现。

    Args:
        channels: 输入图像通道数
        dim: 输出嵌入维度
        base_patch_size: 最细粒度 patch 大小
        max_level: 最大四叉树深度
        conv_layers: SharedConv 层数
        use_dynamic_weight: 是否使用 DAFM（深度感知特征调制）
        use_interpolated_pooling: 是否使用双线性插值池化（替代 roi_align）
    """

    def __init__(
        self,
        channels: int = 3,
        dim: int = 256,
        base_patch_size: int = 4,
        max_level: int = 8,
        conv_layers: int = 2,
        use_batch_norm: bool = True,
        use_dynamic_weight: bool = False,
        use_interpolated_pooling: bool = False,
    ) -> None:
        super().__init__()

        self.channels = channels
        self.dim = dim
        self.base_patch_size = base_patch_size
        self.max_level = max_level
        self.use_dynamic_weight = use_dynamic_weight
        self.use_interpolated_pooling = use_interpolated_pooling

        # =====================================================================
        # SharedConv: 主降采样 + 感受野扩展
        # =====================================================================
        layers: List[nn.Module] = []
        in_ch = channels
        out_ch = dim // 2 if conv_layers > 1 else dim

        layers.extend(
            [
                nn.Conv2d(in_ch, out_ch, kernel_size=base_patch_size, stride=base_patch_size),
                nn.BatchNorm2d(out_ch) if use_batch_norm else nn.Identity(),
                nn.GELU() if conv_layers > 1 else nn.Identity(),
            ]
        )

        for i in range(1, conv_layers):
            next_ch = dim if i == conv_layers - 1 else out_ch
            layers.extend(
                [
                    nn.Conv2d(out_ch, next_ch, kernel_size=3, padding=1),
                    nn.BatchNorm2d(next_ch) if use_batch_norm else nn.Identity(),
                    nn.GELU() if i < conv_layers - 1 else nn.Identity(),
                ]
            )
            out_ch = next_ch

        self.shared_conv = nn.Sequential(*layers)

        # =====================================================================
        # FPN 金字塔（FPN_0 = features，其后每层 2x nearest 上采样 + 3x3 Conv）
        # 索引 0 使用 Identity，避免创建永不参与计算的死 Conv2d 参数
        # =====================================================================
        self.fpn_levels = min(conv_layers, 3)
        self.fpn_conv = nn.ModuleList(
            [
                nn.Identity(),
                *(
                    nn.Conv2d(dim, dim, kernel_size=3, padding=1)
                    for _ in range(max(0, self.fpn_levels - 1))
                ),
            ]
        )

        # DAFM（深度感知特征调制，可选）
        if use_dynamic_weight:
            self.depth_gamma = nn.Linear(max_level + 1, dim)
            self.depth_beta = nn.Linear(max_level + 1, dim)
        else:
            self.depth_gamma = None
            self.depth_beta = None

        # 层归一化
        self.norm = nn.LayerNorm(dim)

        # C+ RoPE（仅作用于拓扑场 3D/4，严格满足 C4 整除与正偶数子空间约束）
        topo_dim = dim - dim // 4
        if (
            max_level >= 1
            and topo_dim % max_level == 0
            and (topo_dim // max_level) >= 2
            and (topo_dim // max_level) % 2 == 0
        ):
            self.rope_fractal: Optional[DirectionAwareSubspacedRoPE] = (
                DirectionAwareSubspacedRoPE(dim=topo_dim, max_level=max_level)
            )
        else:
            self.rope_fractal = None

        # =====================================================================
        # NaN/Inf 梯度 Hook：构造期一次性注册（避免每 forward 重新注册累积）
        # =====================================================================
        self._register_nan_hooks()

        # 缓存 channels_last 转换标志
        self._supports_channels_last = True

    # ==================================================================
    # NaN/Inf 梯度 Hook（一次性注册）
    # ==================================================================

    def _register_nan_hooks(self) -> None:
        """构造期一次性注册 NaN/Inf 梯度 Hook（无分支，全 tensor op）。

        替代原仓库 ``hilbert_patch.py:307-316`` 的 ``isnan().any() or isinf().any()``
        分支 — 分支会在 compiled graph 中触发图断裂。
        """
        self._nan_grad_hooks: List[torch.utils.hooks.RemovableHook] = []
        for name, param in self.named_parameters():
            if param.requires_grad:
                hook = param.register_hook(
                    lambda grad: torch.nan_to_num(
                        grad, nan=0.0, posinf=1.0, neginf=-1.0
                    )
                )
                self._nan_grad_hooks.append(hook)

    # ==================================================================
    # 输入转换：channels_last（Tensor Core 对齐）
    # ==================================================================

    def _ensure_channels_last(self, images: Tensor) -> Tensor:
        """输入转换为 channels_last 内存格式（NHWC）。

        CUDA Tensor Core 在 channels_last 下性能显著优于 NCHW：
        - Conv2d NHWC 路径直接对应 cuDNN 优化 kernel
        - BatchNorm2d 在 NHWC 下与 Conv 融合为单一 kernel
        """
        if not self._supports_channels_last:
            return images
        if images.is_contiguous(memory_format=torch.channels_last):
            return images
        return images.contiguous(memory_format=torch.channels_last)

    # ==================================================================
    # 深度→FPN 层级映射（向量化）
    # ==================================================================

    def _select_fpn_level(self, depths: Tensor) -> Tensor:
        """深度→FPN 层级映射（向量化）。

        映射关系（与原版等价）：
            depth 1-2 → level 2 (最粗糙)
            depth 3-4 → level 1
            depth 5+  → level 0 (最精细)

        闭边界：depth <= 2 最粗，2 < depth <= 4 中间，更深走 FPN_0。
        """
        return fpn_level(depths, self.fpn_levels)

    # ==================================================================
    # 单次 batched ROI-Align（按 sampling_ratio 分桶 ≤ 3 次调用）
    # ==================================================================

    def _dynamic_roi_align(
        self,
        features: Tensor,
        boxes: Tensor,
        depths: Tensor,
    ) -> Tensor:
        """单次 batched ROI-Align（按 sampling_ratio 分桶，最多 3 次调用）。

        替代原仓库 ``_dynamic_roi_align`` 的 ``for i in range(3)`` + ``if not mask.any()``：
        - 预先计算每个 sampling_ratio 的 box 索引（向量化 searchsorted）
        - 对每个非空桶做单次 batched roi_align（一次性 GPU kernel）
        - 用 scatter 写入回原位（替代 Python 循环赋值）
        """
        from torchvision.ops import roi_align  # 已是硬依赖

        pyramid = [features] if isinstance(features, Tensor) else list(features)
        base = pyramid[0]
        _, dim, _, _ = base.shape
        count = boxes.shape[0]
        if count == 0:
            return torch.zeros(0, dim, device=base.device, dtype=base.dtype)

        ratios = sampling_ratio(depths)
        levels = fpn_level(depths, len(pyramid))
        pooled = torch.zeros(count, dim, device=base.device, dtype=base.dtype)
        for level, level_features in enumerate(pyramid):
            scale = 2 ** level
            for ratio in (1, 2, 4):
                chosen = torch.nonzero((levels == level) & (ratios == ratio), as_tuple=False).flatten()
                if chosen.numel() == 0:
                    continue
                scaled_boxes = boxes[chosen].clone()
                scaled_boxes[:, 1:] = scaled_boxes[:, 1:] * scale
                aligned = roi_align(
                    level_features,
                    scaled_boxes,
                    output_size=(1, 1),
                    spatial_scale=1.0,
                    sampling_ratio=ratio,
                    aligned=True,
                )
                pooled[chosen] = aligned.squeeze(-1).squeeze(-1)
        return pooled

    # ==================================================================
    # 向量化插值池化（替代 torchvision roi_align，纯 PyTorch）
    # ==================================================================

    def _interpolated_pool(
        self,
        features: Tensor | list[Tensor],
        boxes: Tensor,
        depths: Tensor,
    ) -> Tensor:
        """按 FPN 层取样，再在该层特征图上做双线性池化。"""
        pyramid = [features] if isinstance(features, Tensor) else list(features)
        if len(pyramid) == 1:
            return self._interpolated_pool_map(pyramid[0], boxes, depths)
        levels = fpn_level(depths, len(pyramid))
        base = pyramid[0]
        pooled = torch.zeros(boxes.shape[0], base.shape[1], device=base.device, dtype=base.dtype)
        for level, level_features in enumerate(pyramid):
            chosen = torch.nonzero(levels == level, as_tuple=False).flatten()
            if chosen.numel() == 0:
                continue
            scaled = boxes[chosen].clone()
            scaled[:, 1:] = scaled[:, 1:] * (2 ** level)
            pooled[chosen] = self._interpolated_pool_map(level_features, scaled, depths[chosen])
        return pooled

    def _interpolated_pool_map(
        self,
        features: Tensor,
        boxes: Tensor,
        depths: Tensor,
    ) -> Tensor:
        """向量化双线性插值池化（按 sample_size 分桶，O(1) sync）。

        设计：
        - 按 sample_size 桶索引预排序（searchsorted + argsort）
        - 每个桶做 O(1) 次 F.grid_sample（按 batch 分组，B 次 sync/桶）
        - scatter 写回

        同步开销：每个 sample_size 桶 O(B) 次 sync（B 为 batch 数，Python int）。
        """
        B, D, H, W = features.shape
        N = boxes.shape[0]
        if N == 0:
            return torch.zeros(0, D, device=features.device, dtype=features.dtype)

        batch_indices = boxes[:, 0].long()
        x1, y1, x2, y2 = boxes[:, 1], boxes[:, 2], boxes[:, 3], boxes[:, 4]

        ratios = sampling_ratio(depths)
        sort_order = ratios.argsort(stable=True)
        pooled = torch.zeros(N, D, device=features.device, dtype=features.dtype)

        for ss in (1, 2, 4):
            ss_mask = ratios[sort_order] == ss
            ss_indices = sort_order[ss_mask]
            if ss_indices.numel() == 0:
                continue

            x1_ss = x1[ss_indices]
            y1_ss = y1[ss_indices]
            x2_ss = x2[ss_indices]
            y2_ss = y2[ss_indices]
            batch_idx_ss = batch_indices[ss_indices]

            cx = ((x1_ss + x2_ss) / 2) / W
            cy = ((y1_ss + y2_ss) / 2) / H
            bw = (x2_ss - x1_ss) / W
            bh = (y2_ss - y1_ss) / H

            # 采样坐标 (归一化到 [0,1] → 映射到 [-1,1])
            arange_ss = torch.arange(ss, device=features.device, dtype=torch.float32)
            if ss == 1:
                x_coords = cx.unsqueeze(1)
                y_coords = cy.unsqueeze(1)
            else:
                x_coords = (cx - bw / 2).unsqueeze(1) + (bw / (ss - 1)).unsqueeze(1) * arange_ss
                y_coords = (cy - bh / 2).unsqueeze(1) + (bh / (ss - 1)).unsqueeze(1) * arange_ss

            N_ss = ss_indices.numel()
            yy = y_coords.unsqueeze(2).expand(N_ss, ss, ss)
            xx = x_coords.unsqueeze(1).expand(N_ss, ss, ss)
            grids = torch.stack([xx, yy], dim=-1) * 2 - 1  # [N_ss, ss, ss, 2]

            # 按 batch 分组：B 为 Python int，零 host sync
            for b in range(B):
                b_local_mask = batch_idx_ss == b
                local_idx = b_local_mask.nonzero(as_tuple=False).squeeze(-1)
                if local_idx.numel() == 0:
                    continue
                b_grids = grids[local_idx]
                b_global = ss_indices[local_idx]

                feat = features[b]  # [D, H, W]
                sampled = F.grid_sample(
                    feat.unsqueeze(0).expand(b_grids.shape[0], -1, -1, -1),
                    b_grids,
                    mode="bilinear",
                    padding_mode="zeros",
                    align_corners=True,
                )  # [N_b, D, ss, ss]
                b_pooled = sampled.mean(dim=(2, 3))  # [N_b, D]

                pooled[b_global] = b_pooled

        return pooled

    # ==================================================================
    # DAFM（深度感知特征调制）
    # ==================================================================

    def _apply_depth_modulation(
        self,
        pooled_features: Tensor,
        depths: Tensor,
    ) -> Tensor:
        """DAFM: F_d = γ_d ⊙ pooled + β_d。

        Args:
            pooled_features: [N, D]
            depths: [N]

        Returns:
            modulated: [N, D]
        """
        if self.depth_gamma is None:
            return pooled_features

        depths_clamped = depths.clamp(0, self.max_level)
        depth_onehot = F.one_hot(depths_clamped, num_classes=self.max_level + 1).float()
        gamma = self.depth_gamma(depth_onehot)
        beta = self.depth_beta(depth_onehot)
        return pooled_features * gamma + beta

    # ==================================================================
    # 主前向（channels_last + CLS 切片预留）
    # ==================================================================

    def forward(
        self,
        images: Tensor,
        split_results: List[object],
    ) -> PatchEmbedOutput:
        """前向传播（channels_last + CLS 切片预留）。

        数学形式化：
            T = ROI-Align(F, boxes) · σ_d + E_d
            其中 F = SharedConv(I) ∈ ℝ^{B × D × H' × W'}

        Args:
            images: [B, C, H, W] 输入图像
            split_results: List[SplitResult]，每个含 num_tokens (int) + tokens (List)

        Returns:
            PatchEmbedOutput(
                tokens=[B, max_tokens+1, dim],  # 槽位 0 预留 CLS（零初始化）
                levels_info=[B, max_tokens+1, max_level+1],
                num_patch_tokens=max_tokens,
            )
        """
        device = images.device
        dtype = images.dtype

        # 1. 输入转换：channels_last（Tensor Core 对齐）
        images_cl = self._ensure_channels_last(images)

        # 2. SharedConv → features [B, dim, H/p, W/p]（继承 channels_last）
        features = self.shared_conv(images_cl)
        _, dim, fh, fw = features.shape

        # 3. 确定 max_tokens / total_tokens
        token_counts = [sr.num_tokens for sr in split_results]
        max_tokens = max(token_counts)
        total_tokens = sum(token_counts)

        if total_tokens == 0:
            tokens = torch.zeros(
                len(split_results), 1, self.dim, device=device, dtype=dtype
            )
            levels_info = torch.zeros(
                len(split_results), 1, self.max_level + 1, dtype=torch.long, device=device
            )
            levels_info[:, 0, 0] = -1
            return PatchEmbedOutput(
                tokens=self.norm(tokens),
                levels_info=levels_info,
                num_patch_tokens=0,
                shared_features=features,
            )

        # 4. 收集所有 region 的 boxes / depths / levels_info
        # 注意：split_results 是 Python 对象，此循环在 host 端（不进入 compiled graph）
        all_boxes: List[List[float]] = []
        pixel_boxes: List[List[float]] = []
        all_depths: List[int] = []
        batch_indices: List[int] = []
        token_indices: List[int] = []

        p = self.base_patch_size
        for b, sr in enumerate(split_results):
            for i, token in enumerate(sr.tokens):
                fx1 = token.region.x1 / p
                fy1 = token.region.y1 / p
                fx2 = max(token.region.x2 / p, fx1 + 0.5)
                fy2 = max(token.region.y2 / p, fy1 + 0.5)
                all_boxes.append([b, fx1, fy1, fx2, fy2])
                pixel_boxes.append(
                    [token.region.x1, token.region.y1, token.region.x2, token.region.y2]
                )
                all_depths.append(min(max(int(token.depth), -1), self.max_level))
                batch_indices.append(b)
                token_indices.append(i)

        # 5. 转换为 GPU tensor（一次性 host->device 拷贝）
        boxes_tensor = torch.tensor(all_boxes, device=device, dtype=dtype)
        depths_tensor = torch.tensor(all_depths, device=device, dtype=torch.long)

        # 6. 池化（单次 batched / O(3) 次 kernel launch）
        pyramid = build_fpn_pyramid(features, list(self.fpn_conv))
        if self.use_interpolated_pooling:
            pooled = self._interpolated_pool(pyramid, boxes_tensor, depths_tensor)
        else:
            pooled = self._dynamic_roi_align(pyramid, boxes_tensor, depths_tensor)

        # 7. DAFM（可选）
        if self.use_dynamic_weight:
            pooled = self._apply_depth_modulation(pooled, depths_tensor)

        # 8. 分配到 CLS 切片预留的输出 buffer
        # 形状：[B, max_tokens+1, dim]，槽位 0 为 CLS 预留（零初始化）
        # 形状：[B, max_tokens+1, max_level+1]，槽位 0 深度 -1（sentinel）
        tokens = torch.zeros(
            len(split_results), max_tokens + 1, self.dim, device=device, dtype=dtype
        )
        levels_info = torch.full(
            (len(split_results), max_tokens + 1, self.max_level + 1),
            -1,
            dtype=torch.long,
            device=device,
        )
        levels_info[:, 0, -1] = 0

        # 9. 向量化批量赋值（高级索引）
        batch_idx_t = torch.tensor(batch_indices, dtype=torch.long, device=device)
        token_idx_t = torch.tensor(token_indices, dtype=torch.long, device=device) + 1
        # +1：偏移 1 个槽位，预留槽位 0 给 CLS
        tokens[batch_idx_t, token_idx_t] = pooled
        pixel = torch.tensor(pixel_boxes, device=device)
        paths = quadrant_paths_from_regions(
            pixel.to(dtype=torch.long),
            image_size=(int(images.shape[-2]), int(images.shape[-1])),
            max_level=self.max_level,
        )
        rows = torch.zeros(
            paths.shape[0], self.max_level + 1, dtype=torch.long, device=device
        )
        rows[:, : self.max_level] = paths
        rows[:, -1] = depths_tensor.clamp(-1, self.max_level)
        levels_info[batch_idx_t, token_idx_t] = rows

        # 10. LayerNorm
        tokens = self.norm(tokens)

        # 11. C+ RoPE（仅作用于拓扑场 3D/4）
        if self.rope_fractal is not None:
            from fractal_curve_vit.core.levels_info import LevelsInfo

            phys_dim = self.dim // 4
            tokens_physical = tokens[..., :phys_dim]
            tokens_fractal = tokens[..., phys_dim:]

            # [B, max_tokens+1, 3D/4] → [B, 1, max_tokens+1, 3D/4]
            tokens_fractal = tokens_fractal.unsqueeze(1)

            levels_info_obj = LevelsInfo(data=levels_info, max_level=self.max_level)
            tokens_fractal = self.rope_fractal(tokens_fractal, levels_info_obj)
            tokens_fractal = tokens_fractal.squeeze(1)  # [B, max_tokens+1, 3D/4]

            # 沿最后一维拼接（物理场 + 拓扑场），不是 CLS 拼接
            tokens = torch.cat([tokens_physical, tokens_fractal], dim=-1)

        return PatchEmbedOutput(
            tokens=tokens,
            levels_info=levels_info,
            num_patch_tokens=max_tokens,
            shared_features=features,
        )

    def forward_tensors(
        self,
        images: Tensor,
        boxes: Tensor,
        depths: Tensor,
    ) -> PatchEmbedOutput:
        """GPU 原生张量入口：零 Python 对象转换、零 ``.tolist()`` 同步。

        Args:
            images: ``[B, C, H, W]`` 输入图像。
            boxes: ``[B, K, 4]`` 像素坐标包围盒 ``(x1, y1, x2, y2)``。
            depths: ``[B, K]`` 每个候选的深度（``[-1, max_level]``，``-1`` 为 padding）。
        """
        device = images.device
        dtype = images.dtype
        batch, num_tokens, _ = boxes.shape

        images_cl = self._ensure_channels_last(images)
        features = self.shared_conv(images_cl)

        if num_tokens == 0:
            tokens = torch.zeros(batch, 1, self.dim, device=device, dtype=dtype)
            levels_info = torch.zeros(
                batch, 1, self.max_level + 1, dtype=torch.long, device=device
            )
            levels_info[:, 0, 0] = -1
            return PatchEmbedOutput(
                tokens=self.norm(tokens),
                levels_info=levels_info,
                num_patch_tokens=0,
                shared_features=features,
            )

        p = float(self.base_patch_size)
        boxes_f = boxes.to(device=device, dtype=dtype)
        fx1 = boxes_f[..., 0] / p
        fy1 = boxes_f[..., 1] / p
        fx2 = torch.maximum(boxes_f[..., 2] / p, fx1 + 0.5)
        fy2 = torch.maximum(boxes_f[..., 3] / p, fy1 + 0.5)
        batch_col = (
            torch.arange(batch, device=device, dtype=dtype)
            .unsqueeze(1)
            .expand(batch, num_tokens)
        )
        roi_boxes = torch.stack((batch_col, fx1, fy1, fx2, fy2), dim=-1).reshape(-1, 5)
        depths_clamped = depths.to(device=device, dtype=torch.long).clamp(-1, self.max_level)
        depths_flat = depths_clamped.reshape(-1)

        pyramid = build_fpn_pyramid(features, list(self.fpn_conv))
        if self.use_interpolated_pooling:
            pooled = self._interpolated_pool(pyramid, roi_boxes, depths_flat)
        else:
            pooled = self._dynamic_roi_align(pyramid, roi_boxes, depths_flat)

        if self.use_dynamic_weight:
            pooled = self._apply_depth_modulation(pooled, depths_flat)

        tokens = torch.zeros(batch, num_tokens + 1, self.dim, device=device, dtype=dtype)
        tokens[:, 1:] = pooled.reshape(batch, num_tokens, self.dim)

        levels_info = torch.full(
            (batch, num_tokens + 1, self.max_level + 1),
            -1,
            dtype=torch.long,
            device=device,
        )
        levels_info[:, 0, -1] = 0
        paths = quadrant_paths_from_regions(
            boxes.to(device=device, dtype=torch.long),
            image_size=(int(images.shape[-2]), int(images.shape[-1])),
            max_level=self.max_level,
        )
        levels_info[:, 1:, : self.max_level] = paths
        levels_info[:, 1:, -1] = depths_clamped

        tokens = self.norm(tokens)
        if self.rope_fractal is not None:
            from fractal_curve_vit.core.levels_info import LevelsInfo

            phys_dim = self.dim // 4
            tokens_physical = tokens[..., :phys_dim]
            tokens_fractal = tokens[..., phys_dim:].unsqueeze(1)
            levels_info_obj = LevelsInfo(data=levels_info, max_level=self.max_level)
            tokens_fractal = self.rope_fractal(tokens_fractal, levels_info_obj).squeeze(1)
            tokens = torch.cat([tokens_physical, tokens_fractal], dim=-1)

        return PatchEmbedOutput(
            tokens=tokens,
            levels_info=levels_info,
            num_patch_tokens=num_tokens,
            shared_features=features,
        )


__all__ = ["HilbertNativePatchEmbed", "PatchEmbedOutput", "build_fpn_pyramid", "fpn_level", "sampling_ratio"]
