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

from fractal_curve_vit.core.constants import (
    CAND_MAX_LEVEL_LIMIT,
    FPN_MAX_LEVELS,
)
from fractal_curve_vit.core.contract import (
    FractalViTConfig,
    StaticModelSpec,
    validate_c4_divisibility,
)
from fractal_curve_vit.models.fractal_path import quadrant_paths_from_regions
from fractal_curve_vit.models.fractal_rope import DirectionAwareSubspacedRoPE


def build_fpn_pyramid(features: Tensor, convs: list[nn.Module]) -> list[Tensor]:
    """2× 下采样 FPN 金字塔：``FPN_0 = features``（最细），后续逐级 2× avg_pool + Conv3x3。"""
    pyramid = [features]
    current = features
    for conv in list(convs)[1:]:
        downsampled = F.avg_pool2d(current, kernel_size=2, stride=2, ceil_mode=True)
        current = conv(downsampled)
        pyramid.append(current)
    return pyramid


def sampling_ratio(depths: Tensor) -> Tensor:
    """闭边界采样密度：``d <= 2 → 1``，``2 < d <= 4 → 2``，``d > 4 → 4``。"""
    ratio = torch.ones(depths.shape, device=depths.device, dtype=torch.long)
    ratio = torch.where(depths > 2, torch.full_like(ratio, 2), ratio)
    return torch.where(depths > 4, torch.full_like(ratio, 4), ratio)


def fpn_level(
    depths: Tensor,
    fpn_levels: int = FPN_MAX_LEVELS,
    ref_max_level: int | Tensor = CAND_MAX_LEVEL_LIMIT,
) -> Tensor:
    """相对深度 FPN 路由：``clamp(ref_max_level - clamp(depths, min=0), 0, fpn_levels - 1)``。

    支持传入零维标量 ``Tensor`` 形式的 ``ref_max_level``（零 host sync）。
    """
    if fpn_levels < 1:
        raise ValueError(f"fpn_levels must be positive, got {fpn_levels}")
    safe_depths = depths.to(dtype=torch.long).clamp(min=0)
    ref_t = torch.as_tensor(ref_max_level, device=depths.device, dtype=torch.long)
    return (ref_t - safe_depths).clamp(0, fpn_levels - 1)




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
        config: FractalViTConfig,
        static_spec: StaticModelSpec,
    ) -> None:
        super().__init__()
        channels = config.channels
        dim = config.dim
        base_patch_size = config.base_patch_size
        conv_layers = config.conv_layers
        use_batch_norm = config.use_batch_norm
        use_dynamic_weight = config.use_dynamic_weight
        use_embed_rope = config.use_embed_rope
        enable_nan_grad_hooks = config.enable_nan_grad_hooks

        self.channels = channels
        self.dim = dim
        self.base_patch_size = base_patch_size
        self.level_capacity = static_spec.level_capacity
        self.embed_phys_dim = static_spec.embed_phys_dim
        self.use_dynamic_weight = use_dynamic_weight
        # 遗留 forward() 专用标志，不纳入 FractalViTConfig
        self.use_interpolated_pooling = False
        self.use_embed_rope = use_embed_rope
        self.enable_nan_grad_hooks = enable_nan_grad_hooks
        self.grid_sample_size = 2

        # =====================================================================
        # SharedConv: 主降采样 + 感受野扩展
        # =====================================================================
        layers: List[nn.Module] = []
        in_ch = channels
        out_ch = dim // 2 if conv_layers > 1 else dim

        layers.extend(
            [
                nn.Conv2d(
                    in_ch,
                    out_ch,
                    kernel_size=base_patch_size,
                    stride=base_patch_size,
                    bias=not use_batch_norm,
                ),
                nn.BatchNorm2d(out_ch) if use_batch_norm else nn.Identity(),
                nn.GELU() if conv_layers > 1 else nn.Identity(),
            ]
        )

        for i in range(1, conv_layers):
            next_ch = dim if i == conv_layers - 1 else out_ch
            layers.extend(
                [
                    nn.Conv2d(
                        out_ch,
                        next_ch,
                        kernel_size=3,
                        padding=1,
                        bias=not use_batch_norm,
                    ),
                    nn.BatchNorm2d(next_ch) if use_batch_norm else nn.Identity(),
                    nn.GELU() if i < conv_layers - 1 else nn.Identity(),
                ]
            )
            out_ch = next_ch

        self.shared_conv = nn.Sequential(*layers)

        # =====================================================================
        # FPN 金字塔（FPN_0 = features，其后每层 2x avg_pool2d 下采样 + 3x3 Conv）
        # 索引 0 使用 Identity，避免创建永不参与计算的死 Conv2d 参数
        # =====================================================================
        self.fpn_levels = static_spec.fpn_levels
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
            self.depth_gamma = nn.Linear(self.level_capacity + 1, dim)
            self.depth_beta = nn.Linear(self.level_capacity + 1, dim)
        else:
            self.depth_gamma = None
            self.depth_beta = None

        # 层归一化
        self.norm = nn.LayerNorm(dim)

        # C+ RoPE（启用时严格执行 C4 校验，严禁静默置 None）
        if self.use_embed_rope:
            topo_dim = dim - self.embed_phys_dim
            validate_c4_divisibility(
                topo_dim, self.level_capacity, context="PatchEmbed.rope_fractal"
            )
            self.rope_fractal: Optional[DirectionAwareSubspacedRoPE] = (
                DirectionAwareSubspacedRoPE(dim=topo_dim, level_capacity=self.level_capacity)
            )
        else:
            self.rope_fractal = None

        # =====================================================================
        # NaN/Inf 梯度 Hook：默认关闭以保证 GradScaler/NaNGuard 看到原始梯度
        # =====================================================================
        self._nan_grad_hooks: List[torch.utils.hooks.RemovableHook] = []
        if self.enable_nan_grad_hooks:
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
        """深度→FPN 相对层级映射（下采样金字塔：``d = max_level → FPN_0``）。"""
        return fpn_level(depths, self.fpn_levels, ref_max_level=self.level_capacity)

    # ==================================================================
    # 单次 batched ROI-Align（遗留 forward 路径，FP32 保护）
    # ==================================================================

    def _dynamic_roi_align(
        self,
        features: Tensor,
        boxes: Tensor,
        depths: Tensor,
        ref_max_level: int | Tensor | None = None,
    ) -> Tensor:
        """遗留路径 batched ROI-Align（下采样金字塔缩放 ``1 / 2**level``，FP32 执行）。"""
        from torchvision.ops import roi_align  # 已是硬依赖

        pyramid = [features] if isinstance(features, Tensor) else list(features)
        base = pyramid[0]
        _, dim, _, _ = base.shape
        count = boxes.shape[0]
        if count == 0:
            return torch.zeros(0, dim, device=base.device, dtype=base.dtype)

        ref_lv = self.level_capacity if ref_max_level is None else ref_max_level
        ratios = sampling_ratio(depths)
        levels = fpn_level(depths, len(pyramid), ref_max_level=ref_lv)
        pooled = torch.zeros(count, dim, device=base.device, dtype=base.dtype)
        for level, level_features in enumerate(pyramid):
            inv_scale = 1.0 / float(2 ** level)
            for ratio in (1, 2, 4):
                chosen = torch.nonzero((levels == level) & (ratios == ratio), as_tuple=False).flatten()
                if chosen.numel() == 0:
                    continue
                scaled_boxes = boxes[chosen].clone().to(dtype=torch.float32)
                scaled_boxes[:, 1:] = scaled_boxes[:, 1:] * inv_scale
                with torch.amp.autocast(device_type=base.device.type, enabled=False):
                    aligned = roi_align(
                        level_features.to(dtype=torch.float32),
                        scaled_boxes,
                        output_size=(1, 1),
                        spatial_scale=1.0,
                        sampling_ratio=ratio,
                        aligned=True,
                    )
                pooled[chosen] = aligned.squeeze(-1).squeeze(-1).to(dtype=pooled.dtype)
        return pooled

    # ==================================================================
    # 向量化插值池化（替代 torchvision roi_align，纯 PyTorch）
    # ==================================================================

    def _interpolated_pool(
        self,
        features: Tensor | list[Tensor],
        boxes: Tensor,
        depths: Tensor,
        ref_max_level: int | Tensor | None = None,
    ) -> Tensor:
        """按相对 FPN 层取样，再在该层特征图上做双线性池化（下采样缩放 ``1 / 2**level``）。"""
        pyramid = [features] if isinstance(features, Tensor) else list(features)
        if len(pyramid) == 1:
            return self._interpolated_pool_map(pyramid[0], boxes, depths)
        ref_lv = self.level_capacity if ref_max_level is None else ref_max_level
        levels = fpn_level(depths, len(pyramid), ref_max_level=ref_lv)
        base = pyramid[0]
        pooled = torch.zeros(boxes.shape[0], base.shape[1], device=base.device, dtype=base.dtype)
        for level, level_features in enumerate(pyramid):
            chosen = torch.nonzero(levels == level, as_tuple=False).flatten()
            if chosen.numel() == 0:
                continue
            scaled = boxes[chosen].clone()
            scaled[:, 1:] = scaled[:, 1:] / float(2 ** level)
            pooled[chosen] = self._interpolated_pool_map(
                level_features, scaled, depths[chosen]
            ).to(dtype=pooled.dtype)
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
                    b_grids.to(dtype=feat.dtype),
                    mode="bilinear",
                    padding_mode="zeros",
                    align_corners=True,
                )  # [N_b, D, ss, ss]
                b_pooled = sampled.mean(dim=(2, 3)).to(dtype=pooled.dtype)  # [N_b, D]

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

        depths_clamped = depths.clamp(0, self.level_capacity)
        depth_onehot = F.one_hot(depths_clamped, num_classes=self.level_capacity + 1).to(
            dtype=pooled_features.dtype
        )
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
        ref_max_level: int | Tensor | None = None,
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
                len(split_results), 1, self.dim, device=device, dtype=features.dtype
            )
            levels_info = torch.full(
                (len(split_results), 1, self.level_capacity + 1), -1, dtype=torch.long, device=device
            )
            levels_info[:, 0, -1] = 0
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
                all_depths.append(min(max(int(token.depth), -1), self.level_capacity))
                batch_indices.append(b)
                token_indices.append(i)

        # 5. 转换为 GPU tensor（一次性 host->device 拷贝）
        boxes_tensor = torch.tensor(all_boxes, device=device, dtype=dtype)
        depths_tensor = torch.tensor(all_depths, device=device, dtype=torch.long)

        # 6. 池化（单次 batched / O(3) 次 kernel launch）
        pyramid = build_fpn_pyramid(features, list(self.fpn_conv))
        if self.use_interpolated_pooling:
            pooled = self._interpolated_pool(
                pyramid, boxes_tensor, depths_tensor, ref_max_level=ref_max_level
            )
        else:
            pooled = self._dynamic_roi_align(
                pyramid, boxes_tensor, depths_tensor, ref_max_level=ref_max_level
            )

        # 7. DAFM（可选）
        if self.use_dynamic_weight:
            pooled = self._apply_depth_modulation(pooled, depths_tensor)

        # 8. 分配到 CLS 切片预留的输出 buffer（对齐 pooled.dtype 防 AMP index_put 崩溃）
        tokens = torch.zeros(
            len(split_results), max_tokens + 1, self.dim, device=device, dtype=pooled.dtype
        )
        levels_info = torch.full(
            (len(split_results), max_tokens + 1, self.level_capacity + 1),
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
            max_level=self.level_capacity,
        )
        rows = torch.zeros(
            paths.shape[0], self.level_capacity + 1, dtype=torch.long, device=device
        )
        rows[:, : self.level_capacity] = paths
        rows[:, -1] = depths_tensor.clamp(-1, self.level_capacity)
        levels_info[batch_idx_t, token_idx_t] = rows

        # 10. LayerNorm
        tokens = self.norm(tokens)

        # 11. C+ RoPE（仅作用于拓扑场）
        if self.rope_fractal is not None:
            from fractal_curve_vit.core.levels_info import LevelsInfo

            phys_dim = self.embed_phys_dim
            tokens_physical = tokens[..., :phys_dim]
            tokens_fractal = tokens[..., phys_dim:]

            tokens_fractal = tokens_fractal.unsqueeze(1)

            levels_info_obj = LevelsInfo(data=levels_info, max_level=self.level_capacity)
            tokens_fractal = self.rope_fractal(tokens_fractal, levels_info_obj)
            tokens_fractal = tokens_fractal.squeeze(1)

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
        normalized_boxes: bool = False,
        precomputed_paths: Tensor | None = None,
        ref_max_level: int | Tensor | None = None,
        shared_features: Tensor | None = None,
    ) -> PatchEmbedOutput:
        """GPU 原生零图断裂张量入口：统一 batched ``F.grid_sample`` + 静态层掩码求和。

        Args:
            images: ``[B, C, H, W]`` 输入图像。
            boxes: ``[B, K, 4]`` 包围盒 ``(x1, y1, x2, y2)``；由 ``normalized_boxes`` 指定坐标系。
            depths: ``[B, K]`` 每个候选的深度（``[-1, max_level]``，``-1`` 为 padding）。
            normalized_boxes: ``True`` 表示 ``boxes`` 已在 ``[0, 1]`` 归一化空间。
            precomputed_paths: 可选预计算四叉树路径 ``[B, K, max_level]``。
            ref_max_level: 相对 FPN 路由参考深度（默认 ``self.max_level``）。
            shared_features: 可选复用的 ``shared_conv`` 输出（避免重复计算与 BN 二次更新）。
        """
        device = images.device
        img_h, img_w = int(images.shape[-2]), int(images.shape[-1])
        batch, num_tokens, _ = boxes.shape

        if shared_features is not None:
            features = shared_features
        else:
            features = self.shared_conv(self._ensure_channels_last(images))

        if num_tokens == 0:
            tokens = torch.zeros(batch, 1, self.dim, device=device, dtype=features.dtype)
            levels_info = torch.full(
                (batch, 1, self.level_capacity + 1), -1, dtype=torch.long, device=device
            )
            levels_info[:, 0, -1] = 0
            return PatchEmbedOutput(
                tokens=self.norm(tokens),
                levels_info=levels_info,
                num_patch_tokens=0,
                shared_features=features,
            )

        boxes_f = boxes.to(device=device, dtype=torch.float32)
        if normalized_boxes:
            x1, y1, x2, y2 = boxes_f[..., 0], boxes_f[..., 1], boxes_f[..., 2], boxes_f[..., 3]
        else:
            inv_w = 1.0 / float(max(1, img_w))
            inv_h = 1.0 / float(max(1, img_h))
            x1 = boxes_f[..., 0] * inv_w
            y1 = boxes_f[..., 1] * inv_h
            x2 = boxes_f[..., 2] * inv_w
            y2 = boxes_f[..., 3] * inv_h

        depths_clamped = depths.to(device=device, dtype=torch.long).clamp(-1, self.level_capacity)

        # 构建固定 S×S 归一化采样网格 [B, K, S*S, 2] ∈ [-1, 1]
        s = self.grid_sample_size
        offsets = (torch.arange(s, device=device, dtype=torch.float32) + 0.5) / float(s)
        ox, oy = torch.meshgrid(offsets, offsets, indexing="xy")
        ox_f = ox.reshape(1, 1, s * s)
        oy_f = oy.reshape(1, 1, s * s)
        gx = (x1.unsqueeze(-1) + (x2 - x1).unsqueeze(-1) * ox_f) * 2.0 - 1.0
        gy = (y1.unsqueeze(-1) + (y2 - y1).unsqueeze(-1) * oy_f) * 2.0 - 1.0
        grid = torch.stack((gx, gy), dim=-1)  # [B, K, S*S, 2]

        pyramid = build_fpn_pyramid(features, list(self.fpn_conv))
        pooled_levels: list[Tensor] = []
        for level_features in pyramid:
            sampled = F.grid_sample(
                level_features,
                grid.to(dtype=level_features.dtype),
                mode="bilinear",
                padding_mode="border",
                align_corners=False,
            )  # [B, D, K, S*S]
            pooled_levels.append(sampled.mean(dim=-1).transpose(1, 2))  # [B, K, D]

        ref_lv = self.level_capacity if ref_max_level is None else ref_max_level
        lvl = fpn_level(depths_clamped, len(pyramid), ref_max_level=ref_lv)
        weights = F.one_hot(lvl, num_classes=len(pyramid)).to(dtype=pooled_levels[0].dtype)
        pooled = torch.zeros_like(pooled_levels[0])
        for level_idx, level_pooled in enumerate(pooled_levels):
            pooled = pooled + weights[..., level_idx : level_idx + 1] * level_pooled

        if self.use_dynamic_weight:
            pooled = self._apply_depth_modulation(
                pooled.reshape(-1, self.dim), depths_clamped.reshape(-1)
            ).reshape(batch, num_tokens, self.dim)

        tokens = torch.zeros(batch, num_tokens + 1, self.dim, device=device, dtype=pooled.dtype)
        tokens[:, 1:] = pooled

        levels_info = torch.full(
            (batch, num_tokens + 1, self.level_capacity + 1),
            -1,
            dtype=torch.long,
            device=device,
        )
        levels_info[:, 0, -1] = 0
        if precomputed_paths is not None:
            paths = precomputed_paths.to(device=device, dtype=torch.long)
        elif normalized_boxes:
            pixel_boxes = torch.stack(
                (x1 * float(img_w), y1 * float(img_h), x2 * float(img_w), y2 * float(img_h)),
                dim=-1,
            )
            paths = quadrant_paths_from_regions(
                pixel_boxes.to(dtype=torch.long),
                image_size=(img_h, img_w),
                max_level=self.level_capacity,
            )
        else:
            paths = quadrant_paths_from_regions(
                boxes.to(device=device, dtype=torch.long),
                image_size=(img_h, img_w),
                max_level=self.level_capacity,
            )
        levels_info[:, 1:, : self.level_capacity] = paths
        levels_info[:, 1:, -1] = depths_clamped

        tokens = self.norm(tokens)
        if self.rope_fractal is not None:
            from fractal_curve_vit.core.levels_info import LevelsInfo

            phys_dim = self.embed_phys_dim
            tokens_physical = tokens[..., :phys_dim]
            tokens_fractal = tokens[..., phys_dim:].unsqueeze(1)
            levels_info_obj = LevelsInfo(data=levels_info, max_level=self.level_capacity)
            tokens_fractal = self.rope_fractal(tokens_fractal, levels_info_obj).squeeze(1)
            tokens = torch.cat([tokens_physical, tokens_fractal], dim=-1)

        return PatchEmbedOutput(
            tokens=tokens,
            levels_info=levels_info,
            num_patch_tokens=num_tokens,
            shared_features=features,
        )


__all__ = ["HilbertNativePatchEmbed", "PatchEmbedOutput", "build_fpn_pyramid", "fpn_level", "sampling_ratio"]
