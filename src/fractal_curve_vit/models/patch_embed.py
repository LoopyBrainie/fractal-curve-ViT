"""Stage 1: 窄瓶颈二进重叠 DW-Stem、精确黎曼金字塔与 Post-RMSNorm 32 态 FractalFrameFiLM。

- ``DivisiveRMS2d``：可选局部均方根稳幅层（``τ = softplus(τ_raw) + EPS``，初值 ``DIVISIVE_RMS_TAU_INIT = 0.25``）。
- ``DWStem``：零 BN/GN、零跨分辨率统计漂移的窄瓶颈二进重叠 DW-Stem。
- ``FractalFrameFiLM``：Post-RMSNorm 32 态（4 深度 × 8 态 D4）恒等初始化 FiLM 调制。
- ``HilbertNativePatchEmbed``：输出 ``(x_all [B, N_cand, D], polar_stats [B, N_cand, 3], sigma_between [B, N_int])``。
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from fractal_curve_vit.core.constants import DIVISIVE_RMS_TAU_INIT, EPS
from fractal_curve_vit.core.contract import FractalViTConfig, FrameFiLMMode, StaticModelSpec
from fractal_curve_vit.models.quadtree_candidates import (
    QuadtreeCandidateGrid,
    extract_riemann_pyramid_and_anova,
)


def _inv_softplus(value: float) -> float:
    return math.log(math.expm1(max(value, EPS)))


class DivisiveRMS2d(nn.Module):
    """局部 3×3 均方根稳幅归一化：``x / sqrt(avg_pool2d(x², 3, 1, 1) + τ²)``。"""

    def __init__(self, init_tau: float = DIVISIVE_RMS_TAU_INIT) -> None:
        super().__init__()
        self.tau_raw = nn.Parameter(
            torch.tensor(_inv_softplus(init_tau), dtype=torch.float32)
        )

    def forward(self, x: Tensor) -> Tensor:
        tau = F.softplus(self.tau_raw).to(dtype=x.dtype) + EPS
        rms = torch.sqrt(F.avg_pool2d(x.square(), kernel_size=3, stride=1, padding=1) + tau * tau)
        return x / rms


class DWStem(nn.Module):
    """窄瓶颈二进重叠 DW-Stem（无 BN/GN，输出线性幅值 ``[B, D, H/4, W/4]``）。"""

    def __init__(
        self,
        in_channels: int,
        dim: int,
        *,
        use_divisive_rms: bool = False,
    ) -> None:
        super().__init__()
        mid_ch = max(16, dim // 4)
        self.conv1 = nn.Conv2d(in_channels, mid_ch, kernel_size=3, stride=2, padding=1, bias=True)
        self.act1 = nn.GELU()
        self.div_rms: nn.Module = DivisiveRMS2d() if use_divisive_rms else nn.Identity()
        self.dw_down = nn.Conv2d(
            mid_ch, mid_ch, kernel_size=3, stride=2, padding=1, groups=mid_ch, bias=True
        )
        self.pw_up = nn.Conv2d(mid_ch, dim, kernel_size=1, bias=True)
        self.res_dw = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, groups=dim, bias=True)

    def forward(self, images: Tensor) -> Tensor:
        x = self.div_rms(self.act1(self.conv1(images)))
        x = self.pw_up(self.dw_down(x))
        return x + self.res_dw(x)


class FractalFrameFiLM(nn.Module):
    """Post-RMSNorm 恒等初始化 FiLM 调制（``off | depth_only | fractal_frame``）。

    ``fractal_frame`` 使用 32 态（4 深度 × 8 态 D4）单个稠密 ``nn.Embedding(32, D)`` 张量，
    自动由 ``isinstance(mod, nn.Embedding)`` 归入 ``no_decay``；单根 2 幂下 15/32 行可达，
    其余 17/32 行保持零初始化以在多根 ``D4-PseudoHilbertCurve`` 迁移时退化为恒等映射。
    """

    def __init__(
        self,
        dim: int,
        mode: FrameFiLMMode = "fractal_frame",
        num_depths: int = 4,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.mode: FrameFiLMMode = mode
        if mode == "fractal_frame":
            num_entries = 8 * max(4, num_depths)
            self.film_delta_gamma: nn.Embedding | None = nn.Embedding(num_entries, dim)
            self.film_beta: nn.Embedding | None = nn.Embedding(num_entries, dim)
            nn.init.zeros_(self.film_delta_gamma.weight)
            nn.init.zeros_(self.film_beta.weight)
        elif mode == "depth_only":
            self.film_delta_gamma = nn.Embedding(max(4, num_depths), dim)
            self.film_beta = nn.Embedding(max(4, num_depths), dim)
            nn.init.zeros_(self.film_delta_gamma.weight)
            nn.init.zeros_(self.film_beta.weight)
        elif mode == "off":
            self.film_delta_gamma = None
            self.film_beta = None
        else:
            raise ValueError(f"Unsupported frame_film_mode: {mode!r}")

    def forward(self, x: Tensor, depths: Tensor, d4_post_states: Tensor) -> Tensor:
        """``x: [B, N, D]``, ``depths: [N]``, ``d4_post_states: [N]``。"""
        valid = (depths >= 1).to(dtype=x.dtype).view(1, -1, 1)
        if self.mode == "off" or self.film_delta_gamma is None or self.film_beta is None:
            return x * valid
        d_idx = (depths - 1).clamp(min=0)
        if self.mode == "fractal_frame":
            idx = (8 * d_idx + d4_post_states.clamp(0, 7)).clamp(
                0, self.film_delta_gamma.num_embeddings - 1
            )
        else:
            idx = d_idx.clamp(0, self.film_delta_gamma.num_embeddings - 1)
        dg = self.film_delta_gamma(idx).to(dtype=x.dtype).unsqueeze(0)
        beta = self.film_beta(idx).to(dtype=x.dtype).unsqueeze(0)
        return ((1.0 + dg) * x + beta) * valid


class _SharedPyramidResidualConv(nn.Module):
    """跨层共享零初始化残差 DW-Sep Conv3×3。"""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dw = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim, bias=True)
        self.pw = nn.Conv2d(dim, dim, kernel_size=1, bias=True)
        self.alpha_fpn = nn.Parameter(torch.zeros(1, dtype=torch.float32))

    def forward(self, feat: Tensor) -> Tensor:
        alpha = self.alpha_fpn.to(dtype=feat.dtype)
        return feat + alpha * self.pw(self.dw(feat))


class HilbertNativePatchEmbed(nn.Module):
    """Stage 1 端到端 Patchify / Stem + 精确黎曼金字塔 + 32 态 FractalFrameFiLM。"""

    def __init__(
        self,
        config: FractalViTConfig,
        static_spec: StaticModelSpec,
    ) -> None:
        super().__init__()
        self.channels = config.channels
        self.dim = config.dim
        self.base_patch_size = config.base_patch_size
        self.cand_min_level = static_spec.cand_min_level
        self.cand_max_capacity = static_spec.cand_max_capacity
        self.use_pyramid_conv = config.use_pyramid_conv
        self.splitter_type = config.splitter_type

        self.stem = DWStem(
            config.channels,
            config.dim,
            use_divisive_rms=config.use_divisive_rms,
        )
        self.pyramid_conv: _SharedPyramidResidualConv | None = (
            _SharedPyramidResidualConv(config.dim) if config.use_pyramid_conv else None
        )
        self.norm = nn.RMSNorm(config.dim)
        self.frame_film = FractalFrameFiLM(
            config.dim,
            mode=config.frame_film_mode,
            num_depths=static_spec.cand_max_capacity,
        )

    @staticmethod
    def _ensure_channels_last(images: Tensor) -> Tensor:
        if images.is_contiguous(memory_format=torch.channels_last):
            return images
        return images.contiguous(memory_format=torch.channels_last)

    def forward_with_internal_pre_film(
        self,
        images: Tensor,
        cand_grid: QuadtreeCandidateGrid,
        active_max_t: Tensor | int,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """返回 ``(x_all, polar_stats, sigma_between, normed_internal_detached)``。

        ``normed_internal_detached [B, N_int, D]`` 为 Pre-FiLM 且 ``.detach()`` 的内部节点特征，
        供 ``RegionScorer`` 在不耦合 FiLM 梯度的前提下仅对内部节点打分。
        """
        shared = self.stem(self._ensure_channels_last(images))
        pyr_min = cand_grid.min_level
        pyr_max = cand_grid.max_capacity
        pyramid_levels, node_feats, polar_stats, sigma_between = (
            extract_riemann_pyramid_and_anova(shared, pyr_min, pyr_max, active_max_t)
        )
        if self.pyramid_conv is not None:
            pyramid_levels = [self.pyramid_conv(lvl) for lvl in pyramid_levels]
            node_feats = torch.cat(
                [lvl.flatten(2).transpose(1, 2) for lvl in pyramid_levels], dim=1
            )
        normed = self.norm(node_feats)
        n_int = cand_grid.num_internal
        normed_internal_detached = normed[:, :n_int].detach()
        x_all = self.frame_film(normed, cand_grid.depths, cand_grid.d4_post_states)
        return x_all, polar_stats, sigma_between, normed_internal_detached

    def forward(
        self,
        images: Tensor,
        cand_grid: QuadtreeCandidateGrid,
        active_max_t: Tensor | int,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """返回 ``(x_all [B, N_cand, D], polar_stats [B, N_cand, 3], sigma_between [B, N_int])``。"""
        x_all, polar_stats, sigma_between, _ = self.forward_with_internal_pre_film(
            images, cand_grid, active_max_t
        )
        return x_all, polar_stats, sigma_between


__all__ = [
    "DWStem",
    "DivisiveRMS2d",
    "FractalFrameFiLM",
    "HilbertNativePatchEmbed",
]
