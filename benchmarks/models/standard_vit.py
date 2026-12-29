"""Track B 独立标准基准模型：``StandardViTP16`` 与 ``ConvStemViTP16``。

严格隔离于 ``benchmarks/`` 目录，绝不被 ``src/fractal_curve_vit/`` 反向依赖。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from fractal_curve_vit.models.patch_embed import DWStem
from fractal_curve_vit.models.transformer_block import DropPath


class _StandardBlock(nn.Module):
    """标准 Pre-LN MHSA + GELU(bias=True) Transformer Block。"""

    def __init__(
        self,
        dim: int,
        heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        drop_path: float = 0.0,
    ) -> None:
        super().__init__()
        self.heads = heads
        self.dim_head = dim // heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)
        self.attn_drop = float(dropout)
        self.proj_drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden, bias=True),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim, bias=True),
            nn.Dropout(dropout),
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        bsz, seq_len, dim = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(bsz, seq_len, 3, self.heads, self.dim_head)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        attn = F.scaled_dot_product_attention(
            q, k, v, dropout_p=self.attn_drop if self.training else 0.0
        )
        attn = attn.transpose(1, 2).reshape(bsz, seq_len, dim)
        x = x + self.drop_path(self.proj_drop(self.proj(attn)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class StandardViTP16(nn.Module):
    """标准 ``ViT-P16``：单层 Linear Patchify + 1D 可学习 ``pos_embed`` + Pre-LN MHSA + GELU。"""

    def __init__(
        self,
        *,
        img_size: int = 224,
        patch_size: int = 16,
        in_channels: int = 3,
        num_classes: int = 100,
        dim: int = 192,
        depth: int = 12,
        heads: int = 3,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        drop_path_rate: float = 0.0,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.grid_size = img_size // patch_size
        num_patches = self.grid_size * self.grid_size
        self.patch_embed = nn.Conv2d(
            in_channels, dim, kernel_size=patch_size, stride=patch_size, bias=True
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        dpr = (
            [drop_path_rate * i / max(1, depth - 1) for i in range(depth)]
            if depth > 0
            else []
        )
        self.blocks = nn.ModuleList(
            [
                _StandardBlock(dim, heads, mlp_ratio=mlp_ratio, dropout=dropout, drop_path=dpr[i])
                for i in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)

    def no_weight_decay_params(self) -> list[nn.Parameter]:
        return [self.cls_token, self.pos_embed]

    def forward(self, images: Tensor, *, m_eff: Tensor | None = None) -> Tensor:
        del m_eff
        x = self.patch_embed(images).flatten(2).transpose(1, 2)
        bsz = x.shape[0]
        cls = self.cls_token.expand(bsz, -1, -1).to(dtype=x.dtype)
        x = torch.cat((cls, x), dim=1) + self.pos_embed.to(dtype=x.dtype)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        with torch.amp.autocast(device_type=images.device.type, enabled=False):
            return self.head(x[:, 0].to(dtype=torch.float32))


class ConvStemViTP16(nn.Module):
    """``ConvStem-ViT-P16``：复用 Stage 1 2 级 DW-Stem 输出池化/投影至 ``14×14``（隔离 Stem 贡献）。"""

    def __init__(
        self,
        *,
        img_size: int = 224,
        grid_size: int = 14,
        in_channels: int = 3,
        num_classes: int = 100,
        dim: int = 192,
        depth: int = 12,
        heads: int = 3,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        drop_path_rate: float = 0.0,
        use_divisive_rms: bool = False,
    ) -> None:
        super().__init__()
        del img_size
        self.grid_size = grid_size
        num_patches = grid_size * grid_size
        self.stem = DWStem(in_channels, dim, use_divisive_rms=use_divisive_rms)
        self.proj_grid = nn.Conv2d(dim, dim, kernel_size=1, bias=True)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        dpr = (
            [drop_path_rate * i / max(1, depth - 1) for i in range(depth)]
            if depth > 0
            else []
        )
        self.blocks = nn.ModuleList(
            [
                _StandardBlock(dim, heads, mlp_ratio=mlp_ratio, dropout=dropout, drop_path=dpr[i])
                for i in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)

    def no_weight_decay_params(self) -> list[nn.Parameter]:
        return [self.cls_token, self.pos_embed]

    def forward(self, images: Tensor, *, m_eff: Tensor | None = None) -> Tensor:
        del m_eff
        feat = self.stem(images)
        feat = F.adaptive_avg_pool2d(feat, (self.grid_size, self.grid_size))
        x = self.proj_grid(feat).flatten(2).transpose(1, 2)
        bsz = x.shape[0]
        cls = self.cls_token.expand(bsz, -1, -1).to(dtype=x.dtype)
        x = torch.cat((cls, x), dim=1) + self.pos_embed.to(dtype=x.dtype)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        with torch.amp.autocast(device_type=images.device.type, enabled=False):
            return self.head(x[:, 0].to(dtype=torch.float32))


__all__ = ["ConvStemViTP16", "StandardViTP16"]
