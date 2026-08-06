"""core.levels_info — 最小化 LevelsInfo(V3 PatchEmbed forward 依赖).

V3 PatchEmbed.forward 在末尾对 tokens_fractal 应用 RoPE,需要把
`levels_info` 张量 `[B, max_tokens+1, max_level+1]` 包装为 LevelsInfo
对象,RoPE 内部访问 `.paths` 与 `.depths`。

本模块为 V2 重构过渡期的最小化实现,后续 V2 完整版本(支持 path
序列化、四叉树遍历、深度 sentinel 等)将在后续 commit 替换此骨架。

字段映射
--------
    data shape: [B, max_tokens+1, max_level+1]
    paths  = data[:, :, :max_level]  clamp 到 [0, CLSSentinelMax]
    depths = data[:, :, max_level]

CLS 槽位处理
------------
V3 PatchEmbed.forward 设置 `levels_info[:, 0, 0] = -1` 作为 CLS sentinel;
geom_map_table 索引范围 [0, 3],直接读取 -1 会越界。此处对 paths 做
clamp(0, 3) — CLS 槽位会被映射到合法路径 0,配合 depth=0 时 depth_mask
全 0 → rotation identity → CLS 槽位 RoPE 不改变值,符合"CLS 物理场
保持不变"的设计意图。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class LevelsInfo:
    """简化版 LevelsInfo — V3 PatchEmbed forward 桥接所需。"""

    data: torch.Tensor  # [B, max_tokens+1, max_level+1]
    max_level: int

    @property
    def paths(self) -> torch.Tensor:
        """[B, max_tokens+1, max_level] 路径序列(经过 clamp 防止越界)。"""
        return self.data[..., : self.max_level].clamp(min=0, max=3)

    @property
    def depths(self) -> torch.Tensor:
        """[B, max_tokens+1] 有效深度(末维存储)。"""
        return self.data[..., self.max_level]


__all__ = ["LevelsInfo"]
