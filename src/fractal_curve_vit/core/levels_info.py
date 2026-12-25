"""core.levels_info — 最小化 LevelsInfo(V3 PatchEmbed forward 依赖).

命名规范（彻底敲定）
--------------------
- ``max_level``：静态路径长度 / 容量上限（默认对应 ``MAX_LEVEL_CAPACITY``）。
- ``depths``：per-token 分形深度，每个 token 实际所在深度（``[-1, level_capacity]``，-1 为 padding）。
- ``depth``：transformer 网络层数（block 数），与分形深度是不同概念，保留 depth 之名。
分形深度的规范属性是 ``max_level``；上限不以 depth 命名（depth 专指网络层数）。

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

def hilbert_index(
    paths: torch.Tensor,
    depths: torch.Tensor,
    normalize: bool = False,
) -> torch.Tensor:
    """深度 d 的 base-4 前缀整数，可选深度根归一化。

    文档把求和写成 ``k = 0..d``。那会多读一个不存在的象限，并使
    ``H / 4^d`` 越出 ``[0, 1)``。这里按值域把深度 d 解释为前 d 个象限::

        H = Σ_{k=0}^{d-1} q_k · 4^{d-1-k}
        H_norm = (H / 4^{min(d, 12)})^{1/min(d, 12)}

    深度 ``<= 0`` 是 padding，索引为 0。这不是 Butz 曲线距离。
    """
    encoded = paths.to(dtype=torch.long)
    depth = depths.to(dtype=torch.long)
    if encoded.shape[-1] == 0:
        raw = torch.zeros_like(depth)
    else:
        running = torch.zeros(encoded.shape[:-1], dtype=torch.long, device=encoded.device)
        prefixes = []
        for quadrant in encoded.unbind(dim=-1):
            running = (running << 2) + quadrant
            prefixes.append(running)
        prefix = torch.stack(prefixes, dim=-1)
        index = (depth - 1).clamp(min=0, max=encoded.shape[-1] - 1)
        raw = prefix.gather(dim=-1, index=index.unsqueeze(-1)).squeeze(-1)
        raw = torch.where(depth > 0, raw, torch.zeros_like(raw))
    if normalize:
        return normalize_hilbert_index(raw, depth)
    return raw


def normalize_hilbert_index(hilbert_dist: torch.Tensor, depth: torch.Tensor) -> torch.Tensor:
    """``(H / 4^d)^{1/d}``。指数深度钳到 ``[1, 12]``，``4^d = exp2(2d)`` 再钳到 ``1e9``。"""
    depth_safe = depth.to(dtype=torch.float32).clamp(min=1, max=12)
    four_pow = torch.exp2(depth_safe * 2.0).clamp(max=1e9)
    normalized = (hilbert_dist.to(dtype=torch.float32) / four_pow) ** (1.0 / depth_safe)
    return torch.where(depth.to(dtype=torch.float32) > 0, normalized, torch.zeros_like(normalized))




def recover_levels_data(data: torch.Tensor, max_level: int) -> torch.Tensor:
    """把 compile 展开的维度恢复成 ``[B, N, L+1]``。

    文档 §5.10 只定义了两种恢复：
    ``[B, N*(L+1)]`` 能整除时重排，``[B, 1, 1, L+1]`` 去掉两个单位维。
    """
    expected_cols = max_level + 1
    if data.ndim == 3:
        return data
    if data.ndim == 2:
        if data.shape[1] % expected_cols == 0:
            tokens = data.shape[1] // expected_cols
            return data.view(data.shape[0], tokens, expected_cols)
        raise ValueError(f"levels_info 实际 2 维 {tuple(data.shape)}，无法恢复。")
    if data.ndim == 4 and data.shape[1] == 1 and data.shape[2] == 1:
        return data.squeeze(2).squeeze(1).unsqueeze(1)
    raise ValueError(f"levels_info 实际 {data.ndim} 维 {tuple(data.shape)}，无法恢复。")


@dataclass
class LevelsInfo:
    """简化版 LevelsInfo — V3 PatchEmbed forward 桥接所需。"""

    data: torch.Tensor  # [B, max_tokens+1, max_level+1]
    max_level: int

    def __post_init__(self) -> None:
        self.data = recover_levels_data(self.data, self.max_level)

    @property
    def paths(self) -> torch.Tensor:
        """[B, max_tokens+1, max_level] 路径序列(经过 clamp 防止越界)。"""
        return self.data[..., : self.max_level].clamp(min=0, max=3)

    @property
    def depths(self) -> torch.Tensor:
        """[B, max_tokens+1] 有效深度(末维存储)。"""
        return self.data[..., self.max_level]



    def get_hilbert_indices(self, normalize: bool = False) -> torch.Tensor:
        """用桥接布局的 ``.paths`` / ``.depths`` 计算文档中的 Hilbert 索引。"""
        return hilbert_index(self.paths, self.depths, normalize=normalize)


__all__ = ["LevelsInfo", "hilbert_index", "normalize_hilbert_index", "recover_levels_data"]
