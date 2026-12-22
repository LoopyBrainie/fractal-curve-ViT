"""FractalCurveViT 分类头。

文档数据流的后半段::

    features = pool(transformer(tokens))
    logits = clamp(head(features), -LOGIT_CLAMP_BOUND, LOGIT_CLAMP_BOUND) * M  (R7-A AlphaModulator)

``cls`` 取槽位 0。``transformer_tokens`` 去掉槽位 0。``mean`` 只平均 ``depth >= 0`` 的 token。
深度直方图留在诊断边界，热路径不把它收成 Python float。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from fractal_curve_vit.core.constants import EMBEDDING_INIT_STD, LOGIT_CLAMP_BOUND, PROB_EPSILON
from fractal_curve_vit.core.levels_info import LevelsInfo, hilbert_index
from fractal_curve_vit.models.alpha_modulator import AlphaModulator
from fractal_curve_vit.models.fractal_path import hilbert_order_from_boxes, lca_attention_bias
from fractal_curve_vit.models.hilbert_splitter import HilbertOptimalSplitter
from fractal_curve_vit.models.manifold_attention import attention_mask_from_depths
from fractal_curve_vit.models.pattern_encoder import HilbertPatternEncoder
from fractal_curve_vit.models.swiglu import tensor_core_mlp_dim
from fractal_curve_vit.models.transformer_block import FractalTransformerBlock


@dataclass
class TrainingStats:
    """训练器读取的输出。``num_tokens`` 与 ``depth_used`` 保持为张量。"""

    logits: torch.Tensor
    num_tokens: torch.Tensor
    depth_used: torch.Tensor
    depth_distribution: dict
    features: torch.Tensor
    transformer_tokens: torch.Tensor
    shared_features: torch.Tensor | None = None
    auxiliary_outputs: dict | None = None


class LogitsClamp(nn.Module):
    """把分类 logit 限制在 ``[-bound, bound]``。默认 bound 是 10。"""

    def __init__(self, bound: float = LOGIT_CLAMP_BOUND) -> None:
        super().__init__()
        self.bound = bound

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits.clamp(min=-self.bound, max=self.bound)


def pool_tokens(
    tokens: torch.Tensor,
    depths: torch.Tensor,
    mode: str,
    split_probs: torch.Tensor | None = None,
) -> torch.Tensor:
    """把 ``[B, N, D]`` 收成 ``[B, D]``。

    weighted: ``z = Σ (w_i/Σw_j) x_i``，``w_i = split_prob_i · mask_i``，
    分母 clamp 到 PROB_EPSILON。缺 split_probs 显式拒绝，不静默回退。
    """
    if mode == "cls":
        return tokens[:, 0]
    if mode == "mean":
        valid = (depths >= 0).to(dtype=tokens.dtype).unsqueeze(-1)
        denom = valid.sum(dim=1).clamp(min=1)
        return (tokens * valid).sum(dim=1) / denom
    if mode == "weighted":
        if split_probs is None:
            raise ValueError("pool='weighted' requires split_probs")
        valid = (depths >= 0).to(dtype=tokens.dtype)
        w = split_probs.to(dtype=tokens.dtype) * valid
        w = w / w.sum(dim=1, keepdim=True).clamp(min=PROB_EPSILON)
        return (tokens * w.unsqueeze(-1)).sum(dim=1)
    raise ValueError(f"pool must be 'cls', 'mean' or 'weighted', got {mode!r}")


class FractalCurveViT(nn.Module):
    """若干残差块之后做池化、线性头、logit 钳制和 R7-A alpha 调制。"""

    def __init__(
        self,
        dim: int,
        heads: int,
        dim_head: int,
        num_classes: int,
        mlp_dim: int | None = None,
        depth: int = 12,
        pool: str = "cls",
        dropout: float = 0.0,
        max_level: int = 2,
        ffn_type: str = "swiglu",
        macro_ratio: float = 0.5,
        macro_base: float = 1000.0,
        patch_embed: nn.Module | None = None,
        use_pattern_plugin: bool = False,
        use_lca_bias: bool = False,
    ) -> None:
        super().__init__()
        if depth < 0:
            raise ValueError(f"depth must be non-negative, got {depth}")
        if pool not in {"cls", "mean", "weighted"}:
            raise ValueError(f"pool must be 'cls', 'mean' or 'weighted', got {pool!r}")
        if patch_embed is not None and getattr(patch_embed, "max_level", max_level) != max_level:
            raise ValueError(
                f"patch_embed.max_level ({patch_embed.max_level}) must match "
                f"model.max_level ({max_level})"
            )
        self.depth = depth
        self.pool = pool
        self.max_level = max_level
        self.patch_embed = patch_embed
        self.cls_token = nn.Parameter(torch.empty(1, 1, dim))
        nn.init.normal_(self.cls_token, std=EMBEDDING_INIT_STD)
        self.pattern_encoder = HilbertPatternEncoder(dim) if use_pattern_plugin else None
        self.use_lca_bias = use_lca_bias
        self.candidate_splitter = HilbertOptimalSplitter()
        resolved_mlp_dim = tensor_core_mlp_dim(dim) if mlp_dim is None else mlp_dim
        self.blocks = nn.ModuleList(
            [
                FractalTransformerBlock(
                    dim=dim,
                    heads=heads,
                    dim_head=dim_head,
                    mlp_dim=resolved_mlp_dim,
                    dropout=dropout,
                    max_level=max_level,
                    ffn_type=ffn_type,
                    macro_ratio=macro_ratio,
                    macro_base=macro_base,
                )
                for _ in range(depth)
            ]
        )
        self.head = nn.Linear(dim, num_classes)
        self.logit_clamp = LogitsClamp()
        self.alpha_modulator = AlphaModulator(logit_scale=1.0)
        self._nan_grad_hooks: list[torch.utils.hooks.RemovableHandle] = []
        self._register_nan_grad_hooks()

    def _register_nan_grad_hooks(self) -> None:
        """文档 §5.1.1：全部可训练参数的梯度无分支钳制为 nan=0, posinf=1, neginf=-1。

        先清理旧句柄避免叠加。``nan_to_num`` 幂等，与 patch_embed 自带的钩子
        重复作用也不改变结果。
        """
        for hook in self._nan_grad_hooks:
            hook.remove()
        self._nan_grad_hooks = []
        for param in self.parameters():
            if param.requires_grad:
                handle = param.register_hook(
                    lambda grad: torch.nan_to_num(grad, nan=0.0, posinf=1.0, neginf=-1.0)
                )
                self._nan_grad_hooks.append(handle)

    def forward(
        self,
        tokens: torch.Tensor,
        levels_info: object,
        attention_mask: torch.Tensor | None = None,
        split_probs: torch.Tensor | None = None,
    ) -> TrainingStats:
        hidden = tokens
        lca_bias = (
            lca_attention_bias(levels_info.paths, depths=levels_info.depths)
            if self.use_lca_bias
            else None
        )
        if self.pattern_encoder is not None:
            order = torch.argsort(
                hilbert_index(levels_info.paths, levels_info.depths),
                dim=-1,
                stable=True,
            )
            hidden = self.pattern_encoder(hidden, order)
        for block in self.blocks:
            hidden = block(hidden, levels_info, attention_mask, lca_bias)
        features = pool_tokens(hidden, levels_info.depths, self.pool, split_probs)
        depths = levels_info.depths
        valid = depths >= 0
        # R7-A：H 取 batch 内有效 token（depth >= 0）的平均深度，忽略 padding；
        # §2.2：logits 在 FP32 钳制并乘 M，供 CrossEntropy 数值稳定。
        valid_f = valid.to(dtype=torch.float32)
        safe_depth_f = depths.clamp(0, self.max_level).to(dtype=torch.float32)
        H = (safe_depth_f * valid_f).sum(dim=-1) / valid_f.sum(dim=-1).clamp(min=1.0)
        modulation = self.alpha_modulator(H, H_max=float(self.max_level)).to(dtype=torch.float32)
        raw_logits = self.head(features).to(dtype=torch.float32)
        logits = self.logit_clamp(raw_logits) * modulation.unsqueeze(-1)
        num_tokens = valid.sum(dim=-1)
        safe_depth = torch.where(valid, depths, torch.zeros_like(depths))
        depth_used = safe_depth.max(dim=-1).values
        return TrainingStats(
            logits=logits,
            num_tokens=num_tokens,
            depth_used=depth_used,
            depth_distribution={},
            features=features,
            transformer_tokens=hidden[:, 1:],
        )

    def _inject_cls(self, tokens: torch.Tensor) -> torch.Tensor:
        """把可学习 ``cls_token`` 写入预留的槽位 0，避免 ``torch.cat``。"""
        out = tokens.clone()
        out[:, 0:1] = self.cls_token.expand(out.shape[0], -1, -1).to(dtype=out.dtype)
        return out

    def forward_image(self, images: torch.Tensor, split_results: list[object]) -> TrainingStats:
        """PatchEmbed 之后注入 CLS token、按深度生成掩码，再走分类头。"""
        if self.patch_embed is None:
            raise RuntimeError("forward_image requires patch_embed")
        embedded = self.patch_embed(images, split_results)
        levels = LevelsInfo(embedded.levels_info, self.max_level)
        mask = attention_mask_from_depths(levels.depths)
        tokens = self._inject_cls(embedded.tokens)
        stats = self.forward(tokens, levels, mask)
        stats.shared_features = embedded.shared_features
        return stats

    def forward_scored(
        self,
        images: torch.Tensor,
        boxes: torch.Tensor,
        depths: torch.Tensor,
        scores: torch.Tensor,
        hard: bool = True,
        hilbert_order: torch.Tensor | None = None,
    ) -> TrainingStats:
        """GPU 原生 H1SS 候选选择 + STE 梯度桥接，零 ``.tolist()`` 同步。"""
        if self.patch_embed is None:
            raise RuntimeError("forward_scored requires patch_embed")
        if boxes.ndim == 2:
            boxes = boxes.unsqueeze(0).expand(images.shape[0], -1, -1)
        if depths.ndim == 1:
            depths = depths.unsqueeze(0).expand(images.shape[0], -1)
        if scores.ndim == 1:
            scores = scores.unsqueeze(0).expand(images.shape[0], -1)
        if hilbert_order is None:
            hilbert_order = hilbert_order_from_boxes(
                boxes,
                image_size=(int(images.shape[-2]), int(images.shape[-1])),
                max_level=self.patch_embed.max_level,
            )
        elif hilbert_order.ndim == 1:
            hilbert_order = hilbert_order.unsqueeze(0).expand(images.shape[0], -1)

        mask_ste, selected = self.candidate_splitter.select_topk_ste(
            scores,
            hard=hard,
            hilbert_order=hilbert_order,
        )
        sel_boxes = boxes.gather(1, selected.unsqueeze(-1).expand(-1, -1, 4))
        sel_depths = depths.gather(1, selected)
        sel_ste = mask_ste.gather(1, selected)

        embedded = self.patch_embed.forward_tensors(images, sel_boxes, sel_depths)
        tokens = self._inject_cls(embedded.tokens)
        # 前向 sel_ste 恒为 1.0（数值不变），反向将梯度经 STE 传回 candidate_splitter
        tokens = torch.cat(
            [tokens[:, 0:1], tokens[:, 1:] * sel_ste.unsqueeze(-1).to(dtype=tokens.dtype)],
            dim=1,
        )
        levels = LevelsInfo(embedded.levels_info, self.max_level)
        mask = attention_mask_from_depths(levels.depths)
        split_probs = None
        if self.pool == "weighted":
            cls_prob = sel_ste.new_ones(sel_ste.shape[0], 1)
            split_probs = torch.cat([cls_prob, sel_ste], dim=1)
        stats = self.forward(tokens, levels, mask, split_probs=split_probs)
        stats.shared_features = embedded.shared_features
        return stats


__all__ = ["FractalCurveViT", "LogitsClamp", "TrainingStats", "pool_tokens"]
