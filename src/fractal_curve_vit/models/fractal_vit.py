"""FractalCurveViT 主模型与分类头。

数据流::

    [可选] shared_features = SharedConv(images)
    [可选] QuadtreeCandidateGrid + RegionScorer + Splitter (h1ss | entmax | uniform)
    [可选] PatchEmbed.forward_tensors(images, norm_boxes, depths, shared_features=...)
    tokens = inject_cls(embedded.tokens)
    [可选] pattern_encoder (仅作用于掩码后的 patch tokens [:, 1:], padding 排尾)
    hidden = blocks(tokens, levels_info, mask, lca_bias, value_ste_gate)
    hidden = final_norm(hidden)
    features = pool(hidden)   # cls: [:, 0] | mean/weighted: 仅 [:, 1:]
    logits = clamp(head(features), -10, 10) * M  (M 仅对有效 patch 均深 H 计算)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch
from torch import nn

from fractal_curve_vit.core.constants import (
    EMBEDDING_INIT_STD,
    HMFT_K_HARD_GLOBAL_POOL,
    LOGIT_CLAMP_BOUND,
    PROB_EPSILON,
)
from fractal_curve_vit.core.levels_info import LevelsInfo, hilbert_index
from fractal_curve_vit.models.alpha_modulator import AlphaModulator
from fractal_curve_vit.models.fractal_path import hilbert_order_from_boxes, lca_attention_bias
from fractal_curve_vit.models.hilbert_entmax import HilbertOrderedEntmaxSplitter
from fractal_curve_vit.models.hilbert_splitter import HilbertOptimalSplitter
from fractal_curve_vit.models.manifold_attention import RopeMode, attention_mask_from_depths
from fractal_curve_vit.models.pattern_encoder import HilbertPatternEncoder
from fractal_curve_vit.models.quadtree_candidates import (
    QuadtreeCandidateGrid,
    RegionScorer,
    UniformGridGenerator,
    extract_candidate_features,
)
from fractal_curve_vit.models.swiglu import tensor_core_mlp_dim
from fractal_curve_vit.models.transformer_block import FractalTransformerBlock

SplitterType = Literal["h1ss", "entmax", "uniform"]
PoolMode = Literal["cls", "mean", "weighted"]


@dataclass(frozen=True)
class FractalViTConfig:
    """集中管理 ``FractalCurveViT`` 全部结构与消融开关。"""

    dim: int
    heads: int
    dim_head: int
    num_classes: int
    mlp_dim: int | None = None
    depth: int = 12
    pool: PoolMode = "cls"
    dropout: float = 0.0
    drop_path_rate: float = 0.0
    max_level: int = 2
    cand_min_level: int = 1
    cand_max_level: int | None = None
    uniform_grid_level: int | None = None
    ffn_type: str = "swiglu"
    macro_ratio: float = 0.5
    macro_base: float = 1000.0
    rope_mode: RopeMode = "dual"
    phys_ratio: float = 0.25
    splitter_type: SplitterType = "h1ss"
    num_tokens_k: int | None = None
    use_pattern_plugin: bool = False
    use_lca_bias: bool = False
    use_residual_gate: bool = True
    use_alpha_modulator: bool = True
    use_logit_clamp: bool = True
    use_final_norm: bool = True
    use_value_ste_gate: bool = True
    enable_nan_grad_hooks: bool = False
    enable_grad_firewall: bool = False

    def __post_init__(self) -> None:
        if self.depth < 0:
            raise ValueError(f"depth must be non-negative, got {self.depth}")
        if self.pool not in {"cls", "mean", "weighted"}:
            raise ValueError(f"pool must be 'cls', 'mean' or 'weighted', got {self.pool!r}")
        if self.splitter_type not in {"h1ss", "entmax", "uniform"}:
            raise ValueError(
                f"splitter_type must be 'h1ss', 'entmax' or 'uniform', got {self.splitter_type!r}"
            )
        if self.rope_mode not in {"dual", "axial_2d", "fractal", "none"}:
            raise ValueError(
                f"rope_mode must be 'dual', 'axial_2d', 'fractal' or 'none', got {self.rope_mode!r}"
            )
        if not (0.0 <= self.phys_ratio <= 1.0):
            raise ValueError(f"phys_ratio must be in [0, 1], got {self.phys_ratio}")
        if self.num_tokens_k is not None and self.num_tokens_k < 1:
            raise ValueError(f"num_tokens_k must be positive, got {self.num_tokens_k}")
        if not (0.0 <= self.drop_path_rate < 1.0):
            raise ValueError(f"drop_path_rate must be in [0, 1), got {self.drop_path_rate}")
        resolved_cand_max = (
            min(self.max_level, 4) if self.cand_max_level is None else self.cand_max_level
        )
        if self.max_level >= 1 and not (0 <= self.cand_min_level <= resolved_cand_max <= self.max_level):
            raise ValueError(
                f"Invalid candidate range [{self.cand_min_level}, {resolved_cand_max}] "
                f"for max_level={self.max_level}"
            )


def vit_baseline_config(
    dim: int,
    heads: int,
    dim_head: int,
    num_classes: int,
    *,
    depth: int = 12,
    max_level: int = 6,
    uniform_grid_level: int | None = None,
    rope_mode: RopeMode = "none",
    ffn_type: str = "gelu",
    drop_path_rate: float = 0.0,
    dropout: float = 0.0,
) -> FractalViTConfig:
    """标准 2 幂均匀网格 ViT 基线预设（关闭全部创新开关）。"""
    grid_lv = min(max_level, 4) if uniform_grid_level is None else uniform_grid_level
    return FractalViTConfig(
        dim=dim,
        heads=heads,
        dim_head=dim_head,
        num_classes=num_classes,
        depth=depth,
        pool="cls",
        dropout=dropout,
        drop_path_rate=drop_path_rate,
        max_level=max_level,
        uniform_grid_level=grid_lv,
        ffn_type=ffn_type,
        rope_mode=rope_mode,
        phys_ratio=0.25,
        splitter_type="uniform",
        num_tokens_k=1 << (2 * grid_lv),
        use_pattern_plugin=False,
        use_lca_bias=False,
        use_residual_gate=False,
        use_alpha_modulator=False,
        use_logit_clamp=False,
        use_final_norm=True,
        use_value_ste_gate=False,
        enable_nan_grad_hooks=False,
    )


def fractal_vit_config(
    dim: int,
    heads: int,
    dim_head: int,
    num_classes: int,
    *,
    depth: int = 12,
    max_level: int = 6,
    cand_min_level: int = 1,
    cand_max_level: int | None = None,
    num_tokens_k: int | None = None,
    splitter_type: SplitterType = "h1ss",
    rope_mode: RopeMode = "dual",
    phys_ratio: float = 0.25,
    pool: PoolMode = "cls",
    ffn_type: str = "swiglu",
    drop_path_rate: float = 0.0,
    dropout: float = 0.0,
    use_pattern_plugin: bool = False,
    use_lca_bias: bool = False,
) -> FractalViTConfig:
    """完整 ``FractalCurveViT`` 实验预设。"""
    return FractalViTConfig(
        dim=dim,
        heads=heads,
        dim_head=dim_head,
        num_classes=num_classes,
        depth=depth,
        pool=pool,
        dropout=dropout,
        drop_path_rate=drop_path_rate,
        max_level=max_level,
        cand_min_level=cand_min_level,
        cand_max_level=cand_max_level,
        ffn_type=ffn_type,
        rope_mode=rope_mode,
        phys_ratio=phys_ratio,
        splitter_type=splitter_type,
        num_tokens_k=num_tokens_k,
        use_pattern_plugin=use_pattern_plugin,
        use_lca_bias=use_lca_bias,
        use_residual_gate=True,
        use_alpha_modulator=True,
        use_logit_clamp=True,
        use_final_norm=True,
        use_value_ste_gate=True,
        enable_nan_grad_hooks=False,
    )


@dataclass
class TrainingStats:
    """训练器读取的输出。``num_tokens``（有效 patch 数，不含 CLS）与 ``depth_used`` 保持为张量。"""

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
    """把 ``[B, 1+K, D]`` 收成 ``[B, D]``。

    - ``cls``: 取槽位 0。
    - ``mean`` / ``weighted``: 严格排除槽位 0（CLS），仅对 ``depths[:, 1:] >= 0`` 的有效 patch 聚合；
      若仅含 CLS 槽位（``S <= 1``），安全回退至 ``tokens[:, 0]``。
    - ``weighted`` 兼容传入 ``[B, K]`` 或 ``[B, 1+K]`` 的 ``split_probs``。
    """
    if mode == "cls":
        return tokens[:, 0]
    if mode == "mean":
        if tokens.shape[1] <= 1:
            return tokens[:, 0]
        patch_tokens = tokens[:, 1:]
        valid = (depths[:, 1:] >= 0).to(dtype=tokens.dtype).unsqueeze(-1)
        denom = valid.sum(dim=1).clamp(min=1)
        return (patch_tokens * valid).sum(dim=1) / denom
    if mode == "weighted":
        if split_probs is None:
            raise ValueError("pool='weighted' requires split_probs")
        if tokens.shape[1] <= 1:
            return tokens[:, 0]
        patch_tokens = tokens[:, 1:]
        patch_depths = depths[:, 1:]
        if split_probs.shape[1] == tokens.shape[1]:
            patch_probs = split_probs[:, 1:]
        elif split_probs.shape[1] == patch_tokens.shape[1]:
            patch_probs = split_probs
        else:
            raise ValueError(
                f"split_probs length {split_probs.shape[1]} must match tokens {tokens.shape[1]} "
                f"or patch tokens {patch_tokens.shape[1]}"
            )
        valid = (patch_depths >= 0).to(dtype=tokens.dtype)
        w = patch_probs.to(dtype=tokens.dtype) * valid
        w = w / w.sum(dim=1, keepdim=True).clamp(min=PROB_EPSILON)
        return (patch_tokens * w.unsqueeze(-1)).sum(dim=1)
    raise ValueError(f"pool must be 'cls', 'mean' or 'weighted', got {mode!r}")


class FractalCurveViT(nn.Module):
    """分形曲线 Vision Transformer（支持端到端自适应分割与完整消融矩阵）。"""

    def __init__(
        self,
        dim: int | None = None,
        heads: int | None = None,
        dim_head: int | None = None,
        num_classes: int | None = None,
        mlp_dim: int | None = None,
        depth: int = 12,
        pool: PoolMode = "cls",
        dropout: float = 0.0,
        max_level: int = 2,
        ffn_type: str = "swiglu",
        macro_ratio: float = 0.5,
        macro_base: float = 1000.0,
        patch_embed: nn.Module | None = None,
        use_pattern_plugin: bool = False,
        use_lca_bias: bool = False,
        *,
        config: FractalViTConfig | None = None,
        drop_path_rate: float = 0.0,
        cand_min_level: int = 1,
        cand_max_level: int | None = None,
        uniform_grid_level: int | None = None,
        rope_mode: RopeMode = "dual",
        phys_ratio: float = 0.25,
        splitter_type: SplitterType = "h1ss",
        num_tokens_k: int | None = None,
        use_residual_gate: bool = True,
        use_alpha_modulator: bool = True,
        use_logit_clamp: bool = True,
        use_final_norm: bool = True,
        use_value_ste_gate: bool = True,
        enable_nan_grad_hooks: bool = False,
        enable_grad_firewall: bool = False,
    ) -> None:
        super().__init__()
        if config is None:
            if dim is None or heads is None or dim_head is None or num_classes is None:
                raise ValueError("Must provide either config or (dim, heads, dim_head, num_classes)")
            config = FractalViTConfig(
                dim=dim,
                heads=heads,
                dim_head=dim_head,
                num_classes=num_classes,
                mlp_dim=mlp_dim,
                depth=depth,
                pool=pool,
                dropout=dropout,
                drop_path_rate=drop_path_rate,
                max_level=max_level,
                cand_min_level=cand_min_level,
                cand_max_level=cand_max_level,
                uniform_grid_level=uniform_grid_level,
                ffn_type=ffn_type,
                macro_ratio=macro_ratio,
                macro_base=macro_base,
                rope_mode=rope_mode,
                phys_ratio=phys_ratio,
                splitter_type=splitter_type,
                num_tokens_k=num_tokens_k,
                use_pattern_plugin=use_pattern_plugin,
                use_lca_bias=use_lca_bias,
                use_residual_gate=use_residual_gate,
                use_alpha_modulator=use_alpha_modulator,
                use_logit_clamp=use_logit_clamp,
                use_final_norm=use_final_norm,
                use_value_ste_gate=use_value_ste_gate,
                enable_nan_grad_hooks=enable_nan_grad_hooks,
                enable_grad_firewall=enable_grad_firewall,
            )

        if patch_embed is not None and getattr(patch_embed, "max_level", config.max_level) != config.max_level:
            raise ValueError(
                f"patch_embed.max_level ({patch_embed.max_level}) must match "
                f"model.max_level ({config.max_level})"
            )

        self.config = config
        self.dim = config.dim
        self.depth = config.depth
        self.pool = config.pool
        self.max_level = config.max_level
        self.cand_min_level = config.cand_min_level
        self.cand_max_level = (
            min(config.max_level, 4) if config.cand_max_level is None else config.cand_max_level
        )
        self.splitter_type: SplitterType = config.splitter_type
        self.num_tokens_k = config.num_tokens_k
        self.use_value_ste_gate = config.use_value_ste_gate
        self.enable_nan_grad_hooks = config.enable_nan_grad_hooks
        self.patch_embed = patch_embed

        self.cls_token = nn.Parameter(torch.empty(1, 1, config.dim))
        nn.init.normal_(self.cls_token, std=EMBEDDING_INIT_STD)
        self.pattern_encoder = (
            HilbertPatternEncoder(config.dim) if config.use_pattern_plugin else None
        )
        self.use_lca_bias = config.use_lca_bias

        # 按 patch_embed 与 splitter_type 条件创建候选网格、打分器与分割器（无死参数）
        self.candidate_grid: QuadtreeCandidateGrid | None = None
        self.region_scorer: RegionScorer | None = None
        self.uniform_grid: UniformGridGenerator | None = None
        self.candidate_splitter: HilbertOptimalSplitter | HilbertOrderedEntmaxSplitter | None = None

        if patch_embed is not None:
            if config.splitter_type == "uniform":
                grid_lv = (
                    min(config.max_level, 4)
                    if config.uniform_grid_level is None
                    else config.uniform_grid_level
                )
                self.uniform_grid = UniformGridGenerator(
                    grid_level=grid_lv, max_level=config.max_level
                )
            elif config.splitter_type == "h1ss":
                self.candidate_grid = QuadtreeCandidateGrid(
                    cand_min_level=self.cand_min_level,
                    cand_max_level=self.cand_max_level,
                    max_level=config.max_level,
                )
                self.region_scorer = RegionScorer(
                    dim=config.dim,
                    cand_min_level=self.cand_min_level,
                    cand_max_level=self.cand_max_level,
                )
                self.candidate_splitter = HilbertOptimalSplitter(k=config.num_tokens_k)
            else:  # entmax
                self.candidate_grid = QuadtreeCandidateGrid(
                    cand_min_level=self.cand_min_level,
                    cand_max_level=self.cand_max_level,
                    max_level=config.max_level,
                )
                self.candidate_splitter = HilbertOrderedEntmaxSplitter(
                    dim=config.dim, enable_grad_firewall=config.enable_grad_firewall
                )
        elif config.splitter_type == "h1ss":
            self.candidate_splitter = HilbertOptimalSplitter(k=config.num_tokens_k)

        resolved_mlp_dim = tensor_core_mlp_dim(config.dim) if config.mlp_dim is None else config.mlp_dim
        if config.depth == 0:
            dpr: list[float] = []
        elif config.depth == 1:
            dpr = [0.0]
        else:
            dpr = [config.drop_path_rate * i / (config.depth - 1) for i in range(config.depth)]
        self.blocks = nn.ModuleList(
            [
                FractalTransformerBlock(
                    dim=config.dim,
                    heads=config.heads,
                    dim_head=config.dim_head,
                    mlp_dim=resolved_mlp_dim,
                    dropout=config.dropout,
                    drop_path=dpr[i],
                    max_level=config.max_level,
                    ffn_type=config.ffn_type,
                    macro_ratio=config.macro_ratio,
                    macro_base=config.macro_base,
                    rope_mode=config.rope_mode,
                    phys_ratio=config.phys_ratio,
                    use_residual_gate=config.use_residual_gate,
                    use_value_ste_gate=config.use_value_ste_gate,
                )
                for i in range(config.depth)
            ]
        )
        self.norm: nn.Module = nn.LayerNorm(config.dim) if config.use_final_norm else nn.Identity()
        self.head = nn.Linear(config.dim, config.num_classes)
        self.logit_clamp: nn.Module = LogitsClamp() if config.use_logit_clamp else nn.Identity()
        self.alpha_modulator: AlphaModulator | None = (
            AlphaModulator(logit_scale=1.0) if config.use_alpha_modulator else None
        )
        self._nan_grad_hooks: list[torch.utils.hooks.RemovableHandle] = []
        if self.enable_nan_grad_hooks:
            self._register_nan_grad_hooks()

    def _register_nan_grad_hooks(self) -> None:
        """可选：全部可训练参数的梯度无分支钳制为 nan=0, posinf=1, neginf=-1。"""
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
        value_ste_gate: torch.Tensor | None = None,
    ) -> TrainingStats:
        """纯 3D token 序列前向：``tokens: [B, 1+K, D]``。"""
        hidden = tokens
        depths = levels_info.depths
        lca_bias = (
            lca_attention_bias(levels_info.paths, depths=depths)
            if self.use_lca_bias
            else None
        )
        if self.pattern_encoder is not None and hidden.shape[1] > 1:
            patch_hidden = hidden[:, 1:]
            patch_paths = levels_info.paths[:, 1:]
            patch_depths = depths[:, 1:]
            patch_valid = patch_depths >= 0
            h_idx = hilbert_index(patch_paths, patch_depths)
            # padding 赋 INT64_MAX 严格排至尾部，避免混入有效 patch 的空间邻域
            h_idx = torch.where(
                patch_valid, h_idx, torch.full_like(h_idx, torch.iinfo(torch.long).max)
            )
            order = torch.argsort(h_idx, dim=-1, stable=True)
            valid_f = patch_valid.to(dtype=patch_hidden.dtype).unsqueeze(-1)
            patch_out = patch_hidden + self.pattern_encoder(patch_hidden * valid_f, order) * valid_f
            hidden = torch.cat((hidden[:, :1], patch_out), dim=1)

        for block in self.blocks:
            hidden = block(
                hidden,
                levels_info,
                attention_mask,
                lca_bias,
                value_ste_gate=value_ste_gate,
            )

        hidden = self.norm(hidden)
        features = pool_tokens(hidden, depths, self.pool, split_probs)

        # R7-A 与统计量严格排除槽位 0（CLS），仅统计有效 patch token
        if depths.shape[1] > 1:
            patch_depths = depths[:, 1:]
        else:
            patch_depths = depths.new_empty(depths.shape[0], 0)
        patch_valid = patch_depths >= 0
        raw_logits = self.head(features).to(dtype=torch.float32)
        logits = self.logit_clamp(raw_logits)
        if self.alpha_modulator is not None:
            valid_f = patch_valid.to(dtype=torch.float32)
            safe_depth_f = patch_depths.clamp(0, self.max_level).to(dtype=torch.float32)
            H = (safe_depth_f * valid_f).sum(dim=-1) / valid_f.sum(dim=-1).clamp(min=1.0)
            modulation = self.alpha_modulator(H, H_max=float(self.max_level)).to(dtype=torch.float32)
            logits = logits * modulation.unsqueeze(-1)

        num_tokens = patch_valid.sum(dim=-1)
        if patch_depths.shape[1] > 0:
            safe_depth = torch.where(patch_valid, patch_depths, torch.zeros_like(patch_depths))
            depth_used = safe_depth.max(dim=-1).values
        else:
            depth_used = torch.zeros(depths.shape[0], dtype=depths.dtype, device=depths.device)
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
        """遗留 Python ``split_results`` 入口。"""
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
        hard: bool | None = None,
        hilbert_order: torch.Tensor | None = None,
    ) -> TrainingStats:
        """GPU 原生候选选择 + 双路 STE（乘法 + Value 流层缩放门），零 host 同步。"""
        if self.patch_embed is None:
            raise RuntimeError("forward_scored requires patch_embed")
        if not isinstance(self.candidate_splitter, HilbertOptimalSplitter):
            raise RuntimeError("forward_scored requires splitter_type='h1ss'")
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

        mask_ste, selected, soft_probs = self.candidate_splitter.select_topk_ste_with_probs(
            scores,
            hard=hard,
            hilbert_order=hilbert_order,
        )
        sel_boxes = boxes.gather(1, selected.unsqueeze(-1).expand(-1, -1, 4))
        sel_depths = depths.gather(1, selected)
        sel_ste = mask_ste.gather(1, selected)
        sel_soft = soft_probs.gather(1, selected)

        embedded = self.patch_embed.forward_tensors(images, sel_boxes, sel_depths)
        tokens = self._inject_cls(embedded.tokens)
        tokens = torch.cat(
            [tokens[:, 0:1], tokens[:, 1:] * sel_ste.unsqueeze(-1).to(dtype=tokens.dtype)],
            dim=1,
        )
        levels = LevelsInfo(embedded.levels_info, self.max_level)
        mask = attention_mask_from_depths(levels.depths)
        split_probs = sel_soft if self.pool == "weighted" else None
        value_ste_gate = (
            1.0 + (sel_ste - 1.0) / float(max(self.depth, 1))
            if (self.use_value_ste_gate and self.depth > 0)
            else None
        )
        stats = self.forward(
            tokens, levels, mask, split_probs=split_probs, value_ste_gate=value_ste_gate
        )
        stats.shared_features = embedded.shared_features
        return stats

    def forward_image_adaptive(
        self,
        images: torch.Tensor,
        hard: bool | None = None,
    ) -> TrainingStats:
        """端到端图像主入口：单次 ``SharedConv`` → 候选提取/打分/分割 → 嵌入 → 主干。"""
        if self.patch_embed is None:
            raise RuntimeError("forward_image_adaptive requires patch_embed")
        batch = images.shape[0]
        images_cl = self.patch_embed._ensure_channels_last(images)
        shared_features = self.patch_embed.shared_conv(images_cl)

        auxiliary_outputs: dict | None = None
        sel_ste: torch.Tensor | None = None
        sel_soft: torch.Tensor | None = None

        if self.splitter_type == "uniform":
            assert self.uniform_grid is not None
            sel_boxes = self.uniform_grid.norm_boxes.unsqueeze(0).expand(batch, -1, -1)
            sel_depths = self.uniform_grid.depths.unsqueeze(0).expand(batch, -1)
            sel_paths = self.uniform_grid.paths.unsqueeze(0).expand(batch, -1, -1)
            ref_max_level = self.uniform_grid.grid_level
        else:
            assert self.candidate_grid is not None
            cand_feats = extract_candidate_features(
                shared_features, self.cand_min_level, self.cand_max_level
            )
            cand_depths = self.candidate_grid.depths
            cand_boxes = self.candidate_grid.norm_boxes.unsqueeze(0).expand(batch, -1, -1)
            cand_depths_b = cand_depths.unsqueeze(0).expand(batch, -1)
            cand_paths_b = self.candidate_grid.paths.unsqueeze(0).expand(batch, -1, -1)
            hilbert_order_b = self.candidate_grid.hilbert_order.unsqueeze(0).expand(batch, -1)

            if self.splitter_type == "h1ss":
                assert self.region_scorer is not None
                assert isinstance(self.candidate_splitter, HilbertOptimalSplitter)
                raw_scores = self.region_scorer(cand_feats, cand_depths)
                mask_ste, selected, soft_probs = self.candidate_splitter.select_topk_ste_with_probs(
                    raw_scores, hard=hard, hilbert_order=hilbert_order_b
                )
                candidate_scores_out = raw_scores
            else:  # entmax
                assert isinstance(self.candidate_splitter, HilbertOrderedEntmaxSplitter)
                k = HMFT_K_HARD_GLOBAL_POOL if self.num_tokens_k is None else self.num_tokens_k
                mask_ste, selected, soft_probs = self.candidate_splitter.select_topk_ste_with_probs(
                    cand_feats, hilbert_order_b, cand_depths_b, k
                )
                candidate_scores_out = soft_probs

            sel_boxes = cand_boxes.gather(1, selected.unsqueeze(-1).expand(-1, -1, 4))
            sel_depths = cand_depths_b.gather(1, selected)
            sel_paths = cand_paths_b.gather(1, selected.unsqueeze(-1).expand(-1, -1, self.max_level))
            sel_ste = mask_ste.gather(1, selected)
            sel_soft = soft_probs.gather(1, selected)
            ref_max_level = self.cand_max_level
            auxiliary_outputs = {
                "candidate_scores": candidate_scores_out,
                "soft_probs": soft_probs,
                "mask_ste": mask_ste,
                "parent_idx": self.candidate_grid.parent_idx,
                "child_idx": self.candidate_grid.child_idx,
                "candidate_depths": cand_depths,
            }

        embedded = self.patch_embed.forward_tensors(
            images,
            sel_boxes,
            sel_depths,
            normalized_boxes=True,
            precomputed_paths=sel_paths,
            ref_max_level=ref_max_level,
            shared_features=shared_features,
        )
        tokens = self._inject_cls(embedded.tokens)
        value_ste_gate: torch.Tensor | None = None
        if sel_ste is not None:
            tokens = torch.cat(
                [tokens[:, 0:1], tokens[:, 1:] * sel_ste.unsqueeze(-1).to(dtype=tokens.dtype)],
                dim=1,
            )
            if self.use_value_ste_gate and self.depth > 0:
                value_ste_gate = 1.0 + (sel_ste - 1.0) / float(max(self.depth, 1))

        levels = LevelsInfo(embedded.levels_info, self.max_level)
        mask = attention_mask_from_depths(levels.depths)
        split_probs = sel_soft if (self.pool == "weighted" and sel_soft is not None) else None
        stats = self.forward(
            tokens, levels, mask, split_probs=split_probs, value_ste_gate=value_ste_gate
        )
        stats.shared_features = shared_features
        stats.auxiliary_outputs = auxiliary_outputs
        return stats


__all__ = [
    "FractalCurveViT",
    "FractalViTConfig",
    "LogitsClamp",
    "PoolMode",
    "SplitterType",
    "TrainingStats",
    "fractal_vit_config",
    "pool_tokens",
    "vit_baseline_config",
]
