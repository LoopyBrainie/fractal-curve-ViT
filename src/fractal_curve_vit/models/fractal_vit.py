"""FractalCurveViT 主模型与分类头（三级变量契约唯一构造入口）。

数据流::

    runtime = derive_runtime_depth(H, W, base_patch_size, static_spec, device)
    shared_features = SharedConv(images)
    [静态满容量候选池 + 纯张量 active_cand_mask 屏蔽 d > active_max_t]
    PatchEmbed.forward_tensors(images, sel_boxes, sel_depths, ref_max_level=active_max_t)
    tokens = inject_cls(embedded.tokens)
    [可选] pattern_encoder (仅作用于掩码后的 patch tokens [:, 1:], padding 排尾)
    hidden = blocks(tokens, levels_info, mask, lca_bias, value_ste_gate)
    hidden = final_norm(hidden)
    features = pool(hidden)
    logits = clamp(head(features), -LOGIT_CLAMP_BOUND, LOGIT_CLAMP_BOUND) * M(H, H_max=active_max_t)
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch
from torch import nn

from fractal_curve_vit.core.constants import (
    EMBEDDING_INIT_STD,
    HMFT_MIN_IMAGE_SIZE,
    LOGIT_CLAMP_BOUND,
    PROB_EPSILON,
    compute_max_level,
)
from fractal_curve_vit.core.contract import (
    FractalViTConfig,
    PoolMode,
    SplitterType,
    derive_runtime_depth,
    derive_static_spec,
    fractal_vit_config,
    vit_baseline_config,
)
from fractal_curve_vit.core.levels_info import LevelsInfo, hilbert_index
from fractal_curve_vit.models.alpha_modulator import AlphaModulator
from fractal_curve_vit.models.fractal_path import (
    compact_valid_order,
    hilbert_order_from_boxes,
    lca_attention_bias,
)
from fractal_curve_vit.models.hilbert_entmax import HilbertOrderedEntmaxSplitter
from fractal_curve_vit.models.hilbert_splitter import HilbertOptimalSplitter
from fractal_curve_vit.models.manifold_attention import attention_mask_from_depths
from fractal_curve_vit.models.patch_embed import HilbertNativePatchEmbed
from fractal_curve_vit.models.pattern_encoder import HilbertPatternEncoder
from fractal_curve_vit.models.quadtree_candidates import (
    QuadtreeCandidateGrid,
    RegionScorer,
    UniformGridGenerator,
    extract_candidate_features,
)
from fractal_curve_vit.models.transformer_block import FractalTransformerBlock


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
    selected_depths: torch.Tensor | None = None


class LogitsClamp(nn.Module):
    """把分类 logit 限制在 ``[-bound, bound]``。默认 bound 是 ``LOGIT_CLAMP_BOUND``。"""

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
    """把 ``[B, 1+K, D]`` 收成 ``[B, D]``。"""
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
    """分形曲线 Vision Transformer（唯一构造入口：``FractalCurveViT(config)``）。"""

    def __init__(self, config: FractalViTConfig) -> None:
        super().__init__()
        static_spec = derive_static_spec(config)

        self.config = config
        self.static_spec = static_spec
        self.dim = config.dim
        self.depth = config.depth
        self.pool: PoolMode = config.pool
        self.level_capacity = static_spec.level_capacity
        self.cand_min_level = static_spec.cand_min_level
        self.cand_max_capacity = static_spec.cand_max_capacity
        self.splitter_type: SplitterType = config.splitter_type
        self.static_k = static_spec.static_k
        self.use_value_ste_gate = config.use_value_ste_gate
        self.enable_nan_grad_hooks = config.enable_nan_grad_hooks

        # 独占构造并持有 HilbertNativePatchEmbed（统一由主模型管理 NaN hooks，避免重复挂载）
        self.patch_embed = HilbertNativePatchEmbed(
            replace(config, enable_nan_grad_hooks=False), static_spec
        )

        self.cls_token = nn.Parameter(torch.empty(1, 1, config.dim))
        nn.init.normal_(self.cls_token, std=EMBEDDING_INIT_STD)
        self.pattern_encoder = (
            HilbertPatternEncoder(config.dim) if config.use_pattern_plugin else None
        )
        self.use_lca_bias = config.use_lca_bias

        # 候选网格 / 打分头 / 分割器（静态满容量）
        self.candidate_grid: QuadtreeCandidateGrid | None = None
        self.region_scorer: RegionScorer | None = None
        self.uniform_grid: UniformGridGenerator | None = None
        self.candidate_splitter: HilbertOptimalSplitter | HilbertOrderedEntmaxSplitter | None = None

        if config.splitter_type == "uniform":
            assert static_spec.uniform_grid_level is not None
            self.uniform_grid = UniformGridGenerator(
                grid_level=static_spec.uniform_grid_level,
                level_capacity=static_spec.level_capacity,
            )
        elif config.splitter_type == "h1ss":
            self.candidate_grid = QuadtreeCandidateGrid(
                min_level=static_spec.cand_min_level,
                max_capacity=static_spec.cand_max_capacity,
                level_capacity=static_spec.level_capacity,
            )
            self.region_scorer = RegionScorer(
                dim=config.dim,
                min_level=static_spec.cand_min_level,
                max_capacity=static_spec.cand_max_capacity,
            )
            self.candidate_splitter = HilbertOptimalSplitter(k=static_spec.static_k)
        else:  # entmax
            self.candidate_grid = QuadtreeCandidateGrid(
                min_level=static_spec.cand_min_level,
                max_capacity=static_spec.cand_max_capacity,
                level_capacity=static_spec.level_capacity,
            )
            self.candidate_splitter = HilbertOrderedEntmaxSplitter(
                dim=config.dim, enable_grad_firewall=config.enable_grad_firewall
            )

        self.blocks = nn.ModuleList(
            [
                FractalTransformerBlock(
                    dim=config.dim,
                    heads=config.heads,
                    dim_head=config.dim_head,
                    static_spec=static_spec,
                    dropout=config.dropout,
                    drop_path=static_spec.drop_path_rates[i],
                    ffn_type=config.ffn_type,
                    rope_mode=config.rope_mode,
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
        x: torch.Tensor,
        levels_info: object | None = None,
        attention_mask: torch.Tensor | None = None,
        split_probs: torch.Tensor | None = None,
        value_ste_gate: torch.Tensor | None = None,
        h_max: float | torch.Tensor | None = None,
        *,
        hard: bool | None = None,
    ) -> TrainingStats:
        """按静态张量秩分发：4D 图像走 ``forward_image_adaptive``，3D token 走 ``forward_tokens``。"""
        if x.ndim == 4:
            if levels_info is not None:
                raise ValueError("4D image forward does not accept levels_info")
            return self.forward_image_adaptive(x, hard=hard)
        if x.ndim == 3:
            if levels_info is None:
                raise ValueError("3D token forward requires levels_info")
            return self.forward_tokens(
                x,
                levels_info,
                attention_mask=attention_mask,
                split_probs=split_probs,
                value_ste_gate=value_ste_gate,
                h_max=h_max,
            )
        raise ValueError(f"Expected 3D tokens or 4D images, got {x.ndim}D tensor")

    def forward_tokens(
        self,
        tokens: torch.Tensor,
        levels_info: object,
        attention_mask: torch.Tensor | None = None,
        split_probs: torch.Tensor | None = None,
        value_ste_gate: torch.Tensor | None = None,
        h_max: float | torch.Tensor | None = None,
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
            order = compact_valid_order(h_idx, patch_valid)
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

        if depths.shape[1] > 1:
            patch_depths = depths[:, 1:]
        else:
            patch_depths = depths.new_empty(depths.shape[0], 0)
        patch_valid = patch_depths >= 0
        raw_logits = self.head(features).to(dtype=torch.float32)
        logits = self.logit_clamp(raw_logits)
        if self.alpha_modulator is not None:
            valid_f = patch_valid.to(dtype=torch.float32)
            safe_depth_f = patch_depths.clamp(0, self.level_capacity).to(dtype=torch.float32)
            H = (safe_depth_f * valid_f).sum(dim=-1) / valid_f.sum(dim=-1).clamp(min=1.0)
            resolved_h_max = float(self.level_capacity) if h_max is None else h_max
            modulation = self.alpha_modulator(H, H_max=resolved_h_max).to(dtype=torch.float32)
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

    def _check_min_image_size(self, images: torch.Tensor) -> tuple[int, int]:
        height, width = int(images.shape[-2]), int(images.shape[-1])
        min_side = min(height, width)
        if min_side < HMFT_MIN_IMAGE_SIZE:
            raise ValueError(
                f"Input image min side ({min_side}) < HMFT_MIN_IMAGE_SIZE ({HMFT_MIN_IMAGE_SIZE})"
            )
        return height, width

    def forward_image(self, images: torch.Tensor, split_results: list[object]) -> TrainingStats:
        """遗留 Python ``split_results`` 入口。"""
        height, width = self._check_min_image_size(images)
        runtime = derive_runtime_depth(
            height, width, self.config.base_patch_size, self.static_spec, images.device
        )
        embedded = self.patch_embed(
            images, split_results, ref_max_level=runtime.active_max_t
        )
        levels = LevelsInfo(embedded.levels_info, self.level_capacity)
        mask = attention_mask_from_depths(levels.depths)
        tokens = self._inject_cls(embedded.tokens)
        stats = self.forward_tokens(tokens, levels, mask, h_max=runtime.active_max_t)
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
        height, width = self._check_min_image_size(images)
        runtime = derive_runtime_depth(
            height, width, self.config.base_patch_size, self.static_spec, images.device
        )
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
                image_size=(height, width),
                max_level=self.level_capacity,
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

        embedded = self.patch_embed.forward_tensors(
            images, sel_boxes, sel_depths, ref_max_level=runtime.active_max_t
        )
        tokens = self._inject_cls(embedded.tokens)
        tokens = torch.cat(
            [tokens[:, 0:1], tokens[:, 1:] * sel_ste.unsqueeze(-1).to(dtype=tokens.dtype)],
            dim=1,
        )
        levels = LevelsInfo(embedded.levels_info, self.level_capacity)
        mask = attention_mask_from_depths(levels.depths)
        split_probs = sel_soft if self.pool == "weighted" else None
        value_ste_gate = (
            1.0 + (sel_ste - 1.0) / float(max(self.depth, 1))
            if (self.use_value_ste_gate and self.depth > 0)
            else None
        )
        stats = self.forward_tokens(
            tokens,
            levels,
            mask,
            split_probs=split_probs,
            value_ste_gate=value_ste_gate,
            h_max=runtime.active_max_t,
        )
        stats.shared_features = embedded.shared_features
        stats.selected_depths = sel_depths
        return stats

    def forward_image_adaptive(
        self,
        images: torch.Tensor,
        hard: bool | None = None,
    ) -> TrainingStats:
        """端到端图像主入口：动态派生 ``L_img`` + 静态满容量候选池 + 纯张量掩码。"""
        batch = images.shape[0]
        height, width = int(images.shape[-2]), int(images.shape[-1])
        if self.splitter_type == "uniform" and self.static_spec.uniform_grid_level is not None:
            l_img_val = min(
                self.level_capacity,
                compute_max_level(
                    (height, width),
                    self.config.base_patch_size,
                    max_level_limit=self.level_capacity,
                ),
            )
            if self.static_spec.uniform_grid_level > l_img_val:
                raise ValueError(
                    f"uniform_grid_level={self.static_spec.uniform_grid_level} exceeds image max "
                    f"level {l_img_val} for input {(height, width)}; set "
                    f"override_uniform_grid_level <= {l_img_val}"
                )
        runtime = derive_runtime_depth(
            height, width, self.config.base_patch_size, self.static_spec, images.device
        )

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
        else:
            assert self.candidate_grid is not None
            cand_feats = extract_candidate_features(
                shared_features, self.cand_min_level, self.cand_max_capacity
            )
            cand_depths = self.candidate_grid.depths
            active_cand_mask = cand_depths <= runtime.active_max_t
            active_edge_mask = (
                cand_depths[self.candidate_grid.child_idx] <= runtime.active_max_t
                if self.candidate_grid.child_idx.numel() > 0
                else torch.empty(0, dtype=torch.bool, device=images.device)
            )

            cand_boxes = self.candidate_grid.norm_boxes.unsqueeze(0).expand(batch, -1, -1)
            cand_depths_b = cand_depths.unsqueeze(0).expand(batch, -1)
            cand_paths_b = self.candidate_grid.paths.unsqueeze(0).expand(batch, -1, -1)
            hilbert_order_b = self.candidate_grid.hilbert_order.unsqueeze(0).expand(batch, -1)

            if self.splitter_type == "h1ss":
                assert self.region_scorer is not None
                assert isinstance(self.candidate_splitter, HilbertOptimalSplitter)
                raw_scores = self.region_scorer(cand_feats, cand_depths)
                mask_ste, selected, soft_probs = self.candidate_splitter.select_topk_ste_with_probs(
                    raw_scores,
                    hard=hard,
                    hilbert_order=hilbert_order_b,
                    valid_mask=active_cand_mask,
                )
                candidate_scores_out = raw_scores
            else:  # entmax
                assert isinstance(self.candidate_splitter, HilbertOrderedEntmaxSplitter)
                mask_ste, selected, soft_probs, raw_scores = (
                    self.candidate_splitter.select_topk_ste_with_probs(
                        cand_feats,
                        hilbert_order_b,
                        cand_depths_b,
                        self.static_k,
                        valid_mask=active_cand_mask,
                    )
                )
                candidate_scores_out = raw_scores

            sel_valid = active_cand_mask.unsqueeze(0).expand(batch, -1).gather(1, selected)
            sel_boxes = cand_boxes.gather(1, selected.unsqueeze(-1).expand(-1, -1, 4))
            raw_sel_depths = cand_depths_b.gather(1, selected)
            # 无效补齐槽位统一标记为 -1 padding sentinel，sel_ste/sel_soft 同步清零
            sel_depths = torch.where(sel_valid, raw_sel_depths, torch.full_like(raw_sel_depths, -1))
            sel_paths = cand_paths_b.gather(
                1, selected.unsqueeze(-1).expand(-1, -1, self.level_capacity)
            )
            sel_paths = torch.where(
                sel_valid.unsqueeze(-1), sel_paths, torch.zeros_like(sel_paths)
            )
            raw_sel_ste = mask_ste.gather(1, selected)
            raw_sel_soft = soft_probs.gather(1, selected)
            sel_ste = torch.where(sel_valid, raw_sel_ste, torch.zeros_like(raw_sel_ste))
            sel_soft = torch.where(sel_valid, raw_sel_soft, torch.zeros_like(raw_sel_soft))

            auxiliary_outputs = {
                "candidate_scores": candidate_scores_out,
                "soft_probs": soft_probs,
                "mask_ste": mask_ste,
                "parent_idx": self.candidate_grid.parent_idx,
                "child_idx": self.candidate_grid.child_idx,
                "candidate_depths": cand_depths,
                "active_min_level": self.cand_min_level,
                "active_max_level": runtime.active_max_t,
                "cand_max_capacity": self.cand_max_capacity,
                "active_cand_mask": active_cand_mask,
                "active_edge_mask": active_edge_mask,
            }

        embedded = self.patch_embed.forward_tensors(
            images,
            sel_boxes,
            sel_depths,
            normalized_boxes=True,
            precomputed_paths=sel_paths,
            ref_max_level=runtime.active_max_t,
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

        levels = LevelsInfo(embedded.levels_info, self.level_capacity)
        mask = attention_mask_from_depths(levels.depths)
        split_probs = sel_soft if (self.pool == "weighted" and sel_soft is not None) else None
        stats = self.forward_tokens(
            tokens,
            levels,
            mask,
            split_probs=split_probs,
            value_ste_gate=value_ste_gate,
            h_max=runtime.active_max_t,
        )
        stats.shared_features = shared_features
        stats.auxiliary_outputs = auxiliary_outputs
        stats.selected_depths = sel_depths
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
