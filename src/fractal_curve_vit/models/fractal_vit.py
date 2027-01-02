"""Stage 6 & L4 唯一编排根: ``FractalCurveViT`` 与 ``RadonNikodymMeasurePool``。

统一数据流（零图断裂、零热路径同步、FP32 数值岛）：
1. ``patch_embed(images, cand_grid, active_max_t)`` -> ``(x_all, polar_stats, sigma_between)``
2. ``splitter(raw_scores, cand_grid, active_internal_mask, m_eff)`` -> ``SplitDecision``
3. 复用块外单次预计算的 340 候选静态几何 ``static_cand_geom``（``persistent=False``）
4. [仅训练期 & 非 uniform & 内部预算] ``blocks[0].probe_child_weights(...)`` (``@torch.no_grad()``)
5. [仅训练期 & 非 uniform & 内部预算] ``attach_ste2c_counterfactual(x_all, decision, w_ch, cand_grid)``
6. ``blocks[0..L-1](tokens, leaf_geom, attention_mask, tree_dist)``
7. FP32 分类头：``pool="cls"``（``final_norm -> hidden[:, 0]``）或
   ``pool="measure"``（``RadonNikodymMeasurePool -> fc_norm``）-> FP32 ``Linear(D, C)``
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from fractal_curve_vit.core.constants import (
    EMBEDDING_INIT_STD,
    EPS,
    ROPE_CARTESIAN_THETA,
)
from fractal_curve_vit.core.contract import (
    FractalViTConfig,
    PoolMode,
    SplitterType,
    TrainStepSchedule,
    derive_runtime_depth,
    derive_static_spec,
    fractal_vit_config,
    vit_baseline_config,
)
from fractal_curve_vit.models.fractal_path import FractalGeometry, tree_geodesic_distance
from fractal_curve_vit.models.fractal_rope import Cartesian2DRoPE
from fractal_curve_vit.models.hilbert_splitter import (
    HilbertOptimalSplitter,
    SplitDecision,
    attach_ste2c_counterfactual,
)
from fractal_curve_vit.models.manifold_attention import (
    _rms_norm_param_free,
    attention_mask_from_depths,
)
from fractal_curve_vit.models.patch_embed import HilbertNativePatchEmbed
from fractal_curve_vit.models.quadtree_candidates import (
    QuadtreeCandidateGrid,
    RegionScorer,
    UniformGridGenerator,
)
from fractal_curve_vit.models.transformer_block import FractalTransformerBlock


@dataclass
class TrainingStats:
    """训练器与 ``eval_step`` 读取的统一输出契约。"""

    logits: Tensor
    num_tokens: Tensor
    depth_used: Tensor
    features: Tensor
    transformer_tokens: Tensor
    selected_depths: Tensor | None = None
    is_split: Tensor | None = None
    sigma_between: Tensor | None = None
    p_split: Tensor | None = None
    pool_weights: Tensor | None = None


class RadonNikodymMeasurePool(nn.Module):
    """4 组球面低秩 Radon-Nikodym 对数测度池化（零初始化 ``W_2: r_pool -> 4``，``mean(dim=1)``）。"""

    def __init__(self, dim: int, num_groups: int = 4) -> None:
        super().__init__()
        self.dim = dim
        self.num_groups = num_groups
        self.r_pool = min(32, max(8, dim // 8))
        self.w1 = nn.Linear(dim, self.r_pool, bias=False)
        self.w2 = nn.Linear(self.r_pool, num_groups, bias=False)
        nn.init.zeros_(self.w2.weight)
        self.fc_norm = nn.RMSNorm(dim)

    def forward(
        self,
        tokens: Tensor,
        leaf_depths: Tensor,
        measure_beta: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """返回 ``(pooled [B, D], pool_weights [B, 4, K])``（权重保持 FP32 供 ``N_eff`` 使用）。"""
        valid = leaf_depths >= 1
        with torch.amp.autocast(device_type=tokens.device.type, enabled=False):
            t32 = tokens.to(dtype=torch.float32)
            s = self.w2(F.silu(self.w1(_rms_norm_param_free(t32))))  # [B, K, G]
            beta = measure_beta.to(device=tokens.device, dtype=torch.float32)
            d_f = leaf_depths.clamp(min=0).to(dtype=torch.float32).unsqueeze(-1)
            logits = s - beta * d_f * math.log(4.0)
            logits = logits.masked_fill(~valid.unsqueeze(-1), -1e9)
            weights = F.softmax(logits, dim=1)  # [B, K, G]
            weights = weights * valid.to(dtype=torch.float32).unsqueeze(-1)
            weights = weights / weights.sum(dim=1, keepdim=True).clamp(min=EPS)
            # [B, G, K] @ [B, K, D] -> [B, G, D] -> mean(dim=1) -> [B, D]
            pool_w = weights.transpose(1, 2)  # [B, G, K]
            grouped = torch.matmul(pool_w, t32)  # [B, G, D]
            pooled = grouped.mean(dim=1)  # [B, D]
        out = self.fc_norm(pooled.to(dtype=tokens.dtype))
        return out, pool_w


class FractalCurveViT(nn.Module):
    """分形曲线 Vision Transformer（L4 唯一编排根）。"""

    def __init__(self, config: FractalViTConfig) -> None:
        super().__init__()
        static_spec = derive_static_spec(config)

        self.config = config
        self.static_spec = static_spec
        self.dim = config.dim
        self.depth = config.depth
        self.pool: PoolMode = config.pool
        self.l_active = static_spec.l_active
        self.cand_min_level = static_spec.cand_min_level
        self.cand_max_capacity = static_spec.cand_max_capacity
        self.splitter_type: SplitterType = config.splitter_type
        self.static_k = static_spec.static_k
        self.m_budget = static_spec.m_budget
        self.use_tree_bias = config.use_tree_bias
        self.enable_nan_grad_hooks = config.enable_nan_grad_hooks

        # Stage 1: Patchify / Stem + 精确黎曼金字塔 + 32 态 FractalFrameFiLM
        self.patch_embed = HilbertNativePatchEmbed(config, static_spec)

        # Stage 2: 候选网格 / RegionScorer / 构造性四叉树划分器
        self.uniform_grid: UniformGridGenerator | None = None
        self.candidate_grid: QuadtreeCandidateGrid | None = None
        self.region_scorer: RegionScorer | None = None
        self.candidate_splitter: HilbertOptimalSplitter | None = None

        if config.splitter_type == "uniform":
            assert static_spec.uniform_grid_level is not None
            self.uniform_grid = UniformGridGenerator(grid_level=static_spec.uniform_grid_level)
            active_grid = self.uniform_grid.grid
        else:
            self.candidate_grid = QuadtreeCandidateGrid(
                min_level=static_spec.cand_min_level,
                max_capacity=static_spec.cand_max_capacity,
            )
            self.region_scorer = RegionScorer(
                dim=config.dim,
                min_level=static_spec.cand_min_level,
                max_capacity=static_spec.cand_max_capacity,
            )
            self.candidate_splitter = HilbertOptimalSplitter(
                k=static_spec.static_k, m_budget=static_spec.m_budget
            )
            active_grid = self.candidate_grid

        # Stage 4: 块外单次预计算 340 候选静态几何（persistent=False buffer）
        phys_half = static_spec.phys_dim // 2
        if static_spec.phys_dim > 0:
            rope_phys = Cartesian2DRoPE(dim=static_spec.phys_dim, theta=ROPE_CARTESIAN_THETA)
            cos_phi, sin_phi = rope_phys.precompute(
                active_grid.cx_cy,
                depths=active_grid.depths,
                grid_scale=static_spec.rope_grid_scale,
            )
        else:
            cos_phi = torch.ones(active_grid.num_candidates, 0, dtype=torch.float32)
            sin_phi = torch.zeros(active_grid.num_candidates, 0, dtype=torch.float32)

        self.register_buffer("geom_cx_cy", active_grid.cx_cy.clone(), persistent=False)
        self.register_buffer("geom_cos_phi", cos_phi.clone(), persistent=False)
        self.register_buffer("geom_sin_phi", sin_phi.clone(), persistent=False)
        self.register_buffer(
            "geom_q_loc",
            active_grid.paths[:, : static_spec.l_active].clone(),
            persistent=False,
        )
        self.register_buffer("geom_depths", active_grid.depths.clone(), persistent=False)
        self.register_buffer("geom_root_id", active_grid.root_id.clone(), persistent=False)
        self.register_buffer(
            "geom_std_quads",
            active_grid.std_quads[:, : static_spec.l_active].clone(),
            persistent=False,
        )

        # Stage 5: 无偏置主干
        self.blocks = nn.ModuleList(
            [
                FractalTransformerBlock(
                    dim=config.dim,
                    heads=config.heads,
                    dim_head=config.dim_head,
                    static_spec=static_spec,
                    num_layers=max(1, config.depth),
                    dropout=config.dropout,
                    drop_path=static_spec.drop_path_rates[i],
                    ffn_type=config.ffn_type,
                    use_tree_bias=config.use_tree_bias,
                    use_attn_measure_bias=static_spec.use_attn_measure_bias,
                    align_gelu_variance=config.align_gelu_variance,
                )
                for i in range(config.depth)
            ]
        )

        # Stage 6: 池化与 FP32 分类头（cls 独占 cls_token；measure 独占持久化 measure_beta）
        if config.pool == "cls":
            self.cls_token: nn.Parameter | None = nn.Parameter(torch.empty(1, 1, config.dim))
            nn.init.normal_(self.cls_token, std=1.0)
            self.final_norm: nn.Module = nn.RMSNorm(config.dim)
            self.measure_pool: RadonNikodymMeasurePool | None = None
        else:
            self.cls_token = None
            self.final_norm = nn.Identity()
            self.measure_pool = RadonNikodymMeasurePool(config.dim, num_groups=4)
            self.register_buffer(
                "measure_beta",
                torch.tensor(0.0, dtype=torch.float32),
                persistent=True,
            )

        self.head = nn.Linear(config.dim, config.num_classes)

        self._nan_grad_hooks: list[torch.utils.hooks.RemovableHandle] = []
        if self.enable_nan_grad_hooks:
            self._register_nan_grad_hooks()

    def _register_nan_grad_hooks(self) -> None:
        for hook in self._nan_grad_hooks:
            hook.remove()
        self._nan_grad_hooks = []
        for param in self.parameters():
            if param.requires_grad:
                handle = param.register_hook(
                    lambda grad: torch.nan_to_num(grad, nan=0.0, posinf=1.0, neginf=-1.0)
                )
                self._nan_grad_hooks.append(handle)

    def no_weight_decay_params(self) -> list[nn.Parameter]:
        """暴露给 ``build_param_groups`` 的根级裸高维 ``no_decay`` 参数。"""
        if self.cls_token is not None:
            return [self.cls_token]
        return []

    def _static_cand_geom(self) -> FractalGeometry:
        return FractalGeometry(
            cx_cy=self.geom_cx_cy,
            cos_phi=self.geom_cos_phi,
            sin_phi=self.geom_sin_phi,
            q_loc=self.geom_q_loc,
            depths=self.geom_depths,
            root_id=self.geom_root_id,
            std_quads=self.geom_std_quads,
        )

    def apply_step_schedule(self, schedule: TrainStepSchedule) -> None:
        """单一调度汇点：就地更新退火 buffer（``newton_tau``, ``noise_scale``, ``measure_beta``）。"""
        if self.candidate_splitter is not None:
            self.candidate_splitter.set_schedule(
                newton_tau=schedule.newton_tau,
                noise_scale=schedule.noise_scale,
            )
        if self.pool == "measure":
            with torch.no_grad():
                self.measure_beta.copy_(
                    torch.as_tensor(
                        schedule.measure_beta,
                        device=self.measure_beta.device,
                        dtype=torch.float32,
                    )
                )

    def forward(
        self,
        images: Tensor,
        *,
        m_eff: Tensor | None = None,
        return_diagnostics: bool = False,
    ) -> Tensor | tuple[Tensor, TrainingStats]:
        """统一端到端前向入口。

        ``return_diagnostics=False`` 时返回 ``logits [B, C]``（FP32）；
        ``return_diagnostics=True`` 时返回 ``(logits, TrainingStats)``。
        """
        if images.ndim != 4:
            raise ValueError(f"Expected 4D images [B, C, H, W], got {images.ndim}D tensor")

        bsz = images.shape[0]
        height, width = int(images.shape[-2]), int(images.shape[-1])
        runtime = derive_runtime_depth(
            height, width, self.config.base_patch_size, self.static_spec, images.device
        )
        cand_geom = self._static_cand_geom()

        if self.splitter_type == "uniform":
            assert self.uniform_grid is not None
            grid = self.uniform_grid.grid
            x_all, _, _ = self.patch_embed(images, grid, runtime.active_max_t)
            # 按 Hilbert 升序重排均匀网格
            sel_idx = grid.hilbert_order.unsqueeze(0).expand(bsz, -1)
            x_tokens = x_all.gather(1, sel_idx.unsqueeze(-1).expand(-1, -1, self.dim))
            leaf_depths = grid.depths.unsqueeze(0).expand(bsz, -1).gather(1, sel_idx)
            leaf_geom = cand_geom.gather(sel_idx).with_depths(leaf_depths)
            is_split_out: Tensor | None = None
            p_split_out: Tensor | None = None
            sigma_bet_out: Tensor | None = None
        else:
            assert self.candidate_grid is not None
            assert self.region_scorer is not None
            assert self.candidate_splitter is not None
            grid = self.candidate_grid

            # Stage 1: Stem + 精确黎曼金字塔 + 32 态 FractalFrameFiLM（同时输出 Pre-FiLM .detach() :n_int 特征）
            x_all, polar_stats, sigma_between, normed_int_det = (
                self.patch_embed.forward_with_internal_pre_film(
                    images, grid, runtime.active_max_t
                )
            )

            # Stage 2: 构造性四叉树划分（仅对前 n_int 内部节点打分 + 运行态小图掩码）
            n_int = grid.num_internal
            active_int_mask = grid.internal_depths < runtime.active_max_t
            raw_scores = self.region_scorer(
                normed_int_det,
                grid.depths[:n_int],
                polar_stats[:, :n_int],
                sigma_between=sigma_between,
            )
            decision: SplitDecision = self.candidate_splitter(
                raw_scores,
                grid,
                active_internal_mask=active_int_mask,
                m_eff=m_eff,
            )

            sel_idx = decision.selected_idx
            leaf_depths = decision.leaf_depths
            leaf_geom = cand_geom.gather(sel_idx).with_depths(leaf_depths)
            x_leaves = x_all.gather(1, sel_idx.unsqueeze(-1).expand(-1, -1, self.dim))

            # Stage 2/4 解耦门控：仅训练期且非边界静态短路时执行 STE-2c 探测与桥接
            static_interior = 0 < self.m_budget < grid.num_internal
            if self.training and static_interior and len(self.blocks) > 0:
                block0 = self.blocks[0]
                child_geom = cand_geom.slice_children(grid.child_idx)
                x_ch = x_all[:, grid.child_idx].detach()
                if self.pool == "cls":
                    assert self.cls_token is not None
                    probe_tok = (
                        self.cls_token.detach() * EMBEDDING_INIT_STD
                    ).expand(bsz, -1, -1).to(dtype=x_all.dtype)
                    probe_prior: Tensor | None = None
                else:
                    probe_tok = x_leaves.detach()
                    valid_f = (leaf_depths >= 1).to(dtype=torch.float32)
                    beta = self.measure_beta.to(device=images.device, dtype=torch.float32)
                    prior_logits = -beta * leaf_depths.clamp(min=0).to(torch.float32) * math.log(4.0)
                    prior_logits = prior_logits.masked_fill(leaf_depths < 1, -1e9)
                    probe_prior = F.softmax(prior_logits, dim=-1) * valid_f
                    probe_prior = probe_prior / probe_prior.sum(dim=-1, keepdim=True).clamp(min=EPS)

                w_ch = block0.probe_child_weights(x_ch, child_geom, probe_tok, probe_prior)
                scale_by_lc = (
                    self.config.pool == "cls"
                    and not self.static_spec.use_attn_measure_bias
                )
                x_tokens = attach_ste2c_counterfactual(
                    x_all, decision, w_ch, grid, scale_by_leaf_count=scale_by_lc
                )
            else:
                x_tokens = x_leaves

            is_split_out = decision.is_split
            p_split_out = decision.p_split
            sigma_bet_out = sigma_between

        # 组装 Transformer 输入序列与几何
        if self.pool == "cls":
            assert self.cls_token is not None
            cls_in = (self.cls_token * EMBEDDING_INIT_STD).expand(bsz, -1, -1).to(
                dtype=x_tokens.dtype
            )
            tokens = torch.cat((cls_in, x_tokens), dim=1)
            seq_geom = leaf_geom.prepend_cls()
        else:
            tokens = x_tokens
            seq_geom = leaf_geom

        attn_mask = attention_mask_from_depths(seq_geom.depths)
        tree_dist = tree_geodesic_distance(seq_geom) if self.use_tree_bias else None

        # Stage 5: 主干
        attn_measure_beta = self.measure_beta if self.pool == "measure" else None
        hidden = tokens
        for block in self.blocks:
            hidden = block(
                hidden, seq_geom, attn_mask, tree_dist, measure_beta=attn_measure_beta
            )

        # Stage 6: 池化与 FP32 分类头
        pool_weights_out: Tensor | None = None
        if self.pool == "cls":
            hidden = self.final_norm(hidden)
            features = hidden[:, 0]
            patch_hidden = hidden[:, 1:]
        else:
            assert self.measure_pool is not None
            features, pool_weights_out = self.measure_pool(
                hidden, leaf_depths, self.measure_beta
            )
            patch_hidden = hidden

        with torch.amp.autocast(device_type=images.device.type, enabled=False):
            logits = self.head(features.to(dtype=torch.float32))

        if not return_diagnostics:
            return logits

        valid_patch = leaf_depths >= 1
        num_tokens = valid_patch.sum(dim=-1)
        safe_depths = torch.where(valid_patch, leaf_depths, torch.zeros_like(leaf_depths))
        depth_used = safe_depths.max(dim=-1).values
        stats = TrainingStats(
            logits=logits,
            num_tokens=num_tokens,
            depth_used=depth_used,
            features=features,
            transformer_tokens=patch_hidden,
            selected_depths=leaf_depths,
            is_split=is_split_out,
            sigma_between=sigma_bet_out,
            p_split=p_split_out,
            pool_weights=pool_weights_out,
        )
        return logits, stats


__all__ = [
    "FractalCurveViT",
    "FractalViTConfig",
    "PoolMode",
    "RadonNikodymMeasurePool",
    "SplitterType",
    "TrainingStats",
    "fractal_vit_config",
    "vit_baseline_config",
]
