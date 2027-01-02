"""Stage 7: 纯任务损失训练闭环、结构化参数二分、纯参数 EMA 与硬树几何遥测。

包含：
- ``fractal_grad_scaler``: 使用 ``core/constants.py`` 锁定的 GradScaler 常量。
- ``configure_cuda``: CUDA TF32 / cuDNN benchmark 开关。
- ``build_param_groups``: 基于模块类型 ``(nn.Embedding, nn.RMSNorm, nn.LayerNorm)``、
  ``ndim < 2``、``.endswith('.bias')`` 与 ``no_weight_decay_params()`` 的严格二分。
- ``build_warmup_cosine_scheduler``: Warmup + Cosine 学习率调度器。
- ``ModelEMA``: 仅平滑 ``requires_grad`` 浮点参数；``eval_model()`` 注入 ``canonical_eval()``。
- ``train_step``: 纯任务损失单步闭环（支持硬标签 CE/LS 与软标签 ``[B, C]``）。
- ``eval_step``: 无梯度验证评测（Top-1/Top-5、``Hard_Pairwise_IoU``、只读
  ``Depth-Stratified Spatial KL``、3 阶精确树背包 DP ``η_bet``、叶深度分布、``N_eff``）。
- ``save_checkpoint`` / ``load_checkpoint``: ``weights_only=True`` 安全存档。
"""

from __future__ import annotations

import copy
import dataclasses
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.optim.lr_scheduler import LambdaLR

from fractal_curve_vit.core.constants import (
    DEFAULT_MAX_GRAD_NORM,
    DEFAULT_WEIGHT_DECAY,
    EMA_WARMUP_DENOMINATOR,
    EMA_WARMUP_NUMERATOR,
    EPS,
    GRAD_SCALER_BACKOFF_FACTOR,
    GRAD_SCALER_GROWTH_INTERVAL,
    GRAD_SCALER_INIT_SCALE,
)
from fractal_curve_vit.core.contract import (
    TrainConfig,
    TrainStepSchedule,
    derive_step_schedule,
)
from fractal_curve_vit.utils.nan_guard import NaNGuard

_NO_DECAY_MODULE_TYPES = (nn.Embedding, nn.RMSNorm, nn.LayerNorm)


def _unwrap_model(model: nn.Module) -> nn.Module:
    """循环剥离 DDP (``.module``) 与 ``torch.compile`` (``._orig_mod``) 包装层。"""
    current: nn.Module = model
    seen: set[int] = set()
    while id(current) not in seen:
        seen.add(id(current))
        if hasattr(current, "module") and isinstance(current.module, nn.Module):
            current = current.module
        elif hasattr(current, "_orig_mod") and isinstance(current._orig_mod, nn.Module):
            current = current._orig_mod
        else:
            break
    return current


def fractal_grad_scaler(
    enabled: bool = True,
    device: str | None = None,
) -> torch.amp.GradScaler | None:
    if not enabled:
        return None
    kwargs = {
        "init_scale": GRAD_SCALER_INIT_SCALE,
        "growth_interval": GRAD_SCALER_GROWTH_INTERVAL,
        "backoff_factor": GRAD_SCALER_BACKOFF_FACTOR,
        "enabled": True,
    }
    if device is None:
        return torch.amp.GradScaler(**kwargs)
    return torch.amp.GradScaler(device, **kwargs)


def configure_cuda() -> None:
    if not torch.cuda.is_available():
        return
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True


def build_param_groups(
    model: nn.Module,
    weight_decay: float = DEFAULT_WEIGHT_DECAY,
) -> list[dict[str, Any]]:
    """结构化严格二分 ``decay ⊔ no_decay == trainable_params``（按 ``id(param)``）。"""
    no_decay_ids: set[int] = set()
    for mod in model.modules():
        if isinstance(mod, _NO_DECAY_MODULE_TYPES):
            for p in mod.parameters(recurse=False):
                no_decay_ids.add(id(p))
        hook = getattr(mod, "no_weight_decay_params", None)
        if callable(hook):
            for p in hook():
                no_decay_ids.add(id(p))

    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    seen: set[int] = set()
    for name, param in model.named_parameters():
        if not param.requires_grad or id(param) in seen:
            continue
        seen.add(id(param))
        if id(param) in no_decay_ids or param.ndim < 2 or name.endswith(".bias"):
            no_decay.append(param)
        else:
            decay.append(param)

    groups: list[dict[str, Any]] = []
    if decay:
        groups.append({"params": decay, "weight_decay": float(weight_decay)})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    return groups


def build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_steps: int = 0,
    min_lr_ratio: float = 0.01,
) -> LambdaLR:
    if total_steps < 1:
        raise ValueError(f"total_steps must be >= 1, got {total_steps}")
    if warmup_steps < 0:
        raise ValueError(f"warmup_steps must be >= 0, got {warmup_steps}")
    if not (0.0 <= min_lr_ratio <= 1.0):
        raise ValueError(f"min_lr_ratio must be in [0, 1], got {min_lr_ratio}")

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        if step >= total_steps:
            return float(min_lr_ratio)
        decay_steps = max(1, total_steps - warmup_steps)
        progress = float(step - warmup_steps) / float(decay_steps)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return float(min_lr_ratio + (1.0 - min_lr_ratio) * cosine)

    return LambdaLR(optimizer, lr_lambda)


class ModelEMA:
    """纯参数 EMA：仅平滑 ``requires_grad`` 浮点参数，绝不平滑 ``measure_beta`` 等 buffer。

    支持动态预热 ``d_t = min(decay, (1 + t) / (10 + t))`` 与 ``__num_updates__`` 持久化。
    """

    def __init__(self, model: nn.Module, decay: float = 0.9998) -> None:
        if not (0.0 <= decay < 1.0):
            raise ValueError(f"ema decay must be in [0, 1), got {decay}")
        self.decay = float(decay)
        self.num_updates: int = 0
        unwrapped = _unwrap_model(model)
        self.shadow: dict[str, Tensor] = {
            name: param.detach().clone().to(dtype=torch.float32)
            for name, param in unwrapped.named_parameters()
            if param.requires_grad and param.is_floating_point()
        }
        self._base_model = unwrapped

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        unwrapped = _unwrap_model(model)
        t = float(self.num_updates)
        d = min(
            self.decay,
            (EMA_WARMUP_NUMERATOR + t) / (EMA_WARMUP_DENOMINATOR + t),
        )
        for name, param in unwrapped.named_parameters():
            if name in self.shadow:
                self.shadow[name].mul_(d).add_(param.detach().to(dtype=torch.float32), alpha=1.0 - d)
        self.num_updates += 1

    def state_dict(self) -> dict[str, Tensor]:
        out = {k: v.detach().clone() for k, v in self.shadow.items()}
        out["__num_updates__"] = torch.tensor(self.num_updates, dtype=torch.long)
        return out

    def load_state_dict(self, state: dict[str, Tensor]) -> None:
        if "__num_updates__" in state:
            self.num_updates = int(state["__num_updates__"].item())
        else:
            self.num_updates = 0
        for k, v in state.items():
            if k in self.shadow:
                self.shadow[k].copy_(v.to(device=self.shadow[k].device, dtype=torch.float32))

    def eval_model(self) -> nn.Module:
        """返回挂载 EMA 参数并强制注入 ``canonical_eval()`` 的评估模型副本。"""
        ema_copy = copy.deepcopy(self._base_model)
        with torch.no_grad():
            for name, param in ema_copy.named_parameters():
                if name in self.shadow:
                    param.copy_(self.shadow[name].to(device=param.device, dtype=param.dtype))
        if hasattr(ema_copy, "apply_step_schedule"):
            ema_copy.apply_step_schedule(TrainStepSchedule.canonical_eval())
        ema_copy.eval()
        return ema_copy


def soft_target_cross_entropy(logits: Tensor, targets: Tensor) -> Tensor:
    """支持硬标签 ``[B]``（long）与软标签 ``[B, C]``（float）的 FP32 交叉熵。"""
    logits_fp32 = logits.to(dtype=torch.float32)
    if targets.ndim == 1:
        return F.cross_entropy(logits_fp32, targets)
    log_probs = F.log_softmax(logits_fp32, dim=-1)
    return -(targets.to(dtype=torch.float32) * log_probs).sum(dim=-1).mean()


def train_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    images: Tensor,
    targets: Tensor,
    *,
    criterion: Any = soft_target_cross_entropy,
    scaler: torch.amp.GradScaler | None = None,
    nan_guard: NaNGuard | None = None,
    amp_dtype: torch.dtype | None = torch.bfloat16,
    schedule: TrainStepSchedule | None = None,
    max_grad_norm: float = DEFAULT_MAX_GRAD_NORM,
    m_eff: Tensor | None = None,
) -> dict[str, float | bool]:
    """纯任务损失单步训练闭环（默认 BF16 无 GradScaler；兼容 FP16 + GradScaler）。"""
    unwrapped = _unwrap_model(model)
    if nan_guard is not None and getattr(unwrapped, "enable_nan_grad_hooks", False):
        raise ValueError(
            "enable_nan_grad_hooks=True conflicts with NaNGuard; disable one to prevent silent NaN masking"
        )

    if schedule is not None and hasattr(unwrapped, "apply_step_schedule"):
        unwrapped.apply_step_schedule(schedule)

    optimizer.zero_grad(set_to_none=True)

    use_autocast = amp_dtype is not None and images.device.type == "cuda"
    with torch.amp.autocast(
        device_type=images.device.type,
        dtype=amp_dtype,
        enabled=use_autocast,
    ):
        logits = model(images, m_eff=m_eff)

    logits_fp32 = logits.to(dtype=torch.float32)
    loss = criterion(logits_fp32, targets)

    if scaler is not None:
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
    else:
        loss.backward()

    if nan_guard is not None and not nan_guard.is_healthy(loss, model):
        optimizer.zero_grad(set_to_none=True)
        if scaler is not None:
            scaler.update()
        return {
            "loss": float(loss.detach().item()),
            "grad_norm": float("nan"),
            "skipped": True,
        }

    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float(max_grad_norm))

    if scaler is not None:
        scaler.step(optimizer)
        scaler.update()
    else:
        optimizer.step()

    return {
        "loss": float(loss.detach().item()),
        "grad_norm": float(grad_norm.detach().item()),
        "skipped": False,
    }


def _compute_hard_pairwise_iou(is_split: Tensor) -> float:
    """评估 batch 内所有不同图像对 ``(i, j)`` 在二值 ``is_split [B, N_int]`` 上的平均 Jaccard IoU。"""
    bsz = int(is_split.shape[0])
    if bsz < 2:
        return 0.0
    m = is_split.to(dtype=torch.float32)
    inter = torch.matmul(m, m.t())
    area = m.sum(dim=-1)
    union = area.unsqueeze(1) + area.unsqueeze(0) - inter
    iou = torch.where(union > 0.0, inter / union.clamp(min=EPS), torch.ones_like(inter))
    tri = torch.triu(torch.ones(bsz, bsz, device=m.device, dtype=torch.bool), diagonal=1)
    return float(iou[tri].mean().item())


def _compute_depth_stratified_spatial_kl(
    p_split: Tensor,
    internal_depths: Tensor,
) -> float:
    """只读深度分层空间 KL：``∑_l (m_l / m) · KL(q_hat_l ‖ U(4^l))``。"""
    p_bar = p_split.to(dtype=torch.float32).mean(dim=0) if p_split.ndim == 2 else p_split.to(dtype=torch.float32)
    m_total = float(p_bar.sum().item())
    if m_total <= EPS:
        return 0.0
    kl_total = 0.0
    for lv in sorted(set(internal_depths.tolist())):
        mask = internal_depths == lv
        p_l = p_bar[mask]
        m_l = float(p_l.sum().item())
        if m_l <= EPS:
            continue
        q_hat = p_l / m_l
        n_l = int(p_l.numel())
        u_l = 1.0 / float(n_l)
        kl_l = float((q_hat * torch.log((q_hat.clamp(min=EPS)) / u_l)).sum().item())
        kl_total += (m_l / m_total) * max(0.0, kl_l)
    return kl_total


def _max_plus_conv_4(children: list[Tensor], max_k: int) -> Tensor:
    """对 4 个子节点的背包表 ``[B, C_q]`` 做 max-plus 卷积，截取 ``[0..max_k]``。"""
    acc = children[0][:, : max_k + 1]
    neg_inf = -1e30
    for nxt in children[1:]:
        nxt_c = nxt[:, : max_k + 1]
        bsz, l1 = acc.shape
        l2 = nxt_c.shape[1]
        out_len = min(max_k + 1, l1 + l2 - 1)
        out = acc.new_full((bsz, out_len), neg_inf)
        for j in range(l2):
            hi = min(l1, out_len - j)
            if hi <= 0:
                break
            cand = acc[:, :hi] + nxt_c[:, j : j + 1]
            out[:, j : j + hi] = torch.maximum(out[:, j : j + hi], cand)
        acc = out
    return acc


def compute_exact_tree_knapsack_eta_bet(
    sigma_between: Tensor,
    is_split: Tensor,
    level_slices: tuple[tuple[int, int, int], ...],
    m_budget: int,
) -> Tensor:
    """3 阶精确树背包 DP 方差捕获效率 ``η_bet ∈ [0, 1]``（返回 ``[B]`` FP32）。

    节点收益 ``r_u = 4^{-d_u} · σ²_between(u)``；支持默认 ``L_cand = 4``（内部层 ``d=1, 2, 3``）。
    边界 ``m == 0``、``OPT(m) == 0`` 或 ``m == N_active`` 时返回 ``1.0``。
    """
    bsz, n_int = sigma_between.shape
    device = sigma_between.device
    if m_budget <= 0 or m_budget >= n_int or n_int == 0:
        return torch.ones(bsz, device=device, dtype=torch.float32)

    int_slices = level_slices[:-1]
    num_int_levels = len(int_slices)
    r_list: list[Tensor] = []
    for li, (off, cnt, _) in enumerate(int_slices):
        depth = li + 1
        weight = 4.0 ** (-depth)
        r_list.append(sigma_between[:, off : off + cnt].to(dtype=torch.float32) * weight)
    r_all = torch.cat(r_list, dim=1)
    model_gain = (r_all * is_split.to(dtype=torch.float32)).sum(dim=-1)

    neg_inf = -1e30
    dp_by_level: dict[int, Tensor] = {}
    for li in range(num_int_levels - 1, -1, -1):
        _, cnt, side = int_slices[li]
        r_lv = r_list[li]  # [B, cnt]
        if li == num_int_levels - 1:
            # 叶子内部层（d=3）：dp[0]=0, dp[1]=r_u
            dp = r_lv.new_zeros(bsz, cnt, 2)
            dp[:, :, 1] = r_lv
            dp_by_level[li] = dp
        else:
            c_dp = dp_by_level[li + 1]  # [B, c_cnt, cap_c]
            c_side = int_slices[li + 1][2]
            cap_c = c_dp.shape[-1]
            c_grid = c_dp.view(bsz, c_side, c_side, cap_c)
            # [B, side, side, 4, cap_c] -> [B*cnt, cap_c] per child
            c4 = (
                c_grid.view(bsz, side, 2, side, 2, cap_c)
                .permute(0, 1, 3, 2, 4, 5)
                .reshape(bsz * cnt, 4, cap_c)
            )
            max_comb = min(m_budget - 1, 4 * (cap_c - 1))
            comb = _max_plus_conv_4([c4[:, q, :] for q in range(4)], max_comb)
            comb = comb.view(bsz, cnt, -1)
            dp = r_lv.new_full((bsz, cnt, comb.shape[-1] + 1), neg_inf)
            dp[:, :, 0] = 0.0
            dp[:, :, 1:] = r_lv.unsqueeze(-1) + comb
            dp_by_level[li] = dp

    # 根层：对 4 个 d=1 节点做 max-plus 卷积得 OPT(m)
    root_dp = dp_by_level[0]  # [B, 4, cap_1]
    opt_table = _max_plus_conv_4([root_dp[:, q, :] for q in range(root_dp.shape[1])], m_budget)
    if opt_table.shape[1] <= m_budget:
        opt = opt_table[:, -1]
    else:
        opt = opt_table[:, m_budget]

    eta = torch.where(
        opt > EPS,
        (model_gain / (opt + EPS)).clamp(0.0, 1.0),
        torch.ones_like(opt),
    )
    return eta


def eval_step(
    model: nn.Module,
    images: Tensor,
    targets: Tensor,
    *,
    criterion: Any = soft_target_cross_entropy,
    amp_dtype: torch.dtype | None = torch.bfloat16,
    m_eff: Tensor | None = None,
) -> dict[str, Any]:
    """无梯度验证评测（评估前强制注入 ``canonical_eval()`` 并自动恢复训练态）。"""
    was_training = model.training
    unwrapped = _unwrap_model(model)
    try:
        if hasattr(unwrapped, "apply_step_schedule"):
            unwrapped.apply_step_schedule(TrainStepSchedule.canonical_eval())
        model.eval()
        use_autocast = amp_dtype is not None and images.device.type == "cuda"
        with (
            torch.no_grad(),
            torch.amp.autocast(
                device_type=images.device.type,
                dtype=amp_dtype,
                enabled=use_autocast,
            ),
        ):
            logits, stats = model(images, m_eff=m_eff, return_diagnostics=True)

        logits_fp32 = logits.to(dtype=torch.float32)
        loss = criterion(logits_fp32, targets)
        hard_targets = targets if targets.ndim == 1 else targets.argmax(dim=-1)
        preds = logits_fp32.argmax(dim=-1)
        top1 = (preds == hard_targets).to(dtype=torch.float32).mean()
        k_top = min(5, int(logits_fp32.shape[-1]))
        topk_idx = logits_fp32.topk(k_top, dim=-1).indices
        top5 = (topk_idx == hard_targets.unsqueeze(-1)).any(dim=-1).to(dtype=torch.float32).mean()

        bsz = int(images.shape[0])
        num_pairs = bsz * (bsz - 1) // 2

        depth_dist: dict[int, float] = {}
        depth_counts: dict[int, int] = {}
        if stats.selected_depths is not None and stats.selected_depths.numel() > 0:
            valid = stats.selected_depths >= 1
            if bool(valid.any().item()):
                vals = stats.selected_depths[valid]
                max_l = int(getattr(unwrapped, "cand_max_capacity", 4))
                counts_t = torch.bincount(vals.reshape(-1), minlength=max_l + 1)
                total_c = float(counts_t.sum().clamp(min=1).item())
                for idx, cnt in enumerate(counts_t.tolist()):
                    if cnt > 0:
                        depth_counts[idx] = int(cnt)
                        depth_dist[idx] = float(cnt) / total_c

        hard_iou = 0.0
        spatial_kl = 0.0
        eta_bet = 1.0
        p_split_sum: Tensor | None = None
        max_soft_budget_err = 0.0
        cand_grid = getattr(unwrapped, "candidate_grid", None)
        if stats.is_split is not None and stats.is_split.numel() > 0:
            hard_iou = _compute_hard_pairwise_iou(stats.is_split)
            if stats.p_split is not None and cand_grid is not None:
                p_f = stats.p_split.detach().to(dtype=torch.float32)
                p_split_sum = p_f.sum(dim=0).cpu()
                m_target = stats.is_split.to(dtype=torch.float32).sum(dim=-1)
                max_soft_budget_err = float((p_f.sum(dim=-1) - m_target).abs().max().item())
                spatial_kl = _compute_depth_stratified_spatial_kl(
                    stats.p_split, cand_grid.internal_depths
                )
            if stats.sigma_between is not None and cand_grid is not None:
                m_used = int(stats.is_split[0].sum().item())
                eta_t = compute_exact_tree_knapsack_eta_bet(
                    stats.sigma_between,
                    stats.is_split,
                    cand_grid.level_slices,
                    m_used,
                )
                eta_bet = float(eta_t.mean().item())

        n_eff: float | None = None
        if stats.pool_weights is not None:
            pw = stats.pool_weights.to(dtype=torch.float32)  # [B, 4, K]
            n_eff_t = 1.0 / pw.square().sum(dim=-1).clamp(min=EPS)
            n_eff = float(n_eff_t.mean().item())

        return {
            "loss": float(loss.detach().item()),
            "top1": float(top1.detach().item()),
            "top5": float(top5.detach().item()),
            "batch_size": bsz,
            "num_pairs": num_pairs,
            "depth_distribution": depth_dist,
            "depth_counts": depth_counts,
            "hard_pairwise_iou": hard_iou,
            "spatial_kl": spatial_kl,
            "p_split_sum": p_split_sum,
            "max_soft_budget_err": max_soft_budget_err,
            "eta_bet": eta_bet,
            "n_eff": n_eff,
        }
    finally:
        model.train(was_training)


@torch.no_grad()
def extract_model_telemetry(model: nn.Module) -> dict[str, Any]:
    """宿主边界只读内省：提取路由器、平滑核与同伦测度偏置标量快照（零热路径同步）。"""
    unwrapped = _unwrap_model(model)
    snap: dict[str, Any] = {}
    scorer = getattr(unwrapped, "region_scorer", None)
    if scorer is not None:
        snap["depth_bias"] = [
            float(v) for v in scorer.depth_bias.weight.detach().float().squeeze(-1).cpu().tolist()
        ]
        snap["rd_prior_weight"] = float(scorer.rd_prior_weight.detach().float().cpu().item())
    splitter = getattr(unwrapped, "candidate_splitter", None)
    if splitter is not None and hasattr(splitter, "smoother"):
        theta = splitter.smoother.theta.detach().float().cpu()
        snap["smoother_theta"] = [float(v) for v in theta.tolist()]
        a = torch.sigmoid(theta) / 16.0
        snap["smoother_w0"] = float((1.0 - 4.0 * a.sum()).item())
    blocks = getattr(unwrapped, "blocks", None)
    if blocks is not None:
        dmu_means: list[float] = []
        for blk in blocks:
            attn = getattr(blk, "attention", None)
            dmu = getattr(attn, "delta_mu_h", None)
            if dmu is not None:
                dmu_means.append(float(dmu.detach().float().mean().cpu().item()))
        if dmu_means:
            snap["delta_mu_h_mean"] = dmu_means
    return snap


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    *,
    ema: ModelEMA | None = None,
    scheduler: Any = None,
    scaler: torch.amp.GradScaler | None = None,
    epoch: int = 0,
    step: int = 0,
    extra: dict[str, Any] | None = None,
) -> None:
    """保存纯 Tensor / 基础 Python 类型字典 Checkpoint（支持 ``weights_only=True`` 加载）。"""
    unwrapped = _unwrap_model(model)
    config_obj = getattr(unwrapped, "config", None)
    config_dict = (
        dataclasses.asdict(config_obj) if dataclasses.is_dataclass(config_obj) else {}
    )
    payload: dict[str, Any] = {
        "model_state_dict": unwrapped.state_dict(),
        "config": config_dict,
        "epoch": int(epoch),
        "step": int(step),
        "torch_rng_state": torch.get_rng_state(),
        "extra": extra if extra is not None else {},
    }
    if ema is not None:
        payload["ema_state_dict"] = ema.state_dict()
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if scheduler is not None:
        payload["scheduler_state_dict"] = scheduler.state_dict()
    if scaler is not None:
        payload["scaler_state_dict"] = scaler.state_dict()
    if torch.cuda.is_available():
        payload["cuda_rng_state_all"] = torch.cuda.get_rng_state_all()

    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, dest)


def load_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    *,
    ema: ModelEMA | None = None,
    scheduler: Any = None,
    scaler: torch.amp.GradScaler | None = None,
    map_location: str | torch.device = "cpu",
    apply_canonical_eval: bool = True,
) -> dict[str, Any]:
    """以 ``weights_only=True`` 加载 Checkpoint（静态 ``persistent=False`` buffer 由模型初始化重建）。"""
    payload = torch.load(Path(path), map_location=map_location, weights_only=True)
    unwrapped = _unwrap_model(model)
    unwrapped.load_state_dict(payload["model_state_dict"], strict=True)
    if ema is not None and "ema_state_dict" in payload:
        ema.load_state_dict(payload["ema_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in payload:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    if scheduler is not None and "scheduler_state_dict" in payload:
        scheduler.load_state_dict(payload["scheduler_state_dict"])
    if scaler is not None and "scaler_state_dict" in payload:
        scaler.load_state_dict(payload["scaler_state_dict"])
    if "torch_rng_state" in payload:
        torch.set_rng_state(payload["torch_rng_state"].cpu())
    if torch.cuda.is_available() and "cuda_rng_state_all" in payload:
        torch.cuda.set_rng_state_all([s.cpu() for s in payload["cuda_rng_state_all"]])
    if apply_canonical_eval and hasattr(unwrapped, "apply_step_schedule"):
        unwrapped.apply_step_schedule(TrainStepSchedule.canonical_eval())
    return {
        "epoch": int(payload.get("epoch", 0)),
        "step": int(payload.get("step", 0)),
        "config": dict(payload.get("config", {})),
        "extra": payload.get("extra", {}),
    }


__all__ = [
    "ModelEMA",
    "TrainConfig",
    "TrainStepSchedule",
    "build_param_groups",
    "build_warmup_cosine_scheduler",
    "compute_exact_tree_knapsack_eta_bet",
    "configure_cuda",
    "derive_step_schedule",
    "eval_step",
    "extract_model_telemetry",
    "fractal_grad_scaler",
    "load_checkpoint",
    "save_checkpoint",
    "soft_target_cross_entropy",
    "train_step",
]
