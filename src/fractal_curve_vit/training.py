"""训练数值设置与最小闭环工具。

包含：
- ``fractal_grad_scaler``: 使用 ``core/constants.py`` 锁定的 GradScaler 常量（2048 / 500 / 0.5）。
- ``configure_cuda``: CUDA TF32 / cuDNN benchmark 开关。
- ``build_param_groups``: 优化器权重衰减分组。
- ``train_step``: 单步闭环（温度退火、AMP 前向、FP32 损失、NaNGuard、动态梯度裁剪、scaler 更新）。
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from fractal_curve_vit.core.constants import (
    GRAD_CLIP_BASE_LR,
    GRAD_SCALER_BACKOFF_FACTOR,
    GRAD_SCALER_GROWTH_INTERVAL,
    GRAD_SCALER_INIT_SCALE,
    dynamic_grad_clip_norm,
    splitter_temperature,
)
from fractal_curve_vit.core.measure_auxiliary_loss import R12AuxLoss, soft_depth_distribution
from fractal_curve_vit.utils.nan_guard import NaNGuard

_NO_DECAY_SUBSTRINGS = (
    "cls_token",
    "delta_theta",
    "_residual_gate",
    "depth_bias",
    "smoother.conv.weight",
)


def fractal_grad_scaler(
    enabled: bool = True,
    device: str | None = None,
) -> torch.amp.GradScaler | None:
    """使用 ``GRAD_SCALER_INIT_SCALE / GROWTH_INTERVAL / BACKOFF_FACTOR`` 构造 GradScaler。"""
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
    """打开三条 CUDA 开关。没有 CUDA 时不改全局状态。"""
    if not torch.cuda.is_available():
        return
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True


def _is_no_decay(name: str, param: nn.Parameter) -> bool:
    if param.ndim < 2 or name.endswith(".bias"):
        return True
    return any(token in name for token in _NO_DECAY_SUBSTRINGS)


def build_param_groups(
    model: nn.Module,
    weight_decay: float = 0.05,
) -> list[dict[str, Any]]:
    """按参数类型拆分 weight_decay / no_decay 两组（仅返回非空组）。"""
    decay: list[nn.Parameter] = []
    no_decay: list[nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if _is_no_decay(name, param):
            no_decay.append(param)
        else:
            decay.append(param)
    groups: list[dict[str, Any]] = []
    if decay:
        groups.append({"params": decay, "weight_decay": float(weight_decay)})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    return groups


def train_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    images: Tensor,
    targets: Tensor,
    *,
    criterion: Any = F.cross_entropy,
    aux_loss: R12AuxLoss | None = None,
    scaler: torch.amp.GradScaler | None = None,
    nan_guard: NaNGuard | None = None,
    amp_dtype: torch.dtype | None = None,
    progress: float = 0.0,
    current_lr: float = GRAD_CLIP_BASE_LR,
    base_lr: float = GRAD_CLIP_BASE_LR,
) -> dict[str, float | bool]:
    """执行单次前反向训练步（FP32 计算 ``criterion`` 与 ``aux_loss``，零 host sync 探测）。"""
    temp = float(splitter_temperature(progress).item())
    splitter = getattr(model, "candidate_splitter", None)
    if splitter is not None and hasattr(splitter, "set_temperature"):
        splitter.set_temperature(temp)

    optimizer.zero_grad(set_to_none=True)

    use_autocast = amp_dtype is not None
    with torch.amp.autocast(
        device_type=images.device.type,
        dtype=amp_dtype,
        enabled=use_autocast,
    ):
        stats = model.forward_image_adaptive(images)

    # 严格在 autocast 外部以 FP32 计算任务损失与 R12 辅助损失
    logits_fp32 = stats.logits.to(dtype=torch.float32)
    task_loss = criterion(logits_fp32, targets)

    r12_term = task_loss.new_zeros(())
    aux_out = stats.auxiliary_outputs
    if aux_loss is not None and isinstance(aux_out, dict):
        cand_scores = aux_out["candidate_scores"].to(dtype=torch.float32)
        soft_probs = aux_out["soft_probs"].to(dtype=torch.float32)
        parent_idx = aux_out["parent_idx"]
        child_idx = aux_out["child_idx"]
        cand_depths = aux_out["candidate_depths"]
        active_min_level = aux_out["active_min_level"]
        active_max_t = aux_out["active_max_level"]
        cand_max_cap = aux_out["cand_max_capacity"]
        active_cand_mask = aux_out["active_cand_mask"]
        active_edge_mask = aux_out["active_edge_mask"]
        if cand_depths.ndim == 1:
            cand_depths = cand_depths.unsqueeze(0).expand(soft_probs.shape[0], -1)
        parent_scores = cand_scores[:, parent_idx]
        child_scores = cand_scores[:, child_idx]
        p_batch = soft_depth_distribution(
            soft_probs,
            cand_depths,
            max_level=cand_max_cap,
            min_level=active_min_level,
            active_max_t=active_max_t,
            active_cand_mask=active_cand_mask,
        )
        r12_term = aux_loss(
            parent_scores,
            child_scores,
            p_batch,
            active_max_t=active_max_t,
            edge_mask=active_edge_mask,
        )

    total_loss = task_loss + r12_term

    if scaler is not None:
        scaler.scale(total_loss).backward()
        scaler.unscale_(optimizer)
    else:
        total_loss.backward()

    if nan_guard is not None and not nan_guard.is_healthy(total_loss, model):
        optimizer.zero_grad(set_to_none=True)
        if scaler is not None:
            scaler.update()
        return {
            "loss": float(total_loss.detach().item()),
            "task_loss": float(task_loss.detach().item()),
            "aux_loss": float(r12_term.detach().item()),
            "grad_norm": float("nan"),
            "skipped": True,
            "temperature": temp,
        }

    max_norm = float(dynamic_grad_clip_norm(current_lr, base_lr).item())
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)

    if scaler is not None:
        scaler.step(optimizer)
        scaler.update()
    else:
        optimizer.step()

    return {
        "loss": float(total_loss.detach().item()),
        "task_loss": float(task_loss.detach().item()),
        "aux_loss": float(r12_term.detach().item()),
        "grad_norm": float(grad_norm.detach().item()),
        "skipped": False,
        "temperature": temp,
    }


__all__ = [
    "build_param_groups",
    "configure_cuda",
    "fractal_grad_scaler",
    "train_step",
]
