"""训练数值设置与最小闭环工具。

包含：
- ``fractal_grad_scaler``: 使用 ``core/constants.py`` 锁定的 GradScaler 常量（2048 / 500 / 0.5）。
- ``configure_cuda``: CUDA TF32 / cuDNN benchmark 开关。
- ``build_param_groups``: 优化器权重衰减分组。
- ``build_warmup_cosine_scheduler``: Warmup + Cosine 学习率调度器。
- ``train_step``: 单步闭环（解包 DDP/compile、温度 buffer 就地退火、AMP 前向、FP32 损失、NaNGuard 互斥检查、自动读取 LR 动态梯度裁剪、scaler 更新）。
- ``eval_step``: 无梯度验证评测（Top-1 / Top-5 / 诊断边界 depth_distribution，自动恢复 training 状态）。
- ``save_checkpoint`` / ``load_checkpoint``: 纯张量/基础类型字典（``weights_only=True`` 安全）。
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.optim.lr_scheduler import LambdaLR

from fractal_curve_vit.core.constants import (
    GRAD_CLIP_BASE_LR,
    GRAD_SCALER_BACKOFF_FACTOR,
    GRAD_SCALER_GROWTH_INTERVAL,
    GRAD_SCALER_INIT_SCALE,
    dynamic_grad_clip_norm,
    splitter_temperature,
)
from fractal_curve_vit.core.measure_auxiliary_loss import (
    R12AuxLoss,
    batch_depth_distribution,
    soft_depth_distribution,
)
from fractal_curve_vit.utils.nan_guard import NaNGuard

_NO_DECAY_SUBSTRINGS = (
    "cls_token",
    "delta_theta",
    "_residual_gate",
    "depth_bias",
    "smoother.conv.weight",
)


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


def build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_steps: int = 0,
    min_lr_ratio: float = 0.01,
) -> LambdaLR:
    """构造线性 Warmup + 余弦退火 ``LambdaLR`` 调度器。"""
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
    current_lr: float | None = None,
    base_lr: float = GRAD_CLIP_BASE_LR,
) -> dict[str, float | bool]:
    """执行单次前反向训练步（FP32 计算 ``criterion`` 与 ``aux_loss``，兼容 DDP/``torch.compile``）。"""
    unwrapped = _unwrap_model(model)
    if nan_guard is not None and getattr(unwrapped, "enable_nan_grad_hooks", False):
        raise ValueError(
            "enable_nan_grad_hooks=True conflicts with NaNGuard; disable one to prevent silent NaN masking"
        )

    temp_t = splitter_temperature(progress)
    splitter = getattr(unwrapped, "candidate_splitter", None)
    if splitter is not None and hasattr(splitter, "set_temperature"):
        splitter.set_temperature(temp_t)
        temp = float(splitter.temperature.detach().item())
    else:
        temp = float(temp_t.item())

    resolved_lr = float(optimizer.param_groups[0]["lr"]) if current_lr is None else float(current_lr)

    optimizer.zero_grad(set_to_none=True)

    use_autocast = amp_dtype is not None
    with torch.amp.autocast(
        device_type=images.device.type,
        dtype=amp_dtype,
        enabled=use_autocast,
    ):
        stats = model(images)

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

    max_norm = float(dynamic_grad_clip_norm(resolved_lr, base_lr).item())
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


def eval_step(
    model: nn.Module,
    images: Tensor,
    targets: Tensor,
    *,
    criterion: Any = F.cross_entropy,
    amp_dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    """无梯度验证步（rank-local 指标；诊断边界汇总 ``depth_distribution``，自动恢复训练态）。"""
    was_training = model.training
    unwrapped = _unwrap_model(model)
    try:
        model.eval()
        use_autocast = amp_dtype is not None
        with (
            torch.no_grad(),
            torch.amp.autocast(
                device_type=images.device.type,
                dtype=amp_dtype,
                enabled=use_autocast,
            ),
        ):
            stats = model(images)

        logits_fp32 = stats.logits.to(dtype=torch.float32)
        loss = criterion(logits_fp32, targets)
        preds = logits_fp32.argmax(dim=-1)
        top1 = (preds == targets).to(dtype=torch.float32).mean()
        k_top = min(5, int(logits_fp32.shape[-1]))
        topk_idx = logits_fp32.topk(k_top, dim=-1).indices
        top5 = (topk_idx == targets.unsqueeze(-1)).any(dim=-1).to(dtype=torch.float32).mean()

        depth_dist: dict[int, float] = {}
        selected_depths = getattr(stats, "selected_depths", None)
        if selected_depths is not None and selected_depths.numel() > 0:
            max_level = int(getattr(unwrapped, "level_capacity", 0))
            hist = batch_depth_distribution(selected_depths, max_level=max_level)
            depth_dist = {
                depth_idx: float(prob)
                for depth_idx, prob in enumerate(hist.tolist())
                if prob > 0.0
            }

        return {
            "loss": float(loss.detach().item()),
            "top1": float(top1.detach().item()),
            "top5": float(top5.detach().item()),
            "depth_distribution": depth_dist,
        }
    finally:
        model.train(was_training)


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    *,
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
    scheduler: Any = None,
    scaler: torch.amp.GradScaler | None = None,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    """以 ``weights_only=True`` 加载 Checkpoint 并恢复模型、优化器、调度器、scaler 与 RNG 状态。"""
    payload = torch.load(Path(path), map_location=map_location, weights_only=True)
    unwrapped = _unwrap_model(model)
    unwrapped.load_state_dict(payload["model_state_dict"])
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
    return {
        "epoch": int(payload.get("epoch", 0)),
        "step": int(payload.get("step", 0)),
        "config": dict(payload.get("config", {})),
        "extra": payload.get("extra", {}),
    }


__all__ = [
    "build_param_groups",
    "build_warmup_cosine_scheduler",
    "configure_cuda",
    "eval_step",
    "fractal_grad_scaler",
    "load_checkpoint",
    "save_checkpoint",
    "train_step",
]
