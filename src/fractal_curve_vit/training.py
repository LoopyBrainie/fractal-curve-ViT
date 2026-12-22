"""训练数值设置。

GradScaler 的三个常数来自文档，不使用 PyTorch 默认的 65536 / 2000。
默认设备跟随 AMP 的 CUDA scaler。测试或 CPU 运行可以显式传入 device。
"""

from __future__ import annotations

import torch

INIT_SCALE = 2048.0
GROWTH_INTERVAL = 500
BACKOFF_FACTOR = 0.5


def fractal_grad_scaler(
    enabled: bool = True,
    device: str | None = None,
) -> torch.amp.GradScaler | None:
    """``init_scale=2048``，``growth_interval=500``，``backoff_factor=0.5``。"""
    if not enabled:
        return None
    kwargs = {
        "init_scale": INIT_SCALE,
        "growth_interval": GROWTH_INTERVAL,
        "backoff_factor": BACKOFF_FACTOR,
        "enabled": True,
    }
    if device is None:
        return torch.amp.GradScaler(**kwargs)
    return torch.amp.GradScaler(device, **kwargs)


def configure_cuda() -> None:
    """打开文档 §4.4 的三条 CUDA 开关。没有 CUDA 时不改全局状态。"""
    if not torch.cuda.is_available():
        return
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True


__all__ = [
    "BACKOFF_FACTOR",
    "GROWTH_INTERVAL",
    "INIT_SCALE",
    "configure_cuda",
    "fractal_grad_scaler",
]
