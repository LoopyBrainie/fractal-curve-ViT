"""训练数值契约。

``set_temperature(t) = max(t, 0.3)``。
GradScaler 使用 ``init_scale=2048``、``growth_interval=500``、``backoff_factor=0.5``。
"""

from __future__ import annotations

import torch

from fractal_curve_vit.core.constants import HMFT_K_HARD_GLOBAL_POOL, splitter_temperature
from fractal_curve_vit.models.hilbert_splitter import HilbertOptimalSplitter
from fractal_curve_vit.training import fractal_grad_scaler


def test_set_temperature_respects_floor_and_schedule() -> None:
    splitter = HilbertOptimalSplitter(k=HMFT_K_HARD_GLOBAL_POOL)
    torch.testing.assert_close(splitter.set_temperature(0.1), torch.tensor(0.3))
    scheduled = splitter.set_temperature(splitter_temperature(0.0))
    torch.testing.assert_close(scheduled, torch.tensor(1.0))
    assert splitter.temperature == 1.0 or torch.equal(
        torch.as_tensor(splitter.temperature), torch.tensor(1.0)
    )


def test_grad_scaler_uses_documented_amp_constants() -> None:
    scaler = fractal_grad_scaler(device="cpu")
    assert scaler is not None
    assert float(scaler.get_scale()) == 2048.0
    assert scaler.get_growth_interval() == 500
    assert scaler.get_backoff_factor() == 0.5
    assert fractal_grad_scaler(enabled=False) is None
