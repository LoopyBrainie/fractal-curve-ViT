"""Splitter 温度的线性退火。

    T(t) = 1.0 + (0.3 - 1.0) * t
    T_safe = max(T, 0.3)

t 可以是张量。结果不低于 ``TEMPERATURE_MIN``。
"""

from __future__ import annotations

import torch

from fractal_curve_vit.core.constants import splitter_temperature


def test_linear_schedule_endpoints_and_midpoint() -> None:
    torch.testing.assert_close(splitter_temperature(0.0), torch.tensor(1.0))
    torch.testing.assert_close(splitter_temperature(1.0), torch.tensor(0.3))
    torch.testing.assert_close(splitter_temperature(0.5), torch.tensor(0.65))
    progress = torch.tensor([0.0, 0.5, 1.0])
    torch.testing.assert_close(splitter_temperature(progress), torch.tensor([1.0, 0.65, 0.3]))
    torch.testing.assert_close(splitter_temperature(-1.0), torch.tensor(1.0))
    torch.testing.assert_close(splitter_temperature(2.0), torch.tensor(0.3))
