"""SafeSoftplus。

``SCALE_CLAMP_BOUND = 15`` 是 softplus 输出上界。
``softplus(15) ≈ 1e-6`` 与函数定义矛盾，不作为契约。
大正数不能溢出，小输入必须等于普通 softplus。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from fractal_curve_vit.core.constants import SCALE_CLAMP_BOUND
from fractal_curve_vit.core.numerical_stability import SafeSoftplus


def test_output_matches_softplus_below_bound_and_never_exceeds_it() -> None:
    assert SCALE_CLAMP_BOUND == 15.0
    layer = SafeSoftplus()
    small = torch.tensor([-4.0, 0.0, 1.3133, 2.0], requires_grad=True)
    got = layer(small)
    torch.testing.assert_close(got, F.softplus(small), atol=1e-6, rtol=1e-6)
    assert got[2] > 1.0

    huge = torch.tensor([15.0, 40.0, 80.0])
    capped = layer(huge)
    assert torch.isfinite(capped).all()
    assert torch.all(capped <= SCALE_CLAMP_BOUND)
    torch.testing.assert_close(capped, torch.full((3,), SCALE_CLAMP_BOUND))

    got.sum().backward()
    assert small.grad is not None
    assert torch.isfinite(small.grad).all()
