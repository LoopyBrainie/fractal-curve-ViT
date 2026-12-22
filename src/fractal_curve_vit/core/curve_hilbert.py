"""方形 2 的幂 Hilbert 距离。

正变换从高位到低位累积::

    d += s^2 * ((3 * rx) XOR ry)
    rx, ry 是当前工作坐标的第 log2(s) 位
    ry == 0 时先按 rx 翻转，再交换 x 与 y

逆变换从低位到高位提取同一对位，先旋转已累积坐标，再加 ``s * (rx, ry)``。
批量入口是唯一实现；标量入口只包一层，避免两套公式漂移。
阶数 n 是 Python int，位循环次数是 log2(n)，不读取张量值。
"""

from __future__ import annotations

import torch


def _is_power_of_2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _require_power_of_two(n: int) -> None:
    if not _is_power_of_2(n):
        raise ValueError(f"n must be a power of 2, got {n}")


class HilbertCurve:
    """n×n Hilbert 曲线，n 必须是 2 的幂。"""

    @staticmethod
    def xy_to_d_batch(n: int, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """点态 Hilbert 距离，输出与 ``x`` 同形。"""
        _require_power_of_two(n)
        if x.shape != y.shape:
            raise ValueError(
                f"x and y must share a shape, got {tuple(x.shape)} and {tuple(y.shape)}"
            )
        x_work = x.to(dtype=torch.long).clone()
        y_work = y.to(dtype=torch.long).clone()
        distance = torch.zeros_like(x_work)
        for k in reversed(range(n.bit_length() - 1)):
            step = 1 << k
            rx = ((x_work & step) > 0).to(dtype=torch.long)
            ry = ((y_work & step) > 0).to(dtype=torch.long)
            distance = distance + (1 << (2 * k)) * ((3 * rx) ^ ry)
            rotate = ry == 0
            flip = (rx == 1) & rotate
            x_work = torch.where(flip, step - 1 - x_work, x_work)
            y_work = torch.where(flip, step - 1 - y_work, y_work)
            x_work, y_work = (
                torch.where(rotate, y_work, x_work),
                torch.where(rotate, x_work, y_work),
            )
        return distance

    @staticmethod
    def d_to_xy_batch(n: int, distance: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """点态逆变换，两个输出都与 ``distance`` 同形。"""
        _require_power_of_two(n)
        remaining = distance.to(dtype=torch.long).clone()
        x = torch.zeros_like(remaining)
        y = torch.zeros_like(remaining)
        for k in range(n.bit_length() - 1):
            step = 1 << k
            rx = 1 & (remaining >> 1)
            ry = 1 & (remaining ^ rx)
            rotate = ry == 0
            flip = (rx == 1) & rotate
            x = torch.where(flip, step - 1 - x, x)
            y = torch.where(flip, step - 1 - y, y)
            x, y = torch.where(rotate, y, x), torch.where(rotate, x, y)
            x = x + step * rx
            y = y + step * ry
            remaining = remaining >> 2
        return x, y

    @staticmethod
    def xy_to_d(n: int, x: int, y: int) -> int:
        distance = HilbertCurve.xy_to_d_batch(n, torch.tensor([x]), torch.tensor([y]))
        return int(distance.reshape(-1)[0])

    @staticmethod
    def d_to_xy(n: int, distance: int) -> tuple[int, int]:
        x, y = HilbertCurve.d_to_xy_batch(n, torch.tensor([distance]))
        return int(x.reshape(-1)[0]), int(y.reshape(-1)[0])


def xy_to_hilbert_distance(n: int, x: int, y: int) -> int:
    return HilbertCurve.xy_to_d(n, x, y)


def hilbert_distance_to_xy(n: int, distance: int) -> tuple[int, int]:
    return HilbertCurve.d_to_xy(n, distance)


__all__ = [
    "HilbertCurve",
    "hilbert_distance_to_xy",
    "xy_to_hilbert_distance",
]
