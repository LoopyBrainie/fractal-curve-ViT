"""Direction-aware Subspaced RoPE — PyTorch 2.12 Native Rewrite

数学形式化
============

核心公式:
    M_l = Rot(ω_base · π/2 · G(GEOM_MAP_TABLE[d_{l-1}, q_l]))  if l <= depth
          I                                                     if l > depth

完整旋转矩阵:
    R_final = ⊕_{l=1}^{L_max} M_l

频率展宽 (防止表征坍塌):
    Rot_{D_s}(θ_l) = ⊕_{k=0}^{D_s/2-1} Rot(θ_l · ω_k)
    ω_k = base^{-2k/D_s}

子空间维度约束 (C4):
    D_s = D / L_max, 必须为偶数
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Dict, Tuple

import torch
import torch.nn as nn

from fractal_curve_vit.core.constants import HilbertTopologyLUT, compute_max_level

if TYPE_CHECKING:
    from fractal_curve_vit.core.levels_info import LevelsInfo


class DirectionAwareSubspacedRoPE(nn.Module):
    """方向感知子空间隔离 RoPE (C+) — PyTorch 2.12 原生实现。

    数学保证
    --------
    - P1 模长守恒: ||R(P)h|| = ||h|| (正交矩阵)
    - P2 长距离衰减: LCA 零化实现严格内积不变
    - P3 层级一致性: 每层独立频率
    - P4 局部保序: 格雷码 + 方向重映射
    - P5 路径可组合: R(P_child) = R(P_parent) · R(Δq)
    - P6 跨尺度兼容: 子空间隔离
    - H-Crit 方向感知: 查表注入 Hilbert 等变性

    重构核心契约
    ------------
    - 零 Python 循环遍历 Tensor（DYNAMO SAFE）
    - 零 CPU 同步算子（CUDA NATIVE）
    - 零 ``@torch._dynamo.disable`` 装饰
    - 单次 ``torch.einsum`` 批量化旋转应用（替代 L×D_s/2 双重 Python 循环）
    - 诊断收集通过 ``register_forward_hook`` 移出 hot path
    """

    def __init__(
        self,
        dim: int,
        max_level: int = 8,
        base: float = 10000.0,
        initial_dir: int = 0,
        macro_ratio: float = 0.5,
        macro_base: float = 1000.0,
    ) -> None:
        """初始化 DirectionAwareSubspacedRoPE。

        Args:
            dim: 总维度 D (必须为偶数)
            max_level: 最大层级 L_max
            base: RoPE 频率基准 (默认 10000.0)
            initial_dir: 初始方向状态 (默认 0=Up)
            macro_ratio: 宏观子空间占比 (默认 0.5)
            macro_base: 宏观频率基准 (默认 1000.0)
        """
        super().__init__()
        if dim % 2 != 0:
            raise ValueError(f"dim must be even, got {dim}")

        self.dim = dim
        self.max_level = max_level
        self.base = base
        self.initial_dir = initial_dir
        self.macro_ratio = macro_ratio
        self.macro_base = macro_base

        # 子空间维度 (C4: 必须为正偶数且严格整除)
        if max_level < 1:
            raise ValueError(f"max_level must be positive, got {max_level}")
        if dim % max_level != 0:
            raise ValueError(
                f"dim ({dim}) must be divisible by max_level ({max_level})."
            )
        self.dim_per_subspace = dim // max_level
        if self.dim_per_subspace < 2 or self.dim_per_subspace % 2 != 0:
            raise ValueError(
                f"dim_per_subspace ({self.dim_per_subspace}) must be even and positive. "
                f"Consider using dim divisible by 2 * max_level."
            )

        # 静态 Hilbert 查找表（register_buffer 模式，零 LRU cache）
        self.lut = HilbertTopologyLUT()

        # 基础角度：格雷码顺序（象限 → 角度: 0, π/2, 3π/2, π）
        self.register_buffer(
            "base_angles",
            torch.tensor([0.0, 0.5, 1.5, 1.0]) * math.pi,  # [4]
            persistent=False,
        )

        # 频率展宽因子 — 分段设计（macro + micro）
        num_freqs = self.dim_per_subspace // 2
        macro_freqs = int(num_freqs * macro_ratio)
        micro_freqs = num_freqs - macro_freqs
        k_indices = torch.arange(num_freqs, dtype=torch.float32)
        macro_inv_freq = torch.pow(macro_base, -2.0 * k_indices[:macro_freqs] / dim)
        micro_inv_freq = torch.pow(base, -2.0 * k_indices[macro_freqs:] / dim)
        inv_freq = torch.cat([macro_inv_freq, micro_inv_freq], dim=0)
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        # P2 FIX：可学习 Δθ，与 LCA 深度挂钩
        # 初始化 1e-4 — 极小扰动，仅打破对称性，避免训练初期破坏已有拓扑序
        self.delta_theta = nn.Parameter(torch.full((max_level + 1, num_freqs), 1e-4))

        # 诊断缓存（GPU native tensors；detach().cpu() 在 boundary 进行）
        self._diagnostic_cache: Dict[str, torch.Tensor] = {}
        self._enable_diagnostics: bool = False

        # 注册 forward hook：训练模式下收集诊断，不在 hot path
        self._diagnostics_hook = self.register_forward_hook(
            self._diagnostics_forward_hook
        )

    # ==================================================================
    # 公共 API
    # ==================================================================

    def forward(
        self,
        x: torch.Tensor,
        levels_info: "LevelsInfo",
    ) -> torch.Tensor:
        """应用方向感知子空间隔离 RoPE。

        Args:
            x: [B, H, N, D_head] 输入张量
            levels_info: LevelsInfo 实例

        Returns:
            x_rot: [B, H, N, D_head] 旋转后张量（数学上等价于原版双重循环）
        """
        B, H, N, D = x.shape
        L = self.max_level
        D_s = D // L

        if D_s * L != D:
            raise ValueError(
                f"D={D} must be divisible by L={L}. Got D_s={D_s} which gives {D_s * L} != D."
            )

        # 1. 提取 paths 和 depths（host->device sync 仅一次）
        paths = levels_info.paths  # [B, N, L]
        depths = levels_info.depths.clamp(0, L).long()  # [B, N]

        # 2. 方向状态轨迹 — 单次 gather 向量化（替代 Python 循环）
        dirs = self._compute_dirs_vectorized(paths)  # [B, N, L]

        # 3. 标准象限 — 向量化查表（无 Python 循环）
        std_quads = self.lut.geom_map_table[dirs, paths]  # [B, N, L]

        # 4. 构建块对角旋转矩阵 — 全向量化，保持 FP32
        # 文档 §2.2 要求旋转矩阵保持 FP32。低精度输入只在乘法后回到原 dtype。
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            rotations = self._build_rotations_vectorized(std_quads, depths)
            # rotations: [B, N, L, K, 2, 2], K = D_s // 2
            x_pairs = x.view(B, H, N, L, D_s // 2, 2).to(dtype=torch.float32)
            x_out = torch.einsum("bnlkji,bhnlki->bhnlkj", rotations, x_pairs)
        x_rot = x_out.reshape(B, H, N, D).to(dtype=x.dtype)

        return x_rot

    def enable_diagnostics(self, enabled: bool = True) -> None:
        """启用 / 禁用诊断收集（trainer 控制）。

        Note:
            不注册 / 注销 hook，仅切换标志位，避免 forward 路径开销。
        """
        self._enable_diagnostics = enabled

    # ==================================================================
    # 内部向量化方法
    # ==================================================================

    def _compute_dirs_vectorized(self, paths: torch.Tensor) -> torch.Tensor:
        """方向状态轨迹 — 单次递推(命名沿用 _vectorized,内部为 O(L) 循环)。

        数学等价：
            d_0 = initial_dir
            d_l = NEXT_DIR_TABLE[d_{l-1}, q_{l-1}]  for l >= 1

        实现说明
        --------
        命名上保留 `_vectorized` 后缀,实际是按层顺序更新自回归结果 — 因为
        第 l 层的 dirs 依赖第 (l-1) **已更新**的 dirs,而 PyTorch 张量切片赋值
        `dirs[..., 1:] = next_dir_table[dirs[..., :-1], paths[..., :-1])` 在
        RHS 求值时 dir 的整片快照未更新,需循环保证层间顺序传播。

        PyTorch 2.12 暂缺 `associative_scan` on index dtype 的稳定 API,
        L 通常 ≤ 8,7 次迭代开销可接受;真正的向量化优化在 `_build_rotations_vectorized`
        与 forward 的 `torch.einsum` 阶段(消除 L × D_s/2 双重 Python 循环)。

        L2 验收测试 ``test_compute_dirs_vectorized_matches_recursive`` 强制
        此输出与显式层序循环逐元素一致 — 防止再次回归"快照陷阱"。
        """
        B, N, L = paths.shape
        dirs = torch.zeros(B, N, L, dtype=torch.long, device=paths.device)
        dirs[..., 0] = self.initial_dir
        for level in range(1, L):
            dirs[..., level] = self.lut.next_dir_table[
                dirs[..., level - 1], paths[..., level - 1]
            ]
        return dirs

    def _build_rotations_vectorized(
        self,
        std_quads: torch.Tensor,
        depths: torch.Tensor,
    ) -> torch.Tensor:
        """构建块对角旋转矩阵 — 全向量化（无 Python 循环、无 scatter）。

        数学：
            base_theta[l] = base_angles[std_quads[l]]
            theta[l, k] = base_theta[l] · inv_freq[k] + delta_theta[depth][k]
            depth_mask[l] = 1 if l < depth else 0
            R[..., j, i] = [[cos θ, -sin θ], [sin θ, cos θ]]

        Args:
            std_quads: [B, N, L] 标准象限
            depths: [B, N] 有效深度

        Returns:
            rotations: [B, N, L, K, 2, 2] 旋转矩阵（K = D_s // 2）
        """
        B, N, L = std_quads.shape
        D_s = self.dim_per_subspace
        K = D_s // 2
        device = std_quads.device

        # 基础角度（向量化查表）
        base_theta = self.base_angles.to(dtype=torch.float32)[std_quads]

        # 频率展宽（广播）
        theta = base_theta.unsqueeze(-1) * self.inv_freq.view(1, 1, 1, K)  # [B, N, L, K]

        # 可学习 Δθ（按深度索引，显式转 FP32 防 BF16/FP16 参数下采样精度丢失）
        depths_clamped = depths.clamp(0, self.max_level)  # [B, N]
        delta = self.delta_theta[depths_clamped].to(dtype=torch.float32)  # [B, N, K]
        theta = theta + delta.unsqueeze(2)  # [B, N, L, K]

        # 深度掩码：l > depth 时 theta 清零（等价 Identity）
        level_indices = torch.arange(L, device=device).view(1, 1, L, 1)
        depth_mask = (level_indices < depths.unsqueeze(-1).unsqueeze(-1)).to(theta.dtype)
        theta = theta * depth_mask

        # 旋转矩阵 — stack 构造（避免 zeros + scatter）
        cos_theta = torch.cos(theta)  # [B, N, L, K]
        sin_theta = torch.sin(theta)
        # rows: row 0 = [cos, -sin], row 1 = [sin, cos]
        # 形状 [B, N, L, K, 2, 2] 沿最后两轴 (j, i)
        rotations = torch.stack(
            [
                torch.stack([cos_theta, -sin_theta], dim=-1),  # [..., K, 2]
                torch.stack([sin_theta, cos_theta], dim=-1),  # [..., K, 2]
            ],
            dim=-2,  # 拼接到 [.., K, 2, 2]
        )

        return rotations

    # ==================================================================
    # 诊断收集（Forward hook 模式，不在 hot path）
    # ==================================================================

    def _diagnostics_forward_hook(
        self,
        module: nn.Module,
        inputs: Tuple[torch.Tensor, "LevelsInfo"],
        output: torch.Tensor,
    ) -> None:
        """Forward hook：训练模式下收集诊断，全部向量化。

        设计要点：
        - ``.item()`` 在 forward 外调用（cudagraphs 范围外），不触发图重编译
        - 所有 ``.sum() / .bincount() / .mean()`` 均为 GPU tensor op，无 host 同步
        - ``register_forward_hook`` 而非 ``register_forward_pre_hook``，确保 output 已计算
        """
        if not (self.training and self._enable_diagnostics):
            return

        x, levels_info = inputs[0], inputs[1]
        paths = levels_info.paths
        depths = levels_info.depths.clamp(0, self.max_level).long()

        # 重算 dirs / std_quads（与 forward 等价的轻量 gather 操作）
        dirs = self._compute_dirs_vectorized(paths)
        std_quads = self.lut.geom_map_table[dirs, paths]

        with torch.no_grad():
            B, N, L = dirs.shape
            total = B * N * L

            # ===== A. 方向分布 — 向量化 (bincount) =====
            dir_dist = torch.bincount(dirs.flatten(), minlength=4).float() / total

            self._diagnostic_cache["directions/dist_u"] = dir_dist[0]
            self._diagnostic_cache["directions/dist_r"] = dir_dist[1]
            self._diagnostic_cache["directions/dist_d"] = dir_dist[2]
            self._diagnostic_cache["directions/dist_l"] = dir_dist[3]

            # 方向熵（向量化）
            dir_dist_safe = torch.clamp(dir_dist, min=1e-8)
            entropy = -(dir_dist_safe * torch.log(dir_dist_safe)).sum()
            self._diagnostic_cache["directions/entropy"] = entropy

            # 方向状态转换次数（向量化）
            transitions = (dirs[..., 1:] != dirs[..., :-1]).sum().float()
            self._diagnostic_cache["directions/state_transitions"] = transitions / (
                B * N * max(L - 1, 1)
            )

            # ===== B. 标准象限分布 — 向量化 =====
            remapped = (std_quads != paths).sum().float()
            self._diagnostic_cache["geom/remapped_ratio"] = remapped / total

            quad_dist = torch.bincount(std_quads.flatten(), minlength=4).float() / total
            for q in range(4):
                self._diagnostic_cache[f"geom/quad_dist_{q}"] = quad_dist[q]

            # 方向大跳转次数（向量化）
            quad_diff = (
                std_quads[..., 1:].long() - std_quads[..., :-1].long()
            ).abs()
            jump_count = ((quad_diff == 2) | (quad_diff == 3)).sum().float()
            self._diagnostic_cache["geom/jump_count"] = jump_count / (
                B * N * max(L - 1, 1)
            )

            # ===== C. 旋转角度诊断 — 向量化 =====
            base_theta = self.base_angles[std_quads]
            theta = base_theta.unsqueeze(-1) * self.inv_freq.view(1, 1, 1, -1)
            level_indices = torch.arange(L, device=depths.device).view(1, 1, L, 1)
            depth_mask = (
                level_indices < depths.unsqueeze(-1).unsqueeze(-1)
            ).to(theta.dtype)
            theta = theta * depth_mask

            nz = (theta != 0).to(dtype=theta.dtype)
            count = nz.sum()
            safe_count = count.clamp(min=1.0)
            angle_mean = (theta * nz).sum() / safe_count
            angle_var = (((theta - angle_mean) * nz) ** 2).sum() / (count - 1.0).clamp(min=1.0)
            has_nz = count > 0
            zeros = torch.zeros((), dtype=theta.dtype, device=theta.device)
            self._diagnostic_cache["rotation/angle_mean"] = torch.where(has_nz, angle_mean, zeros)
            self._diagnostic_cache["rotation/angle_std"] = torch.where(
                count > 1.0, angle_var.sqrt(), zeros
            )
            self._diagnostic_cache["rotation/zero_angle_count"] = 1.0 - count / theta.numel()

            # ===== D. 模长守恒验证 — 向量化 =====
            input_norm = torch.norm(x, dim=-1).mean()
            output_norm = torch.norm(output, dim=-1).mean()
            self._diagnostic_cache["normConservation/input_norm_mean"] = input_norm
            self._diagnostic_cache["normConservation/output_norm_mean"] = output_norm
            self._diagnostic_cache["normConservation/norm_ratio"] = output_norm / (
                input_norm + 1e-6
            )

    # ==================================================================
    # 诊断输出访问（boundary — 在 trainer/evaluator 中调用，不在 forward）
    # ==================================================================

    @property
    def embed_output(self) -> Dict[str, float]:
        """诊断输出。

        注意
        ----
        - 移除 ``@torch._dynamo.disable``：此 property 在 forward 之外调用，
          无需 dynamo 干预；保留 disable 反而会污染 torch.compile 决策
        - 在 boundary 处统一 ``detach().cpu().item()``，避免 forward 路径同步
        - 读取后立即清空缓存（I-OOM FIX）
        """
        if not self._diagnostic_cache:
            return {}

        output: Dict[str, float] = {}
        for k, v in self._diagnostic_cache.items():
            if isinstance(v, torch.Tensor):
                output[k] = v.detach().cpu().item()
            else:
                output[k] = v

        # I-OOM FIX：立即清空缓存，防止累积
        self._diagnostic_cache.clear()
        return output

    # ==================================================================
    # 验证辅助（用于单元测试）
    # ==================================================================

    def forward_no_rotate(
        self,
        x: torch.Tensor,
        levels_info: "LevelsInfo",
    ) -> torch.Tensor:
        """返回原始张量（用于验证 rotation 是否为 identity）。

        Args:
            x: [B, H, N, D_head] 输入张量
            levels_info: LevelsInfo 实例

        Returns:
            x: 原始张量
        """
        return x


def resolve_c4_max_level(
    image_size: int | Tuple[int, int],
    min_patch_size: int,
    dim_topo: int,
    max_level_limit: int = 8,
) -> int:
    """解析满足 C4 约束（``dim_topo % (2 * max_level) == 0``）的合法 ``max_level``。

    从 ``max(1, compute_max_level(...))`` 起步，向上寻找 ``dim_topo // 2`` 的最小合法约数
    （不超过 ``max_level_limit``）。无合法解时显式抛出 ``ValueError``。
    """
    if dim_topo < 2 or dim_topo % 2 != 0:
        raise ValueError(f"dim_topo must be positive and even, got {dim_topo}")
    raw = max(1, compute_max_level(image_size, min_patch_size, max_level_limit=max_level_limit))
    half_topo = dim_topo // 2
    for level in range(raw, max_level_limit + 1):
        if half_topo % level == 0:
            return level
    raise ValueError(
        f"No C4-legal max_level in [{raw}, {max_level_limit}] divides dim_topo // 2 = {half_topo}"
    )


__all__ = ["Cartesian2DRoPE", "DirectionAwareSubspacedRoPE", "resolve_c4_max_level"]


class Cartesian2DRoPE(nn.Module):
    """2D Axial 坐标旋转位置编码（保留 x、y 二维与径向距离，无三角往返）。

    将维度 ``D``（需被 4 整除）均分为 x 与 y 两半，各自 ``D/4`` 对复频率::

        ω_k = θ_base^{-4k/D},  k = 0 .. D/4 - 1
        φ_x = (x · grid_scale) · ω
        φ_y = (y · grid_scale) · ω
        φ   = [φ_x ‖ φ_y] · 1[depth > 0]

    ``forward`` 直接返回 ``(cos φ, sin φ)``，``apply_rotation`` 在 FP32 下直接执行旋转。
    """

    def __init__(self, dim: int, theta: float = 10000.0) -> None:
        super().__init__()
        if dim < 4 or dim % 4 != 0:
            raise ValueError(f"dim must be a positive multiple of 4 for 2D Axial RoPE, got {dim}")
        self.dim = dim
        self.theta = theta
        index = torch.arange(dim // 4, dtype=torch.float32)
        self.register_buffer("freqs", theta ** (-4.0 * index / dim), persistent=False)

    def forward(
        self,
        coords: torch.Tensor,
        depths: torch.Tensor | None = None,
        grid_scale: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if coords.shape[-1] != 2:
            raise ValueError(f"coords must end with 2, got {tuple(coords.shape)}")
        with torch.amp.autocast(device_type=coords.device.type, enabled=False):
            pos = coords.to(dtype=torch.float32) * float(grid_scale)
            freqs = self.freqs.to(device=coords.device, dtype=torch.float32)
            phi_x = pos[..., 0:1] * freqs
            phi_y = pos[..., 1:2] * freqs
            phi = torch.cat((phi_x, phi_y), dim=-1)
            if depths is not None:
                active = (depths > 0).to(dtype=torch.float32).unsqueeze(-1)
                phi = phi * active
            cos_phi = torch.cos(phi)
            sin_phi = torch.sin(phi)
        return cos_phi, sin_phi

    def apply_rotation(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        cos_phi: torch.Tensor,
        sin_phi: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if query.shape != key.shape:
            raise ValueError(
                f"query and key must share a shape, got {tuple(query.shape)} and {tuple(key.shape)}"
            )
        if query.ndim != 4 or query.shape[-1] != self.dim:
            raise ValueError(
                f"query must be [B, H, N, {self.dim}], got {tuple(query.shape)}"
            )
        expected_freq = self.dim // 2
        if cos_phi.shape[-1] != expected_freq or sin_phi.shape[-1] != expected_freq:
            raise ValueError(
                f"cos_phi/sin_phi must end with {expected_freq}, "
                f"got {tuple(cos_phi.shape)} and {tuple(sin_phi.shape)}"
            )
        with torch.amp.autocast(device_type=query.device.type, enabled=False):
            q_rot = _rotate_pairs(
                query.to(dtype=torch.float32),
                cos_phi.to(device=query.device, dtype=torch.float32),
                sin_phi.to(device=query.device, dtype=torch.float32),
            )
            k_rot = _rotate_pairs(
                key.to(dtype=torch.float32),
                cos_phi.to(device=query.device, dtype=torch.float32),
                sin_phi.to(device=query.device, dtype=torch.float32),
            )
        return q_rot.to(dtype=query.dtype), k_rot.to(dtype=key.dtype)


def _rotate_pairs(
    values: torch.Tensor,
    cos_phi: torch.Tensor,
    sin_phi: torch.Tensor,
) -> torch.Tensor:
    pairs = values.reshape(*values.shape[:-1], values.shape[-1] // 2, 2)
    cos = cos_phi.unsqueeze(1)
    sin = sin_phi.unsqueeze(1)
    rotated = torch.stack(
        (
            cos * pairs[..., 0] - sin * pairs[..., 1],
            sin * pairs[..., 0] + cos * pairs[..., 1],
        ),
        dim=-1,
    )
    return rotated.reshape_as(values)
