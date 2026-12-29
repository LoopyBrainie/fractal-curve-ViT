"""Phase 3: 单权重跨分辨率 (64↔384) 与隔离式 K_max=196 Masked Elastic-m 专项入口。

注意：Phase 3 掩码训练仅汇报单权重动态预算精度曲线，吞吐/显存帕累托前沿
严格以 Phase 2 紧致静态 K 口径为准，不混报 O(196²) 掩码延迟。
"""

from __future__ import annotations

import argparse
import json

import torch

from fractal_curve_vit.core.contract import (
    TrainConfig,
    derive_step_schedule,
    fractal_vit_config,
)
from fractal_curve_vit.models.fractal_vit import FractalCurveViT
from fractal_curve_vit.training import build_param_groups, eval_step, train_step

ELASTIC_M_CHOICES = (20, 42, 64)  # 对应 K_eff ∈ {64, 130, 196}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="imagenet-100")
    parser.add_argument("--config", default="elastic_tiny_kmax196")
    parser.add_argument("--aug", choices=("clean", "std", "dyadic"), default="dyadic")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if not args.smoke:
        raise NotImplementedError("Attach dataset loader before running full Phase 3 training.")

    cfg = fractal_vit_config(
        dim=192,
        heads=3,
        dim_head=64,
        num_classes=100,
        depth=12,
        override_num_tokens_k=196,
        pool="measure",
    )
    model = FractalCurveViT(cfg)
    opt = torch.optim.AdamW(build_param_groups(model, weight_decay=0.05), lr=1e-3, betas=(0.9, 0.999))
    imgs = torch.randn(2, 3, 224, 224)
    targets = torch.randint(0, 100, (2,))
    sched = derive_step_schedule(0, TrainConfig(total_steps=10))
    m_sample = torch.tensor(ELASTIC_M_CHOICES[0], dtype=torch.long)
    t_metrics = train_step(model, opt, imgs, targets, schedule=sched, amp_dtype=None, m_eff=m_sample)

    curves: dict[str, dict] = {}
    for m_val in ELASTIC_M_CHOICES:
        k_eff = 4 + 3 * m_val
        curves[f"K={k_eff}"] = eval_step(
            model, imgs, targets, amp_dtype=None, m_eff=torch.tensor(m_val, dtype=torch.long)
        )
    print(json.dumps({"phase": 3, "config": args.config, "train": t_metrics, "elastic_accuracy_only": curves}))


if __name__ == "__main__":
    main()
