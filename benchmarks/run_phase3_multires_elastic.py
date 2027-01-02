"""Phase 3: 单权重跨分辨率 (64↔384) 与隔离式 K_max=196 Masked Elastic-m 专项入口。

注意：Phase 3 掩码训练仅汇报单权重动态预算精度曲线，吞吐/显存帕累托前沿
严格以 Phase 2 紧致静态 K 口径为准，不混报 O(196²) 掩码延迟。
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch

from benchmarks.utils.runner import _try_build_imagefolder_loaders, run_training_loop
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
    parser.add_argument("--data_dir", type=Path, default=Path("/content/data/imagenet-100"))
    parser.add_argument("--config", default="elastic_tiny_kmax196")
    parser.add_argument("--aug", choices=("clean", "std", "dyadic"), default="dyadic")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--ema_decay", type=float, default=0.9998)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=Path, default=None)
    parser.add_argument("--resume", choices=("none", "auto"), default="auto")
    parser.add_argument("--save_every", type=int, default=10)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    cfg = fractal_vit_config(
        dim=192,
        heads=3,
        dim_head=64,
        num_classes=100,
        depth=12,
        override_num_tokens_k=196,
        pool="measure",
    )

    if args.smoke:
        model = FractalCurveViT(cfg)
        opt = torch.optim.AdamW(build_param_groups(model, weight_decay=0.05), lr=args.lr, betas=(0.9, 0.999))
        imgs = torch.randn(2, 3, 224, 224)
        targets = torch.randint(0, 100, (2,))
        sched = derive_step_schedule(0, TrainConfig(total_steps=10))
        m_sample = torch.tensor(ELASTIC_M_CHOICES[0], dtype=torch.long)
        t_metrics = train_step(model, opt, imgs, targets, schedule=sched, amp_dtype=None, m_eff=m_sample)
        curves: dict[str, dict] = {}
        for m_val in ELASTIC_M_CHOICES:
            k_eff = 4 + 3 * m_val
            e_m = eval_step(
                model, imgs, targets, amp_dtype=None, m_eff=torch.tensor(m_val, dtype=torch.long)
            )
            e_m.pop("p_split_sum", None)
            curves[f"K={k_eff}"] = e_m
        print(json.dumps({"phase": 3, "config": args.config, "train": t_metrics, "elastic_accuracy_only": curves}))
        return

    train_loader, val_loader, num_classes = _try_build_imagefolder_loaders(
        args.data_dir, img_size=224, batch_size=args.batch_size, num_workers=args.num_workers
    )
    cfg = fractal_vit_config(
        dim=192,
        heads=3,
        dim_head=64,
        num_classes=num_classes,
        depth=12,
        override_num_tokens_k=196,
        pool="measure",
    )
    model = FractalCurveViT(cfg)
    rng = random.Random(args.seed)
    summary = run_training_loop(
        model,
        train_loader=train_loader,
        val_loader=val_loader,
        num_classes=num_classes,
        epochs=args.epochs,
        base_lr=args.lr,
        ema_decay=args.ema_decay,
        aug_mode=args.aug,
        output_dir=args.output_dir,
        resume=args.resume,
        save_every=args.save_every,
        use_compile=args.compile,
        seed=args.seed,
        img_size=224,
        m_eff_sampler=lambda _step: torch.tensor(rng.choice(ELASTIC_M_CHOICES), dtype=torch.long),
        eval_m_eff_list=list(ELASTIC_M_CHOICES),
        run_meta={"phase": 3, "dataset": args.dataset, "config": args.config, "aug": args.aug},
    )
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
