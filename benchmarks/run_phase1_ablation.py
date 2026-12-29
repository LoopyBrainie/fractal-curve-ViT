"""Phase 1: Tiny-ImageNet (64×64) Track A 单变量消融运行入口。"""

from __future__ import annotations

import argparse
import json

import torch

from benchmarks.data.augmentations import apply_batch_augmentation
from fractal_curve_vit.core.contract import (
    TrainConfig,
    derive_step_schedule,
    fractal_vit_config,
    vit_baseline_config,
)
from fractal_curve_vit.models.fractal_vit import FractalCurveViT
from fractal_curve_vit.training import ModelEMA, build_param_groups, eval_step, train_step


def build_phase1_model(config_name: str, num_classes: int = 200) -> FractalCurveViT:
    common = dict(dim=192, heads=3, dim_head=64, num_classes=num_classes, depth=12, drop_path_rate=0.1)
    if config_name == "a0_uniform64":
        return FractalCurveViT(vit_baseline_config(**common, override_uniform_grid_level=3, rope_phys_ratio=1.0))
    if config_name == "a4_uniform256":
        return FractalCurveViT(vit_baseline_config(**common, override_uniform_grid_level=4, rope_phys_ratio=1.0))
    if config_name.startswith("a2_rho_"):
        rho = float(config_name.split("a2_rho_")[1])
        return FractalCurveViT(fractal_vit_config(**common, override_num_tokens_k=64, rope_phys_ratio=rho))
    if config_name == "a1_fractal64_measure":
        return FractalCurveViT(fractal_vit_config(**common, override_num_tokens_k=64, pool="measure"))
    return FractalCurveViT(fractal_vit_config(**common, override_num_tokens_k=64, rope_phys_ratio=1.0))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="tiny-imagenet")
    parser.add_argument("--config", default="a1_fractal64")
    parser.add_argument("--aug", choices=("clean", "std", "dyadic"), default="clean")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--ema-decay", type=float, default=0.9998)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if not args.smoke:
        raise NotImplementedError("Attach dataset loader before running full Phase 1 training.")

    model = build_phase1_model(args.config, num_classes=200)
    opt = torch.optim.AdamW(build_param_groups(model, weight_decay=0.05), lr=1e-3, betas=(0.9, 0.999))
    ema = ModelEMA(model, decay=args.ema_decay)
    imgs = torch.randn(4, 3, 64, 64)
    targets = torch.randint(0, 200, (4,))
    aug_imgs, soft_t = apply_batch_augmentation(imgs, targets, num_classes=200, mode=args.aug)
    sched = derive_step_schedule(0, TrainConfig(total_steps=max(1, args.epochs), ema_decay=args.ema_decay))
    t_metrics = train_step(model, opt, aug_imgs, soft_t, schedule=sched, amp_dtype=None)
    ema.update(model)
    e_metrics = eval_step(ema.eval_model(), imgs, targets, amp_dtype=None)
    print(json.dumps({"phase": 1, "config": args.config, "aug": args.aug, "train": t_metrics, "eval": e_metrics}))


if __name__ == "__main__":
    main()
