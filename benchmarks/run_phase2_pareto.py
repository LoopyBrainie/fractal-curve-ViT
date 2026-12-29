"""Phase 2: ImageNet-100 (224×224) 紧致静态 K 双轨帕累托主表运行入口。"""

from __future__ import annotations

import argparse
import json

import torch

from benchmarks.data.augmentations import apply_batch_augmentation
from benchmarks.models.standard_vit import ConvStemViTP16, StandardViTP16
from fractal_curve_vit.core.contract import (
    TrainConfig,
    derive_step_schedule,
    fractal_vit_config,
)
from fractal_curve_vit.models.fractal_vit import FractalCurveViT
from fractal_curve_vit.training import ModelEMA, build_param_groups, eval_step, train_step


def build_phase2_model(config_name: str, num_classes: int = 100) -> torch.nn.Module:
    if config_name == "vit_p16_tiny":
        return StandardViTP16(img_size=224, patch_size=16, num_classes=num_classes, dim=192, depth=12, heads=3)
    if config_name == "convstem_vit_p16_tiny":
        return ConvStemViTP16(img_size=224, grid_size=14, num_classes=num_classes, dim=192, depth=12, heads=3)
    k = 196 if "196" in config_name else (130 if "130" in config_name else 64)
    dim, heads = (384, 6) if "small" in config_name else (192, 3)
    return FractalCurveViT(
        fractal_vit_config(
            dim=dim,
            heads=heads,
            dim_head=64,
            num_classes=num_classes,
            depth=12,
            override_num_tokens_k=k,
            drop_path_rate=0.1,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="imagenet-100")
    parser.add_argument("--config", default="fractal_tiny_k64")
    parser.add_argument("--aug", choices=("clean", "std", "dyadic"), default="dyadic")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--ema-decay", type=float, default=0.9998)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if not args.smoke:
        raise NotImplementedError("Attach dataset loader before running full Phase 2 training.")

    model = build_phase2_model(args.config, num_classes=100)
    params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(build_param_groups(model, weight_decay=0.05), lr=1e-3, betas=(0.9, 0.999))
    ema = ModelEMA(model, decay=args.ema_decay)
    imgs = torch.randn(2, 3, 224, 224)
    targets = torch.randint(0, 100, (2,))
    aug_imgs, soft_t = apply_batch_augmentation(imgs, targets, num_classes=100, mode=args.aug)
    sched = derive_step_schedule(0, TrainConfig(total_steps=max(1, args.epochs), ema_decay=args.ema_decay))
    t_metrics = train_step(model, opt, aug_imgs, soft_t, schedule=sched, amp_dtype=None)
    ema.update(model)
    result = {"phase": 2, "config": args.config, "params": params, "train": t_metrics}
    if isinstance(model, FractalCurveViT):
        result["eval"] = eval_step(ema.eval_model(), imgs, targets, amp_dtype=None)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
