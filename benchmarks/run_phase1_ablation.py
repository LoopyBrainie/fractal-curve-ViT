"""Phase 1: Tiny-ImageNet (64×64) Track A 单变量消融运行入口（支持 Colab L4 断点续训）。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from benchmarks.data.augmentations import apply_batch_augmentation
from benchmarks.utils.runner import _try_build_imagefolder_loaders, run_training_loop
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
    if config_name == "a3_divisive_rms":
        return FractalCurveViT(fractal_vit_config(**common, override_num_tokens_k=64, rope_phys_ratio=1.0, use_divisive_rms=True))
    if config_name == "a3_pyramid_conv":
        return FractalCurveViT(fractal_vit_config(**common, override_num_tokens_k=64, rope_phys_ratio=1.0, use_pyramid_conv=True))
    if config_name == "a3_tree_bias":
        return FractalCurveViT(fractal_vit_config(**common, override_num_tokens_k=64, rope_phys_ratio=1.0, use_tree_bias=True))
    if config_name == "a3_measure_bias":
        return FractalCurveViT(fractal_vit_config(**common, override_num_tokens_k=64, rope_phys_ratio=1.0, use_attn_measure_bias=True))
    if config_name == "a3_film_off":
        return FractalCurveViT(fractal_vit_config(**common, override_num_tokens_k=64, rope_phys_ratio=1.0, frame_film_mode="off"))
    if config_name == "a3_film_depth":
        return FractalCurveViT(fractal_vit_config(**common, override_num_tokens_k=64, rope_phys_ratio=1.0, frame_film_mode="depth_only"))
    return FractalCurveViT(fractal_vit_config(**common, override_num_tokens_k=64, rope_phys_ratio=1.0))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="tiny-imagenet-200")
    parser.add_argument("--data_dir", type=Path, default=Path("/content/data/tiny-imagenet-200"))
    parser.add_argument("--config", default="a1_fractal64")
    parser.add_argument("--aug", choices=("clean", "std", "dyadic"), default="clean")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--ema_decay", type=float, default=0.9998)
    parser.add_argument("--output_dir", type=Path, default=None)
    parser.add_argument("--resume", choices=("none", "auto"), default="auto")
    parser.add_argument("--save_every", type=int, default=10)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.smoke:
        model = build_phase1_model(args.config, num_classes=200)
        opt = torch.optim.AdamW(build_param_groups(model, weight_decay=0.05), lr=args.lr, betas=(0.9, 0.999))
        ema = ModelEMA(model, decay=args.ema_decay)
        imgs = torch.randn(4, 3, 64, 64)
        targets = torch.randint(0, 200, (4,))
        aug_imgs, soft_t = apply_batch_augmentation(imgs, targets, num_classes=200, mode=args.aug)
        sched = derive_step_schedule(0, TrainConfig(total_steps=max(1, args.epochs), ema_decay=args.ema_decay))
        t_metrics = train_step(model, opt, aug_imgs, soft_t, schedule=sched, amp_dtype=None)
        ema.update(model)
        e_metrics = eval_step(ema.eval_model(), imgs, targets, amp_dtype=None)
        print(json.dumps({"phase": 1, "config": args.config, "aug": args.aug, "train": t_metrics, "eval": e_metrics}))
        return

    train_loader, val_loader, num_classes = _try_build_imagefolder_loaders(
        args.data_dir, img_size=64, batch_size=args.batch_size, num_workers=args.num_workers
    )
    model = build_phase1_model(args.config, num_classes=num_classes)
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
        run_meta={"phase": 1, "dataset": args.dataset, "config": args.config, "aug": args.aug},
    )
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
