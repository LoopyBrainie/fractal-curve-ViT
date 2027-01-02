"""Phase 2: ImageNet-100 (224×224) 紧致静态 K 双轨帕累托主表运行入口（支持 Colab L4 断点续训）。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from benchmarks.data.augmentations import apply_batch_augmentation
from benchmarks.models.standard_vit import ConvStemViTP16, StandardViTP16
from benchmarks.utils.runner import _try_build_imagefolder_loaders, run_training_loop
from fractal_curve_vit.core.contract import (
    TrainConfig,
    derive_step_schedule,
    fractal_vit_config,
    vit_baseline_config,
)
from fractal_curve_vit.models.fractal_vit import FractalCurveViT
from fractal_curve_vit.training import ModelEMA, build_param_groups, eval_step, train_step


def build_phase2_model(config_name: str, num_classes: int = 100) -> torch.nn.Module:
    if config_name == "vit_p16_tiny":
        return StandardViTP16(img_size=224, patch_size=16, num_classes=num_classes, dim=192, depth=12, heads=3, drop_path_rate=0.1)
    if config_name == "vit_p16_small":
        return StandardViTP16(img_size=224, patch_size=16, num_classes=num_classes, dim=384, depth=12, heads=6, drop_path_rate=0.1)
    if config_name == "convstem_vit_p16_tiny":
        return ConvStemViTP16(img_size=224, grid_size=14, num_classes=num_classes, dim=192, depth=12, heads=3, drop_path_rate=0.1)
    if config_name == "convstem_vit_p16_small":
        return ConvStemViTP16(img_size=224, grid_size=14, num_classes=num_classes, dim=384, depth=12, heads=6, drop_path_rate=0.1)
    dim, heads = (384, 6) if "small" in config_name else (192, 3)
    if "uniform" in config_name:
        lv = 4 if "256" in config_name else 3
        return FractalCurveViT(
            vit_baseline_config(
                dim=dim,
                heads=heads,
                dim_head=64,
                num_classes=num_classes,
                depth=12,
                override_uniform_grid_level=lv,
                drop_path_rate=0.1,
            )
        )
    k = 196 if "196" in config_name else (130 if "130" in config_name else 64)
    pool = "measure" if "measure" in config_name else "cls"
    is_l5 = "l5" in config_name
    return FractalCurveViT(
        fractal_vit_config(
            dim=dim,
            heads=heads,
            dim_head=64,
            num_classes=num_classes,
            depth=12,
            override_num_tokens_k=k,
            override_cand_max_level=5 if is_l5 else None,
            rope_phys_ratio=0.375 if is_l5 else 0.50,
            pool=pool,  # type: ignore[arg-type]
            drop_path_rate=0.1,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="imagenet-100")
    parser.add_argument("--data_dir", type=Path, default=Path("/content/data/imagenet-100"))
    parser.add_argument("--config", default="fractal_tiny_k64")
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

    if args.smoke:
        model = build_phase2_model(args.config, num_classes=100)
        params = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(build_param_groups(model, weight_decay=0.05), lr=args.lr, betas=(0.9, 0.999))
        ema = ModelEMA(model, decay=args.ema_decay)
        imgs = torch.randn(2, 3, 224, 224)
        targets = torch.randint(0, 100, (2,))
        aug_imgs, soft_t = apply_batch_augmentation(imgs, targets, num_classes=100, mode=args.aug)
        sched = derive_step_schedule(0, TrainConfig(total_steps=max(1, args.epochs), ema_decay=args.ema_decay))
        t_metrics = train_step(model, opt, aug_imgs, soft_t, schedule=sched, amp_dtype=None)
        ema.update(model)
        result = {"phase": 2, "config": args.config, "params": params, "train": t_metrics}
        if isinstance(model, FractalCurveViT):
            e_m = eval_step(ema.eval_model(), imgs, targets, amp_dtype=None)
            e_m.pop("p_split_sum", None)
            result["eval"] = e_m
        print(json.dumps(result))
        return

    train_loader, val_loader, num_classes = _try_build_imagefolder_loaders(
        args.data_dir, img_size=224, batch_size=args.batch_size, num_workers=args.num_workers
    )
    model = build_phase2_model(args.config, num_classes=num_classes)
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
        run_meta={"phase": 2, "dataset": args.dataset, "config": args.config, "aug": args.aug},
    )
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
