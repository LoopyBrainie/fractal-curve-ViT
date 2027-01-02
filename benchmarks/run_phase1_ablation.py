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
    # Tier 1: 5 级单变量因果阶梯（同轨 rope_grid_scale=16.0）
    if config_name in ("a0_fair_cls", "a0_uniform64"):
        return FractalCurveViT(
            vit_baseline_config(
                **common,
                override_uniform_grid_level=3,
                rope_phys_ratio=1.0,
                frame_film_mode="off",
                use_attn_measure_bias=False,
            )
        )
    if config_name == "a0_fair_film":
        return FractalCurveViT(
            vit_baseline_config(
                **common,
                override_uniform_grid_level=3,
                rope_phys_ratio=1.0,
                frame_film_mode="fractal_frame",
                use_attn_measure_bias=False,
            )
        )
    if config_name in ("a1_h1ss_cls", "a1_fractal64"):
        return FractalCurveViT(
            fractal_vit_config(
                **common,
                override_num_tokens_k=64,
                rope_phys_ratio=1.0,
                pool="cls",
                use_attn_measure_bias=False,
            )
        )
    if config_name == "a1_h1ss_measure_phys":
        return FractalCurveViT(
            fractal_vit_config(
                **common,
                override_num_tokens_k=64,
                rope_phys_ratio=1.0,
                pool="measure",
            )
        )
    if config_name in ("a1_h1ss_measure_dual", "a1_fractal64_measure"):
        return FractalCurveViT(
            fractal_vit_config(
                **common,
                override_num_tokens_k=64,
                rope_phys_ratio=0.50,
                pool="measure",
            )
        )
    # Tier 2: 非 4^d 预算与弹性优势验证
    if config_name == "a1_k49_measure_dual":
        return FractalCurveViT(
            fractal_vit_config(
                **common,
                override_num_tokens_k=49,
                rope_phys_ratio=0.50,
                pool="measure",
            )
        )
    if config_name == "a1_k76_measure_dual":
        return FractalCurveViT(
            fractal_vit_config(
                **common,
                override_num_tokens_k=76,
                rope_phys_ratio=0.50,
                pool="measure",
            )
        )
    # Tier 3 / Legacy 兼容别名
    if config_name == "a4_uniform256":
        return FractalCurveViT(
            vit_baseline_config(**common, override_uniform_grid_level=4, rope_phys_ratio=1.0)
        )
    if config_name.startswith("a2_rho_"):
        rho = float(config_name.split("a2_rho_")[1])
        return FractalCurveViT(
            fractal_vit_config(**common, override_num_tokens_k=64, rope_phys_ratio=rho)
        )
    if config_name == "a3_divisive_rms":
        return FractalCurveViT(
            fractal_vit_config(**common, override_num_tokens_k=64, rope_phys_ratio=1.0, use_divisive_rms=True)
        )
    if config_name == "a3_pyramid_conv":
        return FractalCurveViT(
            fractal_vit_config(**common, override_num_tokens_k=64, rope_phys_ratio=1.0, use_pyramid_conv=True)
        )
    if config_name == "a3_tree_bias":
        return FractalCurveViT(
            fractal_vit_config(**common, override_num_tokens_k=64, rope_phys_ratio=1.0, use_tree_bias=True)
        )
    if config_name == "a3_measure_bias":
        return FractalCurveViT(
            fractal_vit_config(**common, override_num_tokens_k=64, rope_phys_ratio=1.0, use_attn_measure_bias=True)
        )
    if config_name == "a3_film_off":
        return FractalCurveViT(
            fractal_vit_config(**common, override_num_tokens_k=64, rope_phys_ratio=1.0, frame_film_mode="off")
        )
    if config_name == "a3_film_depth":
        return FractalCurveViT(
            fractal_vit_config(**common, override_num_tokens_k=64, rope_phys_ratio=1.0, frame_film_mode="depth_only")
        )
    raise ValueError(f"Unknown Phase 1 config: {config_name!r}")


def _verify_gate_check(summary: dict) -> None:
    """10 ep 真实数据动态烟雾门禁硬断言（任一失败则中止全量矩阵）。"""
    snap = summary.get("router_snapshot", {})
    last_eval = summary.get("last_eval", {})
    failures: list[str] = []

    depth_bias = snap.get("depth_bias", [])
    if len(depth_bias) >= 3 and depth_bias[2] <= -0.25:
        failures.append(f"depth_bias[d=3]={depth_bias[2]:.4f} <= -0.25 (negative divergence)")

    theta = snap.get("smoother_theta", [])
    if theta and max(abs(t - (-4.0)) for t in theta) <= 1e-3:
        failures.append(f"smoother.theta={theta} stalled near -4.0")

    iou = float(last_eval.get("hard_pairwise_iou", 1.0))
    l4_frac = float(last_eval.get("depth_distribution", {}).get("4", 0.0))
    if iou >= 0.95 or l4_frac <= 0.05:
        failures.append(f"routing collapse: hard_pairwise_iou={iou:.4f} (need <0.95), L4={l4_frac:.4f} (need >0.05)")

    budget_err = float(last_eval.get("max_soft_budget_err", 1.0))
    if budget_err >= 1e-3:
        failures.append(f"max_soft_budget_err={budget_err:.6f} >= 1e-3")

    if failures:
        raise RuntimeError("Phase 1 10-ep dynamic gate check FAILED:\n  - " + "\n  - ".join(failures))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="tiny-imagenet-200")
    parser.add_argument("--data_dir", type=Path, default=Path("/content/data/tiny-imagenet-200"))
    parser.add_argument("--config", default="a1_h1ss_measure_dual")
    parser.add_argument("--aug", choices=("clean", "std", "dyadic"), default="dyadic")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    # 仅 Phase 1 150 ep 套件默认使用 ema_decay=0.9996（Phase 2 200 ep @ B=128 保持 0.9998）
    parser.add_argument("--ema_decay", type=float, default=0.9996)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=Path, default=None)
    parser.add_argument("--resume", choices=("none", "auto"), default="auto")
    parser.add_argument("--save_every", type=int, default=10)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--gate_check", action="store_true")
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
        e_metrics.pop("p_split_sum", None)
        print(json.dumps({"phase": 1, "config": args.config, "aug": args.aug, "ema_decay": args.ema_decay, "train": t_metrics, "eval": e_metrics}))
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
        seed=args.seed,
        img_size=64,
        run_meta={"phase": 1, "dataset": args.dataset, "config": args.config, "aug": args.aug, "ema_decay": args.ema_decay},
    )
    if args.gate_check:
        _verify_gate_check(summary)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
