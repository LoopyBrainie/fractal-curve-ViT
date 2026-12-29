"""Colab-ready training runner utilities: atomic Drive checkpoints, resume, local NVMe DataLoader."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Callable

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset

from benchmarks.data.augmentations import apply_batch_augmentation
from fractal_curve_vit.core.contract import TrainConfig, derive_step_schedule
from fractal_curve_vit.training import (
    ModelEMA,
    build_param_groups,
    eval_step,
    load_checkpoint,
    save_checkpoint,
    train_step,
)


def atomic_save_checkpoint(
    dest: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    ema: ModelEMA,
    epoch: int,
    step: int,
    extra: dict[str, Any],
) -> None:
    """Write checkpoint to a temp file then ``os.replace`` to avoid corrupt Drive writes."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".tmp")
    save_checkpoint(
        tmp_path,
        model,
        optimizer,
        ema=ema,
        epoch=epoch,
        step=step,
        extra=extra,
    )
    os.replace(tmp_path, dest)


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _try_build_imagefolder_loaders(
    data_dir: Path,
    img_size: int,
    batch_size: int,
    num_workers: int,
) -> tuple[DataLoader[Any], DataLoader[Any], int]:
    from torchvision import datasets, transforms

    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)
    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(img_size, scale=(0.08, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandAugment(num_ops=2, magnitude=9),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize(int(round(img_size / 0.875)) if img_size >= 128 else img_size),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    train_root = data_dir / "train"
    val_root = data_dir / "val"
    if not train_root.is_dir() or not val_root.is_dir():
        raise FileNotFoundError(
            f"Expected ImageFolder layout under {data_dir} with train/ and val/ subdirectories."
        )
    train_ds = datasets.ImageFolder(train_root, transform=train_tf)
    val_ds = datasets.ImageFolder(val_root, transform=eval_tf)
    pin = torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin,
        drop_last=True,
        persistent_workers=num_workers > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
        persistent_workers=num_workers > 0,
    )
    return train_loader, val_loader, len(train_ds.classes)


def run_training_loop(
    model: nn.Module,
    *,
    train_loader: DataLoader[Any],
    val_loader: DataLoader[Any],
    num_classes: int,
    epochs: int,
    base_lr: float = 1e-3,
    weight_decay: float = 0.05,
    ema_decay: float = 0.9998,
    aug_mode: str = "clean",
    label_smoothing: float = 0.1,
    output_dir: Path | None = None,
    resume: str = "none",
    save_every: int = 10,
    use_compile: bool = False,
    device: torch.device | None = None,
    m_eff_sampler: Callable[[int], Tensor | None] | None = None,
    eval_m_eff_list: list[int] | None = None,
    run_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministic ``derive_step_schedule`` training loop with zero-pain ``--resume auto``."""
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(dev)
    amp_dtype = torch.bfloat16 if dev.type == "cuda" else None

    optimizer = torch.optim.AdamW(
        build_param_groups(model, weight_decay=weight_decay),
        lr=base_lr,
        betas=(0.9, 0.999),
    )
    ema = ModelEMA(model, decay=ema_decay)

    steps_per_epoch = max(1, len(train_loader))
    total_steps = epochs * steps_per_epoch
    warmup_steps = max(1, int(0.10 * total_steps))
    train_cfg = TrainConfig(
        total_steps=total_steps,
        warmup_steps=warmup_steps,
        base_lr=base_lr,
        weight_decay=weight_decay,
        ema_decay=ema_decay,
    )

    start_epoch = 0
    global_step = 0
    best_top1 = -1.0

    last_ckpt = (output_dir / "last.pt") if output_dir is not None else None
    best_ckpt = (output_dir / "best.pt") if output_dir is not None else None
    metrics_path = (output_dir / "metrics.jsonl") if output_dir is not None else None

    if resume == "auto" and last_ckpt is not None and last_ckpt.is_file():
        meta = load_checkpoint(
            last_ckpt,
            model,
            optimizer,
            ema=ema,
            map_location=dev,
            apply_canonical_eval=False,
        )
        start_epoch = int(meta["epoch"]) + 1
        global_step = int(meta["step"])
        best_top1 = float(meta["extra"].get("best_top1", -1.0))
        print(
            f"[resume] Loaded {last_ckpt} -> start_epoch={start_epoch}, "
            f"global_step={global_step}, best_top1={best_top1:.4f}",
            flush=True,
        )

    exec_model: nn.Module = torch.compile(model) if (use_compile and dev.type == "cuda") else model

    params_count = sum(p.numel() for p in model.parameters())
    last_eval: dict[str, Any] = {}

    for epoch in range(start_epoch, epochs):
        exec_model.train()
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        t0 = time.perf_counter()
        loss_sum = 0.0
        n_batches = 0

        for images, targets in train_loader:
            images = images.to(dev, non_blocking=True)
            targets = targets.to(dev, non_blocking=True)
            aug_imgs, soft_targets = apply_batch_augmentation(
                images,
                targets,
                num_classes=num_classes,
                mode=aug_mode,
                label_smoothing=label_smoothing,
            )
            sched = derive_step_schedule(global_step, train_cfg)
            lr_now = base_lr * sched.lr_scale
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now
            m_eff = m_eff_sampler(global_step) if m_eff_sampler is not None else None
            if m_eff is not None:
                m_eff = m_eff.to(dev)
            step_out = train_step(
                exec_model,
                optimizer,
                aug_imgs,
                soft_targets,
                amp_dtype=amp_dtype,
                schedule=sched,
                max_grad_norm=train_cfg.max_grad_norm,
                m_eff=m_eff,
            )
            if not step_out["skipped"]:
                ema.update(model)
            loss_sum += float(step_out["loss"])
            n_batches += 1
            global_step += 1

        elapsed = max(1e-6, time.perf_counter() - t0)
        imgs_per_sec = (n_batches * train_loader.batch_size) / elapsed if train_loader.batch_size else 0.0
        peak_vram_mb = (
            float(torch.cuda.max_memory_allocated(dev)) / (1024.0 * 1024.0)
            if dev.type == "cuda"
            else 0.0
        )

        # Eval using EMA weights with canonical_eval() injected
        eval_model = ema.eval_model().to(dev)
        eval_results: dict[str, Any] = {}
        if eval_m_eff_list is None:
            eval_results = _run_eval_loader(eval_model, val_loader, dev, amp_dtype, m_eff=None)
            top1_cur = float(eval_results["top1"])
        else:
            per_m: dict[str, Any] = {}
            top1_vals: list[float] = []
            for m_val in eval_m_eff_list:
                k_eff = 4 + 3 * m_val
                r_m = _run_eval_loader(
                    eval_model,
                    val_loader,
                    dev,
                    amp_dtype,
                    m_eff=torch.tensor(m_val, dtype=torch.long, device=dev),
                )
                per_m[f"K={k_eff}"] = r_m
                top1_vals.append(float(r_m["top1"]))
            eval_results = {"elastic_accuracy_only": per_m}
            top1_cur = sum(top1_vals) / max(1, len(top1_vals))

        last_eval = eval_results
        record: dict[str, Any] = {
            "epoch": epoch,
            "step": global_step,
            "train_loss": loss_sum / max(1, n_batches),
            "lr": optimizer.param_groups[0]["lr"],
            "img_per_sec": imgs_per_sec,
            "peak_vram_mb": peak_vram_mb,
            "params": params_count,
            "eval": eval_results,
            **(run_meta or {}),
        }
        if metrics_path is not None:
            append_jsonl(metrics_path, record)

        is_best = top1_cur > best_top1
        if is_best:
            best_top1 = top1_cur
        extra = {"best_top1": best_top1, **(run_meta or {})}
        if best_ckpt is not None and is_best:
            atomic_save_checkpoint(
                best_ckpt, model, optimizer, ema=ema, epoch=epoch, step=global_step, extra=extra
            )
        if last_ckpt is not None and ((epoch + 1) % max(1, save_every) == 0 or (epoch + 1) == epochs or is_best):
            atomic_save_checkpoint(
                last_ckpt, model, optimizer, ema=ema, epoch=epoch, step=global_step, extra=extra
            )

        print(
            f"[epoch {epoch + 1}/{epochs}] loss={record['train_loss']:.4f} "
            f"top1={top1_cur:.4f} best={best_top1:.4f} "
            f"ips={imgs_per_sec:.1f} vram={peak_vram_mb:.0f}MB",
            flush=True,
        )

    return {"params": params_count, "best_top1": best_top1, "last_step": global_step, "last_eval": last_eval}


def _run_eval_loader(
    eval_model: nn.Module,
    val_loader: DataLoader[Any],
    dev: torch.device,
    amp_dtype: torch.dtype | None,
    *,
    m_eff: Tensor | None,
) -> dict[str, Any]:
    sums: dict[str, float] = {}
    counts: dict[str, int] = {}
    depth_acc: dict[int, float] = {}
    n_batches = 0
    for images, targets in val_loader:
        images = images.to(dev, non_blocking=True)
        targets = targets.to(dev, non_blocking=True)
        if hasattr(eval_model, "candidate_splitter"):
            out = eval_step(eval_model, images, targets, amp_dtype=amp_dtype, m_eff=m_eff)
        else:
            with (
                torch.no_grad(),
                torch.amp.autocast(
                    device_type=dev.type,
                    dtype=amp_dtype,
                    enabled=(amp_dtype is not None and dev.type == "cuda"),
                ),
            ):
                logits = eval_model(images)
            loss = torch.nn.functional.cross_entropy(logits.float(), targets)
            preds = logits.argmax(dim=-1)
            top1 = (preds == targets).float().mean()
            k_top = min(5, int(logits.shape[-1]))
            top5 = (logits.topk(k_top, dim=-1).indices == targets.unsqueeze(-1)).any(dim=-1).float().mean()
            out = {"loss": float(loss.item()), "top1": float(top1.item()), "top5": float(top5.item())}
        for k, v in out.items():
            if k == "depth_distribution":
                for dk, dv in v.items():
                    depth_acc[dk] = depth_acc.get(dk, 0.0) + float(dv)
            elif v is not None:
                sums[k] = sums.get(k, 0.0) + float(v)
                counts[k] = counts.get(k, 0) + 1
        n_batches += 1
    avg = {k: sums[k] / max(1, counts[k]) for k in sums}
    if depth_acc:
        avg["depth_distribution"] = {str(k): v / max(1, n_batches) for k, v in sorted(depth_acc.items())}
    return avg


__all__ = [
    "_try_build_imagefolder_loaders",
    "append_jsonl",
    "atomic_save_checkpoint",
    "run_training_loop",
]
