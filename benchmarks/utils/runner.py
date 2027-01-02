"""Colab-ready training runner utilities: atomic Drive checkpoints, resume, local NVMe DataLoader."""

from __future__ import annotations

import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Callable

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset

from benchmarks.data.augmentations import apply_batch_augmentation
from fractal_curve_vit.core.contract import TrainConfig, compute_max_level, derive_step_schedule
from fractal_curve_vit.training import (
    ModelEMA,
    _compute_depth_stratified_spatial_kl,
    build_param_groups,
    eval_step,
    extract_model_telemetry,
    load_checkpoint,
    save_checkpoint,
    train_step,
)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def truncate_jsonl_before_epoch(path: Path, start_epoch: int) -> None:
    """续训幂等截断：仅保留 ``epoch < start_epoch`` 的已落盘记录。"""
    if not path.is_file():
        return
    kept: list[str] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
            except json.JSONDecodeError:
                continue
            if int(rec.get("epoch", -1)) < start_epoch:
                kept.append(s)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for s in kept:
            f.write(s + "\n")
    os.replace(tmp, path)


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
    seed: int = 42,
    img_size: int = 64,
    device: torch.device | None = None,
    m_eff_sampler: Callable[[int], Tensor | None] | None = None,
    eval_m_eff_list: list[int] | None = None,
    run_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministic ``derive_step_schedule`` training loop with zero-pain ``--resume auto``."""
    seed_everything(seed)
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
    eval_cache_path = (output_dir / "eval_cache.json") if output_dir is not None else None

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
        if metrics_path is not None:
            truncate_jsonl_before_epoch(metrics_path, start_epoch)
        print(
            f"[resume] Loaded {last_ckpt} -> start_epoch={start_epoch}, "
            f"global_step={global_step}, best_top1={best_top1:.4f}",
            flush=True,
        )

    exec_model: nn.Module = torch.compile(model) if (use_compile and dev.type == "cuda") else model

    params_count = sum(p.numel() for p in model.parameters())
    last_eval: dict[str, Any] = {}
    last_router_snap: dict[str, Any] = {}

    for epoch in range(start_epoch, epochs):
        # 确定性 epoch 随机种子
        seed_everything(seed + epoch)
        exec_model.train()
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        t0 = time.perf_counter()
        loss_sum = 0.0
        n_batches = 0
        grad_sum = 0.0
        grad_max = 0.0
        grad_clipped = 0
        n_valid_steps = 0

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
                gn = float(step_out["grad_norm"])
                grad_sum += gn
                grad_max = max(grad_max, gn)
                if gn > train_cfg.max_grad_norm:
                    grad_clipped += 1
                n_valid_steps += 1
            loss_sum += float(step_out["loss"])
            n_batches += 1
            global_step += 1

        train_sec = max(1e-6, time.perf_counter() - t0)
        imgs_per_sec = (
            (n_batches * train_loader.batch_size) / train_sec if train_loader.batch_size else 0.0
        )
        peak_vram_mb = (
            float(torch.cuda.max_memory_allocated(dev)) / (1024.0 * 1024.0)
            if dev.type == "cuda"
            else 0.0
        )

        t_eval = time.perf_counter()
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

        # 每 10 轮及终轮额外记录 online (非 EMA) eval 对照
        online_eval: dict[str, Any] | None = None
        if eval_m_eff_list is None and ((epoch + 1) % 10 == 0 or (epoch + 1) == epochs):
            online_eval = _run_eval_loader(model, val_loader, dev, amp_dtype, m_eff=None)
        eval_sec = max(1e-6, time.perf_counter() - t_eval)

        router_snap = extract_model_telemetry(model)
        last_router_snap = router_snap
        last_eval = eval_results
        record: dict[str, Any] = {
            "epoch": epoch,
            "step": global_step,
            "seed": seed,
            "train_loss": loss_sum / max(1, n_batches),
            "lr": optimizer.param_groups[0]["lr"],
            "train_sec": train_sec,
            "eval_sec": eval_sec,
            "img_per_sec": imgs_per_sec,
            "peak_vram_mb": peak_vram_mb,
            "params": params_count,
            "grad_stats": {
                "mean": grad_sum / max(1, n_valid_steps),
                "max": grad_max,
                "clip_rate": grad_clipped / max(1, n_valid_steps),
            },
            "router_snapshot": router_snap,
            "eval": eval_results,
            **(run_meta or {}),
        }
        if online_eval is not None:
            record["online_eval"] = online_eval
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
        if last_ckpt is not None and (
            (epoch + 1) % max(1, save_every) == 0 or (epoch + 1) == epochs or is_best
        ):
            atomic_save_checkpoint(
                last_ckpt, model, optimizer, ema=ema, epoch=epoch, step=global_step, extra=extra
            )
        if eval_cache_path is not None and eval_m_eff_list is None and (is_best or (epoch + 1) == epochs):
            cf = _compute_forced_uniform_counterfactual(
                eval_model, val_loader, dev, amp_dtype, img_size=img_size, natural_eval=eval_results
            )
            cache_payload = {
                "epoch": epoch,
                "step": global_step,
                "best_top1": best_top1,
                "natural_eval": eval_results,
                "forced_uniform_counterfactual": cf,
                "router_snapshot": router_snap,
            }
            tmp_cache = eval_cache_path.with_suffix(".json.tmp")
            tmp_cache.write_text(json.dumps(cache_payload, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(tmp_cache, eval_cache_path)

        print(
            f"[epoch {epoch + 1}/{epochs}] loss={record['train_loss']:.4f} "
            f"top1={top1_cur:.4f} best={best_top1:.4f} "
            f"train={train_sec:.1f}s eval={eval_sec:.1f}s "
            f"ips={imgs_per_sec:.1f} vram={peak_vram_mb:.0f}MB",
            flush=True,
        )

    return {
        "params": params_count,
        "best_top1": best_top1,
        "last_step": global_step,
        "last_eval": last_eval,
        "router_snapshot": last_router_snap,
    }


def _compute_forced_uniform_counterfactual(
    eval_model: nn.Module,
    val_loader: DataLoader[Any],
    dev: torch.device,
    amp_dtype: torch.dtype | None,
    *,
    img_size: int,
    natural_eval: dict[str, Any],
) -> dict[str, Any]:
    """零重训 ``Natural vs Forced Uniform`` 反事实评测（严格 ``K == 4 ** d_target`` 守卫）。"""
    scorer = getattr(eval_model, "region_scorer", None)
    cand_grid = getattr(eval_model, "candidate_grid", None)
    k_val = int(getattr(eval_model, "static_k", 0))
    if scorer is None or cand_grid is None or getattr(eval_model, "splitter_type", "") != "h1ss":
        return {"status": "skipped_not_h1ss", "k": k_val}
    if k_val <= 0:
        return {"status": "skipped_invalid_k", "k": k_val}
    d_target = int(round(math.log(k_val, 4)))
    if k_val != (4 ** d_target):
        return {"status": "skipped_non_power_of_4_budget", "k": k_val}
    d_min = int(cand_grid.min_level)
    d_max = int(cand_grid.max_capacity)
    patch = int(getattr(getattr(eval_model, "config", None), "base_patch_size", 4))
    l_img = compute_max_level((img_size, img_size), patch, max_level_limit=d_max)
    if not (d_min <= d_target <= min(d_max, l_img)):
        return {
            "status": "skipped_depth_out_of_range",
            "k": k_val,
            "d_target": d_target,
            "valid_range": [d_min, min(d_max, l_img)],
        }

    def _override_hook(_mod: nn.Module, inputs: tuple[Any, ...], output: Tensor) -> Tensor:
        cand_depths = inputs[1]
        return torch.where(
            cand_depths.unsqueeze(0) < d_target,
            torch.full_like(output, 100.0),
            torch.full_like(output, -100.0),
        )

    handle = scorer.register_forward_hook(_override_hook)
    try:
        forced_eval = _run_eval_loader(eval_model, val_loader, dev, amp_dtype, m_eff=None)
    finally:
        handle.remove()

    return {
        "status": "ok",
        "k": k_val,
        "d_target": d_target,
        "natural_top1": float(natural_eval.get("top1", 0.0)),
        "forced_top1": float(forced_eval.get("top1", 0.0)),
        "delta_top1": float(natural_eval.get("top1", 0.0)) - float(forced_eval.get("top1", 0.0)),
        "natural_loss": float(natural_eval.get("loss", 0.0)),
        "forced_loss": float(forced_eval.get("loss", 0.0)),
        "forced_eval": forced_eval,
    }


def _run_eval_loader(
    eval_model: nn.Module,
    val_loader: DataLoader[Any],
    dev: torch.device,
    amp_dtype: torch.dtype | None,
    *,
    m_eff: Tensor | None,
) -> dict[str, Any]:
    """精确样本数 ``bsz`` 加权归约 + ``C(bsz, 2)`` 成对 IoU 加权 + 全集边际 Spatial KL。"""
    sample_sums: dict[str, float] = {}
    sample_counts: dict[str, int] = {}
    iou_weighted_sum = 0.0
    total_pairs = 0
    total_samples = 0
    depth_counts_acc: dict[int, int] = {}
    p_split_total_sum: Tensor | None = None
    max_soft_budget_err = 0.0

    for images, targets in val_loader:
        images = images.to(dev, non_blocking=True)
        targets = targets.to(dev, non_blocking=True)
        bsz = int(images.shape[0])
        num_pairs = bsz * (bsz - 1) // 2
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
            top5 = (
                (logits.topk(k_top, dim=-1).indices == targets.unsqueeze(-1))
                .any(dim=-1)
                .float()
                .mean()
            )
            out = {
                "loss": float(loss.item()),
                "top1": float(top1.item()),
                "top5": float(top5.item()),
                "batch_size": bsz,
                "num_pairs": num_pairs,
            }

        total_samples += bsz
        for k in ("loss", "top1", "top5", "eta_bet", "n_eff"):
            val = out.get(k)
            if val is not None:
                sample_sums[k] = sample_sums.get(k, 0.0) + float(val) * bsz
                sample_counts[k] = sample_counts.get(k, 0) + bsz
        if "hard_pairwise_iou" in out and num_pairs > 0:
            iou_weighted_sum += float(out["hard_pairwise_iou"]) * num_pairs
            total_pairs += num_pairs
        if "depth_counts" in out:
            for dk, dc in out["depth_counts"].items():
                depth_counts_acc[dk] = depth_counts_acc.get(dk, 0) + int(dc)
        p_sum = out.get("p_split_sum")
        if p_sum is not None:
            p_split_total_sum = p_sum.clone() if p_split_total_sum is None else (p_split_total_sum + p_sum)
        if "max_soft_budget_err" in out:
            max_soft_budget_err = max(max_soft_budget_err, float(out["max_soft_budget_err"]))

    avg: dict[str, Any] = {
        k: sample_sums[k] / max(1, sample_counts[k]) for k in sample_sums
    }
    if total_pairs > 0:
        avg["hard_pairwise_iou"] = iou_weighted_sum / float(total_pairs)
    elif hasattr(eval_model, "candidate_splitter"):
        avg["hard_pairwise_iou"] = 0.0

    cand_grid = getattr(eval_model, "candidate_grid", None)
    if p_split_total_sum is not None and cand_grid is not None and total_samples > 0:
        p_bar = p_split_total_sum / float(total_samples)
        avg["spatial_kl"] = _compute_depth_stratified_spatial_kl(p_bar, cand_grid.internal_depths)
        avg["max_soft_budget_err"] = max_soft_budget_err

    if depth_counts_acc:
        total_tok = float(sum(depth_counts_acc.values()))
        avg["depth_distribution"] = {
            str(k): float(v) / max(1.0, total_tok) for k, v in sorted(depth_counts_acc.items())
        }
    return avg


__all__ = [
    "_compute_forced_uniform_counterfactual",
    "_run_eval_loader",
    "_try_build_imagefolder_loaders",
    "append_jsonl",
    "atomic_save_checkpoint",
    "run_training_loop",
    "seed_everything",
    "truncate_jsonl_before_epoch",
]
