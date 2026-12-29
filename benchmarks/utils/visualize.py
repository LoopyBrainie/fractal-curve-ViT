"""Quadtree partition overlay visualization & Pareto table export helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from fractal_curve_vit.models.fractal_vit import FractalCurveViT


def save_quadtree_overlay(
    model: FractalCurveViT,
    images: Tensor,
    out_path: str | Path,
    *,
    max_images: int = 4,
    m_eff: Tensor | None = None,
) -> Path:
    """Export validation images overlaid with hard quadtree leaf bounding boxes."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    was_training = model.training
    model.eval()
    try:
        subset = images[:max_images]
        with torch.no_grad():
            _, stats = model(subset, m_eff=m_eff, return_diagnostics=True)
        grid = model.candidate_grid
        n_img = int(subset.shape[0])
        fig, axes = plt.subplots(1, n_img, figsize=(3.5 * n_img, 3.5))
        if n_img == 1:
            axes = [axes]
        img_h, img_w = int(subset.shape[-2]), int(subset.shape[-1])
        mean = torch.tensor([0.485, 0.456, 0.406], device=subset.device).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=subset.device).view(3, 1, 1)
        cmap = {1: "#38bdf8", 2: "#22c55e", 3: "#f59e0b", 4: "#ef4444"}

        for idx in range(n_img):
            rgb = (subset[idx] * std + mean).clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy()
            ax = axes[idx]
            ax.imshow(rgb)
            ax.axis("off")
            if grid is not None and stats.selected_depths is not None:
                depths = stats.selected_depths[idx].cpu()
                with torch.no_grad():
                    x_all, polar_stats, _ = model.patch_embed(subset[idx : idx + 1], grid, model.cand_max_capacity)
                    raw_scores = model.region_scorer(x_all, grid.depths, polar_stats)  # type: ignore[misc]
                    dec = model.candidate_splitter(  # type: ignore[misc]
                        raw_scores, grid, m_eff=m_eff
                    )
                    sel_idx = dec.selected_idx[0].cpu()
                    boxes = grid.norm_boxes[sel_idx].cpu()
                    for b_i in range(boxes.shape[0]):
                        d = int(depths[b_i].item())
                        if d < 1:
                            continue
                        x1, y1, x2, y2 = boxes[b_i].tolist()
                        rect = patches.Rectangle(
                            (x1 * img_w, y1 * img_h),
                            (x2 - x1) * img_w,
                            (y2 - y1) * img_h,
                            linewidth=0.8,
                            edgecolor=cmap.get(d, "#ffffff"),
                            facecolor="none",
                        )
                        ax.add_patch(rect)
            ax.set_title(f"img {idx}")
        fig.tight_layout()
        fig.savefig(dest, dpi=150)
        plt.close(fig)
        return dest
    finally:
        model.train(was_training)


def summarize_runs_jsonl(runs_root: str | Path, out_md: str | Path | None = None) -> list[dict[str, Any]]:
    """Aggregate ``best_top1``, throughput, VRAM and telemetry from ``metrics.jsonl`` files."""
    root = Path(runs_root)
    rows: list[dict[str, Any]] = []
    for metrics_file in sorted(root.glob("*/metrics.jsonl")):
        best_rec: dict[str, Any] | None = None
        best_top1 = -1.0
        for line in metrics_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            ev = rec.get("eval", {})
            if "top1" in ev:
                t1 = float(ev["top1"])
            elif "elastic_accuracy_only" in ev:
                vals = [float(v["top1"]) for v in ev["elastic_accuracy_only"].values()]
                t1 = sum(vals) / max(1, len(vals))
            else:
                continue
            if t1 >= best_top1:
                best_top1 = t1
                best_rec = rec
        if best_rec is not None:
            ev = best_rec.get("eval", {})
            rows.append(
                {
                    "exp": metrics_file.parent.name,
                    "config": best_rec.get("config", ""),
                    "aug": best_rec.get("aug", ""),
                    "params": best_rec.get("params", 0),
                    "best_top1": best_top1,
                    "img_per_sec": best_rec.get("img_per_sec", 0.0),
                    "peak_vram_mb": best_rec.get("peak_vram_mb", 0.0),
                    "eta_bet": ev.get("eta_bet"),
                    "hard_pairwise_iou": ev.get("hard_pairwise_iou"),
                    "spatial_kl": ev.get("spatial_kl"),
                    "n_eff": ev.get("n_eff"),
                }
            )
    if out_md is not None:
        md_lines = [
            "| Exp | Config | Aug | Params | Best Top-1 | img/s | VRAM (MB) | η_bet | IoU | Spatial KL | N_eff |",
            "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for r in rows:
            eta_s = "" if r["eta_bet"] is None else f"{r['eta_bet']:.4f}"
            iou_s = "" if r["hard_pairwise_iou"] is None else f"{r['hard_pairwise_iou']:.4f}"
            kl_s = "" if r["spatial_kl"] is None else f"{r['spatial_kl']:.5f}"
            neff_s = "" if r["n_eff"] is None else f"{r['n_eff']:.2f}"
            md_lines.append(
                f"| {r['exp']} | {r['config']} | {r['aug']} | {r['params']:,} | "
                f"{r['best_top1']:.4f} | {r['img_per_sec']:.1f} | {r['peak_vram_mb']:.0f} | "
                f"{eta_s} | {iou_s} | {kl_s} | {neff_s} |"
            )
        Path(out_md).write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return rows


__all__ = ["save_quadtree_overlay", "summarize_runs_jsonl"]
