"""End-to-end analysis, publication-quality plotting, and Markdown report generator
for comparing ``a0_uniform64`` vs ``a1_fractal64`` (Phase 1 Tiny-ImageNet 64x64).

Produces 10 figures (3 base curves + 7 diagnostic/mechanism/attribution plots) at 300 DPI
plus an auto-populated Chinese Markdown report (``report.md``).

Usage
-----
1. JSONL-only (immediate, no checkpoints needed)::

    python3 -m benchmarks.analyze_a0_a1 \\
        --a0_metrics benchmarks/results/phase1/a0_uniform64/metrics.jsonl \\
        --a1_metrics benchmarks/results/phase1/a1_fractal64/metrics.jsonl \\
        --output_dir benchmarks/results/phase1/report_a0_a1

2. Full mode (including Quadtree overlay + 200-class delta waterfall)::

    python3 -m benchmarks.analyze_a0_a1 \\
        --a0_metrics .../a0_uniform64/metrics.jsonl \\
        --a1_metrics .../a1_fractal64/metrics.jsonl \\
        --a0_ckpt .../a0_uniform64/best.pt \\
        --a1_ckpt .../a1_fractal64/best.pt \\
        --data_dir /content/data/tiny-imagenet-200 \\
        --output_dir benchmarks/results/phase1/report_a0_a1

3. Re-render locally from cached checkpoint evaluation JSON (no GPU/dataset needed)::

    python3 -m benchmarks.analyze_a0_a1 \\
        --a0_metrics .../a0_uniform64/metrics.jsonl \\
        --a1_metrics .../a1_fractal64/metrics.jsonl \\
        --eval_cache .../report_a0_a1/eval_cache.json \\
        --output_dir benchmarks/results/phase1/report_a0_a1

4. Synthetic smoke demo (verifies all 10 figures + report.md)::

    python3 -m benchmarks.analyze_a0_a1 --demo --output_dir /tmp/demo_a0_a1
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import statistics
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Palette & Style Constants (Okabe-Ito colorblind-safe, high contrast on white)
# ---------------------------------------------------------------------------

COLOR_A0 = "#D55E00"  # Vermilion: Uniform 8x8 baseline (a0_uniform64)
COLOR_A1 = "#0072B2"  # Blue: Fractal H1SS K=64 (a1_fractal64)
COLOR_NEUTRAL = "#4B5563"
COLOR_MUTED = "#6B7280"
COLOR_GRID = "#E5E7EB"

LEVEL_COLORS = {
    1: "#56B4E9",  # Sky blue
    2: "#009E73",  # Bluish green
    3: "#E69F00",  # Orange
    4: "#E11D48",  # Crimson rose
}

PHASE_MARK_EPOCHS = (50, 100, 150, 300)
DEFAULT_MILESTONES = (40.0, 45.0, 50.0, 52.5)
DEFAULT_TINY_IMAGENET_IMAGES = 99840  # 390 steps * 256 (drop_last=True on 100,000)


# ---------------------------------------------------------------------------
# 1. Data Loading & Deduplication
# ---------------------------------------------------------------------------

def load_metrics_jsonl(
    path: str | Path,
    *,
    batch_size: int = 256,
    images_per_epoch: int | None = None,
) -> list[dict[str, Any]]:
    """Load ``metrics.jsonl``, deduplicating resumed epochs (keep latest per ``epoch``)."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Metrics file not found: {p}")

    by_epoch: dict[int, dict[str, Any]] = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        raw = json.loads(line)
        ep = int(raw["epoch"])
        by_epoch[ep] = raw

    if not by_epoch:
        raise ValueError(f"No metric records found in {p}")

    ordered_epochs = sorted(by_epoch.keys())
    raw_rows = [by_epoch[ep] for ep in ordered_epochs]

    if images_per_epoch is None:
        step_deltas = [
            int(raw_rows[i]["step"]) - int(raw_rows[i - 1]["step"])
            for i in range(1, len(raw_rows))
            if int(raw_rows[i]["step"]) > int(raw_rows[i - 1]["step"])
        ]
        if step_deltas:
            inferred_steps = int(round(statistics.median(step_deltas)))
            images_per_epoch = max(batch_size, inferred_steps * batch_size)
        elif int(raw_rows[0].get("step", 0)) > 0 and ordered_epochs[0] == 0:
            images_per_epoch = int(raw_rows[0]["step"]) * batch_size
        else:
            images_per_epoch = DEFAULT_TINY_IMAGENET_IMAGES

    rows: list[dict[str, Any]] = []
    cum_min = 0.0
    for raw in raw_rows:
        ev = raw.get("eval", {})
        train_loss = float(raw["train_loss"])
        val_loss = float(ev.get("loss", float("nan")))
        val_top1 = float(ev.get("top1", 0.0)) * 100.0
        val_top5 = float(ev.get("top5", 0.0)) * 100.0
        ips = max(float(raw.get("img_per_sec", 0.0)), 1e-6)
        if "train_sec" in raw and "eval_sec" in raw:
            ep_min = (float(raw["train_sec"]) + float(raw["eval_sec"])) / 60.0
        elif "train_sec" in raw:
            ep_min = float(raw["train_sec"]) / 60.0
        else:
            ep_min = (float(images_per_epoch) / ips) / 60.0
        cum_min += ep_min
        raw_dd = ev.get("depth_distribution") or {}
        depth_dist = {int(k): float(v) for k, v in raw_dd.items()}
        rows.append(
            {
                "epoch": int(raw["epoch"]),
                "epoch_num": int(raw["epoch"]) + 1,
                "step": int(raw.get("step", 0)),
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_top1": val_top1,
                "val_top5": val_top5,
                "gen_gap": val_loss - train_loss if not math.isnan(val_loss) else float("nan"),
                "lr": float(raw.get("lr", 0.0)),
                "img_per_sec": float(raw.get("img_per_sec", 0.0)),
                "peak_vram_mb": float(raw.get("peak_vram_mb", 0.0)),
                "params": int(raw.get("params", 0)),
                "epoch_minutes": ep_min,
                "cum_minutes": cum_min,
                "images_per_epoch": int(images_per_epoch),
                "hard_pairwise_iou": ev.get("hard_pairwise_iou"),
                "spatial_kl": ev.get("spatial_kl"),
                "eta_bet": ev.get("eta_bet"),
                "n_eff": ev.get("n_eff"),
                "depth_distribution": depth_dist,
            }
        )
    return rows


def summarize_run(rows: list[dict[str, Any]], label: str) -> dict[str, Any]:
    """Compute headline KPIs and milestone crossings for a run."""
    best_row = max(rows, key=lambda r: r["val_top1"])
    final_row = rows[-1]
    min_val_loss_row = min(
        (r for r in rows if not math.isnan(r["val_loss"])),
        key=lambda r: r["val_loss"],
        default=rows[0],
    )
    ips_vals = [r["img_per_sec"] for r in rows if r["img_per_sec"] > 0]
    vram_vals = [r["peak_vram_mb"] for r in rows if r["peak_vram_mb"] > 0]
    return {
        "label": label,
        "num_epochs": len(rows),
        "params": final_row["params"],
        "best_top1": best_row["val_top1"],
        "best_epoch": best_row["epoch_num"],
        "best_train_loss": best_row["train_loss"],
        "best_val_loss": best_row["val_loss"],
        "best_top5": best_row["val_top5"],
        "best_cum_minutes": best_row["cum_minutes"],
        "final_top1": final_row["val_top1"],
        "final_epoch": final_row["epoch_num"],
        "final_train_loss": final_row["train_loss"],
        "final_val_loss": final_row["val_loss"],
        "drawdown_pp": final_row["val_top1"] - best_row["val_top1"],
        "min_val_loss": min_val_loss_row["val_loss"],
        "min_val_loss_epoch": min_val_loss_row["epoch_num"],
        "final_gen_gap": final_row["gen_gap"],
        "median_ips": statistics.median(ips_vals) if ips_vals else 0.0,
        "peak_vram_mb": max(vram_vals) if vram_vals else 0.0,
        "total_minutes": final_row["cum_minutes"],
        "best_iou": best_row["hard_pairwise_iou"],
        "best_eta_bet": best_row["eta_bet"],
        "best_spatial_kl": best_row["spatial_kl"],
        "best_n_eff": best_row["n_eff"],
        "best_depth_dist": best_row["depth_distribution"],
        "final_iou": final_row["hard_pairwise_iou"],
        "final_eta_bet": final_row["eta_bet"],
        "final_spatial_kl": final_row["spatial_kl"],
        "final_n_eff": final_row["n_eff"],
        "final_depth_dist": final_row["depth_distribution"],
    }


def first_crossing(rows: list[dict[str, Any]], target_top1: float) -> dict[str, Any] | None:
    """Return the first epoch record where ``val_top1 >= target_top1`` (with linear interp time)."""
    for idx, r in enumerate(rows):
        if r["val_top1"] >= target_top1:
            if idx == 0:
                return {"epoch_num": r["epoch_num"], "cum_minutes": r["cum_minutes"], "train_loss": r["train_loss"]}
            prev = rows[idx - 1]
            denom = max(r["val_top1"] - prev["val_top1"], 1e-9)
            frac = (target_top1 - prev["val_top1"]) / denom
            interp_min = prev["cum_minutes"] + frac * (r["cum_minutes"] - prev["cum_minutes"])
            interp_loss = prev["train_loss"] + frac * (r["train_loss"] - prev["train_loss"])
            return {
                "epoch_num": r["epoch_num"],
                "cum_minutes": interp_min,
                "train_loss": interp_loss,
            }
    return None


# ---------------------------------------------------------------------------
# 2. Image Encoding Helpers for Portable eval_cache.json
# ---------------------------------------------------------------------------

def _encode_rgb_png_b64(rgb_uint8: np.ndarray) -> str:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(rgb_uint8, mode="RGB").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _decode_rgb_png_b64(b64_str: str) -> np.ndarray:
    from PIL import Image

    raw = base64.b64decode(b64_str.encode("ascii"))
    return np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"))


# ---------------------------------------------------------------------------
# 3. Checkpoint Evaluation & Portable Cache Builder (Optional GPU/CPU Step)
# ---------------------------------------------------------------------------

def _load_wordnet_names(data_dir: Path, wnids: list[str]) -> list[str]:
    words_file = data_dir / "words.txt"
    mapping: dict[str, str] = {}
    if words_file.is_file():
        for line in words_file.read_text(encoding="utf-8").splitlines():
            parts = line.split("\t", 1)
            if len(parts) == 2:
                short = parts[1].split(",")[0].strip()
                mapping[parts[0].strip()] = short
    return [mapping.get(w, w) for w in wnids]


def _load_ema_model(config_name: str, ckpt_path: Path, num_classes: int, device: Any) -> Any:
    import torch

    from benchmarks.run_phase1_ablation import build_phase1_model
    from fractal_curve_vit.core.contract import TrainStepSchedule
    from fractal_curve_vit.training import load_checkpoint

    model = build_phase1_model(config_name, num_classes=num_classes)
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    load_checkpoint(ckpt_path, model, map_location="cpu", apply_canonical_eval=True)
    ema_state = payload.get("ema_state_dict")
    if isinstance(ema_state, dict):
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name in ema_state:
                    param.copy_(ema_state[name].to(device=param.device, dtype=param.dtype))
    if hasattr(model, "apply_step_schedule"):
        model.apply_step_schedule(TrainStepSchedule.canonical_eval())
    model.to(device).eval()
    return model


def evaluate_checkpoints_and_cache(
    a0_ckpt: str | Path,
    a1_ckpt: str | Path,
    data_dir: str | Path,
    out_cache_path: str | Path,
    *,
    batch_size: int = 256,
    num_workers: int = 4,
    num_overlay_samples: int = 8,
) -> dict[str, Any]:
    """Run canonical EMA evaluation on Tiny-ImageNet val/ and save portable ``eval_cache.json``."""
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader
    from torchvision import datasets, transforms

    from fractal_curve_vit.core.contract import derive_runtime_depth

    data_root = Path(data_dir)
    val_root = data_root / "val"
    if not val_root.is_dir():
        raise FileNotFoundError(f"Expected validation directory: {val_root}")

    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)
    eval_tf = transforms.Compose(
        [
            transforms.Resize(64),
            transforms.CenterCrop(64),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    val_ds = datasets.ImageFolder(val_root, transform=eval_tf)
    num_classes = len(val_ds.classes)
    class_names = _load_wordnet_names(data_root, list(val_ds.classes))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if device.type == "cuda" else None

    m0 = _load_ema_model("a0_uniform64", Path(a0_ckpt), num_classes, device)
    m1 = _load_ema_model("a1_fractal64", Path(a1_ckpt), num_classes, device)

    loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    class_total = np.zeros(num_classes, dtype=np.int64)
    class_correct_a0 = np.zeros(num_classes, dtype=np.int64)
    class_correct_a1 = np.zeros(num_classes, dtype=np.int64)

    candidates: list[dict[str, Any]] = []
    global_idx = 0
    grid = m1.candidate_grid
    assert grid is not None, "Expected a1_fractal64 to own a QuadtreeCandidateGrid"

    for images, targets in loader:
        bsz = int(images.shape[0])
        images_dev = images.to(device, non_blocking=True)
        targets_np = targets.numpy()
        with (
            torch.no_grad(),
            torch.amp.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=(amp_dtype is not None and device.type == "cuda"),
            ),
        ):
            logits0 = m0(images_dev).float()
            logits1, stats1 = m1(images_dev, return_diagnostics=True)
            logits1 = logits1.float()

        preds0 = logits0.argmax(dim=-1).cpu().numpy()
        preds1 = logits1.argmax(dim=-1).cpu().numpy()
        probs1 = F.softmax(logits1, dim=-1)
        top2_vals, _ = probs1.topk(2, dim=-1)
        margin1 = (top2_vals[:, 0] - top2_vals[:, 1]).cpu().numpy()

        ok0 = preds0 == targets_np
        ok1 = preds1 == targets_np
        for i in range(bsz):
            c = int(targets_np[i])
            class_total[c] += 1
            if ok0[i]:
                class_correct_a0[c] += 1
            if ok1[i]:
                class_correct_a1[c] += 1

        depths_batch = stats1.selected_depths.cpu().numpy() if stats1.selected_depths is not None else None
        for i in range(bsz):
            c = int(targets_np[i])
            if depths_batch is not None:
                d_row = depths_batch[i]
                l2_frac = float((d_row == 2).mean())
                l4_frac = float((d_row == 4).mean())
                mix_score = min(l2_frac, l4_frac)
            else:
                l2_frac = l4_frac = mix_score = 0.0
            candidates.append(
                {
                    "idx": global_idx + i,
                    "class_idx": c,
                    "ok0": bool(ok0[i]),
                    "ok1": bool(ok1[i]),
                    "pred0": int(preds0[i]),
                    "pred1": int(preds1[i]),
                    "margin1": float(margin1[i]),
                    "l4_frac": l4_frac,
                    "mix_score": mix_score,
                }
            )
        global_idx += bsz

    # Deterministic representative selection (prefer distinct classes)
    selected: list[dict[str, Any]] = []
    used_idx: set[int] = set()
    used_cls: set[int] = set()

    def _pick(pool: list[dict[str, Any]], quota: int, category: str) -> None:
        nonlocal selected
        count = 0
        for pass_distinct in (True, False):
            for item in pool:
                if count >= quota or len(selected) >= num_overlay_samples:
                    return
                if item["idx"] in used_idx:
                    continue
                if pass_distinct and item["class_idx"] in used_cls:
                    continue
                rec = dict(item)
                rec["category"] = category
                selected.append(rec)
                used_idx.add(item["idx"])
                used_cls.add(item["class_idx"])
                count += 1

    pool_a1_win = sorted(
        [c for c in candidates if (not c["ok0"]) and c["ok1"]],
        key=lambda x: x["margin1"],
        reverse=True,
    )
    pool_fine = sorted(
        [c for c in candidates if c["ok0"] and c["ok1"]],
        key=lambda x: x["l4_frac"],
        reverse=True,
    )
    pool_mixed = sorted(
        [c for c in candidates if c["ok0"] and c["ok1"]],
        key=lambda x: x["mix_score"],
        reverse=True,
    )
    pool_a0_win = sorted(
        [c for c in candidates if c["ok0"] and (not c["ok1"])],
        key=lambda x: x["margin1"],
        reverse=False,
    )

    _pick(pool_a1_win, 4, "a0_wrong_a1_right")
    _pick(pool_fine, 2, "fine_detail_focus")
    _pick(pool_mixed, 1, "complex_bg_mix")
    _pick(pool_a0_win, 1, "a0_right_a1_wrong")
    if len(selected) < num_overlay_samples:
        _pick(pool_a1_win, num_overlay_samples - len(selected), "a0_wrong_a1_right")

    mean_t = torch.tensor(mean, device=device).view(3, 1, 1)
    std_t = torch.tensor(std, device=device).view(3, 1, 1)
    samples_payload: list[dict[str, Any]] = []
    for item in selected:
        img_t, label = val_ds[item["idx"]]
        img_dev = img_t.unsqueeze(0).to(device)
        runtime = derive_runtime_depth(
            int(img_dev.shape[-2]),
            int(img_dev.shape[-1]),
            m1.config.base_patch_size,
            m1.static_spec,
            device,
        )
        with torch.no_grad():
            x_all, polar_stats, _ = m1.patch_embed(img_dev, grid, runtime.active_max_t)
            active_int_mask = grid.internal_depths < runtime.active_max_t
            raw_scores = m1.region_scorer(x_all, grid.depths, polar_stats)  # type: ignore[misc]
            dec = m1.candidate_splitter(raw_scores, grid, active_internal_mask=active_int_mask)  # type: ignore[misc]
            sel_idx = dec.selected_idx[0]
            depths = dec.leaf_depths[0].cpu().tolist()
            boxes = grid.norm_boxes[sel_idx].cpu().tolist()

        rgb = ((img_dev[0] * std_t + mean_t).clamp(0.0, 1.0) * 255.0).round().to(torch.uint8)
        rgb_np = rgb.permute(1, 2, 0).cpu().numpy()
        samples_payload.append(
            {
                "idx": item["idx"],
                "class_idx": int(label),
                "class_name": class_names[int(label)],
                "wnid": val_ds.classes[int(label)],
                "ok0": item["ok0"],
                "ok1": item["ok1"],
                "category": item["category"],
                "margin1": round(item["margin1"], 4),
                "rgb_png_b64": _encode_rgb_png_b64(rgb_np),
                "boxes": [[round(v, 5) for v in b] for b in boxes],
                "depths": [int(d) for d in depths],
            }
        )

    acc_a0 = (class_correct_a0 / np.maximum(class_total, 1)).tolist()
    acc_a1 = (class_correct_a1 / np.maximum(class_total, 1)).tolist()
    cache = {
        "source": {
            "a0_ckpt": str(a0_ckpt),
            "a1_ckpt": str(a1_ckpt),
            "data_dir": str(data_dir),
            "num_val_images": int(class_total.sum()),
            "selection_rule": (
                "Deterministic: 4 a0-wrong/a1-right (top a1 margin), "
                "2 both-right (top L4 fraction), 1 both-right (top L2/L4 mix), "
                "1 a0-right/a1-wrong (lowest a1 margin); distinct classes preferred."
            ),
        },
        "class_names": class_names,
        "wnids": list(val_ds.classes),
        "class_total": class_total.tolist(),
        "class_acc_a0": acc_a0,
        "class_acc_a1": acc_a1,
        "samples": samples_payload,
    }
    dest = Path(out_cache_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    return cache


def load_eval_cache(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# 4. Matplotlib Setup & 10 Figures
# ---------------------------------------------------------------------------

def _configure_matplotlib() -> tuple[Any, Any, Any]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.edgecolor": "#374151",
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": COLOR_GRID,
            "grid.linewidth": 0.7,
            "grid.linestyle": "-",
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#D1D5DB",
            "legend.fontsize": 8.5,
            "xtick.color": "#374151",
            "ytick.color": "#374151",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
        }
    )
    return plt, patches, matplotlib


def _save_fig(fig: Any, path: Path, plt: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path


def plot_01_loss_vs_epoch(
    a0: list[dict[str, Any]], a1: list[dict[str, Any]], out_path: Path
) -> Path:
    plt, _, _ = _configure_matplotlib()
    fig, ax = plt.subplots(figsize=(7.6, 4.4), layout="constrained")
    e0 = [r["epoch_num"] for r in a0]
    e1 = [r["epoch_num"] for r in a1]

    ax.plot(e0, [r["train_loss"] for r in a0], color=COLOR_A0, lw=1.8, ls="-", label="a0_uniform64 — Train Loss")
    ax.plot(e0, [r["val_loss"] for r in a0], color=COLOR_A0, lw=1.8, ls="--", alpha=0.9, label="a0_uniform64 — Val Loss")
    ax.plot(e1, [r["train_loss"] for r in a1], color=COLOR_A1, lw=1.8, ls="-", label="a1_fractal64 — Train Loss")
    ax.plot(e1, [r["val_loss"] for r in a1], color=COLOR_A1, lw=1.8, ls="--", alpha=0.9, label="a1_fractal64 — Val Loss")

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.set_title("Base Curve 1: Train & Validation Loss vs. Epoch (Tiny-ImageNet 64x64)")
    ax.legend(loc="upper right", ncol=2)
    return _save_fig(fig, out_path, plt)


def plot_02_acc_vs_epoch(
    a0: list[dict[str, Any]], a1: list[dict[str, Any]], out_path: Path
) -> Path:
    plt, _, _ = _configure_matplotlib()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.3), layout="constrained")
    e0 = [r["epoch_num"] for r in a0]
    e1 = [r["epoch_num"] for r in a1]
    s0 = summarize_run(a0, "a0")
    s1 = summarize_run(a1, "a1")

    ax1.plot(e0, [r["val_top1"] for r in a0], color=COLOR_A0, lw=1.8, ls="--", label="a0_uniform64 (Uniform 8x8)")
    ax1.plot(e1, [r["val_top1"] for r in a1], color=COLOR_A1, lw=2.0, ls="-", label="a1_fractal64 (H1SS K=64)")
    ax1.scatter([s0["best_epoch"]], [s0["best_top1"]], color=COLOR_A0, marker="*", s=130, zorder=5)
    ax1.scatter([s1["best_epoch"]], [s1["best_top1"]], color=COLOR_A1, marker="*", s=130, zorder=5)
    ax1.annotate(
        f"Peak {s0['best_top1']:.2f}%\n(ep {s0['best_epoch']})",
        xy=(s0["best_epoch"], s0["best_top1"]),
        xytext=(0, -28),
        textcoords="offset points",
        ha="center",
        fontsize=8,
        color=COLOR_A0,
        arrowprops={"arrowstyle": "->", "color": COLOR_A0, "lw": 0.9},
    )
    ax1.annotate(
        f"Peak {s1['best_top1']:.2f}%\n(ep {s1['best_epoch']})",
        xy=(s1["best_epoch"], s1["best_top1"]),
        xytext=(20, 4),
        textcoords="offset points",
        ha="left",
        fontsize=8,
        color=COLOR_A1,
        arrowprops={"arrowstyle": "->", "color": COLOR_A1, "lw": 0.9},
    )
    ax1.set_ylim(-2.0, max(s0["best_top1"], s1["best_top1"]) + 7.5)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Validation Top-1 (%)")
    ax1.set_title("Validation Top-1 vs. Epoch")
    ax1.legend(loc="lower right")

    ax2.plot(e0, [r["val_top5"] for r in a0], color=COLOR_A0, lw=1.8, ls="--", label="a0_uniform64 (Uniform 8x8)")
    ax2.plot(e1, [r["val_top5"] for r in a1], color=COLOR_A1, lw=2.0, ls="-", label="a1_fractal64 (H1SS K=64)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Validation Top-5 (%)")
    ax2.set_title("Validation Top-5 vs. Epoch")
    ax2.legend(loc="lower right")

    fig.suptitle("Base Curve 2: Validation Accuracy vs. Epoch (Tiny-ImageNet 64x64)", fontweight="bold")
    return _save_fig(fig, out_path, plt)


def plot_03_acc_vs_time(
    a0: list[dict[str, Any]], a1: list[dict[str, Any]], out_path: Path
) -> Path:
    plt, _, _ = _configure_matplotlib()
    fig, ax = plt.subplots(figsize=(7.8, 4.5), layout="constrained")
    s0 = summarize_run(a0, "a0")
    s1 = summarize_run(a1, "a1")

    ax.plot([r["cum_minutes"] for r in a0], [r["val_top1"] for r in a0], color=COLOR_A0, lw=1.9, ls="--", label="a0_uniform64 (Uniform 8x8)")
    ax.plot([r["cum_minutes"] for r in a1], [r["val_top1"] for r in a1], color=COLOR_A1, lw=2.0, ls="-", label="a1_fractal64 (H1SS K=64)")
    ax.scatter([s0["best_cum_minutes"]], [s0["best_top1"]], color=COLOR_A0, marker="*", s=130, zorder=5)
    ax.scatter([s1["best_cum_minutes"]], [s1["best_top1"]], color=COLOR_A1, marker="*", s=130, zorder=5)

    ax.axhline(s0["best_top1"], color=COLOR_A0, lw=0.9, ls=":", alpha=0.65)
    cross = first_crossing(a1, s0["best_top1"])
    if cross is not None:
        ax.scatter([cross["cum_minutes"]], [s0["best_top1"]], color=COLOR_A1, edgecolor="white", s=70, zorder=6)
        ax.annotate(
            f"a1 matches a0 peak\n@{cross['cum_minutes']:.1f} min (ep {cross['epoch_num']})",
            xy=(cross["cum_minutes"], s0["best_top1"]),
            xytext=(16, -32),
            textcoords="offset points",
            fontsize=8,
            color=COLOR_A1,
            arrowprops={"arrowstyle": "->", "color": COLOR_A1, "lw": 0.9},
        )

    ax.set_xlabel("Cumulative Training Wall-Clock Time (minutes)")
    ax.set_ylabel("Validation Top-1 (%)")
    ax.set_title(
        f"Base Curve 3: Validation Top-1 vs. Training Wall-Clock Time\n"
        f"(reconstructed from per-epoch img_per_sec, images/epoch = {a0[0]['images_per_epoch']:,})"
    )
    ax.legend(loc="lower right")
    return _save_fig(fig, out_path, plt)


def plot_04_generalization_phase(
    a0: list[dict[str, Any]], a1: list[dict[str, Any]], out_path: Path
) -> Path:
    """Generalization Phase Diagram: Val Top-1 vs. Train Loss (inverted X-axis)."""
    plt, _, _ = _configure_matplotlib()
    fig, ax = plt.subplots(figsize=(8.0, 4.9), layout="constrained")
    s0 = summarize_run(a0, "a0")

    ax.plot(
        [r["train_loss"] for r in a0],
        [r["val_top1"] for r in a0],
        color=COLOR_A0,
        lw=2.0,
        ls="--",
        alpha=0.9,
        label="a0_uniform64 (Uniform 8x8)",
    )
    ax.plot(
        [r["train_loss"] for r in a1],
        [r["val_top1"] for r in a1],
        color=COLOR_A1,
        lw=2.2,
        ls="-",
        label="a1_fractal64 (H1SS K=64)",
    )

    # Mark milestone epochs on each trajectory
    for rows, color, offsets in (
        (a0, COLOR_A0, {50: (0, -14), 100: (0, -15), 150: (0, -15), 300: (0, -15)}),
        (a1, COLOR_A1, {50: (0, 10), 100: (0, 10), 150: (0, 10), 300: (14, -2)}),
    ):
        by_ep = {r["epoch_num"]: r for r in rows}
        for ep in PHASE_MARK_EPOCHS:
            if ep not in by_ep:
                continue
            r = by_ep[ep]
            dx, dy = offsets.get(ep, (0, 10))
            ax.scatter([r["train_loss"]], [r["val_top1"]], color=color, edgecolor="white", s=58, zorder=5, lw=0.8)
            ax.annotate(
                f"E{ep}",
                xy=(r["train_loss"], r["val_top1"]),
                xytext=(dx, dy),
                textcoords="offset points",
                ha="center",
                fontsize=7.6,
                fontweight="bold",
                color=color,
            )

    # Reference line for a0 peak & callout where a1 surpasses it
    ax.axhline(s0["best_top1"], color=COLOR_A0, lw=1.0, ls=":", alpha=0.7)
    cross = first_crossing(a1, s0["best_top1"])
    if cross is not None:
        ax.scatter([cross["train_loss"]], [s0["best_top1"]], color=COLOR_A1, marker="D", s=64, zorder=6)
        ax.annotate(
            f"a1 matches a0 peak ({s0['best_top1']:.2f}%)\nat train_loss={cross['train_loss']:.2f} "
            f"(vs a0 peak {s0['best_train_loss']:.2f})",
            xy=(cross["train_loss"], s0["best_top1"]),
            xytext=(-18, 22),
            textcoords="offset points",
            ha="right",
            fontsize=8.0,
            color=COLOR_A1,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "#EFF6FF", "edgecolor": COLOR_A1, "lw": 0.8},
            arrowprops={"arrowstyle": "->", "color": COLOR_A1, "lw": 0.9},
        )

    # Restrict window to informative fitting regime (<= 3.8 if early epochs exist)
    all_losses = [r["train_loss"] for r in a0 + a1]
    x_hi = min(max(all_losses), 3.6) if max(all_losses) > 3.6 else max(all_losses) * 1.03
    x_lo = max(min(all_losses) * 0.93, 0.0)
    ax.set_xlim(x_hi, x_lo)  # Inverted X-axis: higher loss (left) -> deeper fit (right)

    valid_vals = [r["val_top1"] for r in a0 + a1 if r["train_loss"] <= x_hi]
    if valid_vals:
        ax.set_ylim(max(0.0, min(valid_vals) - 3.0), min(100.0, max(valid_vals) + 4.5))

    ax.set_xlabel("Train Loss (inverted: deeper memorization / fit →)")
    ax.set_ylabel("Validation Top-1 (%)")
    ax.set_title("Generalization Phase Diagram: Val Top-1 vs. Train Loss")
    ax.legend(loc="lower right")
    return _save_fig(fig, out_path, plt)


def plot_05_overfitting_gap_dumbbell(
    a0: list[dict[str, Any]], a1: list[dict[str, Any]], out_path: Path
) -> Path:
    plt, _, _ = _configure_matplotlib()
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.2, 4.4), gridspec_kw={"width_ratios": [1.55, 1.0]}, layout="constrained"
    )
    s0 = summarize_run(a0, "a0_uniform64")
    s1 = summarize_run(a1, "a1_fractal64")

    ax1.plot([r["epoch_num"] for r in a0], [r["gen_gap"] for r in a0], color=COLOR_A0, lw=1.8, ls="--", label="a0_uniform64 gap")
    ax1.plot([r["epoch_num"] for r in a1], [r["gen_gap"] for r in a1], color=COLOR_A1, lw=2.0, ls="-", label="a1_fractal64 gap")
    ax1.axhline(0.0, color=COLOR_MUTED, lw=0.8, ls=":")

    y_top = ax1.get_ylim()[1]
    ax1.axvline(s0["min_val_loss_epoch"], color=COLOR_A0, lw=1.0, ls=":", alpha=0.8)
    ax1.text(
        s0["min_val_loss_epoch"] + 4,
        y_top * 0.95,
        f"a0 min val_loss\n(ep {s0['min_val_loss_epoch']})",
        fontsize=7.4,
        color=COLOR_A0,
        ha="left",
        va="top",
    )
    ax1.axvline(s1["min_val_loss_epoch"], color=COLOR_A1, lw=1.0, ls=":", alpha=0.8)
    ax1.text(
        s1["min_val_loss_epoch"] + 4,
        y_top * 0.78,
        f"a1 min val_loss\n(ep {s1['min_val_loss_epoch']})",
        fontsize=7.4,
        color=COLOR_A1,
        ha="left",
        va="top",
    )

    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Generalization Gap (Val Loss - Train Loss)")
    ax1.set_title("Overfitting Gap Trajectory")
    ax1.legend(loc="upper left")

    # Right panel: Peak vs Final Dumbbell Chart
    models = [s0, s1]
    y_pos = np.arange(len(models))
    for i, (s, color) in enumerate(zip(models, (COLOR_A0, COLOR_A1))):
        ax2.plot([s["final_top1"], s["best_top1"]], [i, i], color=color, lw=3.0, alpha=0.85, zorder=2)
        ax2.scatter([s["best_top1"]], [i], color=color, s=110, zorder=4, label="Best Top-1" if i == 0 else None)
        ax2.scatter(
            [s["final_top1"]],
            [i],
            facecolor="white",
            edgecolor=color,
            linewidth=2.0,
            s=110,
            zorder=4,
            label="Final Top-1" if i == 0 else None,
        )
        mid_x = 0.5 * (s["final_top1"] + s["best_top1"])
        ax2.text(mid_x, i + 0.16, f"Δ {s['drawdown_pp']:+.2f} pp", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=color)
        ax2.text(s["best_top1"], i - 0.18, f"{s['best_top1']:.2f}%\n(ep {s['best_epoch']})", ha="center", va="top", fontsize=7.6, color=COLOR_NEUTRAL)
        ax2.text(s["final_top1"], i - 0.18, f"{s['final_top1']:.2f}%\n(ep {s['final_epoch']})", ha="center", va="top", fontsize=7.6, color=COLOR_MUTED)

    all_acc = [s["best_top1"] for s in models] + [s["final_top1"] for s in models]
    pad = max(1.2, (max(all_acc) - min(all_acc)) * 0.45)
    ax2.set_xlim(min(all_acc) - pad, max(all_acc) + pad)
    ax2.set_ylim(-0.65, 1.6)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(["a0_uniform64\n(Uniform 8x8)", "a1_fractal64\n(H1SS K=64)"])
    ax2.set_xlabel("Validation Top-1 (%)")
    ax2.set_title("Peak vs. Final Top-1 Drawdown")
    ax2.legend(loc="upper left")

    fig.suptitle("Overfitting Diagnosis (aug='clean', No Mixup/CutMix)", fontweight="bold")
    return _save_fig(fig, out_path, plt)


def plot_06_time_epochs_to_accuracy(
    a0: list[dict[str, Any]],
    a1: list[dict[str, Any]],
    out_path: Path,
    *,
    milestones: tuple[float, ...] = DEFAULT_MILESTONES,
) -> Path:
    plt, _, _ = _configure_matplotlib()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.3), layout="constrained")
    labels = [f"{m:g}%" for m in milestones]
    x = np.arange(len(milestones))
    w = 0.36

    ep_a0, ep_a1, min_a0, min_a1 = [], [], [], []
    for m in milestones:
        c0 = first_crossing(a0, m)
        c1 = first_crossing(a1, m)
        ep_a0.append(c0["epoch_num"] if c0 else 0.0)
        ep_a1.append(c1["epoch_num"] if c1 else 0.0)
        min_a0.append(c0["cum_minutes"] if c0 else 0.0)
        min_a1.append(c1["cum_minutes"] if c1 else 0.0)

    def _draw_bars(ax: Any, v0: list[float], v1: list[float], ylabel: str, title: str, fmt: str) -> None:
        b0 = ax.bar(x - w / 2, v0, width=w, color=COLOR_A0, edgecolor="white", label="a0_uniform64")
        b1 = ax.bar(x + w / 2, v1, width=w, color=COLOR_A1, edgecolor="white", label="a1_fractal64")
        for bars, vals in ((b0, v0), (b1, v1)):
            for bar, val in zip(bars, vals):
                txt = "N/A" if val <= 0.0 else fmt.format(val)
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    val + max(max(v0 + v1), 1.0) * 0.02,
                    txt,
                    ha="center",
                    va="bottom",
                    fontsize=7.6,
                    color=COLOR_NEUTRAL,
                )
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylim(0.0, max(max(v0 + v1), 1.0) * 1.2)
        ax.set_xlabel("Target Validation Top-1 Milestone")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(loc="upper left")

    _draw_bars(ax1, ep_a0, ep_a1, "Epochs to Reach Target", "Epochs-to-Accuracy", "{:.0f}")
    _draw_bars(ax2, min_a0, min_a1, "Wall-Clock Minutes to Reach Target", "Time-to-Accuracy (Minutes)", "{:.1f}m")

    fig.suptitle("Efficiency Cost: Time & Epochs to Reach Top-1 Milestones", fontweight="bold")
    return _save_fig(fig, out_path, plt)


def plot_07_resource_pareto(
    a0: list[dict[str, Any]], a1: list[dict[str, Any]], out_path: Path
) -> Path:
    plt, _, _ = _configure_matplotlib()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.5), layout="constrained")
    s0 = summarize_run(a0, "a0_uniform64")
    s1 = summarize_run(a1, "a1_fractal64")

    p0_m = s0["params"] / 1e6
    p1_m = s1["params"] / 1e6
    p_diff = ((s1["params"] - s0["params"]) / max(s0["params"], 1)) * 100.0
    v_diff = ((s1["peak_vram_mb"] - s0["peak_vram_mb"]) / max(s0["peak_vram_mb"], 1e-6)) * 100.0

    # Area strictly proportional to params (scaled for clear visual display)
    scale = 75.0
    for s, color, pm, dx, dy in (
        (s0, COLOR_A0, p0_m, -10, -28),
        (s1, COLOR_A1, p1_m, 10, 12),
    ):
        ax1.scatter(
            [s["median_ips"]],
            [s["best_top1"]],
            s=pm * scale,
            color=color,
            alpha=0.78,
            edgecolor="white",
            lw=1.4,
            zorder=4,
            label=f"{s['label']} ({pm:.2f}M)",
        )
        ax1.annotate(
            f"{s['label']}\n{s['best_top1']:.2f}% | {s['median_ips']:.0f} ips",
            xy=(s["median_ips"], s["best_top1"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.0,
            color=color,
            ha="center",
        )
        ax2.scatter(
            [s["peak_vram_mb"]],
            [s["best_top1"]],
            s=pm * scale,
            color=color,
            alpha=0.78,
            edgecolor="white",
            lw=1.4,
            zorder=4,
            label=f"{s['label']} ({pm:.2f}M)",
        )
        ax2.annotate(
            f"{s['label']}\n{s['best_top1']:.2f}% | {s['peak_vram_mb']:.0f} MB",
            xy=(s["peak_vram_mb"], s["best_top1"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8.0,
            color=color,
            ha="center",
        )

    # Literature reference band (clearly labeled external reference, 4x token budget)
    top_max = max(s0["best_top1"], s1["best_top1"], 55.0)
    ref_lo, ref_hi = 57.0, 63.0
    for ax in (ax1, ax2):
        ax.axhspan(ref_lo, ref_hi, color="#9CA3AF", alpha=0.14, zorder=1)
        ax.axhline(ref_lo, color="#6B7280", lw=0.9, ls="--", zorder=1)
        ax.text(
            0.02,
            ref_lo + 0.4,
            "Ext. Lit. Ref: 64x64 ViT/Swin from scratch (K=256, 4x token budget)",
            transform=ax.get_yaxis_transform(),
            fontsize=7.0,
            color="#4B5563",
            va="bottom",
        )
        ax.set_ylim(min(s0["best_top1"], s1["best_top1"]) - 4.0, max(top_max, ref_hi) + 2.0)

    ips_vals = [s0["median_ips"], s1["median_ips"]]
    ax1.set_xlim(min(ips_vals) * 0.80, max(ips_vals) * 1.18)
    ax1.set_xlabel("Median Training Throughput (images/sec, higher is better →)")
    ax1.set_ylabel("Best Validation Top-1 (%)")
    ax1.set_title("Accuracy vs. Throughput")
    ax1.legend(loc="lower left")

    vram_vals = [s0["peak_vram_mb"], s1["peak_vram_mb"]]
    ax2.set_xlim(min(vram_vals) * 0.85, max(vram_vals) * 1.18)
    ax2.set_xlabel("Peak Training VRAM (MB, lower is better ←)")
    ax2.set_ylabel("Best Validation Top-1 (%)")
    ax2.set_title(f"Accuracy vs. Peak VRAM (ΔVRAM {v_diff:+.1f}%)")
    ax2.legend(loc="lower left")

    fig.suptitle(
        f"Resource–Accuracy Pareto (Iso-Param: {p0_m:.2f}M vs {p1_m:.2f}M [{p_diff:+.2f}%], Iso-Token K=64)",
        fontweight="bold",
    )
    return _save_fig(fig, out_path, plt)


def plot_08_quadtree_overlay(eval_cache: dict[str, Any], out_path: Path) -> Path:
    """Side-by-side 8-sample overlay: Left=a0 8x8 Uniform, Right=a1 K=64 H1SS."""
    plt, patches, _ = _configure_matplotlib()
    samples = eval_cache.get("samples", [])[:8]
    if not samples:
        raise ValueError("eval_cache contains no samples for quadtree overlay.")

    n_pairs = len(samples)
    n_rows = 4
    fig, axes = plt.subplots(n_rows, 4, figsize=(12.0, 12.2), layout="constrained")

    cat_label = {
        "a0_wrong_a1_right": "a0✗ a1✓",
        "fine_detail_focus": "Fine L4",
        "complex_bg_mix": "Mixed BG",
        "a0_right_a1_wrong": "a0✓ a1✗",
    }

    for i in range(n_rows * 2):
        r = i // 2
        c_pair = (i % 2) * 2
        ax_u = axes[r, c_pair]
        ax_f = axes[r, c_pair + 1]
        if i >= n_pairs:
            ax_u.axis("off")
            ax_f.axis("off")
            continue

        sample = samples[i]
        rgb = _decode_rgb_png_b64(sample["rgb_png_b64"])
        h, w = rgb.shape[:2]

        # Left: a0 8x8 uniform
        ax_u.imshow(rgb)
        for gx in range(8):
            for gy in range(8):
                ax_u.add_patch(
                    patches.Rectangle(
                        (gx * w / 8.0, gy * h / 8.0),
                        w / 8.0,
                        h / 8.0,
                        linewidth=0.55,
                        edgecolor="#FFFFFF",
                        facecolor="none",
                        alpha=0.75,
                    )
                )
        ax_u.axis("off")
        s0_mark = "✓" if sample["ok0"] else "✗"
        ax_u.set_title(f"{sample['class_name'][:16]} | a0 {s0_mark} (8x8)", fontsize=8.2)

        # Right: a1 K=64 H1SS
        ax_f.imshow(rgb)
        for box, d in zip(sample["boxes"], sample["depths"]):
            if d < 1:
                continue
            x1, y1, x2, y2 = box
            ax_f.add_patch(
                patches.Rectangle(
                    (x1 * w, y1 * h),
                    (x2 - x1) * w,
                    (y2 - y1) * h,
                    linewidth=0.95,
                    edgecolor=LEVEL_COLORS.get(int(d), "#FFFFFF"),
                    facecolor="none",
                )
            )
        ax_f.axis("off")
        s1_mark = "✓" if sample["ok1"] else "✗"
        tag = cat_label.get(sample.get("category", ""), "")
        ax_f.set_title(f"a1 {s1_mark} (H1SS) [{tag}]", fontsize=8.2)

    legend_handles = [
        patches.Patch(edgecolor=LEVEL_COLORS[lv], facecolor="none", lw=1.6, label=f"Level {lv} ({64 // (1 << lv)}x{64 // (1 << lv)} px)")
        for lv in (2, 3, 4)
    ]
    fig.legend(handles=legend_handles, loc="outside lower center", ncol=3, frameon=True)
    fig.suptitle(
        "Adaptive Quadtree Partition Overlay: a0 Uniform 8x8 vs. a1 H1SS K=64",
        fontweight="bold",
        fontsize=12.0,
    )
    return _save_fig(fig, out_path, plt)


def plot_09_depth_and_class_waterfall(
    a1: list[dict[str, Any]],
    out_path: Path,
    *,
    eval_cache: dict[str, Any] | None = None,
) -> Path:
    plt, _, _ = _configure_matplotlib()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7), layout="constrained")

    # Left panel: Token depth distribution stacked area over epochs
    epochs = [r["epoch_num"] for r in a1]
    l2 = np.array([r["depth_distribution"].get(2, 0.0) * 100.0 for r in a1])
    l3 = np.array([r["depth_distribution"].get(3, 0.0) * 100.0 for r in a1])
    l4 = np.array([r["depth_distribution"].get(4, 0.0) * 100.0 for r in a1])
    l1 = np.array([r["depth_distribution"].get(1, 0.0) * 100.0 for r in a1])

    series, s_labels, s_colors = [], [], []
    for arr, name, col in (
        (l1, "Level 1 (32x32)", LEVEL_COLORS[1]),
        (l2, "Level 2 (16x16)", LEVEL_COLORS[2]),
        (l3, "Level 3 (8x8)", LEVEL_COLORS[3]),
        (l4, "Level 4 (4x4)", LEVEL_COLORS[4]),
    ):
        if np.any(arr > 0):
            series.append(arr)
            s_labels.append(name)
            s_colors.append(col)

    if series:
        ax1.stackplot(epochs, *series, labels=s_labels, colors=s_colors, alpha=0.85)
        ax1.set_ylim(0.0, 100.0)
    else:
        ax1.text(0.5, 0.5, "No depth_distribution telemetry recorded", ha="center", va="center", transform=ax1.transAxes)

    s1 = summarize_run(a1, "a1")
    note_parts = []
    if s1["final_iou"] is not None:
        note_parts.append(f"Final IoU={s1['final_iou']:.3f}")
    if s1["final_eta_bet"] is not None:
        note_parts.append(f"η_bet={s1['final_eta_bet']:.3f}")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Token Share (%)")
    ax1.set_title("a1 Token Depth Distribution Over Training" + (f"\n({', '.join(note_parts)})" if note_parts else ""))
    if series:
        ax1.legend(loc="lower left")

    # Right panel: 200-class per-class ΔTop-1 waterfall
    if eval_cache is not None and "class_acc_a0" in eval_cache and "class_acc_a1" in eval_cache:
        acc0 = np.asarray(eval_cache["class_acc_a0"], dtype=np.float64) * 100.0
        acc1 = np.asarray(eval_cache["class_acc_a1"], dtype=np.float64) * 100.0
        names = list(eval_cache["class_names"])
        delta = acc1 - acc0
        order = np.argsort(-delta)
        d_sorted = delta[order]
        xs = np.arange(len(d_sorted))
        bar_colors = [COLOR_A1 if v >= 0 else COLOR_A0 for v in d_sorted]
        ax2.bar(xs, d_sorted, width=1.0, color=bar_colors, edgecolor="none")
        ax2.axhline(0.0, color=COLOR_NEUTRAL, lw=0.8)

        n_up = int((delta > 0).sum())
        n_tie = int((delta == 0).sum())
        n_dn = int((delta < 0).sum())
        mean_d = float(delta.mean())

        top5 = "\n".join(f"+{delta[idx]:.1f}% {names[idx][:18]}" for idx in order[:5])
        bot5 = "\n".join(f"{delta[idx]:.1f}% {names[idx][:18]}" for idx in order[-5:][::-1])
        ax2.text(
            0.34,
            0.96,
            f"Top-5 Gains:\n{top5}",
            transform=ax2.transAxes,
            fontsize=7.0,
            va="top",
            ha="left",
            color=COLOR_A1,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": COLOR_A1, "alpha": 0.95, "lw": 0.7},
        )
        ax2.text(
            0.66,
            0.04,
            f"Top-5 Drops:\n{bot5}",
            transform=ax2.transAxes,
            fontsize=7.0,
            va="bottom",
            ha="right",
            color=COLOR_A0,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": COLOR_A0, "alpha": 0.95, "lw": 0.7},
        )
        y_lo = min(float(d_sorted.min()), -1.0)
        y_hi = max(float(d_sorted.max()), 1.0)
        ax2.set_ylim(y_lo * 1.15, y_hi * 1.15)
        ax2.set_xlabel(f"Classes Ranked by ΔTop-1 (Improved {n_up} / Tied {n_tie} / Regressed {n_dn})")
        ax2.set_ylabel("Per-Class ΔTop-1 = Acc(a1) - Acc(a0) (pp)")
        ax2.set_title(f"200-Class ΔTop-1 Waterfall (Mean {mean_d:+.2f} pp)")
    else:
        ax2.text(
            0.5,
            0.5,
            "Per-class ΔTop-1 Waterfall\nPending checkpoint evaluation\n(--a0_ckpt / --a1_ckpt / --data_dir\nor --eval_cache)",
            ha="center",
            va="center",
            transform=ax2.transAxes,
            fontsize=9.5,
            color=COLOR_MUTED,
        )
        ax2.set_xticks([])
        ax2.set_yticks([])
        ax2.set_title("200-Class ΔTop-1 Waterfall (Pending Eval Cache)")

    fig.suptitle("Mechanism Analysis: Depth Capacity Utilization & Per-Class Gains", fontweight="bold")
    return _save_fig(fig, out_path, plt)


def plot_10_attribution_matrix(out_path: Path) -> Path:
    """Factor Decomposition & Ablation Route Matrix (visual table)."""
    plt, _, _ = _configure_matplotlib()
    fig, ax = plt.subplots(figsize=(11.5, 4.4), layout="constrained")
    ax.axis("off")

    columns = [
        "Config",
        "H1SS",
        "FiLM\n(32-state)",
        "RoPE Grid\nScale",
        "Pool\nHead",
        "Dual RoPE\n(phys ratio ρ)",
        "Epochs /\nRole",
    ]
    rows = [
        ["a0_uniform64", "✗ (8x8 Unif)", "off", "8.0 (L=3)", "cls", "1.00 (phys only)", "300 ep · Baseline anchor"],
        ["a1_fractal64", "✓ (K=64)", "fractal_frame", "16.0 (L=4)", "cls", "1.00 (phys only)", "300 ep · Joint anchor*"],
        ["a1_fractal64_measure", "✓ (K=64)", "fractal_frame", "16.0 (L=4)", "measure", "0.50 (dual)", "300 ep · Full default"],
        ["a0_scale16 (planned)", "✗ (8x8 Unif)", "off", "16.0 (L=4)", "cls", "1.00 (phys only)", "100 ep · Isolate 2x scale"],
        ["a3_film_off (funnel)", "✓ (K=64)", "off", "16.0 (L=4)", "cls", "1.00 (phys only)", "100 ep · Isolate FiLM"],
        ["a3_film_depth (funnel)", "✓ (K=64)", "depth_only", "16.0 (L=4)", "cls", "1.00 (phys only)", "100 ep · Isolate D4 frame"],
        ["a2_rho_0.50 (funnel)", "✓ (K=64)", "fractal_frame", "16.0 (L=4)", "cls", "0.50 (dual)", "100 ep · Isolate topo RoPE"],
    ]

    table = ax.table(
        cellText=rows,
        colLabels=columns,
        loc="center",
        cellLoc="center",
        colWidths=[0.20, 0.12, 0.12, 0.11, 0.08, 0.15, 0.22],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.6)
    table.scale(1.0, 2.0)

    for (r_idx, c_idx), cell in table.get_celld().items():
        cell.set_edgecolor("#D1D5DB")
        if r_idx == 0:
            cell.set_facecolor("#1F2937")
            cell.get_text().set_color("white")
            cell.get_text().set_weight("bold")
        elif r_idx == 1:
            cell.set_facecolor("#FFF7ED")
        elif r_idx == 2:
            cell.set_facecolor("#EFF6FF")
        elif r_idx == 3:
            cell.set_facecolor("#ECFDF5")
        else:
            cell.set_facecolor("#F9FAFB" if r_idx % 2 == 0 else "white")
        if c_idx == 0 and r_idx > 0:
            cell.get_text().set_weight("bold")

    ax.set_title(
        "Variable Attribution & 100-Epoch Funnel Decomposition Matrix\n"
        "*a1_fractal64 - a0_uniform64 is a JOINT anchor [H1SS + FiLM + 2x RoPE Grid Scale]; isolate individually via funnel.",
        fontsize=10.8,
        fontweight="bold",
        pad=14,
    )
    return _save_fig(fig, out_path, plt)


# ---------------------------------------------------------------------------
# 5. Auto-Populated Chinese Markdown Report
# ---------------------------------------------------------------------------

def _fmt_opt(val: float | None, fmt: str) -> str:
    return "—" if val is None else fmt.format(val)


def _fmt_depth_dist(dd: dict[int, float]) -> str:
    if not dd:
        return "—"
    return ", ".join(f"L{k}:{v * 100:.1f}%" for k, v in sorted(dd.items()))


def plot_11_routing_dynamics_timeline(
    a0: list[dict[str, Any]], a1: list[dict[str, Any]], out_path: Path
) -> Path:
    """3-row full-cycle routing dynamics timeline with ep 60-100 window & annealing curves."""
    plt, _, _ = _configure_matplotlib()
    fig, (ax1, ax2, ax3) = plt.subplots(
        3, 1, figsize=(10.2, 8.2), sharex=True, layout="constrained"
    )
    e0 = [r["epoch_num"] for r in a0]
    e1 = np.array([r["epoch_num"] for r in a1], dtype=np.float64)
    n_ep = max(len(a1), 1)
    prog = (e1 - 1.0) / max(n_ep - 1.0, 1.0)
    tau_curve = 1.0 - 0.7 * prog
    noise_curve = 1.0 - 1.0 * prog

    s1 = summarize_run(a1, "a1")
    best_ep = s1["best_epoch"]

    for ax in (ax1, ax2, ax3):
        ax.axvspan(60, 100, color="#FEF3C7", alpha=0.55, zorder=0)
        ax.axvline(best_ep, color=COLOR_A1, lw=1.0, ls=":", alpha=0.75, zorder=1)

    # Panel 1: Val Top-1 (%)
    ax1.plot(e0, [r["val_top1"] for r in a0], color=COLOR_A0, lw=1.7, ls="--", label="a0_uniform64 Val Top-1")
    ax1.plot(e1, [r["val_top1"] for r in a1], color=COLOR_A1, lw=1.9, ls="-", label="a1_fractal64 Val Top-1")
    ax1.text(80, ax1.get_ylim()[0] + 4.0 if ax1.get_ylim()[1] > 0 else 5.0, "ep 60-100\ngap window", ha="center", va="bottom", fontsize=7.5, color="#92400E")
    ax1.annotate(
        f"a1 peak {s1['best_top1']:.2f}%\n(ep {best_ep})",
        xy=(best_ep, s1["best_top1"]),
        xytext=(14, -20),
        textcoords="offset points",
        fontsize=7.6,
        color=COLOR_A1,
        arrowprops={"arrowstyle": "->", "color": COLOR_A1, "lw": 0.9},
    )
    ax1.set_ylabel("Val Top-1 (%)")
    ax1.set_title("Row 1: Validation Top-1 Trajectory (a0 vs. a1)")
    ax1.legend(loc="lower right")

    # Panel 2: Hard Pairwise IoU (left) & η_bet (right)
    ious = np.array([float(r["hard_pairwise_iou"] or 0.0) for r in a1])
    etas = np.array([float(r["eta_bet"] or 0.0) for r in a1])
    min_iou_idx = int(np.argmin(ious))
    min_iou_ep = int(e1[min_iou_idx])
    min_iou_val = float(ious[min_iou_idx])

    ln1 = ax2.plot(e1, ious, color=COLOR_A1, lw=1.9, label="Hard Pairwise IoU (left)")
    ax2.scatter([min_iou_ep], [min_iou_val], color=COLOR_A1, s=46, zorder=5)
    ax2.annotate(
        f"min IoU={min_iou_val:.4f}\n(ep {min_iou_ep})",
        xy=(min_iou_ep, min_iou_val),
        xytext=(10, 6),
        textcoords="offset points",
        fontsize=7.6,
        color=COLOR_A1,
        arrowprops={"arrowstyle": "->", "color": COLOR_A1, "lw": 0.8},
    )
    ax2.set_ylabel("Hard Pairwise IoU", color=COLOR_A1)
    ax2.tick_params(axis="y", labelcolor=COLOR_A1)
    ax2.set_ylim(max(0.0, min(ious.min() - 0.02, 0.92)), 1.015)

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ln2 = ax2_r.plot(e1, etas, color="#009E73", lw=1.8, ls="--", label="η_bet tree knapsack (right)")
    ax2_r.set_ylabel("Variance Capture η_bet", color="#009E73")
    ax2_r.tick_params(axis="y", labelcolor="#009E73")
    ax2_r.set_ylim(max(0.0, etas.min() - 0.02), min(1.0, etas.max() + 0.02))

    lines_2 = ln1 + ln2
    ax2.legend(lines_2, [l.get_label() for l in lines_2], loc="lower left")
    ax2.set_title("Row 2: Hard Topology Stability (IoU = 1.0000 Through ep 100) vs. η_bet")

    # Panel 3: L4% & L2% (left) + annealing schedules (right)
    l4_pct = np.array([r["depth_distribution"].get(4, 0.0) * 100.0 for r in a1])
    l2_pct = np.array([r["depth_distribution"].get(2, 0.0) * 100.0 for r in a1])
    la = ax3.plot(e1, l4_pct, color=LEVEL_COLORS[4], lw=1.9, label="L4 4x4 share % (left)")
    lb = ax3.plot(e1, l2_pct, color=LEVEL_COLORS[2], lw=1.7, ls="-.", label="L2 16x16 share % (left)")
    ax3.set_ylabel("Non-L3 Token Share (%)")
    ax3.set_ylim(-0.1, max(float(l4_pct.max()) * 1.28, 1.0))

    ax3_r = ax3.twinx()
    ax3_r.spines["top"].set_visible(False)
    lc = ax3_r.plot(e1, tau_curve, color="#6B7280", lw=1.3, ls=":", label="newton_tau 1.0→0.3 (right)")
    ld = ax3_r.plot(e1, noise_curve, color="#9CA3AF", lw=1.3, ls="--", label="noise_scale 1.0→0.0 (right)")
    ax3_r.set_ylabel("Annealing Schedule", color="#4B5563")
    ax3_r.tick_params(axis="y", labelcolor="#4B5563")
    ax3_r.set_ylim(-0.05, 1.08)

    lines_3 = la + lb + lc + ld
    ax3.legend(lines_3, [l.get_label() for l in lines_3], loc="center left", ncol=2, fontsize=7.8)
    ax3.set_xlabel("Epoch")
    ax3.set_title("Row 3: Non-Uniform Token Share (L4/L2 %) vs. Temperature / Noise Annealing")

    fig.suptitle(
        "Full-Cycle Routing Dynamics Timeline (a1_fractal64, Tiny-ImageNet 64x64)",
        fontweight="bold",
        fontsize=11.8,
    )
    return _save_fig(fig, out_path, plt)


def write_flint_data_json(
    a0: list[dict[str, Any]],
    a1: list[dict[str, Any]],
    out_dir: Path,
    *,
    milestones: tuple[float, ...],
    eval_cache: dict[str, Any] | None,
) -> Path:
    """Export flat, backend-ready record tables for Flint (``theme='nature'``)."""
    s0 = summarize_run(a0, "a0_uniform64")
    s1 = summarize_run(a1, "a1_fractal64")

    epoch_curves: list[dict[str, Any]] = []
    phase_points: list[dict[str, Any]] = []
    mark_set = set(PHASE_MARK_EPOCHS)
    for model_name, rows in (("a0_uniform64", a0), ("a1_fractal64", a1)):
        for r in rows:
            rec = {
                "model": model_name,
                "epoch_num": r["epoch_num"],
                "step": r["step"],
                "train_loss": round(r["train_loss"], 6),
                "val_loss": None if math.isnan(r["val_loss"]) else round(r["val_loss"], 6),
                "gen_gap": None if math.isnan(r["gen_gap"]) else round(r["gen_gap"], 6),
                "val_top1": round(r["val_top1"], 4),
                "val_top5": round(r["val_top5"], 4),
                "cum_minutes": round(r["cum_minutes"], 3),
                "img_per_sec": round(r["img_per_sec"], 2),
                "hard_pairwise_iou": r["hard_pairwise_iou"],
                "eta_bet": r["eta_bet"],
                "spatial_kl": r["spatial_kl"],
                "n_eff": r["n_eff"],
            }
            epoch_curves.append(rec)
            phase_points.append(
                {
                    "model": model_name,
                    "epoch_num": r["epoch_num"],
                    "train_loss": round(r["train_loss"], 6),
                    "val_top1": round(r["val_top1"], 4),
                    "milestone": f"E{r['epoch_num']}" if r["epoch_num"] in mark_set else None,
                }
            )

    dumbbell = [
        {
            "model": s["label"],
            "best_top1": round(s["best_top1"], 4),
            "best_epoch": s["best_epoch"],
            "final_top1": round(s["final_top1"], 4),
            "final_epoch": s["final_epoch"],
            "drawdown_pp": round(s["drawdown_pp"], 4),
            "min_val_loss_epoch": s["min_val_loss_epoch"],
        }
        for s in (s0, s1)
    ]

    milestone_rows: list[dict[str, Any]] = []
    for m in milestones:
        for model_name, rows in (("a0_uniform64", a0), ("a1_fractal64", a1)):
            c = first_crossing(rows, m)
            milestone_rows.append(
                {
                    "milestone": f"{m:g}%",
                    "target_top1": m,
                    "model": model_name,
                    "reached": c is not None,
                    "epochs": c["epoch_num"] if c else None,
                    "cum_minutes": round(c["cum_minutes"], 3) if c else None,
                }
            )

    pareto = [
        {
            "model": s["label"],
            "best_top1": round(s["best_top1"], 4),
            "median_ips": round(s["median_ips"], 2),
            "peak_vram_mb": round(s["peak_vram_mb"], 2),
            "params": s["params"],
            "params_m": round(s["params"] / 1e6, 4),
        }
        for s in (s0, s1)
    ]

    depth_series: list[dict[str, Any]] = []
    for r in a1:
        for lv in (1, 2, 3, 4):
            val = r["depth_distribution"].get(lv, 0.0)
            if val > 0.0 or lv in (2, 3, 4):
                depth_series.append(
                    {
                        "epoch_num": r["epoch_num"],
                        "level": f"Level {lv}",
                        "share_pct": round(val * 100.0, 4),
                    }
                )

    class_waterfall: list[dict[str, Any]] = []
    if eval_cache is not None and "class_acc_a0" in eval_cache and "class_acc_a1" in eval_cache:
        acc0 = np.asarray(eval_cache["class_acc_a0"], dtype=np.float64) * 100.0
        acc1 = np.asarray(eval_cache["class_acc_a1"], dtype=np.float64) * 100.0
        names = list(eval_cache["class_names"])
        delta = acc1 - acc0
        order = np.argsort(-delta)
        for rank, idx in enumerate(order):
            class_waterfall.append(
                {
                    "rank": int(rank + 1),
                    "class_idx": int(idx),
                    "class_name": names[int(idx)],
                    "acc_a0": round(float(acc0[idx]), 4),
                    "acc_a1": round(float(acc1[idx]), 4),
                    "delta_pp": round(float(delta[idx]), 4),
                }
            )

    payload = {
        "schema_version": 1,
        "theme_hint": "nature",
        "epoch_curves": epoch_curves,
        "phase_points": phase_points,
        "dumbbell": dumbbell,
        "milestones": milestone_rows,
        "pareto": pareto,
        "depth_series": depth_series,
        "class_waterfall": class_waterfall,
    }
    dest = out_dir / "flint_data.json"
    dest.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return dest


def write_markdown_report(
    a0: list[dict[str, Any]],
    a1: list[dict[str, Any]],
    out_dir: Path,
    *,
    milestones: tuple[float, ...],
    eval_cache: dict[str, Any] | None,
    has_overlay: bool,
) -> Path:
    s0 = summarize_run(a0, "a0_uniform64")
    s1 = summarize_run(a1, "a1_fractal64")
    cross = first_crossing(a1, s0["best_top1"])
    d_top1 = s1["best_top1"] - s0["best_top1"]
    d_final = s1["final_top1"] - s0["final_top1"]
    p_pct = ((s1["params"] - s0["params"]) / max(s0["params"], 1)) * 100.0
    ips_pct = ((s1["median_ips"] - s0["median_ips"]) / max(s0["median_ips"], 1e-6)) * 100.0
    vram_pct = ((s1["peak_vram_mb"] - s0["peak_vram_mb"]) / max(s0["peak_vram_mb"], 1e-6)) * 100.0

    cross_str = (
        f"{cross['cum_minutes']:.1f} min（ep {cross['epoch_num']}，train_loss={cross['train_loss']:.2f}）"
        if cross is not None
        else "尚未超越"
    )

    milestone_rows = []
    for m in milestones:
        c0 = first_crossing(a0, m)
        c1 = first_crossing(a1, m)
        e0_s = f"{c0['epoch_num']} ep / {c0['cum_minutes']:.1f} m" if c0 else "未达成"
        e1_s = f"{c1['epoch_num']} ep / {c1['cum_minutes']:.1f} m" if c1 else "未达成"
        milestone_rows.append(f"| {m:g}% | {e0_s} | {e1_s} |")

    class_summary_line = "待补充检查点评测（传入 `--a0_ckpt` / `--a1_ckpt` / `--data_dir` 或 `--eval_cache`）。"
    if eval_cache is not None and "class_acc_a0" in eval_cache:
        acc0 = np.asarray(eval_cache["class_acc_a0"], dtype=np.float64) * 100.0
        acc1 = np.asarray(eval_cache["class_acc_a1"], dtype=np.float64) * 100.0
        delta = acc1 - acc0
        class_summary_line = (
            f"200 类中：`a1` 提升 **{int((delta > 0).sum())}** 类，持平 **{int((delta == 0).sum())}** 类，"
            f"下降 **{int((delta < 0).sum())}** 类，逐类均值 **ΔTop-1 = {float(delta.mean()):+.2f} pp**。"
        )

    overlay_block = (
        "![Quadtree Overlay](figures/08_quadtree_overlay.png)"
        if has_overlay
        else "> ⚠️ 尚未提供检查点或 `eval_cache.json`，暂跳过 `08_quadtree_overlay.png`。运行带 `--a0_ckpt` / `--a1_ckpt` / `--data_dir` 的命令后自动生成。"
    )

    # Section 5: Full-cycle routing dynamics & L3 lock-in deep analysis
    a0_by_ep = {r["epoch_num"]: r for r in a0}
    a1_by_ep = {r["epoch_num"]: r for r in a1}
    min_iou_row = min(a1, key=lambda r: float(r["hard_pairwise_iou"] if r["hard_pairwise_iou"] is not None else 1.0))
    max_l4_row = max(a1, key=lambda r: r["depth_distribution"].get(4, 0.0))
    max_l2_row = max(a1, key=lambda r: r["depth_distribution"].get(2, 0.0))
    min_l3_row = min(a1, key=lambda r: r["depth_distribution"].get(3, 0.0))
    min_eta_row = min(a1, key=lambda r: float(r["eta_bet"] if r["eta_bet"] is not None else 1.0))
    max_eta_row = max(a1, key=lambda r: float(r["eta_bet"] if r["eta_bet"] is not None else 0.0))

    dyn_epochs = sorted(
        {
            e
            for e in (
                1,
                50,
                60,
                75,
                96,
                100,
                110,
                140,
                s1["best_epoch"],
                min_iou_row["epoch_num"],
                s1["final_epoch"],
            )
            if e in a1_by_ep and e in a0_by_ep
        }
    )
    dyn_table_rows: list[str] = []
    for e in dyn_epochs:
        r0 = a0_by_ep[e]
        r1 = a1_by_ep[e]
        dd = r1["depth_distribution"]
        tag = ""
        if e == s1["best_epoch"]:
            tag = " (Best)"
        elif e == min_iou_row["epoch_num"]:
            tag = " (Min IoU)"
        elif e == s1["final_epoch"]:
            tag = " (Final)"
        dyn_table_rows.append(
            f"| {e}{tag} | {r0['val_top1']:.2f}% | {r1['val_top1']:.2f}% | {r1['val_top1'] - r0['val_top1']:+.2f} pp | "
            f"{_fmt_opt(r1['hard_pairwise_iou'], '{:.4f}')} | {dd.get(2, 0.0) * 100:.2f}% | "
            f"{dd.get(3, 0.0) * 100:.2f}% | {dd.get(4, 0.0) * 100:.2f}% | "
            f"{_fmt_opt(r1['eta_bet'], '{:.4f}')} | {_fmt_opt(r1['spatial_kl'], '{:.5f}')} |"
        )

    ep100_note = ""
    if 100 in a1_by_ep:
        r100 = a1_by_ep[100]
        rbest = a1_by_ep[s1["best_epoch"]]
        ep100_note = (
            f"ep 100 时 `a1` 在 `IoU = {_fmt_opt(r100['hard_pairwise_iou'], '{:.4f}')}` 下已达 **{r100['val_top1']:.2f}%**，"
            f"而 ep {s1['best_epoch']} 冲到 **{rbest['val_top1']:.2f}%**（**{rbest['val_top1'] - r100['val_top1']:+.2f} pp**）时，"
            f"`L4` 刚好松动到 **{rbest['depth_distribution'].get(4, 0.0) * 100:.2f}%**"
            f"（`IoU = {_fmt_opt(rbest['hard_pairwise_iou'], '{:.4f}')}`）。"
        )

    lines = [
        "# Phase 1 实验对比报告：`a0_uniform64` vs `a1_fractal64`（Tiny-ImageNet 64×64）",
        "",
        "## 核心 KPI 速览",
        "",
        "| 指标 | `a0_uniform64` (Uniform 8×8) | `a1_fractal64` (H1SS K=64) | 差异 (`a1 - a0`) |",
        "| :--- | ---: | ---: | ---: |",
        f"| Params | {s0['params']:,} | {s1['params']:,} | {p_pct:+.2f}% |",
        f"| **Best Val Top-1** | **{s0['best_top1']:.2f}%** (ep {s0['best_epoch']}) | **{s1['best_top1']:.2f}%** (ep {s1['best_epoch']}) | **{d_top1:+.2f} pp** |",
        f"| Final Val Top-1 | {s0['final_top1']:.2f}% (ep {s0['final_epoch']}) | {s1['final_top1']:.2f}% (ep {s1['final_epoch']}) | {d_final:+.2f} pp |",
        f"| 尾段回撤 (Final - Best) | {s0['drawdown_pp']:+.2f} pp | {s1['drawdown_pp']:+.2f} pp | {s1['drawdown_pp'] - s0['drawdown_pp']:+.2f} pp |",
        f"| 峰值处 Train Loss | {s0['best_train_loss']:.3f} | {s1['best_train_loss']:.3f} | {s1['best_train_loss'] - s0['best_train_loss']:+.3f} |",
        f"| 最低 Val Loss | {s0['min_val_loss']:.3f} (ep {s0['min_val_loss_epoch']}) | {s1['min_val_loss']:.3f} (ep {s1['min_val_loss_epoch']}) | {s1['min_val_loss'] - s0['min_val_loss']:+.3f} |",
        f"| 中位吞吐 (img/s) | {s0['median_ips']:.1f} | {s1['median_ips']:.1f} | {ips_pct:+.1f}% |",
        f"| 峰值显存 (MB) | {s0['peak_vram_mb']:.0f} | {s1['peak_vram_mb']:.0f} | {vram_pct:+.1f}% |",
        f"| 追平 `a0` 峰值耗时 | {s0['best_cum_minutes']:.1f} min | {cross_str} | — |",
        f"| Hard Pairwise IoU (Final) | — (N/A) | {_fmt_opt(s1['final_iou'], '{:.4f}')} | — |",
        f"| η_bet (Final) | — (N/A) | {_fmt_opt(s1['final_eta_bet'], '{:.4f}')} | — |",
        f"| Spatial KL (Final) | — (N/A) | {_fmt_opt(s1['final_spatial_kl'], '{:.5f}')} | — |",
        f"| 深度分布 (Final) | {_fmt_depth_dist(s0['final_depth_dist'])} | {_fmt_depth_dist(s1['final_depth_dist'])} | — |",
        "",
        "## 基础训练曲线",
        "",
        "![Loss vs Epoch](figures/01_loss_vs_epoch.png)",
        "",
        "![Accuracy vs Epoch](figures/02_acc_vs_epoch.png)",
        "",
        "![Accuracy vs Time](figures/03_acc_vs_time.png)",
        "",
        "## 一、泛化效率与过拟合诊断",
        "",
        f"泛化相图以**倒序 `train_loss`** 为横轴剥离优化速度快慢干扰。`a1_fractal64` 追平 `a0_uniform64` 峰值（{s0['best_top1']:.2f}%）时所处位置：{cross_str}。",
        "",
        "![Generalization Phase Diagram](figures/04_generalization_phase.png)",
        "",
        "在无 Mixup/CutMix 的 `aug=\"clean\"` 口径下，过拟合鸿沟曲线与 Best → Final 哑铃图量化了尾段回撤：",
        "",
        "![Overfitting Gap and Dumbbell](figures/05_overfitting_gap_dumbbell.png)",
        "",
        "## 二、效率与资源权衡",
        "",
        "| 目标 Top-1 里程碑 | `a0_uniform64` (Epoch / Wall-Clock) | `a1_fractal64` (Epoch / Wall-Clock) |",
        "| :--- | ---: | ---: |",
        *milestone_rows,
        "",
        "![Time and Epochs to Accuracy](figures/06_time_epochs_to_accuracy.png)",
        "",
        "![Resource-Accuracy Pareto](figures/07_resource_pareto.png)",
        "",
        "## 三、架构机制与可解释性",
        "",
        overlay_block,
        "",
        f"逐类分析：{class_summary_line}",
        "",
        "![Depth Distribution and Class Waterfall](figures/09_depth_and_class_waterfall.png)",
        "",
        "## 四、变量归因与 100 ep 漏斗拆账路线",
        "",
        "当前 `a1_fractal64 - a0_uniform64` 严格界定为 **`[H1SS + 32-state FractalFrameFiLM + 2× RoPE Grid Scale]` 联合锚点增益**，将在下一批 100 ep 同口径漏斗（以 `a1_fractal64_100ep` 为统一基准）中逐项剥离：",
        "",
        "![Attribution Matrix](figures/10_attribution_matrix.png)",
        "",
        "## 五、路由全周期动力学与现象记录（待归因）",
        "",
        "![Routing Dynamics Timeline](figures/11_routing_dynamics_timeline.png)",
        "",
        "### 5.1 关键现象记录（全周期遥测与初始化前向实测）",
        "",
        f"- **300 轮极值与阶段特征**：最小 `Hard Pairwise IoU` = **`{_fmt_opt(min_iou_row['hard_pairwise_iou'], '{:.4f}')}`**（ep {min_iou_row['epoch_num']}）；"
        f"最大 `L4%` = **`{max_l4_row['depth_distribution'].get(4, 0.0) * 100:.2f}%`**（ep {max_l4_row['epoch_num']}）；"
        f"最大 `L2%` = **`{max_l2_row['depth_distribution'].get(2, 0.0) * 100:.2f}%`**（ep {max_l2_row['epoch_num']}）；"
        f"最小 `L3%` = **`{min_l3_row['depth_distribution'].get(3, 0.0) * 100:.2f}%`**（ep {min_l3_row['epoch_num']}）；"
        f"`η_bet` 区间 **`{_fmt_opt(min_eta_row['eta_bet'], '{:.4f}')}`**（ep {min_eta_row['epoch_num']}）→ **`{_fmt_opt(max_eta_row['eta_bet'], '{:.4f}')}`**（ep {max_eta_row['epoch_num']}）。",
        "- **前中期现象（ep 1–100）**：在 `ep 1 → ep 100`（含 `ep 60–100` 拉距窗口，`a1` 于 ep 100 率先达到 `52.74%` 并超过 `a0` 全周期峰值），验证集上 `a1_fractal64` 硬路由始终停留在 **`L3 = 100.00%`、`IoU = 1.0000`**，同时 `η_bet` 维持在 `0.805–0.808`。这与“前中期活跃、后期才退化回 8×8”的预期形态不符。",
        "- **中后期现象（ep 110–300）**：`ep 110` 起开始出现少量非均匀切分，于 `ep 193` 达到全周期最高非均匀度（`IoU = 0.9408`, `L4 = 2.35%`, `L2 = 0.59%`），尾段略微回弹至 `ep 300`（`IoU = 0.9742`, `L4 = 0.99%`），而 `η_bet` 在后半程持续升至 `0.8449`。",
        "- **`ep 155 → ep 193` 高台滞留与“尾段断崖”集中爆发**：`a0` 在 ep 148 触顶（`52.69%`）后即持续滑坡（ep 155 `52.41%` → ep 193 `52.09%`）；而 `a1` 在 ep 155 触顶（`53.55%`）后直到 ep 193 仍稳在 `53.45%`（38 轮仅微跌 `0.10 pp`，`ΔTop-1` 拉大至全表极值 **`+1.36 pp`**）。`a1` 全周期 `-2.32 pp` 总回撤中，有 **`-2.22 pp`（约 96%）** 集中在 `ep 193 → ep 300` 爆发，且与 `L4%` 回缩（`2.35% → 0.99%`）及 `η_bet` 加速上扬（`0.8186 → 0.8449`）同步出现；仅看 Best → Final 哑铃图会掩盖这近 40 轮的稳定高台期。",
        "- **`ep 100 → ep 140` 滞涨期与松动后跃升**：`a1` 在 ep 97 追平 `52.69%`、ep 100 达 `52.74%` 后，`ep 100 → ep 140` 整整 40 轮基本原地踏步（`52.74% → 52.66% → 52.68%`），领先优势一度被 `a0` 从 `+0.67 pp` 追近至 `+0.22 pp`，恰好与硬路由首次松动（`L4: 0.00% → 2.28%`, `IoU → 0.9419`）重合；随后 `ep 140 → ep 155` 跃升 `+0.87 pp` 时 `L4` 回落至 `1.15%`，ep 193 又涨回 `2.35%`。",
        f"- **`Val Loss` 触底与 `Val Top-1` 触顶的过自信剪刀差**：`a0` 最低 Val Loss 在 ep {s0['min_val_loss_epoch']}（`{s0['min_val_loss']:.3f}`）、Best Top-1 在 ep {s0['best_epoch']}（间隔 **`{s0['best_epoch'] - s0['min_val_loss_epoch']}` 轮**）；`a1` 最低 Val Loss 在 ep {s1['min_val_loss_epoch']}（`{s1['min_val_loss']:.3f}`，早 10 轮）、Best Top-1 一直爬到 ep {s1['best_epoch']}（间隔长达 **`{s1['best_epoch'] - s1['min_val_loss_epoch']}` 轮**，期间 Top-1 从 `51.55%` 续涨 **`+2.00 pp`**）。因此 100 ep 漏斗适合做同口径相对排位与变量拆账，不宜直接将 100 ep 终值差线性外推为 300 ep 峰值收益。",
        "- **`ep 50–100` 软指标暗流**：在硬树 `IoU = 1.0000` 期间，`η_bet` 从 ep 1 的 `0.8417` 下探至 ep 58 全周期最低点 `0.8044` 后立即转头单调爬升，紧接 `ep 60 → ep 75` `ΔTop-1` 从 `-0.17 pp` 拉开至 `+0.80 pp`；同期 `Spatial KL` 从 ep 50 的 `0.00053` 翻倍涨至 ep 96–100 的 `0.00119 / 0.00111`，提示底层打分器软分布早在 ep 60 前后已开始空间分化。",
        "- **初始化前向实测（`64×64` 合成高对比度图，32 样本）**：`RegionScorer` 中 `rd_prior_weight` 为可学习标量参数（初值 `0.25`），`w2` / `stat_mlp_out` / `depth_bias` 均为零初始化。步 0 前向实测显示：",
        "  - 当前默认（`K=64, rd=0.25`）：`L2/L3/L4 = 0.00% / 100.00% / 0.00%`，`ℓ_split` 在 `d=1/2/3` 均值依次为 `-1.022 / -2.177 / -3.396`；",
        "  - 仅清零 `rd=0.0`（含随机头 `std=0.1` 或 `std=1.0`）：在 `K=64` 下仍为 `0.00% / 100.00% / 0.00%`，`d=1/2/3` 的 `ℓ_split` 均值依次为 `-0.693 / -1.386 / -2.079`（`std=0.0` 时）；",
        "  - 非 `4^n` 预算 `K=49 (m=15)` 与 `K=76 (m=24)`（`rd=0.25`）：步 0 即分别出现 `L2/L3 = 10.20% / 89.80%` 与 `L3/L4 = 78.95% / 21.05%` 混合分布。",
        "",
        "| Epoch | `a0` Top-1 | `a1` Top-1 | `ΔTop-1` | `a1` IoU | `L2%` | `L3%` | `L4%` | `η_bet` | Spatial KL |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        *dyn_table_rows,
        "",
        "### 5.2 待检验的候选解释（不提前钉死单一原因）",
        "",
        "当前数据仅能确立上述现象，以下几类机制均作为**待检验的并列候选假设**保留，需通过后续对照实验逐项区分：",
        "",
        f"1. **静态配置差异的贡献**：`ep 1–100` 期间硬路由虽保持 `L3 = 100%`，但 `a1_fractal64` 相对 `a0_uniform64` 仍存在 `32-state FractalFrameFiLM` 与 `2× RoPE grid_scale (8.0 → 16.0)` 两处静态差异，其各自贡献占比尚待拆账。",
        "2. **训练期软权重与探索噪声的隐式正则**：在验证集硬树 `IoU = 1.0000` 期间，`η_bet` 仍停留在 `0.805–0.808` 且训练期存在 `noise_scale > 0`，软路由与噪声扰动是否在前中期提供了额外正则化效应仍需纯静态对照剥离。",
        f"3. **`ep 100 → ep {s1['best_epoch']}` 二段增益与 `L4` 松动的关系**：{ep100_note}这两者在时间上同步出现，但是否存在因果贡献尚未证实。",
        "4. **开局全 `L3` 现象的多因素交互**：初始化前向实测提示，`_conditional_log_chain` 的逐层负累加、`rd_prior_weight` 的负深度偏置、`K=64 (m=20 = 4 + 16)` 恰好落在 `d=2/d=3` 边界以及 `64×64` 下 `L4` 仅剩 `1×1` 特征像素，均可能共同参与塑造了开局分布；各因素的权重占比仍需单变量实验验证。",
        "",
        "### 5.3 后续低成本核验与消融优先级",
        "",
        "- **零重训反事实评测**：取 `best.pt`（ep 155）在推理期强制锁死均匀 `L3`（`8×8`），对比干预前后的 Val Top-1，直接检验后半程微弱的 `~1%` 非均匀切分是否承载有效判别信息。若保留有中间检查点，建议将 **`ep 140`、`ep 155`、`ep 193`** 三个节点一并评测，以区分“松动期短暂阵痛”与“常规验证集波动”。",
        "- **100 ep 漏斗拆账优先级**：优先运行 **`a0_scale16`**（纯均匀 `8×8` + `grid_scale=16.0`）、**`a0_scale16 + FiLM`** 与 **`a3_film_off`**，先将非路由增益无损拆出并建立干净的强静态基线 **`a0_fair`**（以 `a1_fractal64_100ep` 为同口径对照）。",
        "- **路由激活度探索的候选方向**：",
        "  1. 非 `4^n` 预算对照（如 `K=49, m=15` 或 `K=76, m=24`），在数学上避开 `m=20=4+16` 的均匀截断点；",
        "  2. 调节 `rd_prior_weight`、零初始化或为内部节点引入正基线偏置（观察跨层 `ℓ_split` 竞争是否提前启动）；",
        "  3. 在更高分辨率（如 `224×224` ImageNet-100，此时 `K=64` 对应真正的稀疏压缩）下检验动态四叉树的行为与收益。",
        "",
    ]

    report_path = out_dir / "report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


# ---------------------------------------------------------------------------
# 6. Synthetic --demo Generator (Verifies All 10 Figures + Deduplication)
# ---------------------------------------------------------------------------

def _generate_demo_inputs(demo_dir: Path) -> tuple[Path, Path, Path]:
    rng = np.random.default_rng(20270101)
    demo_dir.mkdir(parents=True, exist_ok=True)
    a0_path = demo_dir / "a0_metrics.jsonl"
    a1_path = demo_dir / "a1_metrics.jsonl"
    cache_path = demo_dir / "eval_cache.json"

    def _synth_jsonl(path: Path, is_a1: bool) -> None:
        lines: list[str] = []
        steps_per_ep = 390
        for ep in range(300):
            prog = ep / 299.0
            if not is_a1:
                train_loss = 5.30 * math.exp(-ep / 45.0) + 1.48 + rng.normal(0, 0.015)
                val_loss = 5.30 * math.exp(-ep / 40.0) + 1.92 + 0.48 * max(0.0, prog - 0.34) ** 1.3
                top1 = 0.5269 * (1.0 - math.exp(-ep / 30.0)) - 0.0293 * max(0.0, prog - 0.48) / 0.52
                top5 = min(0.80, top1 + 0.24 * (1.0 - math.exp(-ep / 25.0)))
                ips = 2260.0 + rng.normal(0, 22.0)
                vram = 2574.0
                params = 5369996
                ev = {
                    "loss": float(max(0.5, val_loss)),
                    "top1": float(max(0.005, min(0.95, top1))),
                    "top5": float(max(0.02, min(0.99, top5))),
                    "hard_pairwise_iou": 0.0,
                    "spatial_kl": 0.0,
                    "eta_bet": 1.0,
                    "depth_distribution": {"3": 1.0},
                }
            else:
                train_loss = 5.30 * math.exp(-ep / 48.0) + 1.54 + rng.normal(0, 0.015)
                val_loss = 5.30 * math.exp(-ep / 38.0) + 1.78 + 0.36 * max(0.0, prog - 0.42) ** 1.3
                top1 = 0.5585 * (1.0 - math.exp(-ep / 28.0)) - 0.0185 * max(0.0, prog - 0.60) / 0.40
                top5 = min(0.84, top1 + 0.23 * (1.0 - math.exp(-ep / 24.0)))
                ips = 1510.0 + rng.normal(0, 18.0)
                vram = 3107.0
                params = 5385461
                l4 = 0.10 + 0.34 * (1.0 - math.exp(-ep / 55.0))
                l2 = 0.06 + 0.18 * (1.0 - math.exp(-ep / 50.0))
                l3 = max(0.05, 1.0 - l4 - l2)
                ev = {
                    "loss": float(max(0.5, val_loss)),
                    "top1": float(max(0.005, min(0.95, top1))),
                    "top5": float(max(0.02, min(0.99, top5))),
                    "hard_pairwise_iou": float(0.98 - 0.44 * (1.0 - math.exp(-ep / 45.0))),
                    "spatial_kl": float(0.001 + 0.045 * (1.0 - math.exp(-ep / 60.0))),
                    "eta_bet": float(0.86 + 0.11 * (1.0 - math.exp(-ep / 65.0))),
                    "depth_distribution": {"2": l2, "3": l3, "4": l4},
                }
            rec = {
                "epoch": ep,
                "step": (ep + 1) * steps_per_ep,
                "train_loss": float(max(0.3, train_loss)),
                "lr": 1e-3 * 0.5 * (1.0 + math.cos(math.pi * prog)),
                "img_per_sec": float(max(100.0, ips)),
                "peak_vram_mb": vram,
                "params": params,
                "eval": ev,
            }
            lines.append(json.dumps(rec))
            # Inject duplicate resumed epoch to test deduplication
            if ep in (48, 104):
                dup = dict(rec)
                dup["train_loss"] = rec["train_loss"] + 0.01
                lines.append(json.dumps(rec))
                lines.insert(-1, json.dumps(dup))
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    _synth_jsonl(a0_path, is_a1=False)
    _synth_jsonl(a1_path, is_a1=True)

    # Build 8 synthetic 64x64 images with valid 64-leaf quadtrees (m=20 splits)
    class_names = [f"demo_class_{i:03d}" for i in range(200)]
    acc0 = np.clip(rng.normal(0.527, 0.12, size=200), 0.1, 0.95)
    acc1 = np.clip(acc0 + rng.normal(0.031, 0.06, size=200), 0.1, 0.98)

    def _synth_tree(seed: int) -> tuple[list[list[float]], list[int]]:
        lrng = np.random.default_rng(seed)
        leaves: list[tuple[float, float, float, float, int]] = [
            (0.0, 0.0, 0.5, 0.5, 1),
            (0.5, 0.0, 1.0, 0.5, 1),
            (0.0, 0.5, 0.5, 1.0, 1),
            (0.5, 0.5, 1.0, 1.0, 1),
        ]
        for _ in range(20):
            # Prefer splitting leaves near image center
            weights = np.array(
                [
                    1.0 if d >= 4 else (0.1 + math.exp(-8.0 * (((x1 + x2) / 2 - 0.5) ** 2 + ((y1 + y2) / 2 - 0.5) ** 2)))
                    for (x1, y1, x2, y2, d) in leaves
                ]
            )
            splittable = [i for i, (_, _, _, _, d) in enumerate(leaves) if d < 4]
            sw = weights[splittable]
            sw /= sw.sum()
            pick = int(lrng.choice(splittable, p=sw))
            x1, y1, x2, y2, d = leaves.pop(pick)
            xm, ym = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            leaves.extend(
                [
                    (x1, y1, xm, ym, d + 1),
                    (xm, y1, x2, ym, d + 1),
                    (x1, ym, xm, y2, d + 1),
                    (xm, ym, x2, y2, d + 1),
                ]
            )
        return [[x1, y1, x2, y2] for (x1, y1, x2, y2, _) in leaves], [d for (_, _, _, _, d) in leaves]

    yy, xx = np.mgrid[0:64, 0:64]
    cats = ["a0_wrong_a1_right"] * 4 + ["fine_detail_focus"] * 2 + ["complex_bg_mix", "a0_right_a1_wrong"]
    samples: list[dict[str, Any]] = []
    for i, cat in enumerate(cats):
        r2 = ((xx - 32.0) / 14.0) ** 2 + ((yy - 32.0) / 14.0) ** 2
        bg = 0.25 + 0.15 * np.sin(xx / 6.0 + i)
        fg = np.exp(-r2)
        rgb = np.stack(
            [
                np.clip(bg + 0.65 * fg, 0.0, 1.0),
                np.clip(bg * 0.9 + 0.45 * fg * (0.5 + 0.5 * np.cos(i)), 0.0, 1.0),
                np.clip(bg * 1.1 + 0.25 * fg, 0.0, 1.0),
            ],
            axis=-1,
        )
        rgb_u8 = (rgb * 255.0).round().astype(np.uint8)
        boxes, depths = _synth_tree(100 + i)
        samples.append(
            {
                "idx": i,
                "class_idx": i,
                "class_name": class_names[i],
                "wnid": f"n0000{i:03d}",
                "ok0": cat in ("fine_detail_focus", "complex_bg_mix", "a0_right_a1_wrong"),
                "ok1": cat != "a0_right_a1_wrong",
                "category": cat,
                "margin1": 0.45,
                "rgb_png_b64": _encode_rgb_png_b64(rgb_u8),
                "boxes": boxes,
                "depths": depths,
            }
        )

    cache = {
        "source": {"mode": "synthetic_demo"},
        "class_names": class_names,
        "wnids": [f"n0000{i:03d}" for i in range(200)],
        "class_total": [50] * 200,
        "class_acc_a0": acc0.tolist(),
        "class_acc_a1": acc1.tolist(),
        "samples": samples,
    }
    cache_path.write_text(json.dumps(cache), encoding="utf-8")
    return a0_path, a1_path, cache_path


# ---------------------------------------------------------------------------
# 7. CLI Entry Point
# ---------------------------------------------------------------------------

def parse_milestones(text: str) -> tuple[float, ...]:
    vals = [float(x.strip()) for x in text.split(",") if x.strip()]
    if not vals:
        raise ValueError("At least one milestone is required.")
    return tuple(vals)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze and plot a0_uniform64 vs a1_fractal64.")
    parser.add_argument("--a0_metrics", type=Path, default=None)
    parser.add_argument("--a1_metrics", type=Path, default=None)
    parser.add_argument("--a0_ckpt", type=Path, default=None)
    parser.add_argument("--a1_ckpt", type=Path, default=None)
    parser.add_argument("--data_dir", type=Path, default=None)
    parser.add_argument("--eval_cache", type=Path, default=None)
    parser.add_argument("--output_dir", type=Path, default=Path("benchmarks/results/phase1/report_a0_a1"))
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--images_per_epoch", type=int, default=None)
    parser.add_argument("--milestones", type=str, default="40,45,50,52.5")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--demo", action="store_true", help="Run end-to-end with synthetic demo data.")
    args = parser.parse_args()

    out_dir: Path = args.output_dir
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    milestones = parse_milestones(args.milestones)

    eval_cache: dict[str, Any] | None = None
    if args.demo:
        a0_path, a1_path, cache_path = _generate_demo_inputs(out_dir / "_demo_inputs")
        eval_cache = load_eval_cache(cache_path)
    else:
        if args.a0_metrics is None or args.a1_metrics is None:
            parser.error("--a0_metrics and --a1_metrics are required unless --demo is set.")
        a0_path = args.a0_metrics
        a1_path = args.a1_metrics
        if args.eval_cache is not None:
            eval_cache = load_eval_cache(args.eval_cache)
        elif args.a0_ckpt is not None and args.a1_ckpt is not None and args.data_dir is not None:
            eval_cache = evaluate_checkpoints_and_cache(
                args.a0_ckpt,
                args.a1_ckpt,
                args.data_dir,
                out_dir / "eval_cache.json",
                batch_size=args.batch_size,
                num_workers=args.num_workers,
            )

    a0 = load_metrics_jsonl(a0_path, batch_size=args.batch_size, images_per_epoch=args.images_per_epoch)
    a1 = load_metrics_jsonl(a1_path, batch_size=args.batch_size, images_per_epoch=args.images_per_epoch)

    written: list[Path] = [
        plot_01_loss_vs_epoch(a0, a1, fig_dir / "01_loss_vs_epoch.png"),
        plot_02_acc_vs_epoch(a0, a1, fig_dir / "02_acc_vs_epoch.png"),
        plot_03_acc_vs_time(a0, a1, fig_dir / "03_acc_vs_time.png"),
        plot_04_generalization_phase(a0, a1, fig_dir / "04_generalization_phase.png"),
        plot_05_overfitting_gap_dumbbell(a0, a1, fig_dir / "05_overfitting_gap_dumbbell.png"),
        plot_06_time_epochs_to_accuracy(a0, a1, fig_dir / "06_time_epochs_to_accuracy.png", milestones=milestones),
        plot_07_resource_pareto(a0, a1, fig_dir / "07_resource_pareto.png"),
    ]
    has_overlay = False
    if eval_cache is not None and eval_cache.get("samples"):
        written.append(plot_08_quadtree_overlay(eval_cache, fig_dir / "08_quadtree_overlay.png"))
        has_overlay = True
    written.append(
        plot_09_depth_and_class_waterfall(
            a1, fig_dir / "09_depth_and_class_waterfall.png", eval_cache=eval_cache
        )
    )
    written.append(plot_10_attribution_matrix(fig_dir / "10_attribution_matrix.png"))
    written.append(plot_11_routing_dynamics_timeline(a0, a1, fig_dir / "11_routing_dynamics_timeline.png"))

    flint_path = write_flint_data_json(
        a0,
        a1,
        out_dir,
        milestones=milestones,
        eval_cache=eval_cache,
    )
    report_path = write_markdown_report(
        a0,
        a1,
        out_dir,
        milestones=milestones,
        eval_cache=eval_cache,
        has_overlay=has_overlay,
    )
    print(f"[analyze_a0_a1] Generated {len(written)} figures + {flint_path.name} + {report_path}")
    print(f"[analyze_a0_a1] a0 epochs={len(a0)}, a1 epochs={len(a1)}, overlay={has_overlay}")


if __name__ == "__main__":
    main()
