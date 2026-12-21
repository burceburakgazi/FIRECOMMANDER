"""Generate real V4 training, validation, and prediction figures for FIRECOMMANDER.

Run after src/24_train_unet_more_data_v4.py finishes successfully.
All examples come from the saved train.zarr validation split, never eval.zarr.
This script does not train or change the selected model/threshold.

Usage:
    python src/25_visualize_unet_v4_results.py
    python src/25_visualize_unet_v4_results.py --skip-gallery
"""

from __future__ import annotations

import argparse
import csv
import importlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset


BASE_DIR = Path(__file__).resolve().parent.parent
TRAINING_DIR = BASE_DIR / "outputs" / "training"
VALIDATION_DIR = BASE_DIR / "outputs" / "validation_analysis"
FIGURE_DIR = BASE_DIR / "outputs" / "visualizations"

V3_HISTORY_PATH = TRAINING_DIR / "unet_more_data_v3_history.csv"
V4_HISTORY_PATH = TRAINING_DIR / "unet_more_data_v4_history.csv"
V4_SPLIT_PATH = TRAINING_DIR / "unet_more_data_v4_split_indices.npz"
V3_GROUPS_PATH = VALIDATION_DIR / "unet_more_data_v3_groups.csv"
V4_GROUPS_PATH = VALIDATION_DIR / "unet_more_data_v4_groups.csv"
V4_METRICS_PATH = VALIDATION_DIR / "unet_more_data_v4_metrics.csv"
V4_THRESHOLDS_PATH = VALIDATION_DIR / "unet_more_data_v4_thresholds.csv"
MODEL_COMPARISON_PATH = VALIDATION_DIR / "unet_v1_v2_v3_v4_validation.csv"
MODEL_PATH = BASE_DIR / "models" / "unet_more_data_v4.pth"
TRAIN_PATH = BASE_DIR / "data" / "raw" / "ndws" / "train.zarr"
STATS_PATH = (
    BASE_DIR / "data" / "processed" / "ndws"
    / "preliminary_channel_statistics.csv"
)


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Required V4 result file is missing: {path}\n"
            "Run src/24_train_unet_more_data_v4.py successfully first."
        )
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"CSV is empty: {path}")
    return rows


def as_numbers(rows: list[dict[str, str]], key: str) -> np.ndarray:
    try:
        return np.asarray([float(row[key]) for row in rows], dtype=float)
    except (KeyError, ValueError) as exc:
        raise ValueError(f"Missing/invalid column {key!r}") from exc


def finalize_figure(fig, name: str) -> Path:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURE_DIR / name
    fig.savefig(path, dpi=190, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved:", path)
    return path


def plot_training_loss() -> None:
    v4 = read_rows(V4_HISTORY_PATH)
    epochs = as_numbers(v4, "Epoch")
    train_loss = as_numbers(v4, "TrainLoss")
    val_loss = as_numbers(v4, "ValidationLoss")
    best_idx = int(np.argmin(val_loss))

    fig, ax = plt.subplots(figsize=(9, 5.3))
    ax.plot(epochs, train_loss, marker="o", linewidth=2, label="V4 training loss")
    ax.plot(epochs, val_loss, marker="o", linewidth=2, label="V4 validation loss")
    ax.scatter([epochs[best_idx]], [val_loss[best_idx]], s=90, zorder=5)
    ax.annotate(
        f"Best: epoch {int(epochs[best_idx])} ({val_loss[best_idx]:.4f})",
        (epochs[best_idx], val_loss[best_idx]),
        xytext=(-135, 23), textcoords="offset points",
        arrowprops={"arrowstyle": "->"},
    )
    ax.set(xlabel="Epoch", ylabel="Loss", title="U-Net V4 | Training and validation loss")
    ax.set_xticks(epochs)
    ax.grid(alpha=0.22)
    ax.legend()
    fig.tight_layout()
    finalize_figure(fig, "unet_v4_training_loss.png")


def plot_v3_v4_validation_loss() -> None:
    v3 = read_rows(V3_HISTORY_PATH)
    v4 = read_rows(V4_HISTORY_PATH)
    fig, ax = plt.subplots(figsize=(9, 5.3))
    ax.plot(as_numbers(v3, "Epoch"), as_numbers(v3, "ValidationLoss"),
            marker="o", linewidth=2, label="V3: 3,000 training images")
    ax.plot(as_numbers(v4, "Epoch"), as_numbers(v4, "ValidationLoss"),
            marker="s", linewidth=2, label="V4: 6,000 training images")
    ax.set(xlabel="Epoch", ylabel="Validation loss",
           title="Same 300 validation images | V3 vs V4")
    ax.grid(alpha=0.22)
    ax.legend()
    fig.tight_layout()
    finalize_figure(fig, "unet_v3_v4_validation_loss.png")


def plot_model_comparison() -> None:
    rows = read_rows(MODEL_COMPARISON_PATH)
    names = [row["Model"].replace(" (", "\n(") for row in rows]
    metrics = ["Dice", "IoU", "Precision", "Recall"]
    x = np.arange(len(names))
    width = 0.19
    fig, ax = plt.subplots(figsize=(12.2, 5.8))
    for j, name in enumerate(metrics):
        vals = 100.0 * as_numbers(rows, name)
        positions = x + (j - 1.5) * width
        bars = ax.bar(positions, vals, width, label=name)
        if j == 0:
            for bar, value in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.9, f"{value:.1f}",
                        ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, names)
    ax.set(ylabel="Score (%)", title="U-Net validation comparison | V1–V4")
    ax.set_ylim(0, min(100, max(100.0 * as_numbers(rows, "Recall")) + 18))
    ax.grid(axis="y", alpha=0.20)
    ax.legend(ncol=4)
    fig.tight_layout()
    finalize_figure(fig, "unet_v1_v2_v3_v4_metrics.png")


def plot_threshold_tradeoff() -> None:
    rows = read_rows(V4_THRESHOLDS_PATH)
    summary = read_rows(V4_METRICS_PATH)[0]
    selected = float(summary["Threshold"])
    x = as_numbers(rows, "Threshold")
    fig, ax = plt.subplots(figsize=(9, 5.3))
    for metric in ("Dice", "Precision", "Recall"):
        ax.plot(x, as_numbers(rows, metric), linewidth=2, label=metric)
    ax.axvline(selected, color="black", ls="--", lw=1.3,
               label=f"Selected threshold = {selected:.2f}")
    ax.set(xlabel="Classification threshold", ylabel="Score (0–1)",
           title="U-Net V4 | Threshold trade-off on train.zarr validation")
    ax.set_xlim(0.05, 0.99)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.20)
    ax.legend()
    fig.tight_layout()
    finalize_figure(fig, "unet_v4_threshold_tradeoff.png")


def plot_fire_group_recall() -> None:
    v3_rows = read_rows(V3_GROUPS_PATH)
    v4_rows = read_rows(V4_GROUPS_PATH)
    get = lambda rows: {row["PreviousFireStatus"]: float(row["Recall"]) for row in rows}
    v3, v4 = get(v3_rows), get(v4_rows)
    groups = ("previous_fire", "previous_no_fire", "previous_unknown")
    labels = ("Previous fire", "Previous no fire", "Previous unknown")
    a, b = [100 * v3[g] for g in groups], [100 * v4[g] for g in groups]
    x = np.arange(len(groups))
    fig, ax = plt.subplots(figsize=(9, 5.3))
    ax.bar(x - 0.19, a, 0.38, label="V3")
    ax.bar(x + 0.19, b, 0.38, label="V4")
    ax.set(xticks=x, xticklabels=labels, ylabel="Recall (%)",
           title="Recall by previous fire state | V3 vs V4", ylim=(0, 105))
    ax.grid(axis="y", alpha=0.20)
    ax.legend()
    fig.tight_layout()
    finalize_figure(fig, "unet_v3_v4_previous_fire_recall.png")


def error_counts(prediction: np.ndarray, truth: np.ndarray, valid: np.ndarray) -> dict:
    tp = int(np.count_nonzero(prediction & truth & valid))
    fp = int(np.count_nonzero(prediction & ~truth & valid))
    fn = int(np.count_nonzero(~prediction & truth & valid))
    denom = 2 * tp + fp + fn
    return {"tp": tp, "fp": fp, "fn": fn,
            "dice": 2 * tp / denom if denom else np.nan,
            "fire_pixels": int(np.count_nonzero(truth & valid))}


def plot_validation_prediction_gallery() -> None:
    for required in (MODEL_PATH, TRAIN_PATH, STATS_PATH, V4_SPLIT_PATH):
        if not required.exists():
            raise FileNotFoundError(f"Required prediction input missing: {required}")

    with np.load(V4_SPLIT_PATH, allow_pickle=False) as split:
        indices = np.asarray(split["validation_indices"], dtype=int)
    if len(indices) != 300:
        raise ValueError("Expected the same 300 validation images used by V1-V4.")

    dataset_module = importlib.import_module("10_ndws_dataloader")
    model_module = importlib.import_module("11_unet_model")
    dataset = dataset_module.NDWSDataset(TRAIN_PATH, STATS_PATH)
    if np.any(indices < 0) or np.any(indices >= len(dataset)):
        raise ValueError("Invalid saved validation indices.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    threshold = float(checkpoint["selected_threshold"])
    model = model_module.UNet(in_channels=12, out_channels=1).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    loader = DataLoader(Subset(dataset, indices.tolist()), batch_size=8,
                        shuffle=False, num_workers=0,
                        pin_memory=device.type == "cuda")
    cases = []
    with torch.inference_mode():
        for x, y, valid in loader:
            prob = torch.sigmoid(model(x.to(device))).cpu().numpy()[:, 0]
            xx, yy, vv = x.numpy(), y.numpy()[:, 0], valid.numpy()[:, 0] > 0
            for i in range(len(prob)):
                truth = yy[i] >= 0.5
                prediction = prob[i] >= threshold
                counts = error_counts(prediction, truth, vv[i])
                cases.append({**counts,
                              "previous": xx[i, 0].copy(),
                              "truth": truth.copy(),
                              "valid": vv[i].copy(),
                              "prob": prob[i].copy(),
                              "prediction": prediction.copy()})

    if len(cases) != len(indices):
        raise RuntimeError("Prediction count does not match validation split.")

    fire_indices = [i for i, c in enumerate(cases) if c["fire_pixels"] >= 10]
    if not fire_indices:
        raise ValueError("No validation cases with at least 10 positive pixels.")

    sorted_dice = sorted(fire_indices, key=lambda i: cases[i]["dice"])
    candidates = [
        ("Highest Dice", sorted_dice[-1]),
        ("Median Dice", sorted_dice[len(sorted_dice) // 2]),
        ("Most missed fires", max(fire_indices, key=lambda i: cases[i]["fn"])),
        ("Most false alarms", max(range(len(cases)), key=lambda i: cases[i]["fp"])),
    ]
    selected = []
    used = set()
    for label, idx in candidates:
        if idx in used:
            ranked = sorted(fire_indices, key=lambda i: cases[i]["fp"], reverse=True)
            idx = next((i for i in ranked if i not in used), idx)
        selected.append((label, idx))
        used.add(idx)

    err_cmap = ListedColormap(["#e9edef", "#20a56b", "#e5a142", "#d64e58", "#bdc3c7"])
    err_norm = BoundaryNorm(np.arange(-0.5, 5.5, 1), err_cmap.N)
    fig, axes = plt.subplots(4, 4, figsize=(13.5, 13.0))
    columns = ("Previous fire", "Next-day truth", "V4 fire probability", "Prediction errors")
    for j, col in enumerate(columns):
        axes[0, j].set_title(col, fontsize=11, weight="bold")

    for row, (label, idx) in enumerate(selected):
        c = cases[idx]
        previous = np.ma.masked_where(c["previous"] == -1, c["previous"])
        truth = np.ma.masked_where(~c["valid"], c["truth"].astype(float))
        errors = np.zeros_like(c["truth"], dtype=np.uint8)
        errors[c["prediction"] & c["truth"] & c["valid"]] = 1
        errors[c["prediction"] & ~c["truth"] & c["valid"]] = 2
        errors[~c["prediction"] & c["truth"] & c["valid"]] = 3
        errors[~c["valid"]] = 4
        axes[row, 0].imshow(previous, cmap="Reds", vmin=0, vmax=1,
                            interpolation="nearest")
        axes[row, 1].imshow(truth, cmap="Reds", vmin=0, vmax=1,
                            interpolation="nearest")
        axes[row, 2].imshow(c["prob"], cmap="inferno", vmin=0, vmax=1,
                            interpolation="nearest")
        axes[row, 3].imshow(errors, cmap=err_cmap, norm=err_norm,
                            interpolation="nearest")
        axes[row, 0].set_ylabel(
            f"{label}\nNDWS #{indices[idx]}\nDice={c['dice']:.3f}",
            fontsize=9, weight="bold"
        )
        for ax in axes[row]:
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle(
        f"U-Net V4 | Real NDWS validation predictions (threshold={threshold:.2f})",
        fontsize=15, y=0.995
    )
    legend = [
        Patch(facecolor="#20a56b", label="TP: Correct fire"),
        Patch(facecolor="#e5a142", label="FP: False alarm"),
        Patch(facecolor="#d64e58", label="FN: Missed fire"),
        Patch(facecolor="#e9edef", label="TN: Correct no-fire"),
        Patch(facecolor="#bdc3c7", label="Invalid label"),
    ]
    fig.legend(handles=legend, loc="lower center", ncol=5,
               bbox_to_anchor=(0.5, 0.005), frameon=False)
    fig.subplots_adjust(top=0.965, bottom=0.065, hspace=0.15, wspace=0.08)
    finalize_figure(fig, "unet_v4_prediction_gallery.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-gallery", action="store_true",
                        help="Only generate plots from V4 CSVs, without loading the NDWS data/model")
    args = parser.parse_args()

    print("FIRECOMMANDER - U-NET V4 VISUAL RESULTS")
    print("=" * 55)
    for make_plot in (
        plot_training_loss,
        plot_v3_v4_validation_loss,
        plot_model_comparison,
        plot_threshold_tradeoff,
        plot_fire_group_recall,
    ):
        make_plot()
    if not args.skip_gallery:
        print("Generating prediction gallery from saved train.zarr validation indices...")
        plot_validation_prediction_gallery()
    print("\nAll visual results saved in:", FIGURE_DIR)
    print("No model retraining and no eval.zarr usage.")


if __name__ == "__main__":
    main()
