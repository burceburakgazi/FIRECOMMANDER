"""Diagnose FIRECOMMANDER U-Net V1 on its existing train-only validation split.

This script does NOT train a model, change its checkpoint, or use eval.zarr.
It examines class-wise errors and decision-threshold tradeoffs on the exact
validation images saved by 19_train_unet_improved.py.

All outputs are exploratory validation diagnostics, not final test results.
"""

from __future__ import annotations

import csv
import importlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset


BASE_DIR = Path(__file__).resolve().parent.parent
TRAIN_PATH = BASE_DIR / "data" / "raw" / "ndws" / "train.zarr"
STATS_PATH = (
    BASE_DIR / "data" / "processed" / "ndws" / "preliminary_channel_statistics.csv"
)
CHECKPOINT_PATH = BASE_DIR / "models" / "unet_improved_v1.pth"
SPLIT_PATH = BASE_DIR / "outputs" / "training" / "unet_improved_v1_split_indices.npz"
OUTPUT_DIR = BASE_DIR / "outputs" / "validation_analysis"
GROUP_CSV = OUTPUT_DIR / "unet_v1_validation_by_previous_fire.csv"
THRESHOLD_CSV = OUTPUT_DIR / "unet_v1_validation_thresholds.csv"
SUMMARY_CSV = OUTPUT_DIR / "unet_v1_validation_summary.csv"
THRESHOLD_FIGURE = OUTPUT_DIR / "unet_v1_validation_threshold_tradeoff.png"
BATCH_SIZE = 8


def calculate_counts(predicted: np.ndarray, actual: np.ndarray) -> dict[str, int]:
    return {
        "TP": int(np.count_nonzero(predicted & actual)),
        "FP": int(np.count_nonzero(predicted & ~actual)),
        "FN": int(np.count_nonzero(~predicted & actual)),
        "TN": int(np.count_nonzero(~predicted & ~actual)),
    }


def calculate_metrics(counts: dict[str, int]) -> dict[str, float]:
    tp, fp, fn, tn = (counts[key] for key in ("TP", "FP", "FN", "TN"))

    def divide(numerator: int, denominator: int) -> float:
        return numerator / denominator if denominator > 0 else 0.0

    return {
        "IoU": divide(tp, tp + fp + fn),
        "Dice": divide(2 * tp, 2 * tp + fp + fn),
        "Precision": divide(tp, tp + fp),
        "Recall": divide(tp, tp + fn),
        "Accuracy": divide(tp + tn, tp + fp + fn + tn),
    }


def save_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"No data to save: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def read_validation_indices(dataset_length: int) -> np.ndarray:
    with np.load(SPLIT_PATH, allow_pickle=False) as split:
        if "train_indices" not in split or "validation_indices" not in split:
            raise KeyError("Saved split file does not contain expected indices.")
        train_indices = np.asarray(split["train_indices"], dtype=np.int64)
        validation_indices = np.asarray(split["validation_indices"], dtype=np.int64)

    if validation_indices.size == 0:
        raise ValueError("Validation split is empty.")
    if np.any(validation_indices < 0) or np.any(validation_indices >= dataset_length):
        raise ValueError("Validation indices are outside the dataset range.")
    if np.unique(validation_indices).size != validation_indices.size:
        raise ValueError("Validation split contains duplicate indices.")
    if np.intersect1d(train_indices, validation_indices).size != 0:
        raise ValueError("Training and validation splits overlap.")
    return validation_indices


@torch.inference_mode()
def collect_predictions(model, loader, device):
    scores_parts, target_parts, previous_parts = [], [], []
    total_valid = 0

    model.eval()
    for batch_index, (inputs, targets, valid_masks) in enumerate(loader, 1):
        scores = torch.sigmoid(model(inputs.to(device, non_blocking=True)))
        scores = scores.cpu().numpy()[:, 0]
        actual = targets.numpy()[:, 0] > 0.5
        valid = valid_masks.numpy()[:, 0] > 0
        previous = inputs.numpy()[:, 0]

        scores_parts.append(scores[valid].astype(np.float32))
        target_parts.append(actual[valid])
        previous_parts.append(previous[valid].astype(np.int8))
        total_valid += int(np.count_nonzero(valid))

        if batch_index % 10 == 0:
            print(f"Processed {batch_index} validation batches")

    scores = np.concatenate(scores_parts)
    targets = np.concatenate(target_parts)
    previous = np.concatenate(previous_parts)
    if not (len(scores) == len(targets) == len(previous) == total_valid):
        raise RuntimeError("Validation prediction arrays have inconsistent sizes.")
    if not np.isin(previous, (-1, 0, 1)).all():
        raise ValueError("Unexpected previous-fire mask values.")
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite model predictions detected.")

    return scores, targets, previous


def make_threshold_rows(scores, actual, saved_threshold):
    thresholds = np.round(np.arange(0.05, 1.0, 0.01), 2)
    thresholds = np.unique(np.r_[thresholds, saved_threshold])
    rows = []
    for threshold in thresholds:
        counts = calculate_counts(scores >= threshold, actual)
        rows.append({
            "Threshold": float(threshold),
            "ValidPixels": len(scores),
            "ActualFirePixels": int(np.count_nonzero(actual)),
            **counts,
            **calculate_metrics(counts),
        })
    return rows


def make_group_rows(scores, actual, previous, saved_threshold):
    prediction = scores >= saved_threshold
    groups = (
        ("previous_fire", previous == 1),
        ("previous_no_fire", previous == 0),
        ("previous_unknown", previous == -1),
    )
    rows = []
    for group_name, group_mask in groups:
        counts = calculate_counts(prediction[group_mask], actual[group_mask])
        rows.append({
            "PreviousFireStatus": group_name,
            "ValidPixels": int(np.count_nonzero(group_mask)),
            "ActualFirePixels": int(np.count_nonzero(actual[group_mask])),
            "PredictedFirePixels": counts["TP"] + counts["FP"],
            **counts,
            **calculate_metrics(counts),
        })
    return rows


def plot_thresholds(rows, saved_threshold):
    x = [row["Threshold"] for row in rows]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for field in ("Dice", "Precision", "Recall"):
        ax.plot(x, [row[field] for row in rows], label=field, linewidth=2)
    ax.axvline(saved_threshold, linestyle="--", color="black", alpha=0.7,
               label=f"Saved threshold: {saved_threshold:.2f}")
    ax.set_xlabel("Classification threshold")
    ax.set_ylabel("Validation metric")
    ax.set_title("Improved U-Net V1: validation threshold trade-off")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(THRESHOLD_FIGURE, dpi=180)
    plt.close(fig)


def main():
    for path in (TRAIN_PATH, STATS_PATH, CHECKPOINT_PATH, SPLIT_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Required input not found: {path}")

    dataset_module = importlib.import_module("10_ndws_dataloader")
    model_module = importlib.import_module("11_unet_model")
    dataset = dataset_module.NDWSDataset(TRAIN_PATH, STATS_PATH)
    validation_indices = read_validation_indices(len(dataset))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True)
    threshold = float(checkpoint["selected_threshold"])
    if not (0.0 < threshold < 1.0):
        raise ValueError("Saved threshold is outside the expected range.")

    expected_val_images = checkpoint.get("validation_images")
    if expected_val_images is not None and int(expected_val_images) != len(validation_indices):
        raise ValueError("Checkpoint and saved validation split size do not match.")

    model = model_module.UNet(in_channels=12, out_channels=1).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    loader = DataLoader(
        Subset(dataset, validation_indices.tolist()),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )

    print("FIRECOMMANDER - VALIDATION ERROR DIAGNOSTICS")
    print("=" * 56)
    print("Dataset: train.zarr (saved validation split only)")
    print("Validation images:", len(validation_indices))
    print("Device:", device)
    print(f"Saved threshold: {threshold:.4f}")

    scores, actual, previous = collect_predictions(model, loader, device)
    overall_counts = calculate_counts(scores >= threshold, actual)
    overall_metrics = calculate_metrics(overall_counts)
    group_rows = make_group_rows(scores, actual, previous, threshold)
    threshold_rows = make_threshold_rows(scores, actual, threshold)

    summary = {
        "Model": "UNetImprovedV1",
        "Partition": "train_zarr_validation",
        "ValidationImages": len(validation_indices),
        "Threshold": threshold,
        "ValidPixels": len(scores),
        "ActualFirePixels": int(np.count_nonzero(actual)),
        **overall_counts,
        **overall_metrics,
    }
    save_csv(SUMMARY_CSV, [summary])
    save_csv(GROUP_CSV, group_rows)
    save_csv(THRESHOLD_CSV, threshold_rows)
    plot_thresholds(threshold_rows, threshold)

    print("\nOVERALL VALIDATION RESULTS")
    for key in ("TP", "FP", "FN", "TN"):
        print(f"{key}: {summary[key]}")
    for metric in ("IoU", "Dice", "Precision", "Recall"):
        print(f"{metric}: {overall_metrics[metric]:.4f}")

    print("\nRECALL BY PREVIOUS FIRE STATUS")
    for row in group_rows:
        print(f"{row['PreviousFireStatus']}: actual_fire={row['ActualFirePixels']}, "
              f"recall={row['Recall']:.4f}, precision={row['Precision']:.4f}")

    print("\nTHRESHOLD DIAGNOSTICS (VALIDATION ONLY)")
    for selected in (0.50, 0.70, 0.80, 0.86, 0.90, 0.95):
        candidate = min(threshold_rows, key=lambda row: abs(row["Threshold"] - selected))
        print(f"Threshold {candidate['Threshold']:.2f}: "
              f"Dice={candidate['Dice']:.4f}, "
              f"Precision={candidate['Precision']:.4f}, "
              f"Recall={candidate['Recall']:.4f}")

    print("\nOUTPUT FILES")
    for path in (SUMMARY_CSV, GROUP_CSV, THRESHOLD_CSV, THRESHOLD_FIGURE):
        print(path)
    print("\nNo retraining or eval.zarr evaluation was performed.")


if __name__ == "__main__":
    main()
