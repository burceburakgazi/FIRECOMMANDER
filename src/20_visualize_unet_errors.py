"""Inspect improved U-Net prediction errors on the NDWS comparison partition.

Uses the existing saved checkpoint and its validation-selected threshold.
Does not retrain the model or tune a threshold on eval.zarr.

The eval.zarr partition has been consulted in earlier model comparisons.
These findings are diagnostic, not independent final-test estimates.
"""

from __future__ import annotations

import csv
import importlib
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
import numpy as np
import torch
from torch.utils.data import DataLoader

BASE_DIR = Path(__file__).resolve().parent.parent
EVAL_PATH = BASE_DIR / "data" / "raw" / "ndws" / "eval.zarr"
STATS_PATH = (
    BASE_DIR / "data" / "processed" / "ndws" / "preliminary_channel_statistics.csv"
)
CHECKPOINT_PATH = BASE_DIR / "models" / "unet_improved_v1.pth"
OUTPUT_DIR = BASE_DIR / "outputs" / "error_analysis"
PER_IMAGE_PATH = OUTPUT_DIR / "unet_improved_v1_per_image_metrics.csv"
GROUP_PATH = OUTPUT_DIR / "unet_improved_v1_previous_fire_groups.csv"
SUMMARY_PATH = OUTPUT_DIR / "unet_improved_v1_error_summary.csv"
GALLERY_PATH = OUTPUT_DIR / "unet_improved_v1_error_gallery.png"
BATCH_SIZE = 8


def metrics_from_counts(tp, fp, fn, tn):
    """Compute micro metrics; undefined ratios are reported as zero."""
    def divide(a, b):
        return a / b if b else 0.0

    return {
        "IoU": divide(tp, tp + fp + fn),
        "Dice": divide(2 * tp, 2 * tp + fp + fn),
        "Precision": divide(tp, tp + fp),
        "Recall": divide(tp, tp + fn),
        "Accuracy": divide(tp + tn, tp + fp + fn + tn),
    }


def confusion_counts(predicted, actual, valid):
    return {
        "TP": int(np.count_nonzero(predicted & actual & valid)),
        "FP": int(np.count_nonzero(predicted & ~actual & valid)),
        "FN": int(np.count_nonzero(~predicted & actual & valid)),
        "TN": int(np.count_nonzero(~predicted & ~actual & valid)),
    }


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No records to write: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def select_cases(records):
    """Select diagnostic cases by explicit, reproducible criteria."""
    with_fire = [r for r in records if r["ActualFirePixels"] > 0]
    if not with_fire:
        return []

    # Use >0-ground-truth cases for meaningful Dice comparisons.
    by_dice = sorted(with_fire, key=lambda r: (r["Dice"], r["Index"]))
    candidates = [
        ("Highest Dice (fire present)", max(with_fire, key=lambda r: (r["Dice"], r["ActualFirePixels"]))),
        ("Median Dice (fire present)", by_dice[len(by_dice) // 2]),
        ("Most missed fire pixels", max(with_fire, key=lambda r: (r["FN"], r["ActualFirePixels"]))),
        ("Most false alarms", max(with_fire, key=lambda r: (r["FP"], r["PredictedFirePixels"]))),
    ]
    chosen = []
    selected_indices = set()
    for title, row in candidates:
        if row["Index"] not in selected_indices:
            chosen.append((title, row))
            selected_indices.add(row["Index"])

    # Add an informative worst-Dice case if the categories overlap.
    if len(chosen) < 4:
        for row in by_dice:
            if row["Index"] not in selected_indices:
                chosen.append(("Low Dice (fire present)", row))
                selected_indices.add(row["Index"])
                break
    return chosen


def plot_gallery(dataset, model, device, threshold, selected):
    count = len(selected)
    if not count:
        print("No ground-truth fire examples available for the gallery.")
        return

    fig, axes = plt.subplots(count, 5, figsize=(19, count * 3.6), squeeze=False)
    error_palette = ListedColormap([
        "#E8E9EC",  # Correct no-fire classification
        "#249D70",  # True positive
        "#E2AB42",  # False positive
        "#DE5357",  # False negative
        "#656C7A",  # Invalid target
    ])
    error_norm = BoundaryNorm(np.arange(-0.5, 5.5, 1), error_palette.N)

    model.eval()
    with torch.inference_mode():
        for row_idx, (case_name, record) in enumerate(selected):
            index = record["Index"]
            x, y, valid_mask = dataset[index]
            probabilities = torch.sigmoid(
                model(x.unsqueeze(0).to(device))
            ).squeeze().cpu().numpy()

            valid = valid_mask[0].numpy() > 0
            actual = y[0].numpy() > 0.5
            predicted = probabilities >= threshold
            previous = x[0].numpy()

            categories = np.full(valid.shape, 4, dtype=np.int8)
            categories[valid & ~actual & ~predicted] = 0
            categories[valid & actual & predicted] = 1
            categories[valid & ~actual & predicted] = 2
            categories[valid & actual & ~predicted] = 3

            images = [
                np.ma.masked_where(~np.isin(previous, [0.0, 1.0]), previous),
                np.ma.masked_where(~valid, actual.astype(np.float32)),
                np.ma.masked_where(~valid, probabilities),
                np.ma.masked_where(~valid, predicted.astype(np.float32)),
                categories,
            ]
            col_titles = [
                "Previous fire", "Next-day truth", "Predicted score",
                f"Prediction (>= {threshold:.2f})", "Error map",
            ]
            for col_idx, (arr, title) in enumerate(zip(images, col_titles)):
                axis = axes[row_idx, col_idx]
                if col_idx == 4:
                    axis.imshow(arr, cmap=error_palette, norm=error_norm, interpolation="nearest")
                elif col_idx == 2:
                    axis.imshow(arr, cmap="magma", vmin=0, vmax=1, interpolation="nearest")
                else:
                    axis.imshow(arr, cmap="Reds", vmin=0, vmax=1, interpolation="nearest")
                if row_idx == 0:
                    axis.set_title(title, fontsize=11, fontweight="bold")
                if col_idx == 0:
                    axis.set_ylabel(
                        f"{case_name}\nImage #{index}\n"
                        f"Dice={record['Dice']:.3f} | Recall={record['Recall']:.3f}",
                        fontsize=9,
                    )
                axis.set_xticks([])
                axis.set_yticks([])

    legend = [
        Patch(facecolor="#E8E9EC", label="TN: correct no-fire"),
        Patch(facecolor="#249D70", label="TP: detected fire"),
        Patch(facecolor="#E2AB42", label="FP: false alarm"),
        Patch(facecolor="#DE5357", label="FN: missed fire"),
        Patch(facecolor="#656C7A", label="Ignored: invalid target"),
    ]
    fig.legend(handles=legend, loc="lower center", ncol=5, fontsize=9,
               bbox_to_anchor=(0.5, 0.005))
    fig.suptitle("FIRECOMMANDER | Improved U-Net Error Analysis", fontsize=16, fontweight="bold")
    fig.tight_layout(rect=[0, 0.035, 1, 0.965])
    fig.savefig(GALLERY_PATH, dpi=170, bbox_inches="tight")
    plt.close(fig)


def main():
    for path in (EVAL_PATH, STATS_PATH, CHECKPOINT_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")

    dataset_module = importlib.import_module("10_ndws_dataloader")
    model_module = importlib.import_module("11_unet_model")
    dataset = dataset_module.NDWSDataset(EVAL_PATH, STATS_PATH)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Only load a checkpoint you created and trust.
    checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True)
    if "model_state_dict" not in checkpoint:
        raise KeyError("Checkpoint is missing model_state_dict.")
    if "selected_threshold" not in checkpoint:
        raise KeyError("Checkpoint is missing validation-selected threshold.")
    threshold = float(checkpoint["selected_threshold"])
    if not (0.0 < threshold < 1.0):
        raise ValueError(f"Invalid saved threshold: {threshold}")

    model = model_module.UNet(in_channels=12, out_channels=1).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    loader = DataLoader(
        dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0,
        pin_memory=device.type == "cuda",
    )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    totals = defaultdict(int)
    group_totals = {key: defaultdict(int) for key in (
        "previous_fire", "previous_no_fire", "previous_unknown"
    )}
    records = []
    processed = 0

    print("FIRECOMMANDER - IMPROVED U-NET ERROR ANALYSIS")
    print("=" * 55)
    print("Device:", device)
    print("Evaluation images:", len(dataset))
    print("Saved threshold:", threshold)
    print("Checkpoint best epoch:", checkpoint.get("best_epoch", "unknown"))

    with torch.inference_mode():
        for inputs, targets, valid_masks in loader:
            probs = torch.sigmoid(model(inputs.to(device))).cpu().numpy()[:, 0]
            actual_batch = targets.numpy()[:, 0] > 0.5
            valid_batch = valid_masks.numpy()[:, 0] > 0
            previous_batch = inputs.numpy()[:, 0]

            for j in range(len(inputs)):
                index = processed + j
                valid = valid_batch[j]
                actual = actual_batch[j]
                predicted = probs[j] >= threshold
                previous = previous_batch[j]
                counts = confusion_counts(predicted, actual, valid)
                metrics = metrics_from_counts(**{k.lower(): v for k, v in counts.items()})
                record = {
                    "Index": index,
                    "ValidPixels": int(np.count_nonzero(valid)),
                    "ActualFirePixels": counts["TP"] + counts["FN"],
                    "PredictedFirePixels": counts["TP"] + counts["FP"],
                    **counts,
                    **metrics,
                }
                records.append(record)
                totals["ValidPixels"] += record["ValidPixels"]
                for name, value in counts.items():
                    totals[name] += value

                group_masks = {
                    "previous_fire": previous == 1.0,
                    "previous_no_fire": previous == 0.0,
                    "previous_unknown": previous == -1.0,
                }
                for group_name, group_mask in group_masks.items():
                    group_valid = valid & group_mask
                    group_totals[group_name]["ValidPixels"] += int(np.count_nonzero(group_valid))
                    grouped = confusion_counts(predicted, actual, group_valid)
                    for name, value in grouped.items():
                        group_totals[group_name][name] += value

            processed += len(inputs)
            if processed // 250 > (processed - len(inputs)) // 250 or processed == len(dataset):
                print(f"Analyzed {processed}/{len(dataset)} images")

    assert totals["ValidPixels"] == sum(totals[k] for k in ("TP", "FP", "FN", "TN"))
    assert sum(g["ValidPixels"] for g in group_totals.values()) == totals["ValidPixels"]

    overall = metrics_from_counts(*(totals[k] for k in ("TP", "FP", "FN", "TN")))
    summary = {
        "Model": "UNetImprovedV1", "Partition": "eval_zarr_comparison",
        "Images": len(dataset), "Threshold": threshold,
        "ImagesWithFire": sum(r["ActualFirePixels"] > 0 for r in records),
        "ImagesWithoutFire": sum(r["ActualFirePixels"] == 0 for r in records),
        **dict(totals), **overall,
    }
    group_rows = []
    for group_name, counts in group_totals.items():
        group_rows.append({
            "PreviousFireStatus": group_name,
            **dict(counts),
            "ActualFirePixels": counts["TP"] + counts["FN"],
            **metrics_from_counts(*(counts[k] for k in ("TP", "FP", "FN", "TN"))),
        })

    write_csv(PER_IMAGE_PATH, records)
    write_csv(GROUP_PATH, group_rows)
    write_csv(SUMMARY_PATH, [summary])

    # Detect accidental mismatches with earlier reports (without changing threshold).
    previous_csv = BASE_DIR / "outputs" / "model_comparison" / "unet_improved_v1_eval_metrics.csv"
    if previous_csv.exists():
        with previous_csv.open("r", newline="", encoding="utf-8") as handle:
            prior = next(csv.DictReader(handle), None)
        if prior is not None:
            for key in ("TP", "FP", "FN", "TN"):
                if int(prior[key]) != totals[key]:
                    print(f"WARNING: {key} differs from saved comparison CSV: "
                          f"new={totals[key]}, previous={prior[key]}")

    selected = select_cases(records)
    plot_gallery(dataset, model, device, threshold, selected)

    print("\nOVERALL RESULTS")
    for key in ("TP", "FP", "FN", "TN"):
        print(f"{key}: {totals[key]}")
    for key, value in overall.items():
        print(f"{key}: {value:.4f}")

    print("\nERRORS BY PREVIOUS FIRE STATUS")
    for row in group_rows:
        print(f"{row['PreviousFireStatus']}: pixels={row['ValidPixels']}, "
              f"actual_fire={row['ActualFirePixels']}, "
              f"recall={row['Recall']:.4f}, precision={row['Precision']:.4f}")

    print("\nGALLERY CASES")
    for name, row in selected:
        print(f"{name}: image #{row['Index']} (Dice {row['Dice']:.4f})")

    print("\nFiles saved:")
    for path in (SUMMARY_PATH, PER_IMAGE_PATH, GROUP_PATH, GALLERY_PATH):
        print(path)
    print("\nNOTE: This is a diagnostic analysis of an already-consulted comparison set.")
    print("Error analysis completed successfully.")


if __name__ == "__main__":
    main()
