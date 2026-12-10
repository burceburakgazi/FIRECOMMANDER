"""Evaluate the saved initial U-Net checkpoint on the complete NDWS eval partition.

The model is not retrained. Its original fixed threshold (0.50) is preserved.
An additional result excludes the 64 samples used for monitoring during
initial U-Net training; this prevents calling those samples untouched test data.
"""

from pathlib import Path
import csv
import importlib

import torch
from torch.utils.data import DataLoader


BASE_DIR = Path(__file__).resolve().parent.parent
NDWS_EVAL_PATH = BASE_DIR / "data" / "raw" / "ndws" / "eval.zarr"
STATS_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "ndws"
    / "preliminary_channel_statistics.csv"
)
CHECKPOINT_PATH = BASE_DIR / "models" / "unet_initial_experiment.pth"
OUTPUT_DIR = BASE_DIR / "outputs" / "model_comparison"
FULL_METRICS_PATH = OUTPUT_DIR / "unet_initial_full_eval_metrics.csv"
UNSEEN_METRICS_PATH = OUTPUT_DIR / "unet_initial_unseen_eval_metrics.csv"

BATCH_SIZE = 8
THRESHOLD = 0.50  # Same decision threshold as the initial U-Net experiment.
PILOT_EVAL_SAMPLES = 64
PILOT_EVAL_SEED = 43  # SEED + 1 in 13_train_unet.py (42 + 1).


def calculate_metrics(tp, fp, fn, tn):
    """Compute binary classification metrics from aggregate valid pixels."""
    def divide(numerator, denominator):
        return numerator / denominator if denominator else 0.0

    return {
        "IoU": divide(tp, tp + fp + fn),
        "Dice": divide(2 * tp, 2 * tp + fp + fn),
        "Precision": divide(tp, tp + fp),
        "Recall": divide(tp, tp + fn),
        "Accuracy": divide(tp + tn, tp + fp + fn + tn),
    }


def empty_counts():
    return {"TP": 0, "FP": 0, "FN": 0, "TN": 0, "ValidPixels": 0}


def add_counts(totals, predictions, targets, valid):
    """Accumulate pixel counts for an already selected batch or subset."""
    totals["TP"] += int((predictions & targets & valid).sum().item())
    totals["FP"] += int((predictions & ~targets & valid).sum().item())
    totals["FN"] += int((~predictions & targets & valid).sum().item())
    totals["TN"] += int((~predictions & ~targets & valid).sum().item())
    totals["ValidPixels"] += int(valid.sum().item())


def make_record(model_name, samples, counts, subset_name):
    return {
        "Model": model_name,
        "Subset": subset_name,
        "EvaluationSamples": samples,
        "ValidPixels": counts["ValidPixels"],
        "Threshold": THRESHOLD,
        "TP": counts["TP"],
        "FP": counts["FP"],
        "FN": counts["FN"],
        "TN": counts["TN"],
        **calculate_metrics(
            counts["TP"], counts["FP"], counts["FN"], counts["TN"]
        ),
    }


def save_record(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(record.keys()))
        writer.writeheader()
        writer.writerow(record)


def print_record(record):
    print(f"\n{record['Subset'].upper()} RESULTS")
    for name, value in record.items():
        if name in {"IoU", "Dice", "Precision", "Recall", "Accuracy", "Threshold"}:
            print(f"{name}: {value:.4f}")
        else:
            print(f"{name}: {value}")


def main():
    for path in (NDWS_EVAL_PATH, STATS_PATH, CHECKPOINT_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Required input not found: {path}")

    # Reuse exactly the same normalization and model architecture as training.
    dataset_module = importlib.import_module("10_ndws_dataloader")
    model_module = importlib.import_module("11_unet_model")
    NDWSDataset = dataset_module.NDWSDataset
    UNet = model_module.UNet

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("FIRECOMMANDER - INITIAL U-NET FULL EVALUATION")
    print("=" * 55)
    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    dataset = NDWSDataset(NDWS_EVAL_PATH, STATS_PATH)
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )

    # Load the state dictionary, not an entire pickled model object.
    checkpoint = torch.load(
        CHECKPOINT_PATH, map_location="cpu", weights_only=True
    )
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError("Checkpoint does not contain a model_state_dict.")
    if checkpoint.get("input_channels", 12) != 12:
        raise ValueError("Checkpoint expects a different number of input channels.")

    model = UNet(in_channels=12, out_channels=1)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device)
    model.eval()

    # Reconstruct the 64 samples selected for evaluation in the pilot script.
    generator = torch.Generator().manual_seed(PILOT_EVAL_SEED)
    pilot_indices = set(
        torch.randperm(len(dataset), generator=generator)[
            :PILOT_EVAL_SAMPLES
        ].tolist()
    )

    full_counts = empty_counts()
    unseen_counts = empty_counts()
    unseen_samples = 0
    print("Evaluation images:", len(dataset))
    print("Pilot-monitored images:", len(pilot_indices))
    print("Threshold:", THRESHOLD)
    print("Saved training epochs:", checkpoint.get("epochs", "unknown"))

    with torch.inference_mode():
        for batch_number, (inputs, targets, valid_mask) in enumerate(loader):
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            valid_mask = valid_mask.to(device, non_blocking=True)

            logits = model(inputs)
            predictions = torch.sigmoid(logits) >= THRESHOLD
            actual = targets >= 0.5
            valid = valid_mask > 0

            add_counts(full_counts, predictions, actual, valid)

            batch_start = batch_number * BATCH_SIZE
            remaining_rows = [
                row
                for row in range(inputs.shape[0])
                if (batch_start + row) not in pilot_indices
            ]
            if remaining_rows:
                add_counts(
                    unseen_counts,
                    predictions[remaining_rows],
                    actual[remaining_rows],
                    valid[remaining_rows],
                )
                unseen_samples += len(remaining_rows)

            processed = min(batch_start + inputs.shape[0], len(dataset))
            if processed // 250 > batch_start // 250 or processed == len(dataset):
                print(f"Evaluated {processed}/{len(dataset)} images")

    if full_counts["ValidPixels"] != sum(
        full_counts[key] for key in ("TP", "FP", "FN", "TN")
    ):
        raise AssertionError("Full confusion counts do not sum to valid pixels.")

    full_record = make_record("UNetInitial", len(dataset), full_counts, "full_eval")
    unseen_record = make_record(
        "UNetInitial", unseen_samples, unseen_counts, "never_monitored_in_pilot"
    )

    save_record(FULL_METRICS_PATH, full_record)
    save_record(UNSEEN_METRICS_PATH, unseen_record)
    print_record(full_record)
    print_record(unseen_record)

    print("\nFiles saved:")
    print(FULL_METRICS_PATH)
    print(UNSEEN_METRICS_PATH)
    print("\nWARNING: This U-Net was trained for only two epochs on 256 examples.")
    print("The initial 64 monitored images came from the eval partition.")
    print("The full 1,877-image result is comparable by dataset, but not an untouched test estimate.")
    print("No retraining or threshold tuning was performed in this script.")
    print("Initial U-Net evaluation completed successfully.")


if __name__ == "__main__":
    main()

