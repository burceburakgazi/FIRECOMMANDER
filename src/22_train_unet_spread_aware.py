"""Train a controlled spread-aware U-Net experiment for FIRECOMMANDER.

V2 uses the *same* architecture, saved train/validation indices, optimizer,
training size and maximum epoch count as Improved U-Net V1. The only intended
training change is extra BCE weight on newly observed positive fire pixels,
where PrevFireMask == 0 and the next-day FireMask == 1.

Only train.zarr is accessed. No eval.zarr data is read by this script.
Validation metrics are exploratory, not untouched final-test results.
"""

from __future__ import annotations

import csv
import importlib
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset


BASE_DIR = Path(__file__).resolve().parent.parent
TRAIN_PATH = BASE_DIR / "data" / "raw" / "ndws" / "train.zarr"
STATS_PATH = (
    BASE_DIR / "data" / "processed" / "ndws" / "preliminary_channel_statistics.csv"
)
SPLIT_PATH = BASE_DIR / "outputs" / "training" / "unet_improved_v1_split_indices.npz"
MODEL_PATH = BASE_DIR / "models" / "unet_spread_aware_v2.pth"
HISTORY_PATH = BASE_DIR / "outputs" / "training" / "unet_spread_aware_v2_history.csv"
RESULT_DIR = BASE_DIR / "outputs" / "validation_analysis"
SUMMARY_PATH = RESULT_DIR / "unet_spread_aware_v2_metrics.csv"
GROUP_PATH = RESULT_DIR / "unet_spread_aware_v2_groups.csv"
THRESHOLD_PATH = RESULT_DIR / "unet_spread_aware_v2_thresholds.csv"
COMPARISON_PATH = RESULT_DIR / "unet_v1_vs_v2_validation.csv"
V1_SUMMARY_PATH = RESULT_DIR / "unet_v1_validation_summary.csv"
V1_GROUP_PATH = RESULT_DIR / "unet_v1_validation_by_previous_fire.csv"

SEED = 42
TRAIN_IMAGES = 1500
VALIDATION_IMAGES = 300
MAX_EPOCHS = 8
BATCH_SIZE = 8
LEARNING_RATE = 0.0003
PATIENCE = 3
POSITIVE_WEIGHT = 15.0
NEW_FIRE_MULTIPLIER = 2.0


def save_csv(path: Path, records: list[dict]) -> None:
    if not records:
        raise ValueError(f"No rows for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def load_v1_split(dataset_length: int) -> tuple[np.ndarray, np.ndarray]:
    with np.load(SPLIT_PATH, allow_pickle=False) as split:
        train_indices = np.asarray(split["train_indices"], dtype=np.int64)
        validation_indices = np.asarray(split["validation_indices"], dtype=np.int64)

    if train_indices.size != TRAIN_IMAGES or validation_indices.size != VALIDATION_IMAGES:
        raise ValueError("V1 split sizes differ from the controlled experiment settings.")
    for label, indices in (("train", train_indices), ("validation", validation_indices)):
        if np.any(indices < 0) or np.any(indices >= dataset_length):
            raise ValueError(f"Invalid {label} indices.")
        if len(np.unique(indices)) != len(indices):
            raise ValueError(f"Duplicate {label} indices.")
    if np.intersect1d(train_indices, validation_indices).size:
        raise ValueError("Training and validation indices overlap.")
    return train_indices, validation_indices


def loss_function(
    logits: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
    inputs: torch.Tensor | None = None,
    spread_aware: bool = False,
) -> torch.Tensor:
    """Use the V1 loss, with one optional extra training-only BCE weight."""
    positive_weight = torch.as_tensor(
        POSITIVE_WEIGHT, dtype=logits.dtype, device=logits.device
    )
    bce = F.binary_cross_entropy_with_logits(
        logits, targets, pos_weight=positive_weight, reduction="none"
    )

    if spread_aware:
        if inputs is None:
            raise ValueError("Inputs are required for spread-aware training.")
        # Only true next-day fires with no previous-day fire get extra weight.
        # Unknown previous-day observations (-1) do not receive extra weight.
        new_fire_positive = (inputs[:, 0:1] == 0.0) & (targets >= 0.5)
        pixel_multiplier = 1.0 + (
            NEW_FIRE_MULTIPLIER - 1.0
        ) * new_fire_positive.to(bce.dtype)
        bce = bce * pixel_multiplier

    valid_count = valid_mask.sum().clamp(min=1.0)
    bce_loss = (bce * valid_mask).sum() / valid_count

    probabilities = torch.sigmoid(logits) * valid_mask
    masked_targets = targets * valid_mask
    intersection = (probabilities * masked_targets).sum()
    denominator = probabilities.sum() + masked_targets.sum()
    dice_loss = 1.0 - (2.0 * intersection + 1.0) / (denominator + 1.0)
    return 0.5 * bce_loss + 0.5 * dice_loss


def counts_from_masks(predicted: np.ndarray, actual: np.ndarray) -> dict[str, int]:
    return {
        "TP": int(np.count_nonzero(predicted & actual)),
        "FP": int(np.count_nonzero(predicted & ~actual)),
        "FN": int(np.count_nonzero(~predicted & actual)),
        "TN": int(np.count_nonzero(~predicted & ~actual)),
    }


def metrics_from_counts(counts: dict[str, int]) -> dict[str, float]:
    tp, fp, fn, tn = (counts[key] for key in ("TP", "FP", "FN", "TN"))

    def divide(a: int, b: int) -> float:
        return float(a / b) if b else 0.0

    return {
        "IoU": divide(tp, tp + fp + fn),
        "Dice": divide(2 * tp, 2 * tp + fp + fn),
        "Precision": divide(tp, tp + fp),
        "Recall": divide(tp, tp + fn),
        "Accuracy": divide(tp + tn, tp + fp + fn + tn),
    }


@torch.inference_mode()
def evaluate_reference_loss(model, loader, device) -> float:
    """Select V2 checkpoints with the unchanged V1 validation loss."""
    model.eval()
    losses = []
    for inputs, targets, valid_mask in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        valid_mask = valid_mask.to(device, non_blocking=True)
        logits = model(inputs)
        losses.append(float(loss_function(logits, targets, valid_mask).item()))
    return float(np.mean(losses))


@torch.inference_mode()
def collect_validation_outputs(model, loader, device):
    model.eval()
    scores_parts, labels_parts, previous_parts = [], [], []
    for inputs, targets, valid_mask in loader:
        probabilities = torch.sigmoid(model(inputs.to(device, non_blocking=True)))
        valid = valid_mask.numpy()[:, 0] > 0
        scores_parts.append(
            probabilities.cpu().numpy()[:, 0][valid].astype(np.float32)
        )
        labels_parts.append((targets.numpy()[:, 0] >= 0.5)[valid])
        previous_parts.append(inputs.numpy()[:, 0][valid].astype(np.int8))

    scores = np.concatenate(scores_parts)
    labels = np.concatenate(labels_parts)
    previous = np.concatenate(previous_parts)
    if not np.isfinite(scores).all() or not np.isin(previous, [-1, 0, 1]).all():
        raise ValueError("Invalid validation predictions or previous-day labels.")
    return scores, labels, previous


def select_threshold(scores: np.ndarray, labels: np.ndarray):
    best_threshold = None
    best_dice = -1.0
    rows = []
    for threshold in np.round(np.linspace(0.05, 0.99, 95), 2):
        counts = counts_from_masks(scores >= threshold, labels)
        metrics = metrics_from_counts(counts)
        rows.append({"Threshold": float(threshold), **counts, **metrics})
        if metrics["Dice"] > best_dice:
            best_threshold = float(threshold)
            best_dice = metrics["Dice"]
    return best_threshold, best_dice, rows


def make_group_rows(scores, labels, previous, threshold):
    predictions = scores >= threshold
    groups = (
        ("previous_fire", previous == 1),
        ("previous_no_fire", previous == 0),
        ("previous_unknown", previous == -1),
    )
    rows = []
    for name, mask in groups:
        counts = counts_from_masks(predictions[mask], labels[mask])
        rows.append({
            "PreviousFireStatus": name,
            "ValidPixels": int(mask.sum()),
            "ActualFirePixels": int(np.count_nonzero(labels[mask])),
            **counts,
            **metrics_from_counts(counts),
        })
    return rows


def read_first_csv(path: Path) -> dict[str, str] | None:
    if not path.exists():
        return None
    with path.open(newline="", encoding="utf-8") as handle:
        return next(csv.DictReader(handle), None)


def main() -> None:
    for path in (TRAIN_PATH, STATS_PATH, SPLIT_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Missing required file: {path}")

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    dataset_module = importlib.import_module("10_ndws_dataloader")
    model_module = importlib.import_module("11_unet_model")
    dataset = dataset_module.NDWSDataset(TRAIN_PATH, STATS_PATH)
    train_indices, val_indices = load_v1_split(len(dataset))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        Subset(dataset, train_indices.tolist()),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(SEED),
        num_workers=0,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        Subset(dataset, val_indices.tolist()),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=pin_memory,
    )

    model = model_module.UNet(in_channels=12, out_channels=1).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scaler = torch.amp.GradScaler("cuda", enabled=pin_memory)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    print("FIRECOMMANDER - SPREAD-AWARE U-NET V2")
    print("=" * 54)
    print("Device:", device)
    print("Training images:", len(train_indices))
    print("Validation images:", len(val_indices))
    print("Max epochs:", MAX_EPOCHS)
    print("Positive BCE weight:", POSITIVE_WEIGHT)
    print("Extra new-fire positive multiplier:", NEW_FIRE_MULTIPLIER)
    print("Validation checkpoint loss: unchanged V1 loss")
    print("Only train.zarr is used; eval.zarr is NOT accessed.")

    best_loss = float("inf")
    best_epoch = 0
    bad_epochs = 0
    history = []

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        train_losses = []
        for inputs, targets, valid_mask in train_loader:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            valid_mask = valid_mask.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=pin_memory):
                logits = model(inputs)
                loss = loss_function(
                    logits, targets, valid_mask, inputs=inputs, spread_aware=True
                )
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss encountered.")
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_losses.append(float(loss.detach().item()))

        train_loss = float(np.mean(train_losses))
        val_loss = evaluate_reference_loss(model, val_loader, device)
        history.append({
            "Epoch": epoch,
            "SpreadAwareTrainLoss": train_loss,
            "ReferenceValidationLoss": val_loss,
        })
        save_csv(HISTORY_PATH, history)
        print(
            f"Epoch {epoch}/{MAX_EPOCHS} | Spread-aware train loss: {train_loss:.4f} "
            f"| Reference validation loss: {val_loss:.4f}"
        )

        if val_loss < best_loss - 0.0001:
            best_loss = val_loss
            best_epoch = epoch
            bad_epochs = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "input_channels": 12,
                "best_epoch": best_epoch,
                "validation_loss": best_loss,
                "selected_threshold": 0.5,
                "training_images": len(train_indices),
                "validation_images": len(val_indices),
                "training_seed": SEED,
                "normalization_stats": str(STATS_PATH),
                "new_fire_multiplier": NEW_FIRE_MULTIPLIER,
                "training_variant": "spread_aware_v2",
            }, MODEL_PATH)
        else:
            bad_epochs += 1
            if bad_epochs >= PATIENCE:
                print("Early stopping: no further validation loss improvement.")
                break

    print("\nRestoring best checkpoint from epoch", best_epoch)
    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    scores, labels, previous = collect_validation_outputs(model, val_loader, device)
    threshold, validation_dice, threshold_rows = select_threshold(scores, labels)
    predicted = scores >= threshold
    counts = counts_from_masks(predicted, labels)
    overall = metrics_from_counts(counts)
    group_rows = make_group_rows(scores, labels, previous, threshold)

    checkpoint["selected_threshold"] = threshold
    checkpoint["validation_dice"] = validation_dice
    torch.save(checkpoint, MODEL_PATH)

    summary = {
        "Model": "UNetSpreadAwareV2",
        "Partition": "train_zarr_validation",
        "ValidationImages": len(val_indices),
        "Threshold": threshold,
        "BestEpoch": best_epoch,
        "ExtraNewFireWeight": NEW_FIRE_MULTIPLIER,
        "ValidPixels": len(scores),
        "ActualFirePixels": int(np.count_nonzero(labels)),
        **counts,
        **overall,
    }
    save_csv(SUMMARY_PATH, [summary])
    save_csv(GROUP_PATH, group_rows)
    save_csv(THRESHOLD_PATH, threshold_rows)

    print("\nV2 VALIDATION RESULTS")
    print(f"Threshold: {threshold:.2f} | Best epoch: {best_epoch}")
    for name in ("IoU", "Dice", "Precision", "Recall"):
        print(f"{name}: {overall[name]:.4f}")
    print("\nV2 RECALL BY PREVIOUS FIRE STATUS")
    for row in group_rows:
        print(f"{row['PreviousFireStatus']}: {row['Recall']:.4f}")

    v1 = read_first_csv(V1_SUMMARY_PATH)
    if v1 is not None:
        comparison = []
        for name in ("Dice", "IoU", "Precision", "Recall"):
            v1_value = float(v1[name])
            v2_value = overall[name]
            comparison.append({
                "Metric": name,
                "V1": v1_value,
                "V2": v2_value,
                "DifferenceV2MinusV1": v2_value - v1_value,
            })
            print(f"Validation {name}: V1={v1_value:.4f}, V2={v2_value:.4f}, "
                  f"difference={v2_value - v1_value:+.4f}")
        save_csv(COMPARISON_PATH, comparison)

    if V1_GROUP_PATH.exists():
        with V1_GROUP_PATH.open(newline="", encoding="utf-8") as handle:
            old_groups = {
                row["PreviousFireStatus"]: row for row in csv.DictReader(handle)
            }
        print("\nPREVIOUS-NO-FIRE RECALL COMPARISON")
        v1_group = old_groups.get("previous_no_fire")
        v2_group = next(row for row in group_rows
                        if row["PreviousFireStatus"] == "previous_no_fire")
        if v1_group:
            print(f"V1: {float(v1_group['Recall']):.4f}")
            print(f"V2: {v2_group['Recall']:.4f}")

    print("\nFILES SAVED")
    for path in (MODEL_PATH, HISTORY_PATH, SUMMARY_PATH, GROUP_PATH, THRESHOLD_PATH):
        print(path)
    if v1 is not None:
        print(COMPARISON_PATH)
    print("\nNo eval.zarr evaluation was performed.")
    print("Spread-aware V2 experiment completed.")


if __name__ == "__main__":
    main()
