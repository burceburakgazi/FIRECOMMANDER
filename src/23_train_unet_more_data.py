"""FIRECOMMANDER — controlled U-Net V3 experiment with more training images.

Compared with Improved U-Net V1, the intended change is only the number of
training images (1,500 -> 3,000). V3 retains V1's architecture, masked
BCE+Dice loss, optimizer, batch size, learning rate, maximum epochs, and
exact same 300 validation image indices. The original V1 training images
are retained, with 1,500 new images added outside the validation split.

Only train.zarr is accessed. Never use eval.zarr for this development run.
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
ORIGINAL_SPLIT_PATH = (
    BASE_DIR / "outputs" / "training" / "unet_improved_v1_split_indices.npz"
)
TRAINING_DIR = BASE_DIR / "outputs" / "training"
VALIDATION_DIR = BASE_DIR / "outputs" / "validation_analysis"
MODEL_PATH = BASE_DIR / "models" / "unet_more_data_v3.pth"
SPLIT_PATH = TRAINING_DIR / "unet_more_data_v3_split_indices.npz"
HISTORY_PATH = TRAINING_DIR / "unet_more_data_v3_history.csv"
METRICS_PATH = VALIDATION_DIR / "unet_more_data_v3_metrics.csv"
GROUPS_PATH = VALIDATION_DIR / "unet_more_data_v3_groups.csv"
THRESHOLDS_PATH = VALIDATION_DIR / "unet_more_data_v3_thresholds.csv"
COMPARISON_PATH = VALIDATION_DIR / "unet_v1_v2_v3_validation.csv"

V1_METRICS_PATH = VALIDATION_DIR / "unet_v1_validation_summary.csv"
V2_METRICS_PATH = VALIDATION_DIR / "unet_spread_aware_v2_metrics.csv"

SEED = 42
V1_TRAIN_IMAGES = 1500
TRAIN_IMAGES = 3000
VALIDATION_IMAGES = 300
MAX_EPOCHS = 8
BATCH_SIZE = 8
LEARNING_RATE = 0.0003
PATIENCE = 3
POSITIVE_WEIGHT = 15.0


def save_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"Cannot write an empty CSV file: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_original_split(dataset_length: int) -> tuple[np.ndarray, np.ndarray]:
    with np.load(ORIGINAL_SPLIT_PATH, allow_pickle=False) as data:
        original_train = np.asarray(data["train_indices"], dtype=np.int64)
        validation = np.asarray(data["validation_indices"], dtype=np.int64)

    if len(original_train) != V1_TRAIN_IMAGES:
        raise ValueError("Original V1 training split must have 1,500 images.")
    if len(validation) != VALIDATION_IMAGES:
        raise ValueError("Original V1 validation split must have 300 images.")

    for name, indices in (("training", original_train), ("validation", validation)):
        if len(np.unique(indices)) != len(indices):
            raise ValueError(f"Duplicate indices in {name} split.")
        if (indices < 0).any() or (indices >= dataset_length).any():
            raise ValueError(f"Out-of-range indices in {name} split.")

    if np.intersect1d(original_train, validation).size:
        raise ValueError("Original training and validation splits overlap.")
    return original_train, validation


def create_expanded_split(
    dataset_length: int,
    original_train: np.ndarray,
    validation: np.ndarray,
) -> np.ndarray:
    occupied = np.concatenate((original_train, validation))
    available_mask = np.ones(dataset_length, dtype=bool)
    available_mask[occupied] = False
    available = np.flatnonzero(available_mask)

    new_images_needed = TRAIN_IMAGES - len(original_train)
    if new_images_needed <= 0 or new_images_needed > len(available):
        raise ValueError("Cannot expand training to the requested image count.")

    # Preserve every V1 training image, then add new images without leakage.
    rng = np.random.default_rng(SEED)
    additional = rng.permutation(available)[:new_images_needed]
    expanded = np.concatenate((original_train, additional))
    if np.intersect1d(expanded, validation).size:
        raise AssertionError("Validation leakage detected in expanded training split.")
    if len(np.unique(expanded)) != TRAIN_IMAGES:
        raise AssertionError("Expanded training split contains duplicate images.")
    return expanded


def compute_v1_loss(logits, targets, valid_mask):
    """Keep the exact V1 masked BCE+soft Dice objective."""
    positive_weight = torch.as_tensor(
        POSITIVE_WEIGHT, dtype=logits.dtype, device=logits.device
    )
    bce = F.binary_cross_entropy_with_logits(
        logits, targets, pos_weight=positive_weight, reduction="none"
    )
    valid_count = valid_mask.sum().clamp(min=1.0)
    masked_bce = (bce * valid_mask).sum() / valid_count

    probabilities = torch.sigmoid(logits) * valid_mask
    masked_targets = targets * valid_mask
    intersection = (probabilities * masked_targets).sum()
    denominator = probabilities.sum() + masked_targets.sum()
    soft_dice_loss = 1.0 - (2.0 * intersection + 1.0) / (denominator + 1.0)
    return 0.5 * masked_bce + 0.5 * soft_dice_loss


def confusion_counts(predicted: np.ndarray, actual: np.ndarray) -> dict[str, int]:
    return {
        "TP": int(np.count_nonzero(predicted & actual)),
        "FP": int(np.count_nonzero(predicted & ~actual)),
        "FN": int(np.count_nonzero(~predicted & actual)),
        "TN": int(np.count_nonzero(~predicted & ~actual)),
    }


def calculate_metrics(counts: dict[str, int]) -> dict[str, float]:
    tp, fp, fn, tn = (counts[key] for key in ("TP", "FP", "FN", "TN"))

    def divide(numerator, denominator):
        return float(numerator / denominator) if denominator else 0.0

    return {
        "IoU": divide(tp, tp + fp + fn),
        "Dice": divide(2 * tp, 2 * tp + fp + fn),
        "Precision": divide(tp, tp + fp),
        "Recall": divide(tp, tp + fn),
        "Accuracy": divide(tp + tn, tp + fp + fn + tn),
    }


@torch.inference_mode()
def get_validation_loss(model, loader, device):
    model.eval()
    losses = []
    for inputs, targets, valid_mask in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        valid_mask = valid_mask.to(device, non_blocking=True)
        logits = model(inputs)
        losses.append(float(compute_v1_loss(logits, targets, valid_mask).item()))
    return float(np.mean(losses))


@torch.inference_mode()
def collect_valid_predictions(model, loader, device):
    model.eval()
    score_parts, label_parts, previous_parts = [], [], []
    for inputs, targets, valid_mask in loader:
        logits = model(inputs.to(device, non_blocking=True))
        probabilities = torch.sigmoid(logits).cpu().numpy()[:, 0]
        valid = valid_mask.numpy()[:, 0] > 0
        score_parts.append(probabilities[valid].astype(np.float32))
        label_parts.append((targets.numpy()[:, 0] >= 0.5)[valid])
        previous_parts.append(inputs.numpy()[:, 0][valid].astype(np.int8))

    scores = np.concatenate(score_parts)
    labels = np.concatenate(label_parts)
    previous = np.concatenate(previous_parts)
    if not np.isfinite(scores).all() or not np.isin(previous, [-1, 0, 1]).all():
        raise ValueError("Unexpected validation score or previous fire mask label.")
    return scores, labels, previous


def choose_threshold(scores: np.ndarray, labels: np.ndarray):
    rows = []
    best_threshold = 0.5
    best_dice = -1.0
    for threshold in np.round(np.linspace(0.05, 0.99, 95), 2):
        counts = confusion_counts(scores >= threshold, labels)
        metrics = calculate_metrics(counts)
        rows.append({"Threshold": float(threshold), **counts, **metrics})
        if metrics["Dice"] > best_dice:
            best_threshold = float(threshold)
            best_dice = metrics["Dice"]
    return best_threshold, rows


def previous_fire_groups(scores, labels, previous, threshold):
    predictions = scores >= threshold
    masks = (
        ("previous_fire", previous == 1),
        ("previous_no_fire", previous == 0),
        ("previous_unknown", previous == -1),
    )
    rows = []
    for name, mask in masks:
        counts = confusion_counts(predictions[mask], labels[mask])
        rows.append({
            "PreviousFireStatus": name,
            "ValidPixels": int(np.count_nonzero(mask)),
            "ActualFirePixels": int(np.count_nonzero(labels[mask])),
            **counts,
            **calculate_metrics(counts),
        })
    return rows


def read_metrics(path: Path):
    if not path.is_file():
        return None
    with path.open(newline="", encoding="utf-8") as handle:
        return next(csv.DictReader(handle), None)


def main():
    for required in (TRAIN_PATH, STATS_PATH, ORIGINAL_SPLIT_PATH):
        if not required.exists():
            raise FileNotFoundError(f"Required input missing: {required}")

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    dataset_module = importlib.import_module("10_ndws_dataloader")
    model_module = importlib.import_module("11_unet_model")
    dataset = dataset_module.NDWSDataset(TRAIN_PATH, STATS_PATH)
    original_train, validation_indices = load_original_split(len(dataset))
    train_indices = create_expanded_split(
        len(dataset), original_train, validation_indices
    )

    TRAINING_DIR.mkdir(parents=True, exist_ok=True)
    VALIDATION_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        SPLIT_PATH,
        train_indices=train_indices,
        validation_indices=validation_indices,
        original_train_count=len(original_train),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    train_loader = DataLoader(
        Subset(dataset, train_indices.tolist()),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(SEED),
        num_workers=0,
        pin_memory=use_cuda,
    )
    validation_loader = DataLoader(
        Subset(dataset, validation_indices.tolist()),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=use_cuda,
    )

    model = model_module.UNet(in_channels=12, out_channels=1).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

    print("FIRECOMMANDER - MORE DATA U-NET V3")
    print("=" * 54)
    print("Device:", device)
    if use_cuda:
        print("GPU:", torch.cuda.get_device_name(0))
    print("Training images:", len(train_indices))
    print("Retained original V1 training images:", len(original_train))
    print("New additional training images:", len(train_indices) - len(original_train))
    print("Validation images (exact original V1 split):", len(validation_indices))
    print("Maximum epochs:", MAX_EPOCHS)
    print("Batch size:", BATCH_SIZE)
    print("Learning rate:", LEARNING_RATE)
    print("Training objective: unchanged V1 masked BCE + Dice")
    print("Only train.zarr is used. eval.zarr is NOT accessed.")

    best_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    history = []

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        training_losses = []
        for inputs, targets, valid_mask in train_loader:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            valid_mask = valid_mask.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=use_cuda):
                logits = model(inputs)
                loss = compute_v1_loss(logits, targets, valid_mask)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss detected.")
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            training_losses.append(float(loss.detach().item()))

        train_loss = float(np.mean(training_losses))
        val_loss = get_validation_loss(model, validation_loader, device)
        history.append({
            "Epoch": epoch,
            "TrainLoss": train_loss,
            "ValidationLoss": val_loss,
        })
        save_csv(HISTORY_PATH, history)
        print(
            f"Epoch {epoch}/{MAX_EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | Validation Loss: {val_loss:.4f}"
        )

        if val_loss < best_loss - 0.0001:
            best_loss = val_loss
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "input_channels": 12,
                "best_epoch": best_epoch,
                "validation_loss": best_loss,
                "training_images": len(train_indices),
                "validation_images": len(validation_indices),
                "training_seed": SEED,
                "normalization_stats": str(STATS_PATH),
                "training_variant": "more_data_v3",
                "selected_threshold": 0.5,
            }, MODEL_PATH)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= PATIENCE:
                print("Early stopping: validation loss did not improve.")
                break

    print("\nRestoring best checkpoint from epoch", best_epoch)
    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    scores, labels, previous = collect_valid_predictions(
        model, validation_loader, device
    )
    threshold, threshold_rows = choose_threshold(scores, labels)
    counts = confusion_counts(scores >= threshold, labels)
    metrics = calculate_metrics(counts)
    groups = previous_fire_groups(scores, labels, previous, threshold)
    checkpoint["selected_threshold"] = threshold
    checkpoint["validation_dice"] = metrics["Dice"]
    torch.save(checkpoint, MODEL_PATH)

    summary = {
        "Model": "UNetMoreDataV3",
        "Partition": "train_zarr_validation",
        "ValidationImages": len(validation_indices),
        "TrainingImages": len(train_indices),
        "Threshold": threshold,
        "BestEpoch": best_epoch,
        "ValidPixels": len(scores),
        "ActualFirePixels": int(np.count_nonzero(labels)),
        **counts,
        **metrics,
    }
    save_csv(METRICS_PATH, [summary])
    save_csv(GROUPS_PATH, groups)
    save_csv(THRESHOLDS_PATH, threshold_rows)

    comparisons = []
    for model_name, path in (
        ("U-Net V1 (1500 images)", V1_METRICS_PATH),
        ("U-Net V2 (spread-aware)", V2_METRICS_PATH),
    ):
        old = read_metrics(path)
        if old is not None:
            comparisons.append({
                "Model": model_name,
                "Dice": float(old["Dice"]),
                "IoU": float(old["IoU"]),
                "Precision": float(old["Precision"]),
                "Recall": float(old["Recall"]),
            })
    comparisons.append({
        "Model": "U-Net V3 (3000 images)",
        "Dice": metrics["Dice"],
        "IoU": metrics["IoU"],
        "Precision": metrics["Precision"],
        "Recall": metrics["Recall"],
    })
    save_csv(COMPARISON_PATH, comparisons)

    print("\nV3 VALIDATION RESULTS")
    print(f"Threshold: {threshold:.2f} | Best epoch: {best_epoch}")
    for key in ("IoU", "Dice", "Precision", "Recall", "Accuracy"):
        print(f"{key}: {metrics[key]:.4f}")
    print("\nV3 RECALL BY PREVIOUS FIRE STATUS")
    for row in groups:
        print(f"{row['PreviousFireStatus']}: {row['Recall']:.4f}")
    print("\nVALIDATION MODEL COMPARISON")
    for row in comparisons:
        print(
            f"{row['Model']}: "
            f"Dice={row['Dice']:.4f}, IoU={row['IoU']:.4f}, "
            f"Precision={row['Precision']:.4f}, Recall={row['Recall']:.4f}"
        )
    print("\nFILES SAVED")
    for path in (
        MODEL_PATH, SPLIT_PATH, HISTORY_PATH, METRICS_PATH,
        GROUPS_PATH, THRESHOLDS_PATH, COMPARISON_PATH,
    ):
        print(path)
    print("\nNo eval.zarr evaluation was performed.")
    print("More-data U-Net V3 experiment completed successfully.")


if __name__ == "__main__":
    main()
