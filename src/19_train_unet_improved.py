"""Train an improved FIRECOMMANDER U-Net using train-only NDWS splits.

Training and validation are both drawn from train.zarr without overlap.
The saved model and decision threshold are selected using validation data.
The separate eval.zarr partition is evaluated only after those choices.

IMPORTANT: The project's eval.zarr partition has already been inspected in
previous benchmark experiments. Its scores are comparison results, not a
pristine final-test estimate.
"""

from pathlib import Path
import argparse
import csv
import importlib
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset


BASE_DIR = Path(__file__).resolve().parent.parent
NDWS_DIR = BASE_DIR / "data" / "raw" / "ndws"
STATS_PATH = (
    BASE_DIR / "data" / "processed" / "ndws" / "preliminary_channel_statistics.csv"
)
MODEL_PATH = BASE_DIR / "models" / "unet_improved_v1.pth"
TRAINING_DIR = BASE_DIR / "outputs" / "training"
COMPARISON_DIR = BASE_DIR / "outputs" / "model_comparison"
HISTORY_PATH = TRAINING_DIR / "unet_improved_v1_history.csv"
SPLIT_PATH = TRAINING_DIR / "unet_improved_v1_split_indices.npz"
VALIDATION_PATH = COMPARISON_DIR / "unet_improved_v1_validation_metrics.csv"
EVALUATION_PATH = COMPARISON_DIR / "unet_improved_v1_eval_metrics.csv"

SEED = 42
POSITIVE_WEIGHT = 15.0


def parse_args():
    parser = argparse.ArgumentParser(description="Train and evaluate an improved NDWS U-Net.")
    parser.add_argument("--train-samples", type=int, default=1500)
    parser.add_argument("--val-samples", type=int, default=300)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=0.0003)
    parser.add_argument("--patience", type=int, default=3)
    args = parser.parse_args()

    if min(args.train_samples, args.val_samples, args.epochs, args.batch_size, args.patience) < 1:
        parser.error("Sample counts, epochs, batch size, and patience must be positive.")
    if args.learning_rate <= 0:
        parser.error("Learning rate must be positive.")
    return args


def compute_loss(logits, targets, valid_mask):
    weights = torch.tensor(POSITIVE_WEIGHT, dtype=logits.dtype, device=logits.device)
    bce = F.binary_cross_entropy_with_logits(
        logits, targets, pos_weight=weights, reduction="none"
    )
    valid_total = valid_mask.sum().clamp(min=1.0)
    masked_bce = (bce * valid_mask).sum() / valid_total

    probabilities = torch.sigmoid(logits) * valid_mask
    masked_targets = targets * valid_mask
    intersection = (probabilities * masked_targets).sum()
    denominator = probabilities.sum() + masked_targets.sum()
    dice_loss = 1.0 - (2.0 * intersection + 1.0) / (denominator + 1.0)
    return 0.5 * masked_bce + 0.5 * dice_loss


def metrics_from_counts(counts):
    def divide(numerator, denominator):
        return numerator / denominator if denominator else 0.0

    tp, fp, fn, tn = (counts[key] for key in ("TP", "FP", "FN", "TN"))
    return {
        "IoU": divide(tp, tp + fp + fn),
        "Dice": divide(2 * tp, 2 * tp + fp + fn),
        "Precision": divide(tp, tp + fp),
        "Recall": divide(tp, tp + fn),
        "Accuracy": divide(tp + tn, tp + fp + fn + tn),
    }


def get_counts(predicted, actual):
    return {
        "TP": int(np.count_nonzero(predicted & actual)),
        "FP": int(np.count_nonzero(predicted & ~actual)),
        "FN": int(np.count_nonzero(~predicted & actual)),
        "TN": int(np.count_nonzero(~predicted & ~actual)),
    }


def save_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


@torch.no_grad()
def validation_loss(model, loader, device):
    model.eval()
    total = 0.0
    for inputs, targets, valid_mask in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        valid_mask = valid_mask.to(device, non_blocking=True)
        logits = model(inputs)
        total += float(compute_loss(logits, targets, valid_mask).item())
    return total / len(loader)


@torch.no_grad()
def collect_validation_predictions(model, loader, device):
    """Collect only valid pixels from validation samples for threshold tuning."""
    model.eval()
    scores, labels = [], []
    for inputs, targets, valid_mask in loader:
        probabilities = torch.sigmoid(model(inputs.to(device, non_blocking=True)))
        is_valid = valid_mask > 0
        scores.append(probabilities.cpu()[is_valid].numpy().astype(np.float32))
        labels.append((targets[is_valid] > 0.5).numpy())
    return np.concatenate(scores), np.concatenate(labels)


def choose_threshold(scores, labels):
    best_threshold = 0.5
    best_dice = -1.0
    for value in np.linspace(0.05, 0.99, 95):
        counts = get_counts(scores >= value, labels)
        dice = metrics_from_counts(counts)["Dice"]
        if dice > best_dice:
            best_threshold = float(value)
            best_dice = dice
    return best_threshold, best_dice


@torch.no_grad()
def evaluate_partition(model, loader, device, threshold, total_samples):
    model.eval()
    counts = {"TP": 0, "FP": 0, "FN": 0, "TN": 0}
    valid_pixels = 0
    processed = 0

    for inputs, targets, valid_mask in loader:
        probabilities = torch.sigmoid(model(inputs.to(device, non_blocking=True)))
        predicted = probabilities >= threshold
        actual = targets.to(device, non_blocking=True) >= 0.5
        valid = valid_mask.to(device, non_blocking=True) > 0

        counts["TP"] += int((predicted & actual & valid).sum().item())
        counts["FP"] += int((predicted & ~actual & valid).sum().item())
        counts["FN"] += int((~predicted & actual & valid).sum().item())
        counts["TN"] += int((~predicted & ~actual & valid).sum().item())
        valid_pixels += int(valid.sum().item())

        previous = processed
        processed += inputs.shape[0]
        if processed // 250 > previous // 250 or processed == total_samples:
            print(f"Evaluated {processed}/{total_samples} images")

    assert valid_pixels == sum(counts.values()), "Invalid confusion counts."
    return {"ValidPixels": valid_pixels, **counts, **metrics_from_counts(counts)}


def main():
    args = parse_args()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    for path in (NDWS_DIR / "train.zarr", NDWS_DIR / "eval.zarr", STATS_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Required input not found: {path}")

    dataset_module = importlib.import_module("10_ndws_dataloader")
    model_module = importlib.import_module("11_unet_model")
    NDWSDataset = dataset_module.NDWSDataset
    UNet = model_module.UNet

    train_source = NDWSDataset(NDWS_DIR / "train.zarr", STATS_PATH)
    eval_source = NDWSDataset(NDWS_DIR / "eval.zarr", STATS_PATH)
    if args.train_samples + args.val_samples > len(train_source):
        raise ValueError("Requested train + validation samples exceed train.zarr size.")

    permutation = torch.randperm(len(train_source), generator=torch.Generator().manual_seed(SEED))
    train_indices = permutation[: args.train_samples].numpy()
    val_indices = permutation[args.train_samples : args.train_samples + args.val_samples].numpy()
    assert not set(train_indices.tolist()).intersection(val_indices.tolist())

    TRAINING_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(SPLIT_PATH, train_indices=train_indices, validation_indices=val_indices)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        Subset(train_source, train_indices.tolist()),
        batch_size=args.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(SEED),
        num_workers=0,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        Subset(train_source, val_indices.tolist()),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=pin_memory,
    )
    eval_loader = DataLoader(
        eval_source,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=pin_memory,
    )

    model = UNet(in_channels=12, out_channels=1).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    scaler = torch.amp.GradScaler("cuda", enabled=pin_memory)
    best_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    history = []

    print("FIRECOMMANDER - IMPROVED U-NET TRAINING")
    print("=" * 55)
    print("Device:", device)
    if pin_memory:
        print("GPU:", torch.cuda.get_device_name(0))
    print("Training samples:", len(train_indices))
    print("Validation samples (from train.zarr):", len(val_indices))
    print("Evaluation samples (from eval.zarr):", len(eval_source))
    print("Maximum epochs:", args.epochs)
    print("Batch size:", args.batch_size)
    print("Learning rate:", args.learning_rate)

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss_total = 0.0

        for inputs, targets, valid_mask in train_loader:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            valid_mask = valid_mask.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=pin_memory):
                logits = model(inputs)
                loss = compute_loss(logits, targets, valid_mask)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss_total += float(loss.detach().item())

        train_loss = train_loss_total / len(train_loader)
        val_loss = validation_loss(model, val_loader, device)
        history.append({"Epoch": epoch, "TrainLoss": train_loss, "ValidationLoss": val_loss})
        save_csv(HISTORY_PATH, history)
        print(f"Epoch {epoch}/{args.epochs} | Train Loss: {train_loss:.4f} | Validation Loss: {val_loss:.4f}")

        if val_loss < best_loss - 0.0001:
            best_loss = val_loss
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "input_channels": 12,
                    "best_epoch": best_epoch,
                    "validation_loss": best_loss,
                    "training_images": len(train_indices),
                    "validation_images": len(val_indices),
                    "training_seed": SEED,
                    "normalization_stats": str(STATS_PATH),
                },
                MODEL_PATH,
            )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print("Early stopping: validation loss did not improve.")
                break

    print("\nRestoring best checkpoint from epoch", best_epoch)
    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device)

    print("Selecting a classification threshold using train.zarr validation images...")
    scores, labels = collect_validation_predictions(model, val_loader, device)
    threshold, validation_dice = choose_threshold(scores, labels)
    validation_counts = get_counts(scores >= threshold, labels)
    validation_record = {
        "Model": "UNetImprovedV1",
        "Partition": "train_zarr_validation",
        "Images": len(val_indices),
        "ValidPixels": len(labels),
        "Threshold": threshold,
        **validation_counts,
        **metrics_from_counts(validation_counts),
    }
    save_csv(VALIDATION_PATH, [validation_record])
    print(f"Selected validation threshold: {threshold:.2f}")
    print(f"Validation Dice: {validation_dice:.4f}")

    checkpoint["selected_threshold"] = threshold
    checkpoint["validation_dice"] = validation_dice
    torch.save(checkpoint, MODEL_PATH)

    print("\nEvaluating the saved model on all eval.zarr images...")
    eval_metrics = evaluate_partition(model, eval_loader, device, threshold, len(eval_source))
    eval_record = {
        "Model": "UNetImprovedV1",
        "Partition": "eval_zarr_comparison",
        "EvaluationSamples": len(eval_source),
        "Threshold": threshold,
        "BestEpoch": best_epoch,
        "TrainingImages": len(train_indices),
        "ValidationImages": len(val_indices),
        **eval_metrics,
    }
    save_csv(EVALUATION_PATH, [eval_record])

    print("\nEVALUATION RESULTS")
    for key, value in eval_record.items():
        print(f"{key}: {value:.4f}" if key in {"Threshold", "IoU", "Dice", "Precision", "Recall", "Accuracy"} else f"{key}: {value}")
    print("\nFiles saved:")
    for path in (MODEL_PATH, HISTORY_PATH, SPLIT_PATH, VALIDATION_PATH, EVALUATION_PATH):
        print(path)
    print("\nNOTE: eval.zarr has been consulted in earlier benchmarks; this is a model-comparison result, not a pristine final test.")
    print("Improved U-Net experiment completed successfully.")


if __name__ == "__main__":
    main()
