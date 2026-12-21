"""FIRECOMMANDER | Staged U-Net V5 ablations (V5a through V5e).

Usage:
    python src/26_train_unet_v5_ablations.py --variant v5a
    python src/26_train_unet_v5_ablations.py --variant v5b
    python src/26_train_unet_v5_ablations.py --variant v5c
    python src/26_train_unet_v5_ablations.py --variant v5d
    python src/26_train_unet_v5_ablations.py --variant v5e

No eval.zarr access. Each variant starts from random initialization, retaining
V4's 6,000 training images and its exact 300-image validation split.
A new disjoint 1,000-image validation pool is drawn from previously-unused
train.zarr images: 500 for checkpoint selection, 500 for threshold calibration.
The original V4 300-image validation split is used ONLY for historical model
comparison. It is not used for V5 model/threshold selection.

Variants:
 v5a: 12 original channels; V4 objective (pos_weight=15); AdamW,
       OneCycleLR, EMA and gradient clipping; up to 30 epochs.
 v5b: v5a with pos_weight=3.
 v5c: v5b with previous fire encoded as fire/known/distance (14 channels).
 v5d: v5c with degree-based wind direction encoded as (east,north)
       unit-vector components (15 channels), no augmentation.
 v5e: v5d plus physically consistent 90-degree rotations and flips.

All input channels, including wind direction, come from NDWS train.zarr.
Original wind azimuth is measured clockwise from geographic North.
"""

from __future__ import annotations

import argparse
import csv
import importlib
import math
import random
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader, Dataset, Subset


BASE_DIR = Path(__file__).resolve().parent.parent
TRAIN_PATH = BASE_DIR / "data" / "raw" / "ndws" / "train.zarr"
STATS_PATH = (
    BASE_DIR / "data" / "processed" / "ndws"
    / "preliminary_channel_statistics.csv"
)
V4_SPLIT_PATH = (
    BASE_DIR / "outputs" / "training"
    / "unet_more_data_v4_split_indices.npz"
)
V4_MODEL_PATH = BASE_DIR / "models" / "unet_more_data_v4.pth"
TRAIN_OUTPUT = BASE_DIR / "outputs" / "training"
VAL_OUTPUT = BASE_DIR / "outputs" / "validation_analysis"
MODEL_OUTPUT = BASE_DIR / "models"
PLOT_OUTPUT = BASE_DIR / "outputs" / "visualizations" / "v5"

SEED = 42
SELECTION_SEED = 2405
MAX_EPOCHS = 30
PATIENCE = 6
BATCH_SIZE = 8
MAX_LR = 0.001
WEIGHT_DECAY = 1e-4
EMA_DECAY = 0.999
GRAD_CLIP_NORM = 1.0
V4_TRAIN_COUNT = 6000
V4_VALIDATION_COUNT = 300
EARLY_STOP_COUNT = 500
THRESHOLD_COUNT = 500
WIND_DIRECTION_ORIGINAL_INDEX = 8  # INPUT_CHANNELS: 'th'
WIND_U_INDEX = 10  # V5d/e: eastward component of wind FROM azimuth
WIND_V_INDEX = 11  # V5d/e: northward component of wind FROM azimuth
DISTANCE_NORMALIZER = float(math.hypot(63, 63))

VARIANTS = {
    "v5a": {"pos_weight": 15.0, "prev3": False, "wind_uv": False, "augment": False},
    "v5b": {"pos_weight": 3.0, "prev3": False, "wind_uv": False, "augment": False},
    "v5c": {"pos_weight": 3.0, "prev3": True, "wind_uv": False, "augment": False},
    "v5d": {"pos_weight": 3.0, "prev3": True, "wind_uv": True, "augment": False},
    "v5e": {"pos_weight": 3.0, "prev3": True, "wind_uv": True, "augment": True},
}


def save_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"No rows to save: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_splits(dataset_length: int):
    if not V4_SPLIT_PATH.is_file():
        raise FileNotFoundError(f"Missing saved V4 split: {V4_SPLIT_PATH}")
    with np.load(V4_SPLIT_PATH, allow_pickle=False) as data:
        train = np.asarray(data["train_indices"], dtype=np.int64)
        validation = np.asarray(data["validation_indices"], dtype=np.int64)
    if train.size != V4_TRAIN_COUNT or validation.size != V4_VALIDATION_COUNT:
        raise ValueError("V4 split does not contain 6000 train and 300 validation images.")
    for name, values in (("train", train), ("validation", validation)):
        if np.unique(values).size != values.size:
            raise ValueError(f"Duplicate image indices in {name} split.")
        if np.any(values < 0) or np.any(values >= dataset_length):
            raise ValueError(f"Out-of-range image indices in {name} split.")
    if np.intersect1d(train, validation).size:
        raise ValueError("Training/validation sample overlap detected.")

    # Draw an entirely new 1,000-image V5 tuning pool, separate from V4.
    available_mask = np.ones(dataset_length, dtype=bool)
    available_mask[train] = False
    available_mask[validation] = False
    available = np.flatnonzero(available_mask)
    if len(available) < EARLY_STOP_COUNT + THRESHOLD_COUNT:
        raise ValueError("Not enough previously-unused NDWS training images for V5 tuning.")
    rng = np.random.default_rng(SELECTION_SEED)
    chosen = rng.permutation(available)[:EARLY_STOP_COUNT + THRESHOLD_COUNT]
    early_stop = chosen[:EARLY_STOP_COUNT]
    threshold_calibration = chosen[EARLY_STOP_COUNT:]
    assert threshold_calibration.size == THRESHOLD_COUNT
    assert np.intersect1d(early_stop, threshold_calibration).size == 0
    for selected in (early_stop, threshold_calibration):
        assert np.intersect1d(train, selected).size == 0
        assert np.intersect1d(validation, selected).size == 0
    return train, validation, early_stop, threshold_calibration


def encode_previous_fire(previous: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Convert {-1,0,1} to fire, known and normalized distance channels."""
    if previous.shape != (64, 64):
        raise ValueError(f"Unexpected previous-fire shape: {previous.shape}")
    present = previous == 1
    known = previous != -1
    if bool(present.any()):
        # The EDT is zero at known fire pixels and increases away from them.
        distance = distance_transform_edt(~present.cpu().numpy().astype(bool))
        distance = np.clip(distance / DISTANCE_NORMALIZER, 0.0, 1.0)
    else:
        # No known fire: represent undefined distance with the maximum value.
        distance = np.ones((64, 64), dtype=np.float32)
    return (
        present.to(torch.float32),
        known.to(torch.float32),
        torch.from_numpy(np.asarray(distance, dtype=np.float32)),
    )


def wind_degrees_to_uv(raw_degrees: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode azimuth clockwise from North as sin(theta), cos(theta).

    This encodes the direction FROM which the wind originates; it does not
    assume a wind-to vector. Invalid observations map to (0,0).
    """
    angles = np.asarray(raw_degrees, dtype=np.float32)
    valid = np.isfinite(angles) & (angles >= 0.0) & (angles <= 360.0)
    unexpected = np.isfinite(angles) & ((angles < -1.0) | (angles > 360.0))
    if unexpected.any():
        raise ValueError(
            "Wind 'th' values outside expected degree range. "
            "Inspect dataset units before enabling wind-encoding variants."
        )
    radians = np.deg2rad(np.where(valid, angles, 0.0))
    east = (np.sin(radians) * valid).astype(np.float32)
    north = (np.cos(radians) * valid).astype(np.float32)
    return torch.from_numpy(east), torch.from_numpy(north)


def augment_with_wind(
    features: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
    previous: torch.Tensor,
    k: int,
    flip_horizontal: bool,
    flip_vertical: bool,
):
    """Apply identical spatial transforms to all data and rotate wind vectors.

    Coordinates: image columns increase east; image rows increase south.
    torch.rot90(k=1) rotates the image CCW. Wind vector (u east, v north)
    therefore transforms as (u', v') = (-v, u). Horizontal and vertical
    reflections negate u and v, respectively.
    """
    k = k % 4
    if k:
        features = torch.rot90(features, k, dims=(-2, -1))
        target = torch.rot90(target, k, dims=(-2, -1))
        valid = torch.rot90(valid, k, dims=(-2, -1))
        previous = torch.rot90(previous, k, dims=(-2, -1))
        u = features[WIND_U_INDEX].clone()
        v = features[WIND_V_INDEX].clone()
        for _ in range(k):
            u, v = -v, u
        features[WIND_U_INDEX] = u
        features[WIND_V_INDEX] = v
    if flip_horizontal:
        features = torch.flip(features, dims=(-1,))
        target = torch.flip(target, dims=(-1,))
        valid = torch.flip(valid, dims=(-1,))
        previous = torch.flip(previous, dims=(-1,))
        features[WIND_U_INDEX] *= -1.0
    if flip_vertical:
        features = torch.flip(features, dims=(-2,))
        target = torch.flip(target, dims=(-2,))
        valid = torch.flip(valid, dims=(-2,))
        previous = torch.flip(previous, dims=(-2,))
        features[WIND_V_INDEX] *= -1.0
    return features, target, valid, previous


class V5Dataset(Dataset):
    def __init__(self, original: Dataset, variant: str, training: bool = False):
        self.original = original
        self.variant = variant
        self.config = VARIANTS[variant]
        self.training = bool(training)
        self.num_channels = (15 if self.config["wind_uv"] else
                             14 if self.config["prev3"] else 12)

    def __len__(self):
        return len(self.original)

    def __getitem__(self, index: int):
        inputs, target, valid = self.original[index]
        previous = inputs[0].clone()
        if self.config["prev3"]:
            parts = list(encode_previous_fire(previous))
            for feature_index in range(1, 12):
                if feature_index == WIND_DIRECTION_ORIGINAL_INDEX and self.config["wind_uv"]:
                    # Read unnormalized raw degrees. The base loader standardizes 'th'.
                    raw_wind = np.asarray(
                        self.original.dataset["th"][index], dtype=np.float32
                    )
                    parts.extend(wind_degrees_to_uv(raw_wind))
                else:
                    parts.append(inputs[feature_index])
            inputs = torch.stack(parts, dim=0)
        if self.training and self.config["augment"]:
            k = int(torch.randint(0, 4, ()).item())
            horizontal = bool(torch.rand(()).item() < 0.5)
            vertical = bool(torch.rand(()).item() < 0.5)
            inputs, target, valid, previous = augment_with_wind(
                inputs, target, valid, previous, k, horizontal, vertical
            )
        if inputs.shape != (self.num_channels, 64, 64):
            raise AssertionError(f"Wrong input shape: {tuple(inputs.shape)}")
        if not torch.isfinite(inputs).all():
            raise ValueError("Non-finite transformed input detected.")
        return inputs, target, valid, previous


def masked_bce_dice(logits, target, valid, positive_weight: float):
    weight = torch.as_tensor(
        positive_weight, dtype=logits.dtype, device=logits.device
    )
    pixel_bce = F.binary_cross_entropy_with_logits(
        logits, target, pos_weight=weight, reduction="none"
    )
    bce = (pixel_bce * valid).sum() / valid.sum().clamp(min=1.0)
    probabilities = torch.sigmoid(logits) * valid
    actual = target * valid
    numerator = 2.0 * (probabilities * actual).sum() + 1.0
    denominator = probabilities.sum() + actual.sum() + 1.0
    dice_loss = 1.0 - numerator / denominator
    return 0.5 * bce + 0.5 * dice_loss


def metric_counts(prediction: np.ndarray, actual: np.ndarray):
    return np.array([
        np.count_nonzero(prediction & actual),
        np.count_nonzero(prediction & ~actual),
        np.count_nonzero(~prediction & actual),
        np.count_nonzero(~prediction & ~actual),
    ], dtype=np.int64)


def metrics_from_counts(counts: np.ndarray) -> dict[str, float]:
    tp, fp, fn, tn = [int(x) for x in counts]

    def safe(num, den):
        return float(num / den) if den else 0.0

    return {
        "IoU": safe(tp, tp + fp + fn),
        "Dice": safe(2 * tp, 2 * tp + fp + fn),
        "Precision": safe(tp, tp + fp),
        "Recall": safe(tp, tp + fn),
        "Accuracy": safe(tp + tn, tp + fp + fn + tn),
    }


@torch.inference_mode()
def validation_loss(model, loader, device, positive_weight):
    model.eval()
    losses = []
    for inputs, target, valid, _ in loader:
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            logits = model(inputs.to(device, non_blocking=True))
            loss = masked_bce_dice(
                logits,
                target.to(device, non_blocking=True),
                valid.to(device, non_blocking=True),
                positive_weight,
            )
        losses.append(float(loss.item()))
    return float(np.mean(losses))


@torch.inference_mode()
def predictions_per_image(model, loader, device):
    """Return only valid-pixel score/label/previous vectors for each image."""
    model.eval()
    images = []
    for inputs, targets, valid, previous in loader:
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            logits = model(inputs.to(device, non_blocking=True))
        probabilities = torch.sigmoid(logits.float()).cpu().numpy()[:, 0]
        target_arr = targets.numpy()[:, 0] >= 0.5
        valid_arr = valid.numpy()[:, 0] > 0
        previous_arr = previous.numpy()
        for i in range(len(probabilities)):
            mask = valid_arr[i]
            images.append((
                probabilities[i][mask].astype(np.float32),
                target_arr[i][mask],
                previous_arr[i][mask].astype(np.int8),
            ))
    return images


def select_threshold(images):
    scores = np.concatenate([record[0] for record in images])
    labels = np.concatenate([record[1] for record in images])
    rows = []
    selected_threshold = None
    best_dice = -1.0
    for threshold in np.round(np.linspace(0.05, 0.99, 95), 2):
        counts = metric_counts(scores >= threshold, labels)
        metrics = metrics_from_counts(counts)
        rows.append({"Threshold": float(threshold), **{
            key: int(value) for key, value in zip(("TP", "FP", "FN", "TN"), counts)
        }, **metrics})
        if metrics["Dice"] > best_dice:
            best_dice = metrics["Dice"]
            selected_threshold = float(threshold)
    return selected_threshold, rows


def summarize(images, threshold):
    per_image_counts = np.vstack([
        metric_counts(scores >= threshold, labels)
        for scores, labels, _ in images
    ])
    counts = per_image_counts.sum(axis=0)
    result = {
        **{key: int(value) for key, value in zip(("TP", "FP", "FN", "TN"), counts)},
        **metrics_from_counts(counts),
        "ValidPixels": int(counts.sum()),
        "ActualFirePixels": int(counts[0] + counts[2]),
    }
    groups = []
    for group_name, code in (("previous_fire", 1), ("previous_no_fire", 0), ("previous_unknown", -1)):
        group_counts = np.zeros(4, dtype=np.int64)
        pixel_count = 0
        for scores, labels, previous in images:
            condition = previous == code
            if np.any(condition):
                pixel_count += int(condition.sum())
                group_counts += metric_counts(scores[condition] >= threshold, labels[condition])
        groups.append({"PreviousFireStatus": group_name, "ValidPixels": pixel_count,
                       "ActualFirePixels": int(group_counts[0] + group_counts[2]),
                       **{key: int(value) for key, value in zip(("TP", "FP", "FN", "TN"), group_counts)},
                       **metrics_from_counts(group_counts)})
    return result, groups, per_image_counts


def paired_bootstrap(new_counts: np.ndarray, old_counts: np.ndarray, n=1000):
    """Exploratory image-bootstrap CI for delta in micro Dice (V5 - V4)."""
    if new_counts.shape != old_counts.shape:
        raise ValueError("Bootstrap comparison requires matching image counts.")
    rng = np.random.default_rng(2026)
    diffs = np.empty(n, dtype=np.float64)
    count = len(new_counts)
    for i in range(n):
        sampled = rng.integers(0, count, size=count)
        new_dice = metrics_from_counts(new_counts[sampled].sum(axis=0))["Dice"]
        old_dice = metrics_from_counts(old_counts[sampled].sum(axis=0))["Dice"]
        diffs[i] = new_dice - old_dice
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(diffs.mean()), float(lo), float(hi)



def create_validation_figures(
    tag, variant, history, threshold_rows, threshold,
    calibration, overall, groups, chosen, validation_data, validation_indices, device
):
    """Save lightweight, reproducible PNGs for the research presentation."""
    PLOT_OUTPUT.mkdir(parents=True, exist_ok=True)
    x = np.asarray([row["Epoch"] for row in history])
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(x, [row["TrainLoss"] for row in history], marker="o", label="Train loss")
    ax.plot(x, [row["EarlyStopValidationLoss"] for row in history], marker="o", label="Early-stop loss (500 images)")
    ax.set(xlabel="Epoch", ylabel="Loss", title=f"{variant.upper()} | Training and checkpoint-validation loss")
    ax.grid(alpha=.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOT_OUTPUT / f"{tag}_loss.png", dpi=170)
    plt.close(fig)

    ts = [r["Threshold"] for r in threshold_rows]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for key in ("Dice", "Precision", "Recall"):
        ax.plot(ts, [r[key] for r in threshold_rows], label=key)
    ax.axvline(threshold, linestyle="--", color="black", label=f"Selected {threshold:.2f}")
    ax.set(xlabel="Classification threshold", ylabel="Metric", ylim=(0, 1),
           title=f"{variant.upper()} | Threshold calibration (500 images)")
    ax.grid(alpha=.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOT_OUTPUT / f"{tag}_threshold.png", dpi=170)
    plt.close(fig)

    v4_path = VAL_OUTPUT / "unet_more_data_v4_metrics.csv"
    if v4_path.is_file():
        with v4_path.open(newline="", encoding="utf-8") as handle:
            v4 = next(csv.DictReader(handle))
        names = ("Dice", "IoU", "Precision", "Recall")
        xaxis = np.arange(len(names))
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.bar(xaxis - .18, [float(v4[name]) for name in names], width=.36, label="V4")
        ax.bar(xaxis + .18, [overall[name] for name in names], width=.36, label=variant.upper())
        ax.set_xticks(xaxis, names)
        ax.set_ylim(0, 1)
        ax.set_ylabel("Score (0-1)")
        ax.set_title("Exploratory 300-image validation comparison (not a final test)")
        ax.legend()
        ax.grid(axis="y", alpha=.2)
        fig.tight_layout()
        fig.savefig(PLOT_OUTPUT / f"{tag}_vs_v4_metrics.png", dpi=170)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar([g["PreviousFireStatus"].replace("previous_", "") for g in groups],
           [g["Recall"] for g in groups])
    ax.set(ylabel="Recall", ylim=(0, 1),
           title=f"{variant.upper()} | Recall by previous-fire status")
    ax.grid(axis="y", alpha=.2)
    fig.tight_layout()
    fig.savefig(PLOT_OUTPUT / f"{tag}_previous_fire_recall.png", dpi=170)
    plt.close(fig)

    from matplotlib.colors import ListedColormap
    error_cmap = ListedColormap(["#e7ecf0", "#24a276", "#e6a93d", "#d95359", "#7c8590"])
    chosen.eval()
    count = min(3, len(validation_indices))
    fig, axes = plt.subplots(count, 4, figsize=(12, 3.1 * count), squeeze=False)
    for row, image_index in enumerate(validation_indices[:count]):
        features, target, valid, previous = validation_data[int(image_index)]
        with torch.inference_mode(), torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            scores = torch.sigmoid(chosen(features.unsqueeze(0).to(device)).float())[0, 0].cpu().numpy()
        truth = target[0].numpy() >= .5
        is_valid = valid[0].numpy() > 0
        predicted = scores >= threshold
        errors = np.zeros((64, 64), dtype=np.uint8)
        errors[predicted & truth & is_valid] = 1
        errors[predicted & ~truth & is_valid] = 2
        errors[~predicted & truth & is_valid] = 3
        errors[~is_valid] = 4
        images = [
            (np.ma.masked_where(previous.numpy() == -1, previous.numpy()), "Previous fire", "Reds", 0, 1),
            (np.ma.masked_where(~is_valid, truth), "Next-day truth", "Reds", 0, 1),
            (scores, "Predicted score", "inferno", 0, 1),
            (errors, "TP / FP / FN / invalid", error_cmap, 0, 4),
        ]
        for column, (image_data, name, cmap, vmin, vmax) in enumerate(images):
            axes[row, column].imshow(image_data, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
            axes[row, column].set_title(f"Image {image_index}: {name}", fontsize=9)
            axes[row, column].set_xticks([])
            axes[row, column].set_yticks([])
    fig.suptitle(f"{variant.upper()} | Fixed 300-image validation sample gallery", fontsize=13)
    fig.tight_layout()
    fig.savefig(PLOT_OUTPUT / f"{tag}_gallery.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=sorted(VARIANTS), required=True)
    parser.add_argument("--seed", type=int, default=SEED, help="Training seed, default 42")
    args = parser.parse_args()
    variant = args.variant
    config = VARIANTS[variant]
    tag = f"unet_{variant}" + (f"_seed{args.seed}" if args.seed != SEED else "")
    model_path = MODEL_OUTPUT / f"{tag}.pth"
    history_path = TRAIN_OUTPUT / f"{tag}_history.csv"
    indices_path = TRAIN_OUTPUT / f"{tag}_split_indices.npz"
    calibration_path = VAL_OUTPUT / f"{tag}_calibration_metrics.csv"
    full_path = VAL_OUTPUT / f"{tag}_validation_metrics.csv"
    groups_path = VAL_OUTPUT / f"{tag}_previous_fire_groups.csv"
    thresholds_path = VAL_OUTPUT / f"{tag}_thresholds.csv"
    comparison_path = VAL_OUTPUT / f"{tag}_vs_v4_bootstrap.csv"

    for required in (TRAIN_PATH, STATS_PATH, V4_SPLIT_PATH):
        if not required.exists():
            raise FileNotFoundError(f"Required input missing: {required}")
    seed_all(args.seed)
    TRAIN_OUTPUT.mkdir(parents=True, exist_ok=True)
    VAL_OUTPUT.mkdir(parents=True, exist_ok=True)
    MODEL_OUTPUT.mkdir(parents=True, exist_ok=True)
    PLOT_OUTPUT.mkdir(parents=True, exist_ok=True)

    dataset_module = importlib.import_module("10_ndws_dataloader")
    model_module = importlib.import_module("11_unet_model")
    original = dataset_module.NDWSDataset(TRAIN_PATH, STATS_PATH)
    train_indices, val_indices, stop_indices, calibration_indices = read_splits(len(original))
    np.savez(indices_path, train_indices=train_indices, validation_indices=val_indices,
             early_stop_indices=stop_indices, threshold_indices=calibration_indices)

    train_data = V5Dataset(original, variant, training=True)
    validation_data = V5Dataset(original, variant, training=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin = device.type == "cuda"

    def loader(dataset, indices, shuffle=False):
        return DataLoader(Subset(dataset, indices.tolist()), batch_size=BATCH_SIZE,
                          shuffle=shuffle, num_workers=0, pin_memory=pin,
                          generator=torch.Generator().manual_seed(args.seed) if shuffle else None)

    train_loader = loader(train_data, train_indices, shuffle=True)
    stopper_loader = loader(validation_data, stop_indices)
    calibration_loader = loader(validation_data, calibration_indices)
    full_loader = loader(validation_data, val_indices)
    in_channels = validation_data.num_channels

    network = model_module.UNet(in_channels=in_channels, out_channels=1).to(device)
    ema_model = AveragedModel(network, multi_avg_fn=get_ema_multi_avg_fn(EMA_DECAY),
                              use_buffers=False).to(device)
    optimizer = torch.optim.AdamW(network.parameters(), lr=MAX_LR / 25,
                                  weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=MAX_LR, epochs=MAX_EPOCHS,
        steps_per_epoch=len(train_loader), pct_start=0.15,
        div_factor=25, final_div_factor=1000,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=pin)

    print(f"FIRECOMMANDER - {variant.upper()} TRAINING")
    print("=" * 56)
    print("Device:", device)
    print("Train images:", len(train_indices))
    print("New early-stopping images:", len(stop_indices))
    print("New threshold-calibration images:", len(calibration_indices))
    print("Historical V4 comparison images (never used for V5 tuning):", len(val_indices))
    print("Channels:", in_channels)
    print("Positive BCE weight:", config["pos_weight"])
    print("Wind encoding:", config["wind_uv"])
    print("Wind-aware augmentation:", config["augment"])
    print("Maximum epochs:", MAX_EPOCHS)
    print("Only train.zarr is used. eval.zarr is NOT accessed.")

    best_loss = float("inf")
    best_epoch = 0
    stale = 0
    history = []
    for epoch in range(1, MAX_EPOCHS + 1):
        network.train()
        train_losses = []
        skipped_steps = 0
        for inputs, target, valid, _ in train_loader:
            inputs = inputs.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            valid = valid.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=pin):
                logits = network(inputs)
                loss = masked_bce_dice(logits, target, valid, config["pos_weight"])
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch}.")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(network.parameters(), GRAD_CLIP_NORM)
            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            # AMP may skip an optimizer step when gradients overflow.
            if scaler.get_scale() >= previous_scale:
                scheduler.step()
                ema_model.update_parameters(network)
            else:
                skipped_steps += 1
            train_losses.append(float(loss.detach().item()))

        # use_buffers=False: current BatchNorm buffers are copied to the EMA model.
        checkpoint_loss = validation_loss(
            ema_model.module, stopper_loader, device, config["pos_weight"]
        )
        row = {"Epoch": epoch, "TrainLoss": float(np.mean(train_losses)),
               "EarlyStopValidationLoss": checkpoint_loss,
               "LearningRate": float(optimizer.param_groups[0]["lr"]),
               "SkippedAMPSteps": skipped_steps}
        history.append(row)
        save_csv(history_path, history)
        print(f"Epoch {epoch:02d}/{MAX_EPOCHS} | Train={row['TrainLoss']:.4f} "
              f"| StopVal={checkpoint_loss:.4f} | LR={row['LearningRate']:.7f} "
              f"| AMP skipped={skipped_steps}")
        if checkpoint_loss < best_loss - 1e-4:
            best_loss = checkpoint_loss
            best_epoch = epoch
            stale = 0
            torch.save({
                "model_state_dict": ema_model.module.state_dict(),
                "variant": variant, "input_channels": in_channels,
                "selected_threshold": None,
                "best_epoch": epoch, "best_stop_loss": checkpoint_loss,
                "training_images": int(len(train_indices)),
                "stop_images": int(len(stop_indices)),
                "threshold_calibration_images": int(len(calibration_indices)),
                "positive_weight": config["pos_weight"],
                "normalization_stats": str(STATS_PATH),
                "ema_decay": EMA_DECAY, "seed": args.seed,
                "feature_encoding": ("prev3_wind_uv" if config["wind_uv"] else
                                     "prev3" if config["prev3"] else "original_12"),
            }, model_path)
        else:
            stale += 1
            if stale >= PATIENCE:
                print("Early stopping: no checkpoint-loss improvement for", PATIENCE, "epochs")
                break

    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    chosen = model_module.UNet(in_channels=in_channels, out_channels=1).to(device)
    chosen.load_state_dict(checkpoint["model_state_dict"], strict=True)
    chosen.eval()
    print("\nRestored EMA checkpoint at epoch", best_epoch)

    calibrated_images = predictions_per_image(chosen, calibration_loader, device)
    threshold, threshold_rows = select_threshold(calibrated_images)
    calibration, _, _ = summarize(calibrated_images, threshold)
    full_images = predictions_per_image(chosen, full_loader, device)
    overall, groups, new_image_counts = summarize(full_images, threshold)

    checkpoint["selected_threshold"] = threshold
    checkpoint["calibration_dice"] = calibration["Dice"]
    checkpoint["full_validation_dice"] = overall["Dice"]
    torch.save(checkpoint, model_path)
    save_csv(thresholds_path, threshold_rows)
    save_csv(groups_path, groups)
    save_csv(calibration_path, [{"Model": variant.upper(), "Partition": "threshold_calibration_500",
                                  "Images": THRESHOLD_COUNT, "Threshold": threshold,
                                  "BestEpoch": best_epoch, **calibration}])
    save_csv(full_path, [{"Model": variant.upper(), "Partition": "comparison_validation_300",
                           "Images": V4_VALIDATION_COUNT, "Threshold": threshold,
                           "BestEpoch": best_epoch, **overall}])

    print("\nTHRESHOLD-CALIBRATION RESULTS (500 images)")
    print(f"Selected threshold: {threshold:.2f}, Dice: {calibration['Dice']:.4f}")
    print("V5 COMPARISON VALIDATION RESULTS (300 images; not an independent test)")
    for key in ("Dice", "IoU", "Precision", "Recall", "Accuracy"):
        print(f"{key}: {overall[key]:.4f}")
    print("RECALL BY PREVIOUS FIRE STATUS")
    for entry in groups:
        print(f"{entry['PreviousFireStatus']}: {entry['Recall']:.4f}")

    if V4_MODEL_PATH.is_file():
        v4_checkpoint = torch.load(V4_MODEL_PATH, map_location="cpu", weights_only=True)
        v4_model = model_module.UNet(in_channels=12, out_channels=1).to(device)
        v4_model.load_state_dict(v4_checkpoint["model_state_dict"], strict=True)
        original_wrapper = V5Dataset(original, "v5a", training=False)
        v4_images = predictions_per_image(v4_model, loader(original_wrapper, val_indices), device)
        v4_threshold = float(v4_checkpoint.get("selected_threshold", 0.85))
        v4_result, _, v4_image_counts = summarize(v4_images, v4_threshold)
        mean, lower, upper = paired_bootstrap(new_image_counts, v4_image_counts)
        save_csv(comparison_path, [{
            "Comparison": f"{variant.upper()}_minus_V4",
            "Images": V4_VALIDATION_COUNT,
            "V5Threshold": threshold, "V4Threshold": v4_threshold,
            "V5Dice": overall["Dice"], "V4Dice": v4_result["Dice"],
            "DiceDifference": overall["Dice"] - v4_result["Dice"],
            "BootstrapMeanDifference": mean, "BootstrapLower95": lower,
            "BootstrapUpper95": upper,
        }])
        print(f"\nV4 reference Dice on same images: {v4_result['Dice']:.4f}")
        print(f"Paired image bootstrap delta Dice (V5-V4): [{lower:+.4f}, {upper:+.4f}]")
        print("NOTE: Image bootstrap does not account for correlation within fire events.")
        print("NOTE: Original V4 300-image comparison has been consulted in prior experiments.")
    else:
        print("V4 checkpoint not present; paired comparison was skipped.")

    create_validation_figures(
        tag, variant, history, threshold_rows, threshold,
        calibration, overall, groups, chosen,
        validation_data, val_indices, device
    )
    print("\nPNG figures saved under:", PLOT_OUTPUT)

    print("\nFILES SAVED")
    for path in (model_path, indices_path, history_path, calibration_path,
                 full_path, groups_path, thresholds_path):
        print(path)
    print("No eval.zarr evaluation. Validation is reused for model research only.")
    print("Completed:", variant.upper())


if __name__ == "__main__":
    main()
