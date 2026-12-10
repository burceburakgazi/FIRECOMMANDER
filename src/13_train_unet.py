
from pathlib import Path
import importlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from torch.utils.data import DataLoader, Subset


# Import existing project modules
dataset_module = importlib.import_module("10_ndws_dataloader")
model_module = importlib.import_module("11_unet_model")

NDWSDataset = dataset_module.NDWSDataset
UNet = model_module.UNet


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
NDWS_DIR = BASE_DIR / "data" / "raw" / "ndws"

STATS_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "ndws"
    / "preliminary_channel_statistics.csv"
)

MODEL_DIR = BASE_DIR / "models"
RESULT_DIR = BASE_DIR / "outputs" / "training"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)


# Experiment settings
SEED = 42
TRAIN_SAMPLES = 256
EVAL_SAMPLES = 64
BATCH_SIZE = 8
EPOCHS = 2
LEARNING_RATE = 0.001
POSITIVE_WEIGHT = 15.0

torch.manual_seed(SEED)
np.random.seed(SEED)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("FIRECOMMANDER - UNET TRAINING")
print("=" * 50)
print("Device:", device)

if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


# Load datasets
train_dataset = NDWSDataset(
    NDWS_DIR / "train.zarr",
    STATS_PATH
)

eval_dataset = NDWSDataset(
    NDWS_DIR / "eval.zarr",
    STATS_PATH
)


# Select reproducible subsets
def create_subset(dataset, sample_count, seed):

    generator = torch.Generator().manual_seed(seed)

    indices = torch.randperm(
        len(dataset),
        generator=generator
    )[:sample_count].tolist()

    return Subset(dataset, indices)


train_subset = create_subset(
    train_dataset,
    TRAIN_SAMPLES,
    SEED
)

eval_subset = create_subset(
    eval_dataset,
    EVAL_SAMPLES,
    SEED + 1
)


train_loader = DataLoader(
    train_subset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=device.type == "cuda"
)

eval_loader = DataLoader(
    eval_subset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=device.type == "cuda"
)


# Create the U-Net model
model = UNet(
    in_channels=12,
    out_channels=1
).to(device)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

scaler = torch.amp.GradScaler(
    "cuda",
    enabled=device.type == "cuda"
)


# Masked BCE and Dice loss
def calculate_loss(logits, targets, valid_mask):

    positive_weight = torch.tensor(
        POSITIVE_WEIGHT,
        device=logits.device
    )

    bce = F.binary_cross_entropy_with_logits(
        logits,
        targets,
        pos_weight=positive_weight,
        reduction="none"
    )

    masked_bce = (
        (bce * valid_mask).sum()
        / valid_mask.sum().clamp(min=1.0)
    )

    probabilities = torch.sigmoid(logits)

    probabilities = probabilities * valid_mask
    masked_targets = targets * valid_mask

    intersection = (
        probabilities * masked_targets
    ).sum()

    denominator = (
        probabilities.sum()
        + masked_targets.sum()
    )

    dice_loss = 1.0 - (
        (2.0 * intersection + 1.0)
        / (denominator + 1.0)
    )

    return 0.5 * masked_bce + 0.5 * dice_loss


# Evaluate model predictions
@torch.no_grad()
def evaluate_model():

    model.eval()

    total_loss = 0.0
    true_positive = 0
    false_positive = 0
    false_negative = 0

    for inputs, targets, valid_mask in eval_loader:

        inputs = inputs.to(device)
        targets = targets.to(device)
        valid_mask = valid_mask.to(device)

        logits = model(inputs)

        loss = calculate_loss(
            logits,
            targets,
            valid_mask
        )

        total_loss += loss.item()

        predictions = torch.sigmoid(logits) >= 0.5
        actual = targets >= 0.5
        valid = valid_mask > 0

        true_positive += int(
            (predictions & actual & valid).sum().item()
        )

        false_positive += int(
            (predictions & ~actual & valid).sum().item()
        )

        false_negative += int(
            (~predictions & actual & valid).sum().item()
        )

    precision = (
        true_positive
        / max(true_positive + false_positive, 1)
    )

    recall = (
        true_positive
        / max(true_positive + false_negative, 1)
    )

    iou = (
        true_positive
        / max(
            true_positive + false_positive + false_negative,
            1
        )
    )

    dice = (
        2 * true_positive
        / max(
            2 * true_positive + false_positive + false_negative,
            1
        )
    )

    return {
        "eval_loss": total_loss / len(eval_loader),
        "precision": precision,
        "recall": recall,
        "iou": iou,
        "dice": dice
    }


# Training loop
history = []

print("\nTraining samples:", len(train_subset))
print("Evaluation samples:", len(eval_subset))
print("Epochs:", EPOCHS)

for epoch in range(EPOCHS):

    model.train()
    running_loss = 0.0

    for inputs, targets, valid_mask in train_loader:

        inputs = inputs.to(device)
        targets = targets.to(device)
        valid_mask = valid_mask.to(device)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(
            "cuda",
            enabled=device.type == "cuda"
        ):
            logits = model(inputs)

            loss = calculate_loss(
                logits,
                targets,
                valid_mask
            )

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item()

    train_loss = running_loss / len(train_loader)

    metrics = evaluate_model()

    record = {
        "epoch": epoch + 1,
        "train_loss": train_loss,
        **metrics
    }

    history.append(record)

    print(
        f"\nEpoch {epoch + 1}/{EPOCHS}"
        f" | Train Loss: {train_loss:.4f}"
        f" | Eval Loss: {metrics['eval_loss']:.4f}"
        f" | IoU: {metrics['iou']:.4f}"
        f" | Dice: {metrics['dice']:.4f}"
    )


# Save the model checkpoint
model_path = MODEL_DIR / "unet_initial_experiment.pth"

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "input_channels": 12,
        "epochs": EPOCHS,
        "train_samples": len(train_subset),
        "eval_samples": len(eval_subset),
        "normalization_stats": str(STATS_PATH),
        "experiment_metrics": history[-1]
    },
    model_path
)


# Save training metrics
history_df = pd.DataFrame(history)

metrics_path = RESULT_DIR / "unet_initial_metrics.csv"

history_df.to_csv(
    metrics_path,
    index=False
)


# Visualize training and evaluation losses
fig, ax = plt.subplots(figsize=(8, 5))

ax.plot(
    history_df["epoch"],
    history_df["train_loss"],
    marker="o",
    label="Training Loss"
)

ax.plot(
    history_df["epoch"],
    history_df["eval_loss"],
    marker="o",
    label="Evaluation Loss"
)

ax.set_xlabel("Epoch")
ax.set_ylabel("Loss")
ax.set_title("Initial U-Net Training Experiment")
ax.set_xticks(history_df["epoch"])
ax.legend()
ax.grid(alpha=0.3)

fig.tight_layout()

loss_figure_path = (
    RESULT_DIR / "unet_initial_loss.png"
)

fig.savefig(
    loss_figure_path,
    dpi=200,
    bbox_inches="tight"
)


# Visualize one evaluation prediction
model.eval()

sample_x, sample_y, sample_valid = eval_subset[0]

with torch.no_grad():

    sample_logits = model(
        sample_x.unsqueeze(0).to(device)
    )

    sample_prediction = torch.sigmoid(
        sample_logits
    ).squeeze().cpu().numpy()


previous_mask = sample_x[0].numpy()
target_mask = sample_y[0].numpy()
valid_pixels = sample_valid[0].numpy() > 0

fig, axes = plt.subplots(1, 3, figsize=(12, 4))

axes[0].imshow(
    np.ma.masked_where(
        previous_mask == -1,
        previous_mask
    ),
    cmap="Reds",
    vmin=0,
    vmax=1
)

axes[0].set_title("Previous Fire Mask")

axes[1].imshow(
    np.ma.masked_where(
        ~valid_pixels,
        target_mask
    ),
    cmap="Reds",
    vmin=0,
    vmax=1
)

axes[1].set_title("Next-Day Ground Truth")

image = axes[2].imshow(
    sample_prediction,
    cmap="Reds",
    vmin=0,
    vmax=1
)

axes[2].set_title("U-Net Predicted Probability")

fig.colorbar(
    image,
    ax=axes[2],
    fraction=0.046,
    pad=0.04
)

for axis in axes:
    axis.set_xlabel("Grid Column")
    axis.set_ylabel("Grid Row")

fig.tight_layout()

prediction_path = (
    RESULT_DIR / "unet_initial_prediction.png"
)

fig.savefig(
    prediction_path,
    dpi=200,
    bbox_inches="tight"
)


print("\nTRAINING COMPLETED")
print("Model saved to:", model_path)
print("Metrics saved to:", metrics_path)
print("Loss figure saved to:", loss_figure_path)
print("Prediction figure saved to:", prediction_path)

plt.show()
