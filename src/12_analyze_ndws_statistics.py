
from pathlib import Path

import numpy as np
import pandas as pd
import zarr


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

TRAIN_PATH = (
    BASE_DIR / "data" / "raw" / "ndws" / "train.zarr"
)

OUTPUT_DIR = (
    BASE_DIR / "data" / "processed" / "ndws"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# NDWS input channels
CHANNELS = [
    "PrevFireMask",
    "NDVI",
    "elevation",
    "erc",
    "pdsi",
    "population",
    "pr",
    "sph",
    "th",
    "tmmn",
    "tmmx",
    "vs",
]


# Open the training dataset
train = zarr.open_group(
    str(TRAIN_PATH),
    mode="r"
)

SAMPLE_COUNT = 64
RANDOM_SEED = 42

rng = np.random.default_rng(RANDOM_SEED)

sample_indices = rng.choice(
    len(train["FireMask"]),
    size=min(SAMPLE_COUNT, len(train["FireMask"])),
    replace=False
)

print("NDWS TRAINING DATA STATISTICS")
print("=" * 65)
print("Samples analyzed:", len(sample_indices))


# Calculate channel statistics
records = []

for channel in CHANNELS:

    valid_values = []
    missing_count = 0
    negative_one_count = 0

    for index in sample_indices:

        array = np.asarray(
            train[channel][int(index)],
            dtype=np.float64
        )

        finite_mask = np.isfinite(array)

        missing_count += int(
            (~finite_mask).sum()
        )

        negative_one_count += int(
            (array == -1).sum()
        )

        values = array[finite_mask]

        if values.size > 0:
            valid_values.append(values)

    if not valid_values:
        raise ValueError(
            f"No finite values found for {channel}"
        )

    combined = np.concatenate(valid_values)

    mean = float(combined.mean())
    std = float(combined.std())

    records.append({
        "channel": channel,
        "mean": mean,
        "std": std,
        "minimum": float(combined.min()),
        "maximum": float(combined.max()),
        "nonfinite_count": missing_count,
        "negative_one_count": negative_one_count,
        "normalize": channel != "PrevFireMask"
    })


# Save preliminary statistics
stats = pd.DataFrame(records)

output_path = (
    OUTPUT_DIR / "preliminary_channel_statistics.csv"
)

stats.to_csv(output_path, index=False)

print("\nCHANNEL STATISTICS")
print(stats.to_string(index=False))


# Inspect target label validity
valid_target_pixels = 0
invalid_target_pixels = 0
positive_target_pixels = 0

for index in sample_indices:

    target = np.asarray(
        train["FireMask"][int(index)]
    )

    valid_mask = (
        np.isfinite(target)
        & np.isin(target, [0.0, 1.0])
    )

    valid_target_pixels += int(valid_mask.sum())

    invalid_target_pixels += int(
        (~valid_mask).sum()
    )

    positive_target_pixels += int(
        ((target == 1) & valid_mask).sum()
    )


positive_percentage = (
    100.0 * positive_target_pixels
    / valid_target_pixels
    if valid_target_pixels > 0
    else 0.0
)

print("\nTARGET MASK STATISTICS")
print("Valid pixels:", valid_target_pixels)
print("Invalid pixels:", invalid_target_pixels)
print("Positive fire pixels:", positive_target_pixels)

print(
    f"Positive fire percentage: "
    f"{positive_percentage:.4f}%"
)

print("\nStatistics saved to:", output_path)
print("Preliminary statistical analysis completed.")
