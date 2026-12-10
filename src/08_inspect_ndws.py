
from pathlib import Path

import numpy as np
import zarr


# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent
NDWS_DIR = BASE_DIR / "data" / "raw" / "ndws"

TRAIN_PATH = NDWS_DIR / "train.zarr"
EVAL_PATH = NDWS_DIR / "eval.zarr"


# Check dataset locations
for path in [TRAIN_PATH, EVAL_PATH]:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")


# Open the training dataset
train = zarr.open_group(str(TRAIN_PATH), mode="r")
evaluation = zarr.open_group(str(EVAL_PATH), mode="r")

print("NDWS DATASET INSPECTION")
print("=" * 50)

print("\nTraining dataset arrays:")
for name in sorted(train.array_keys()):
    dataset = train[name]
    print(
        f"{name:20s} "
        f"Shape: {str(dataset.shape):22s} "
        f"Dtype: {dataset.dtype}"
    )

print("\nEvaluation dataset arrays:")
for name in sorted(evaluation.array_keys()):
    dataset = evaluation[name]
    print(
        f"{name:20s} "
        f"Shape: {str(dataset.shape):22s} "
        f"Dtype: {dataset.dtype}"
    )


# Inspect fire mask arrays
for name in ["PrevFireMask", "FireMask"]:

    if name not in train:
        print(f"\n{name} was not found.")
        continue

    dataset = train[name]

    print(f"\n{name}")
    print("Full shape:", dataset.shape)
    print("Data type:", dataset.dtype)

    if dataset.shape[0] == 0:
        print("Dataset is empty.")
        continue

    # Read only the first sample
    sample = np.asarray(dataset[0])

    print("First sample shape:", sample.shape)
    print("Minimum:", np.nanmin(sample))
    print("Maximum:", np.nanmax(sample))
    print("Missing values:", int(np.isnan(sample).sum()))
    print("Unique values:", np.unique(sample))


print("\nInspection completed.")
