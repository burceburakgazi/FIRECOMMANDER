
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import zarr

from torch.utils.data import Dataset, DataLoader


# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent

NDWS_DIR = BASE_DIR / "data" / "raw" / "ndws"

STATS_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "ndws"
    / "preliminary_channel_statistics.csv"
)


# Model input channels
INPUT_CHANNELS = [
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

CLIP_VALUE = 5.0


class NDWSDataset(Dataset):

    def __init__(self, dataset_path, stats_path):

        self.dataset = zarr.open_group(
            str(dataset_path),
            mode="r"
        )

        self.sample_count = self.dataset["FireMask"].shape[0]

        # Load training-derived channel statistics
        stats = pd.read_csv(stats_path)
        stats = stats.set_index("channel")

        self.channel_stats = {}

        for channel in INPUT_CHANNELS:

            if channel not in self.dataset:
                raise ValueError(
                    f"Missing dataset channel: {channel}"
                )

            expected_shape = (
                self.sample_count,
                64,
                64
            )

            if self.dataset[channel].shape != expected_shape:
                raise ValueError(
                    f"Unexpected shape for {channel}"
                )

            if channel == "PrevFireMask":
                continue

            if channel not in stats.index:
                raise ValueError(
                    f"Missing statistics for {channel}"
                )

            mean = float(stats.loc[channel, "mean"])
            std = float(stats.loc[channel, "std"])

            if not np.isfinite(mean):
                raise ValueError(
                    f"Invalid mean for {channel}"
                )

            if not np.isfinite(std) or std < 0:
                raise ValueError(
                    f"Invalid standard deviation for {channel}"
                )

            self.channel_stats[channel] = (
                mean,
                max(std, 1e-6)
            )

    def __len__(self):
        return self.sample_count

    def __getitem__(self, index):

        features = []

        for channel in INPUT_CHANNELS:

            array = np.asarray(
                self.dataset[channel][index],
                dtype=np.float32
            )

            if channel == "PrevFireMask":

                # Preserve -1 as an unknown observation
                array = np.where(
                    np.isfinite(array),
                    array,
                    -1.0
                )

                if not np.isin(
                    array, [-1.0, 0.0, 1.0]
                ).all():
                    raise ValueError(
                        "Unexpected previous fire mask labels."
                    )

            else:

                mean, std = self.channel_stats[channel]

                # Replace non-finite values with training mean
                array = np.where(
                    np.isfinite(array),
                    array,
                    mean
                )

                # Apply training-derived standardization
                array = (array - mean) / std

                # Limit extreme standardized values
                array = np.clip(
                    array,
                    -CLIP_VALUE,
                    CLIP_VALUE
                )

            features.append(array)

        # Stack into 12 input channels
        x = np.stack(
            features,
            axis=0
        ).astype(np.float32)


        # Load target fire mask
        target = np.asarray(
            self.dataset["FireMask"][index],
            dtype=np.float32
        )

        # Keep track of valid target labels
        valid = (
            np.isfinite(target)
            & np.isin(target, [0.0, 1.0])
        )

        # Invalid targets are masked during training
        y = (target == 1.0).astype(np.float32)

        y = y[np.newaxis, :, :]

        valid_mask = valid.astype(np.float32)
        valid_mask = valid_mask[np.newaxis, :, :]

        return (
            torch.from_numpy(x.copy()),
            torch.from_numpy(y.copy()),
            torch.from_numpy(valid_mask.copy())
        )


def main():

    train_dataset = NDWSDataset(
        NDWS_DIR / "train.zarr",
        STATS_PATH
    )

    eval_dataset = NDWSDataset(
        NDWS_DIR / "eval.zarr",
        STATS_PATH
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=4,
        shuffle=True,
        num_workers=0
    )

    eval_loader = DataLoader(
        eval_dataset,
        batch_size=4,
        shuffle=False,
        num_workers=0
    )


    # Test one normalized training batch
    x, y, valid_mask = next(iter(train_loader))

    print("NORMALIZED NDWS DATALOADER TEST")
    print("=" * 50)

    print("Training samples:", len(train_dataset))
    print("Evaluation samples:", len(eval_dataset))

    print("\nTRAINING BATCH")

    print("Input shape:", tuple(x.shape))
    print("Target shape:", tuple(y.shape))
    print("Valid mask shape:", tuple(valid_mask.shape))

    print("Input minimum:", float(x.min()))
    print("Input maximum:", float(x.max()))

    print("Input contains NaN:", bool(torch.isnan(x).any()))
    print("Input contains Inf:", bool(torch.isinf(x).any()))

    print(
        "Previous fire mask values:",
        torch.unique(x[:, 0]).tolist()
    )

    print(
        "Valid target pixels:",
        int(valid_mask.sum().item())
    )

    print(
        "Positive fire pixels:",
        int((y * valid_mask).sum().item())
    )


    # Verify normalization bounds
    environmental_features = x[:, 1:, :, :]

    assert torch.isfinite(x).all()
    assert torch.isfinite(y).all()

    assert environmental_features.min() >= -CLIP_VALUE
    assert environmental_features.max() <= CLIP_VALUE

    assert set(torch.unique(x[:, 0]).tolist()).issubset(
        {-1.0, 0.0, 1.0}
    )

    assert x.shape == (4, 12, 64, 64)
    assert y.shape == (4, 1, 64, 64)
    assert valid_mask.shape == (4, 1, 64, 64)


    # Check evaluation preprocessing
    eval_x, eval_y, eval_valid = next(iter(eval_loader))

    assert torch.isfinite(eval_x).all()

    print("\nEVALUATION BATCH")

    print("Input shape:", tuple(eval_x.shape))
    print("Target shape:", tuple(eval_y.shape))
    print("Valid mask shape:", tuple(eval_valid.shape))

    print("\nNormalization test: PASSED")


if __name__ == "__main__":
    main()
