
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pyproj import Transformer


# Configuration
DATA_PATH = Path(
    "data/raw/firms/fire_archive_SV-C2_841341.csv"
)

MASK_DIR = Path("data/processed/fire_masks")
FIGURE_DIR = Path("outputs/figures/fire_masks")

GRID_SIZE = 64
CELL_SIZE_METERS = 1000

CENTER_LONGITUDE = 28.35
CENTER_LATITUDE = 37.30

START_DATE = "2021-07-28"
END_DATE = "2021-08-10"


# Create output directories
MASK_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


# Load and validate the dataset
df = pd.read_csv(DATA_PATH)

required_columns = {
    "latitude",
    "longitude",
    "acq_date",
    "type"
}

missing_columns = required_columns - set(df.columns)

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

df["acq_date"] = pd.to_datetime(df["acq_date"])

df = df[
    (df["type"] == 0)
    & (df["acq_date"] >= START_DATE)
    & (df["acq_date"] <= END_DATE)
].copy()


# Convert geographic coordinates to UTM coordinates
transformer = Transformer.from_crs(
    "EPSG:4326",
    "EPSG:32635",
    always_xy=True
)

center_x, center_y = transformer.transform(
    CENTER_LONGITUDE,
    CENTER_LATITUDE
)

half_extent = GRID_SIZE * CELL_SIZE_METERS / 2

min_x = center_x - half_extent
max_x = center_x + half_extent

min_y = center_y - half_extent
max_y = center_y + half_extent

x_coords, y_coords = transformer.transform(
    df["longitude"].to_numpy(),
    df["latitude"].to_numpy()
)

df["x_utm"] = x_coords
df["y_utm"] = y_coords


# Keep detections within the selected grid
df = df[
    (df["x_utm"] >= min_x)
    & (df["x_utm"] < max_x)
    & (df["y_utm"] >= min_y)
    & (df["y_utm"] < max_y)
].copy()

print("Detections inside the grid:", len(df))


# Generate one mask for each calendar day
dates = pd.date_range(
    start=START_DATE,
    end=END_DATE,
    freq="D"
)

summary = []

for date in dates:
    daily = df[df["acq_date"] == date]

    mask = np.zeros(
        (GRID_SIZE, GRID_SIZE),
        dtype=np.uint8
    )

    if not daily.empty:
        col_indices = np.floor(
            (daily["x_utm"].to_numpy() - min_x)
            / CELL_SIZE_METERS
        ).astype(int)

        row_indices = np.floor(
            (max_y - daily["y_utm"].to_numpy())
            / CELL_SIZE_METERS
        ).astype(int)

        col_indices = np.clip(
            col_indices, 0, GRID_SIZE - 1
        )

        row_indices = np.clip(
            row_indices, 0, GRID_SIZE - 1
        )

        mask[row_indices, col_indices] = 1

    date_string = date.strftime("%Y-%m-%d")

    # Save the numerical mask
    np.save(
        MASK_DIR / f"fire_mask_{date_string}.npy",
        mask
    )

    # Save a visual representation
    plt.figure(figsize=(7, 7))

    plt.imshow(
        mask,
        cmap="Reds",
        vmin=0,
        vmax=1,
        interpolation="nearest"
    )

    plt.title(
        f"NASA FIRMS Detection Mask - {date_string}"
    )

    plt.xlabel("Grid Column")
    plt.ylabel("Grid Row")

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / f"fire_mask_{date_string}.png",
        dpi=180
    )

    plt.close()

    active_cells = int(mask.sum())

    summary.append({
        "date": date_string,
        "detections": len(daily),
        "active_cells": active_cells
    })

    print(
        f"{date_string} | "
        f"Detections: {len(daily)} | "
        f"Active cells: {active_cells}"
    )


# Save the daily summary
summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    MASK_DIR / "daily_mask_summary.csv",
    index=False
)

print("\nMask generation completed.")
print("Total masks:", len(dates))
print("Mask shape:", (GRID_SIZE, GRID_SIZE))
print("Mask directory:", MASK_DIR)
print("Figure directory:", FIGURE_DIR)
