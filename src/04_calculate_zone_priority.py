
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent

MASK_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "fire_masks"
    / "fire_mask_2021-08-05.npy"
)

OUTPUT_DIR = BASE_DIR / "outputs" / "figures"
RESULT_DIR = BASE_DIR / "data" / "processed" / "zone_priority"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)


# Load the daily fire detection mask
fire_mask = np.load(MASK_PATH)

print("Mask shape:", fire_mask.shape)

if fire_mask.shape != (64, 64):
    raise ValueError("Expected a 64x64 fire mask.")

if not np.isin(fire_mask, [0, 1]).all():
    raise ValueError("The fire mask must contain only 0 and 1.")

print("Total active cells:", int(fire_mask.sum()))


# Divide the mask into a 4x4 zone grid
ZONE_COUNT = 4
ZONE_SIZE = 64 // ZONE_COUNT

zone_records = []
zone_map = np.zeros((ZONE_COUNT, ZONE_COUNT), dtype=int)

for row in range(ZONE_COUNT):
    for col in range(ZONE_COUNT):

        row_start = row * ZONE_SIZE
        row_end = row_start + ZONE_SIZE

        col_start = col * ZONE_SIZE
        col_end = col_start + ZONE_SIZE

        zone = fire_mask[
            row_start:row_end,
            col_start:col_end
        ]

        active_cells = int(zone.sum())
        zone_id = row * ZONE_COUNT + col + 1

        zone_map[row, col] = active_cells

        zone_records.append({
            "zone_id": zone_id,
            "row": row,
            "column": col,
            "active_cells": active_cells,
            "activity_score": active_cells / zone.size
        })


# Create and save the zone priority table
zone_df = pd.DataFrame(zone_records)

zone_df = zone_df.sort_values(
    by="active_cells",
    ascending=False
).reset_index(drop=True)

csv_path = RESULT_DIR / "zone_priority_2021-08-05.csv"
zone_df.to_csv(csv_path, index=False)

print("\nZone Priority Ranking:")
print(zone_df.to_string(index=False))

assert zone_df["active_cells"].sum() == fire_mask.sum()


# Visualize the original mask and zone activity
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].imshow(
    fire_mask,
    cmap="Reds",
    interpolation="nearest",
    vmin=0,
    vmax=1
)

axes[0].set_title("Daily Fire Detection Mask")
axes[0].set_xlabel("Grid Column")
axes[0].set_ylabel("Grid Row")

for boundary in range(0, 65, ZONE_SIZE):
    axes[0].axhline(
        boundary - 0.5,
        color="black",
        linewidth=0.5
    )
    axes[0].axvline(
        boundary - 0.5,
        color="black",
        linewidth=0.5
    )


heatmap = axes[1].imshow(
    zone_map,
    cmap="YlOrRd",
    interpolation="nearest",
    vmin=0
)

axes[1].set_title("Fire Activity by Zone")
axes[1].set_xlabel("Zone Column")
axes[1].set_ylabel("Zone Row")

axes[1].set_xticks(range(ZONE_COUNT))
axes[1].set_yticks(range(ZONE_COUNT))

for row in range(ZONE_COUNT):
    for col in range(ZONE_COUNT):
        axes[1].text(
            col,
            row,
            str(zone_map[row, col]),
            ha="center",
            va="center",
            color="black",
            fontsize=11,
            fontweight="bold"
        )

fig.colorbar(
    heatmap,
    ax=axes[1],
    label="Active Detection Cells"
)

plt.tight_layout()

figure_path = OUTPUT_DIR / "zone_priority_2021-08-05.png"
plt.savefig(figure_path, dpi=200, bbox_inches="tight")

print("\nCSV saved to:", csv_path)
print("Figure saved to:", figure_path)

plt.show()
