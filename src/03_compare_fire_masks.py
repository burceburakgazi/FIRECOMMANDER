
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


MASK_DIR = Path("data/processed/fire_masks")
OUTPUT_DIR = Path("outputs/figures")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

dates = [
    "2021-08-04",
    "2021-08-05",
    "2021-08-06"
]

fig, axes = plt.subplots(
    1, 3,
    figsize=(15, 5),
    sharex=True,
    sharey=True
)

for ax, date in zip(axes, dates):
    mask_path = MASK_DIR / f"fire_mask_{date}.npy"

    mask = np.load(mask_path)

    ax.imshow(
        mask,
        cmap="Reds",
        vmin=0,
        vmax=1,
        interpolation="nearest"
    )

    ax.set_title(
        f"{date}\nActive Cells: {int(mask.sum())}"
    )

    ax.set_xlabel("Grid Column")
    ax.set_ylabel("Grid Row")

plt.suptitle(
    "NASA FIRMS - Daily Fire Detection Comparison",
    fontsize=14
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "daily_fire_comparison.png",
    dpi=200
)

plt.show()

print("Daily comparison figure saved successfully")
