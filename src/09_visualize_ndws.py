
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import zarr


# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent
TRAIN_PATH = BASE_DIR / "data" / "raw" / "ndws" / "train.zarr"
OUTPUT_DIR = BASE_DIR / "outputs" / "figures"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Open the training dataset
train = zarr.open_group(str(TRAIN_PATH), mode="r")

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


# Find an example with fire detections on both days
sample_index = 0

for index in range(min(100, train["FireMask"].shape[0])):

    previous = np.asarray(train["PrevFireMask"][index])
    target = np.asarray(train["FireMask"][index])

    if np.any(previous == 1) and np.any(target == 1):
        sample_index = index
        break


print("Selected sample index:", sample_index)


# Load selected layers
layers = {
    "Previous Fire Mask": np.asarray(
        train["PrevFireMask"][sample_index]
    ),
    "Next-Day Fire Mask": np.asarray(
        train["FireMask"][sample_index]
    ),
    "NDVI": np.asarray(
        train["NDVI"][sample_index]
    ),
    "Elevation": np.asarray(
        train["elevation"][sample_index]
    ),
    "Wind Speed": np.asarray(
        train["vs"][sample_index]
    ),
    "Precipitation": np.asarray(
        train["pr"][sample_index]
    ),
}


# Inspect all input channels for the selected sample
print("\nINPUT CHANNEL STATISTICS")
print("-" * 75)

for channel in INPUT_CHANNELS:

    data = np.asarray(train[channel][sample_index])
    finite_values = data[np.isfinite(data)]

    if finite_values.size > 0:
        minimum = float(finite_values.min())
        maximum = float(finite_values.max())
    else:
        minimum = float("nan")
        maximum = float("nan")

    print(
        f"{channel:15s} "
        f"Min: {minimum:12.4f} "
        f"Max: {maximum:12.4f} "
        f"NaN: {int(np.isnan(data).sum()):5d} "
        f"Inf: {int(np.isinf(data).sum()):5d} "
        f"Minus-one: {int((data == -1).sum()):5d}"
    )


# Report fire activity in both masks
previous = layers["Previous Fire Mask"]
target = layers["Next-Day Fire Mask"]

print("\nPrevious fire cells:", int((previous == 1).sum()))
print("Next-day fire cells:", int((target == 1).sum()))


# Create the visualization
fig, axes = plt.subplots(2, 3, figsize=(14, 9))

settings = [
    ("Previous Fire Mask", "Reds", 0, 1),
    ("Next-Day Fire Mask", "Reds", 0, 1),
    ("NDVI", "YlGn", None, None),
    ("Elevation", "terrain", None, None),
    ("Wind Speed", "viridis", None, None),
    ("Precipitation", "Blues", None, None),
]

for ax, (name, cmap, vmin, vmax) in zip(
    axes.flat, settings
):

    data = np.ma.masked_invalid(layers[name])

    image = ax.imshow(
        data,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        interpolation="nearest"
    )

    ax.set_title(name)
    ax.set_xlabel("Grid Column")
    ax.set_ylabel("Grid Row")

    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)


fig.suptitle(
    f"NDWS Training Sample {sample_index}",
    fontsize=16
)

plt.tight_layout()

figure_path = (
    OUTPUT_DIR
    / f"ndws_sample_{sample_index}.png"
)

plt.savefig(
    figure_path,
    dpi=200,
    bbox_inches="tight"
)

print("\nFigure saved to:", figure_path)

plt.show()
