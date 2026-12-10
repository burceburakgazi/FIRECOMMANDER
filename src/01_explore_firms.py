
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# 1. Load the NASA FIRMS dataset
file_path = Path(
    "data/raw/firms/fire_archive_SV-C2_841341.csv"
)

df = pd.read_csv(file_path)

print("Total records:", len(df))
print("Columns:", df.columns.tolist())

# 2. Convert the acquisition date to datetime
df["acq_date"] = pd.to_datetime(df["acq_date"])

# 3. Filter vegetation fire detections
fires = df[df["type"] == 0].copy()

print("Records after filtering:", len(fires))

# 4. Check the geographic boundaries
print("\n--- Geographic Boundaries ---")
print("Minimum longitude:", fires["longitude"].min())
print("Maximum longitude:", fires["longitude"].max())
print("Minimum latitude:", fires["latitude"].min())
print("Maximum latitude:", fires["latitude"].max())

# 5. Create the output directory
output = Path("outputs/figures")
output.mkdir(parents=True, exist_ok=True)

# 6. Visualize the spatial distribution of fire detections
plt.figure(figsize=(10, 7))

plt.scatter(
    fires["longitude"],
    fires["latitude"],
    c=fires["frp"],
    cmap="hot",
    s=8,
    alpha=0.7
)

plt.colorbar(label="Fire Radiative Power (MW)")
plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.title("NASA FIRMS - Mugla 2021 Fire Detections")
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    output / "mugla_fire_detections.png",
    dpi=200
)

plt.show()

# 7. Calculate daily fire detection counts
daily = fires.groupby("acq_date").size()

# 8. Visualize daily fire activity
plt.figure(figsize=(11, 5))

daily.plot(kind="bar")

plt.title("Daily Fire Detections - Mugla 2021")
plt.ylabel("Detection Count")
plt.xlabel("Date")
plt.tight_layout()

plt.savefig(
    output / "daily_detections.png",
    dpi=200
)

plt.show()

print("\nAll figures have been saved successfully.")
