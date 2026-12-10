
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "zone_priority"
    / "zone_priority_2021-08-05.csv"
)

RESULT_DIR = BASE_DIR / "data" / "processed" / "resource_allocation"
FIGURE_DIR = BASE_DIR / "outputs" / "figures"

RESULT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


# Resource allocation settings
TOTAL_CREWS = 10
MAX_CREWS_PER_ZONE = 3

# Hypothetical marginal benefit of each additional crew
MARGINAL_BENEFITS = [0.50, 0.25, 0.10]


# Load zone priority data
zones = pd.read_csv(INPUT_PATH)

required_columns = {"zone_id", "active_cells"}

if not required_columns.issubset(zones.columns):
    raise ValueError("Required columns are missing.")

if zones["zone_id"].duplicated().any():
    raise ValueError("Duplicate zone identifiers found.")

if (zones["active_cells"] < 0).any():
    raise ValueError("Active cell counts cannot be negative.")

if MAX_CREWS_PER_ZONE != len(MARGINAL_BENEFITS):
    raise ValueError("Marginal benefit settings do not match capacity.")

zones = zones.sort_values("zone_id").reset_index(drop=True)

zones["allocated_crews"] = 0

remaining_crews = TOTAL_CREWS
allocation_log = []


# Marginal-gain greedy resource allocation
for crew_number in range(1, TOTAL_CREWS + 1):

    best_index = None
    best_gain = -1.0

    for index, zone in zones.iterrows():

        active_cells = int(zone["active_cells"])
        assigned_crews = int(zone["allocated_crews"])

        if active_cells == 0:
            continue

        if assigned_crews >= MAX_CREWS_PER_ZONE:
            continue

        marginal_gain = (
            active_cells * MARGINAL_BENEFITS[assigned_crews]
        )

        if marginal_gain > best_gain:
            best_gain = marginal_gain
            best_index = index

    if best_index is None:
        break

    zones.at[best_index, "allocated_crews"] += 1
    remaining_crews -= 1

    selected_zone = int(zones.at[best_index, "zone_id"])

    allocation_log.append({
        "crew_number": crew_number,
        "zone_id": selected_zone,
        "marginal_gain": best_gain
    })

    print(
        f"Crew {crew_number} -> Zone {selected_zone} "
        f"(Marginal gain: {best_gain:.2f})"
    )


# Calculate total priority-weighted utility
def calculate_zone_utility(row):

    crew_count = int(row["allocated_crews"])

    cumulative_benefit = sum(
        MARGINAL_BENEFITS[:crew_count]
    )

    return row["active_cells"] * cumulative_benefit


zones["priority_weighted_utility"] = zones.apply(
    calculate_zone_utility,
    axis=1
)


# Validate allocation constraints
allocated_total = int(zones["allocated_crews"].sum())

assert allocated_total <= TOTAL_CREWS

assert (
    zones["allocated_crews"] <= MAX_CREWS_PER_ZONE
).all()

assert (
    zones.loc[
        zones["active_cells"] == 0,
        "allocated_crews"
    ] == 0
).all()

assert allocated_total + remaining_crews == TOTAL_CREWS


# Save allocation results
output_path = (
    RESULT_DIR
    / "marginal_greedy_allocation_2021-08-05.csv"
)

zones.to_csv(output_path, index=False)

log_path = (
    RESULT_DIR
    / "marginal_greedy_steps_2021-08-05.csv"
)

pd.DataFrame(allocation_log).to_csv(log_path, index=False)


# Display results
print("\nMarginal-Gain Greedy Allocation Results")

print(
    zones[
        [
            "zone_id",
            "active_cells",
            "allocated_crews",
            "priority_weighted_utility"
        ]
    ].sort_values(
        "active_cells",
        ascending=False
    ).to_string(index=False)
)

print("\nTotal available crews:", TOTAL_CREWS)
print("Allocated crews:", allocated_total)
print("Remaining crews:", remaining_crews)

total_utility = zones["priority_weighted_utility"].sum()

print(f"Total priority-weighted utility: {total_utility:.2f}")


# Visualize results
plot_data = zones.sort_values("zone_id")

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].bar(
    plot_data["zone_id"].astype(str),
    plot_data["active_cells"],
    color="darkorange"
)

axes[0].set_title("Fire Activity by Zone")
axes[0].set_xlabel("Zone ID")
axes[0].set_ylabel("Active Detection Cells")


axes[1].bar(
    plot_data["zone_id"].astype(str),
    plot_data["allocated_crews"],
    color="firebrick"
)

axes[1].set_title("Marginal-Gain Greedy Crew Allocation")
axes[1].set_xlabel("Zone ID")
axes[1].set_ylabel("Allocated Crews")
axes[1].set_yticks(range(MAX_CREWS_PER_ZONE + 1))

for axis in axes:
    axis.grid(axis="y", alpha=0.25)

plt.tight_layout()

figure_path = (
    FIGURE_DIR
    / "marginal_greedy_allocation_2021-08-05.png"
)

plt.savefig(figure_path, dpi=200, bbox_inches="tight")

print("\nCSV saved to:", output_path)
print("Allocation log saved to:", log_path)
print("Figure saved to:", figure_path)

plt.show()
