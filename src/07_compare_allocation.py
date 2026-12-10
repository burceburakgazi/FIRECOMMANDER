
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = (
    BASE_DIR
    / "data"
    / "processed"
    / "resource_allocation"
)

FIGURE_DIR = BASE_DIR / "outputs" / "figures"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


# Input files
GREEDY_PATH = (
    DATA_DIR / "marginal_greedy_allocation_2021-08-05.csv"
)

CPSAT_PATH = (
    DATA_DIR / "cpsat_allocation_2021-08-05.csv"
)


# Shared optimization settings
TOTAL_CREWS = 10
MAX_CREWS_PER_ZONE = 3
MARGINAL_BENEFITS = [0.50, 0.25, 0.10]


# Load allocation results
greedy = pd.read_csv(GREEDY_PATH)
cpsat = pd.read_csv(CPSAT_PATH)

required_columns = {
    "zone_id",
    "active_cells",
    "allocated_crews",
    "priority_weighted_utility"
}

for name, data in [("Greedy", greedy), ("CP-SAT", cpsat)]:

    if not required_columns.issubset(data.columns):
        raise ValueError(f"{name} results contain missing columns.")

    if data["zone_id"].duplicated().any():
        raise ValueError(f"{name} contains duplicate zone IDs.")

    if len(data) != 16:
        raise ValueError(f"{name} must contain 16 zones.")

    if (data["allocated_crews"] < 0).any():
        raise ValueError(f"{name} has negative crew allocations.")

    if (data["allocated_crews"] > MAX_CREWS_PER_ZONE).any():
        raise ValueError(f"{name} exceeds zone capacity.")

    if data["allocated_crews"].sum() > TOTAL_CREWS:
        raise ValueError(f"{name} exceeds the crew budget.")

    if (
        data.loc[
            data["active_cells"] == 0,
            "allocated_crews"
        ] != 0
    ).any():
        raise ValueError(f"{name} assigned crews to inactive zones.")


# Recalculate the objective independently
def calculate_utility(data):

    total = 0.0

    for _, row in data.iterrows():

        active_cells = int(row["active_cells"])
        crew_count = int(row["allocated_crews"])

        benefit = sum(MARGINAL_BENEFITS[:crew_count])

        total += active_cells * benefit

    return total


greedy_utility = calculate_utility(greedy)
cpsat_utility = calculate_utility(cpsat)

if not np.isclose(
    greedy_utility,
    greedy["priority_weighted_utility"].sum()
):
    raise ValueError("Greedy utility values are inconsistent.")

if not np.isclose(
    cpsat_utility,
    cpsat["priority_weighted_utility"].sum()
):
    raise ValueError("CP-SAT utility values are inconsistent.")


# Merge results by zone ID
comparison = pd.merge(
    greedy[
        ["zone_id", "active_cells", "allocated_crews"]
    ],
    cpsat[
        ["zone_id", "active_cells", "allocated_crews"]
    ],
    on="zone_id",
    suffixes=("_greedy", "_cpsat"),
    validate="one_to_one"
)

if len(comparison) != 16:
    raise ValueError("The algorithms do not cover the same zones.")

if not (
    comparison["active_cells_greedy"]
    == comparison["active_cells_cpsat"]
).all():
    raise ValueError("Input fire activity differs between algorithms.")


# Calculate allocation differences
comparison["crew_difference"] = (
    comparison["allocated_crews_cpsat"]
    - comparison["allocated_crews_greedy"]
)

comparison = comparison.rename(
    columns={
        "active_cells_greedy": "active_cells"
    }
)

comparison = comparison.drop(
    columns=["active_cells_cpsat"]
)

comparison = comparison.sort_values(
    by=["active_cells", "zone_id"],
    ascending=[False, True]
).reset_index(drop=True)


# Calculate evaluation metrics
greedy_total = int(greedy["allocated_crews"].sum())
cpsat_total = int(cpsat["allocated_crews"].sum())

utility_difference = cpsat_utility - greedy_utility

identical_allocation = (
    comparison["crew_difference"] == 0
).all()

identical_utility = np.isclose(
    greedy_utility,
    cpsat_utility
)


# Display comparison results
print("\nGREEDY VS CP-SAT COMPARISON")

print(
    comparison[
        [
            "zone_id",
            "active_cells",
            "allocated_crews_greedy",
            "allocated_crews_cpsat",
            "crew_difference"
        ]
    ].to_string(index=False)
)

print("\nEVALUATION SUMMARY")

print(f"Greedy allocated crews: {greedy_total}")
print(f"CP-SAT allocated crews: {cpsat_total}")

print(f"Greedy utility: {greedy_utility:.2f}")
print(f"CP-SAT utility: {cpsat_utility:.2f}")

print(f"Utility difference: {utility_difference:.2f}")
print(f"Identical allocation: {identical_allocation}")
print(f"Identical utility: {identical_utility}")

print("Resource constraints: PASSED")


# Save comparison table
csv_path = DATA_DIR / "allocation_comparison_2021-08-05.csv"

comparison.to_csv(csv_path, index=False)


# Create comparison visualization
active_zones = comparison[
    comparison["active_cells"] > 0
].copy()

x = np.arange(len(active_zones))
bar_width = 0.35

fig, ax = plt.subplots(figsize=(10, 5))

ax.bar(
    x - bar_width / 2,
    active_zones["allocated_crews_greedy"],
    width=bar_width,
    label="Marginal-Gain Greedy",
    color="firebrick"
)

ax.bar(
    x + bar_width / 2,
    active_zones["allocated_crews_cpsat"],
    width=bar_width,
    label="CP-SAT",
    color="steelblue"
)

ax.set_xticks(x)
ax.set_xticklabels(
    [f"Zone {z}" for z in active_zones["zone_id"]]
)

ax.set_xlabel("Fire Activity Zone")
ax.set_ylabel("Allocated Crews")

ax.set_title("Greedy vs CP-SAT Resource Allocation")
ax.set_yticks(range(MAX_CREWS_PER_ZONE + 1))

ax.legend()
ax.grid(axis="y", alpha=0.25)

fig.tight_layout()

figure_path = FIGURE_DIR / "allocation_comparison_2021-08-05.png"

fig.savefig(
    figure_path,
    dpi=200,
    bbox_inches="tight"
)


# Save evaluation summary
summary_path = DATA_DIR / "allocation_evaluation_summary.txt"

summary_lines = [
    "FIRECOMMANDER - Resource Allocation Evaluation",
    "Historical observation date: 2021-08-05",
    "",
    "Optimization settings:",
    f"Total crews: {TOTAL_CREWS}",
    f"Maximum crews per zone: {MAX_CREWS_PER_ZONE}",
    f"Marginal benefits: {MARGINAL_BENEFITS}",
    "",
    "Evaluation results:",
    f"Greedy allocated crews: {greedy_total}",
    f"CP-SAT allocated crews: {cpsat_total}",
    f"Greedy utility: {greedy_utility:.2f}",
    f"CP-SAT utility: {cpsat_utility:.2f}",
    f"Utility difference: {utility_difference:.2f}",
    f"Identical allocation: {identical_allocation}",
    f"Identical utility: {identical_utility}",
    "Resource constraints: PASSED",
    "",
    "Limitations:",
    "Fire activity is based on satellite detections.",
    "Marginal benefits are hypothetical.",
    "The objective does not represent measured suppression success.",
    "Solver optimality status must be verified separately."
]

summary_path.write_text(
    "\n".join(summary_lines),
    encoding="utf-8"
)

print("\nComparison CSV saved to:", csv_path)
print("Comparison figure saved to:", figure_path)
print("Evaluation summary saved to:", summary_path)

plt.show()