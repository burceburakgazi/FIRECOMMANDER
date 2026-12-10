
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from ortools.sat.python import cp_model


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


# Optimization settings
TOTAL_CREWS = 10
MAX_CREWS_PER_ZONE = 3

# Hypothetical marginal benefits scaled by 100
MARGINAL_BENEFITS = [50, 25, 10]


# Load zone priority data
zones = pd.read_csv(INPUT_PATH)

required_columns = {"zone_id", "active_cells"}

if not required_columns.issubset(zones.columns):
    raise ValueError("Required columns are missing.")

if zones["zone_id"].duplicated().any():
    raise ValueError("Duplicate zone identifiers found.")

if (zones["active_cells"] < 0).any():
    raise ValueError("Active cell counts cannot be negative.")

if len(MARGINAL_BENEFITS) != MAX_CREWS_PER_ZONE:
    raise ValueError("Marginal benefit settings do not match capacity.")

zones = zones.sort_values("zone_id").reset_index(drop=True)


# Create the CP-SAT optimization model
model = cp_model.CpModel()

crew_variables = {}
objective_terms = []


for _, zone in zones.iterrows():

    zone_id = int(zone["zone_id"])
    active_cells = int(zone["active_cells"])

    crew_variables[zone_id] = []

    for crew_index in range(MAX_CREWS_PER_ZONE):

        variable = model.new_bool_var(
            f"zone_{zone_id}_crew_{crew_index + 1}"
        )

        crew_variables[zone_id].append(variable)

        # A later crew requires all previous crews
        if crew_index > 0:
            model.add(
                variable <= crew_variables[zone_id][crew_index - 1]
            )

        # Zones without fire detections receive no crews
        if active_cells == 0:
            model.add(variable == 0)

        # Add the marginal benefit to the objective
        objective_terms.append(
            active_cells
            * MARGINAL_BENEFITS[crew_index]
            * variable
        )


# Total resource capacity constraint
model.add(
    sum(
        variable
        for variables in crew_variables.values()
        for variable in variables
    ) <= TOTAL_CREWS
)


# Maximize total priority-weighted utility
model.maximize(sum(objective_terms))


# Solve the optimization problem
solver = cp_model.CpSolver()
solver.parameters.max_time_in_seconds = 30.0

status = solver.solve(model)

if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
    raise RuntimeError(
        f"No feasible solution found. Status: {solver.status_name(status)}"
    )


# Extract allocation results
allocation_records = []

for _, zone in zones.iterrows():

    zone_id = int(zone["zone_id"])
    active_cells = int(zone["active_cells"])

    allocated_crews = sum(
        solver.value(variable)
        for variable in crew_variables[zone_id]
    )

    utility = (
        active_cells
        * sum(MARGINAL_BENEFITS[:allocated_crews])
        / 100.0
    )

    allocation_records.append({
        "zone_id": zone_id,
        "active_cells": active_cells,
        "allocated_crews": allocated_crews,
        "priority_weighted_utility": utility
    })


results = pd.DataFrame(allocation_records)


# Validate resource constraints
allocated_total = int(results["allocated_crews"].sum())

assert allocated_total <= TOTAL_CREWS
assert (results["allocated_crews"] <= MAX_CREWS_PER_ZONE).all()

assert (
    results.loc[
        results["active_cells"] == 0,
        "allocated_crews"
    ] == 0
).all()


# Save optimization results
output_path = (
    RESULT_DIR
    / "cpsat_allocation_2021-08-05.csv"
)

results.to_csv(output_path, index=False)


# Display results
print("\nCP-SAT Optimization Results")
print("Solver status:", solver.status_name(status))

print(
    results.sort_values(
        "active_cells",
        ascending=False
    ).to_string(index=False)
)

print("\nTotal available crews:", TOTAL_CREWS)
print("Allocated crews:", allocated_total)
print("Remaining crews:", TOTAL_CREWS - allocated_total)

print(
    f"Total priority-weighted utility: "
    f"{solver.objective_value / 100.0:.2f}"
)

print(f"Solver runtime: {solver.wall_time:.4f} seconds")


# Visualize allocation
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].bar(
    results["zone_id"].astype(str),
    results["active_cells"],
    color="darkorange"
)

axes[0].set_title("Fire Activity by Zone")
axes[0].set_xlabel("Zone ID")
axes[0].set_ylabel("Active Detection Cells")


axes[1].bar(
    results["zone_id"].astype(str),
    results["allocated_crews"],
    color="steelblue"
)

axes[1].set_title("CP-SAT Optimal Crew Allocation")
axes[1].set_xlabel("Zone ID")
axes[1].set_ylabel("Allocated Crews")
axes[1].set_yticks(range(MAX_CREWS_PER_ZONE + 1))

for axis in axes:
    axis.grid(axis="y", alpha=0.25)

plt.tight_layout()

figure_path = (
    FIGURE_DIR
    / "cpsat_allocation_2021-08-05.png"
)

plt.savefig(figure_path, dpi=200, bbox_inches="tight")
plt.show()

print("\nCSV saved to:", output_path)
print("Figure saved to:", figure_path)
