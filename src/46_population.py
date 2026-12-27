"""FIRECOMMANDER | Step 46. Population-aware crew allocation.

    python src/46_population.py

A burning pixel is worth 1 + strength * log10(1 + people per km2), so crews
lean towards fire that threatens people. strength = 0 is the area-only rule of
Step 41. The weighting is a policy choice, not a measured damage model.
Uses the clean development set. eval.zarr is not opened.
"""
import importlib
import json

import numpy as np
import torch
import zarr

final = importlib.import_module("37_final_eval")
alloc = importlib.import_module("41_allocation")
clean = importlib.import_module("40_train_clean")

NAME, SEEDS = "v5b_n6000", final.SEEDS
OUT = alloc.OUT / "population"
STRENGTHS = (0.0, 0.5, 1.0, 2.0)


def value_map(population, strength):
    """Value of saving each pixel. Missing or negative population counts as zero."""
    people = np.where(np.isfinite(population), population, 0).clip(min=0)
    return 1 + strength * np.log10(1 + people)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with np.load(clean.SPLIT, allow_pickle=False) as f:
        tiles = f["dev"]
    with np.load(alloc.OUT / f"{NAME}_seeds{'-'.join(map(str, SEEDS))}" / "calibration.npz") as f:
        calibration = f["x"], f["y"]
    x, truth, valid = final.load("train", tiles)
    probability = np.interp(alloc.predict(alloc.load_models(NAME, SEEDS, device), x, device), *calibration)
    group = zarr.open_group(str(final.NDWS / "train.zarr"), mode="r")
    population = group["population"].get_orthogonal_selection((tiles, slice(None), slice(None)))
    people = np.where(np.isfinite(population), population, 0).clip(min=0)

    fire = (truth & valid).astype(np.float64)
    area, exposed = alloc.zone_sum(fire), alloc.zone_sum(fire * people)
    rows = []
    samples = np.random.default_rng(0).integers(0, len(tiles), (2000, len(tiles)))
    for total in (3, 5, alloc.CREWS):
        plain = alloc.allocate(alloc.zone_sum(probability), total)
        best_area = (area * alloc.CUMULATIVE[alloc.allocate(area, total)]).sum()
        for strength in STRENGTHS:
            value = value_map(population, strength)
            crews = alloc.allocate(alloc.zone_sum(probability * value), total)
            weighted = alloc.zone_sum(fire * value)
            best = (weighted * alloc.CUMULATIVE[alloc.allocate(weighted, total)]).sum()
            rows.append(dict(
                Crews=total, Strength=strength,
                WeightedOfOracle=float((weighted * alloc.CUMULATIVE[crews]).sum() / best),
                AreaOnlyRuleWeighted=float((weighted * alloc.CUMULATIVE[plain]).sum() / best),
                AreaOfOracle=float((area * alloc.CUMULATIVE[crews]).sum() / best_area),
                PeopleCovered=float(exposed[crews > 0].sum() / exposed.sum()),
                TilesChanged=float((crews != plain).any(1).mean()),
                PeopleGain95=np.percentile(
                    ((exposed * (crews > 0)).sum(1) - (exposed * (plain > 0)).sum(1))[samples].sum(1)
                    / exposed.sum(1)[samples].sum(1), [2.5, 97.5]).round(4).tolist()))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "comparison.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    for row in rows:
        print(" ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))
    print("fire pixels with any population:", round(float((people[fire > 0] >= 1).mean()), 3))


if __name__ == "__main__":
    main()
