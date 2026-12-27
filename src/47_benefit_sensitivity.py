"""FIRECOMMANDER | Step 47. How much do the results depend on the crew benefits?

    python src/47_benefit_sensitivity.py

The marginal benefits 0.50 / 0.25 / 0.10 of the 1st, 2nd and 3rd crew in a zone
are assumed, not measured. This repeats the Step 41 comparison under other
values, and also scores the reference plan as if another set were the true one.
Uses the clean development set. eval.zarr is not opened.
"""
import importlib
import json

import numpy as np
import torch

final = importlib.import_module("37_final_eval")
alloc = importlib.import_module("41_allocation")
clean = importlib.import_module("40_train_clean")

NAME = f"v5b_n6000_seeds{'-'.join(map(str, final.SEEDS))}"
OUT = alloc.OUT / "sensitivity"
TOTALS = (3, 5, alloc.CREWS)
# Only the ratios between the three numbers change where crews go.
SCENARIOS = {
    "reference 0.50/0.25/0.10": (0.50, 0.25, 0.10),
    "no diminishing 1/1/1": (1.0, 1.0, 1.0),
    "weak diminishing 0.50/0.40/0.30": (0.50, 0.40, 0.30),
    "halving 0.50/0.25/0.125": (0.50, 0.25, 0.125),
    "strong diminishing 0.70/0.15/0.05": (0.70, 0.15, 0.05),
    "very strong 0.80/0.08/0.01": (0.80, 0.08, 0.01),
}


def allocate(risk, total, benefits):
    """Step 41 allocate() with the benefits as an argument (non-increasing)."""
    gains = (risk[:, :, None] * np.asarray(benefits)).reshape(len(risk), -1)
    top = np.argsort(-gains, axis=1, kind="stable")[:, :total]
    chosen = np.zeros_like(gains, dtype=bool)
    np.put_along_axis(chosen, top, True, axis=1)
    chosen &= gains > 0
    return chosen.reshape(len(risk), -1, len(benefits)).sum(2)


def value(fire, crews, benefits):
    """Benefit collected on each tile."""
    return (fire * np.concatenate([[0.0], np.cumsum(benefits)])[crews]).sum(1)


def main():
    with np.load(alloc.OUT / NAME / "dev_allocations.npz") as f:
        tiles, fire, predicted = f["tile"], f["fire"], f["risk"]
    x, _, _ = final.load("train", tiles)
    previous = (x[:, 0] == 1).float()
    nearby = torch.nn.functional.max_pool2d(previous[:, None], 5, stride=1, padding=2)[:, 0]
    risks = {
        "U-Net": predicted,
        "today+2px": alloc.zone_sum(nearby.numpy().astype(np.float64)),
        "today": alloc.zone_sum(previous.numpy().astype(np.float64)),
    }
    mask = fire.sum(1) > 0
    fire, risks = fire[mask], {k: v[mask] for k, v in risks.items()}
    samples = np.random.default_rng(0).integers(0, len(fire), (2000, len(fire)))
    reference = SCENARIOS["reference 0.50/0.25/0.10"]

    rows = []
    for total in TOTALS:
        fixed = allocate(risks["U-Net"], total, reference)
        for label, benefits in SCENARIOS.items():
            best = value(fire, allocate(fire, total, benefits), benefits)
            plans = {k: allocate(r, total, benefits) for k, r in risks.items()}
            got = {k: value(fire, c, benefits) for k, c in plans.items()}
            gain = got["U-Net"] - got["today+2px"]
            rows.append(dict(
                Crews=total, Scenario=label,
                **{k: float(v.sum() / best.sum()) for k, v in got.items()},
                GainOverMargin95=np.percentile(
                    gain[samples].sum(1) / best[samples].sum(1), [2.5, 97.5]).round(4).tolist(),
                # The reference plan, scored as if these benefits were the true ones.
                ReferencePlan=float(value(fire, fixed, benefits).sum() / best.sum()),
                CrewsSameAsReference=float(np.minimum(plans["U-Net"], fixed).sum() / fixed.sum())))

    # Random non-increasing triples, to cover what the named scenarios miss.
    triples = -np.sort(-np.random.default_rng(1).uniform(0.01, 1, (500, 3)), axis=1)
    random = {}
    for total in TOTALS:
        gains = []
        for benefits in triples:
            best = value(fire, allocate(fire, total, benefits), benefits).sum()
            unet, margin = (value(fire, allocate(risks[k], total, benefits), benefits).sum()
                            for k in ("U-Net", "today+2px"))
            gains.append((unet - margin) / best)
        random[total] = dict(Triples=len(triples), MinGain=float(min(gains)),
                             MedianGain=float(np.median(gains)), MaxGain=float(max(gains)))

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "comparison.json").write_text(
        json.dumps(dict(tiles=len(fire), scenarios=rows, random=random), indent=2), encoding="utf-8")
    for row in rows:
        print(f"crews={row['Crews']:2d} {row['Scenario']:34s} U-Net={row['U-Net']:.3f} "
              f"margin={row['today+2px']:.3f} today={row['today']:.3f} gain95={row['GainOverMargin95']} "
              f"refplan={row['ReferencePlan']:.3f} same={row['CrewsSameAsReference']:.3f}")
    print(json.dumps(random, indent=2))


if __name__ == "__main__":
    main()
