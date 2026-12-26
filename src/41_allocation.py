"""FIRECOMMANDER | Step 41. Prediction -> zone risk -> crew allocation on NDWS tiles.

    python src/41_allocation.py                  # average of the 5 reference seeds
    python src/41_allocation.py --seeds 42       # single model

Each 64x64 tile is split into 4x4 zones. Crews are placed using only what is
known on day t, then scored against the observed fire of day t+1.
Rules are those of Steps 05/06: 10 crews, at most 3 per zone, marginal
benefits 0.50 / 0.25 / 0.10 (hypothetical, not measured suppression effects).
Uses the clean development set. eval.zarr is not opened.
"""
import argparse
import csv
import importlib
import json
from pathlib import Path

import numpy as np
import torch
from ortools.sat.python import cp_model
from sklearn.isotonic import IsotonicRegression

final = importlib.import_module("37_final_eval")
clean = importlib.import_module("40_train_clean")

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "allocation"
ZONES, SIDE = 4, 16
CREWS, CAPACITY = 10, 3
BENEFITS = np.array([0.50, 0.25, 0.10])
CUMULATIVE = np.concatenate([[0.0], np.cumsum(BENEFITS)])


def zone_sum(maps):
    """(N, 64, 64) -> (N, 16): total per zone."""
    n = len(maps)
    return maps.reshape(n, ZONES, SIDE, ZONES, SIDE).sum((2, 4)).reshape(n, -1)


def allocate(risk, total=CREWS):
    """Crews per zone. Taking the largest marginal gains is optimal here
    because each zone's benefits decrease with every extra crew."""
    gains = (risk[:, :, None] * BENEFITS).reshape(len(risk), -1)
    top = np.argsort(-gains, axis=1, kind="stable")[:, :total]
    chosen = np.zeros_like(gains, dtype=bool)
    np.put_along_axis(chosen, top, True, axis=1)
    chosen &= gains > 0
    return chosen.reshape(len(risk), -1, CAPACITY).sum(2)


def cpsat_objective(risk):
    """Optimal objective of the Step 06 model, used to check allocate()."""
    weights = np.rint(risk * 1000).astype(int)
    model = cp_model.CpModel()
    crews, terms = [], []
    for weight in weights:
        slots = [model.new_bool_var("") for _ in range(CAPACITY)]
        for first, second in zip(slots, slots[1:]):
            model.add(second <= first)
        terms += [int(weight) * int(b * 100) * v for b, v in zip(BENEFITS, slots)]
        crews += slots
    model.add(sum(crews) <= CREWS)
    model.maximize(sum(terms))
    solver = cp_model.CpSolver()
    if solver.solve(model) != cp_model.OPTIMAL:
        raise RuntimeError("CP-SAT did not prove optimality.")
    return solver.objective_value / 100_000, weights


def load_models(name, seeds, device):
    models = []
    for seed in seeds:
        checkpoint = torch.load(
            clean.RUNS / f"{name}_seed{seed}" / "model.pth", map_location=device, weights_only=True)
        if checkpoint.get("dropped"):
            raise ValueError("Runs with dropped channels are not supported here.")
        model = final.UNet(in_channels=12, out_channels=1).to(device).eval()
        model.load_state_dict(checkpoint["model_state_dict"])
        models.append(model)
    return models


@torch.inference_mode()
def predict(models, x, device):
    """Mean sigmoid score of the models."""
    return np.concatenate([
        sum(m(x[i:i + 32].to(device)).sigmoid()[:, 0] for m in models).div(len(models)).cpu().numpy()
        for i in range(0, len(x), 32)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="v5b_n6000")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(final.SEEDS))
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    with np.load(clean.SPLIT, allow_pickle=False) as f:
        plan = {k: f[k] for k in ("threshold", "dev")}
    models = load_models(args.name, args.seeds, device)

    # pos_weight=3 inflates the raw scores, so map them to fire frequencies on the
    # threshold split before summing them into an expected number of fire pixels.
    x, truth, valid = final.load("train", plan["threshold"])
    calibrate = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip")
    calibrate.fit(predict(models, x, device)[valid], truth[valid])

    x, truth, valid = final.load("train", plan["dev"])
    scores = predict(models, x, device)
    probability = calibrate.predict(scores.ravel()).reshape(scores.shape)
    previous = (x[:, 0] == 1).float()
    nearby = torch.nn.functional.max_pool2d(previous[:, None], 5, stride=1, padding=2)[:, 0]

    fire = zone_sum((truth & valid).astype(np.float64))
    risks = {
        "oracle (true next-day fire)": fire,
        "U-Net prediction": zone_sum(probability),
        "persistence (today's fire)": zone_sum(previous.numpy().astype(np.float64)),
        "today's fire + 2 px margin": zone_sum(nearby.numpy().astype(np.float64)),
    }
    mask = fire.sum(1) > 0

    for index in np.flatnonzero(mask)[:100]:
        best, weights = cpsat_objective(risks["U-Net prediction"][index])
        greedy = (weights / 1000 * CUMULATIVE[allocate(weights[None].astype(float))[0]]).sum()
        assert np.isclose(best, greedy), (index, best, greedy)

    ids = np.flatnonzero(mask)
    samples = ids[np.random.default_rng(0).integers(0, len(ids), (2000, len(ids)))]

    def interval(a, b):
        return np.percentile(a[samples].sum(1) / b[samples].sum(1), [2.5, 97.5])

    rows, table = [], {}
    # 10 crews is the project setting; 3 and 5 show what happens when crews are scarce.
    for total in (3, 5, CREWS):
        crews = {name: allocate(risk, total) for name, risk in risks.items()}
        captured = {name: (fire * CUMULATIVE[c]).sum(1) for name, c in crews.items()}
        covered = {name: (fire * (c > 0)).sum(1) for name, c in crews.items()}
        # Expected value of one crew in each of `total` randomly chosen zones.
        captured["random zones"] = fire.sum(1) * total / ZONES**2 * BENEFITS[0]
        covered["random zones"] = fire.sum(1) * total / ZONES**2
        oracle = captured["oracle (true next-day fire)"]
        table[total] = crews["U-Net prediction"]
        for name, value in captured.items():
            low, high = interval(value, oracle)
            gain_low, gain_high = interval(captured["U-Net prediction"] - value, oracle)
            rows.append(dict(
                Crews=total, Tiles=len(ids), Strategy=name,
                OfOracle=value[mask].sum() / oracle[mask].sum(), Low95=low, High95=high,
                UNetGainLow95=gain_low, UNetGainHigh95=gain_high,
                FireInCrewedZones=covered[name][mask].sum() / fire[mask].sum()))

    out = OUT / f"{args.name}_seeds{'-'.join(map(str, args.seeds))}"
    out.mkdir(parents=True, exist_ok=True)
    # np.interp over these points reproduces the isotonic calibration.
    np.savez(out / "calibration.npz", x=calibrate.X_thresholds_, y=calibrate.y_thresholds_)
    with (out / "comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(
        out / "dev_allocations.npz", tile=plan["dev"], fire=fire,
        risk=risks["U-Net prediction"], crews=table[CREWS])
    for row in rows:
        print(f"crews={row['Crews']:2d} n={row['Tiles']} {row['Strategy']:28s} "
              f"of oracle={row['OfOracle']:.3f} [{row['Low95']:.3f}, {row['High95']:.3f}] "
              f"fire in crewed zones={row['FireInCrewedZones']:.3f} "
              f"U-Net gain [{row['UNetGainLow95']:+.3f}, {row['UNetGainHigh95']:+.3f}]")


if __name__ == "__main__":
    main()
