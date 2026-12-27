"""FIRECOMMANDER | Step 48. Does disagreement between the 5 models point at errors?

    python src/48_uncertainty.py

Disagreement rises with the predicted probability, and so does error. Every
comparison is therefore made inside narrow groups with a similar prediction: is
the half where the models disagree more also the half that is more often wrong?
The groups must be narrow: with about 14 wide ones the pixel result looks
positive only because the high-disagreement half also has higher probabilities.
Uses the clean development set. eval.zarr is not opened.
"""
import importlib
import json

import numpy as np
import torch

final = importlib.import_module("37_final_eval")
alloc = importlib.import_module("41_allocation")
clean = importlib.import_module("40_train_clean")

NAME, SEEDS = "v5b_n6000", final.SEEDS
OUT = alloc.OUT / "uncertainty"


def members(models, x, device, calibration):
    """(models, N, 64, 64): calibrated probability of every single model."""
    return np.stack([np.interp(alloc.predict([m], x, device), *calibration) for m in models])


def matched(prediction, spread, error, tile, edges, tiles):
    """Mean error of the high- and low-disagreement halves of each prediction bin,
    weighted by bin size. Returns (high, low, 95% interval of high - low by tile)."""
    group = np.digitize(prediction, edges)
    high = np.zeros(len(prediction), dtype=bool)
    weight = np.zeros(len(prediction))
    for g in np.unique(group):
        index = np.flatnonzero(group == g)
        order = index[np.argsort(spread[index], kind="stable")]
        upper, lower = order[len(order) - len(order) // 2:], order[:len(order) // 2]
        if len(upper) == 0:
            continue
        high[upper] = True
        weight[upper] = weight[lower] = 1
    sums = np.stack([np.bincount(tile[m], weights=v, minlength=tiles)
                     for m in (high, ~high & (weight > 0))
                     for v in (error[m], np.ones(m.sum()))])
    samples = np.random.default_rng(0).integers(0, tiles, (2000, tiles))
    totals = sums[:, samples].sum(2)
    difference = totals[0] / totals[1] - totals[2] / totals[3]
    total = sums.sum(1)
    return dict(HighDisagreement=float(total[0] / total[1]), LowDisagreement=float(total[2] / total[3]),
                Difference95=np.percentile(difference, [2.5, 97.5]).tolist())


def narrow_edges(prediction, bins):
    """Quantile edges, with extra ones in the upper tail where values spread out."""
    return np.unique(np.concatenate([
        np.quantile(prediction, np.linspace(0, 1, bins + 1)[1:-1]),
        np.quantile(prediction, 1 - np.geomspace(.05, .0005, bins // 2))]))


def ranks(v):
    return np.argsort(np.argsort(v, kind="stable"), kind="stable")


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with np.load(clean.SPLIT, allow_pickle=False) as f:
        dev = f["dev"]
    with np.load(alloc.OUT / f"{NAME}_seeds{'-'.join(map(str, SEEDS))}" / "calibration.npz") as f:
        calibration = f["x"], f["y"]
    x, truth, valid = final.load("train", dev)
    models = alloc.load_models(NAME, SEEDS, device)
    single = members(models, x, device, calibration)
    probability = np.interp(alloc.predict(models, x, device), *calibration)
    spread = single.std(0)
    n = len(dev)
    result = {}

    # Pixels: squared error of the probability.
    tile = np.broadcast_to(np.arange(n)[:, None, None], truth.shape)[valid]
    p, s, y = probability[valid], spread[valid], truth[valid].astype(float)
    result["pixel_squared_error"] = matched(p, s, (p - y) ** 2, tile, narrow_edges(p, 500), n)

    # Zones: absolute error of the expected fire area.
    fire = alloc.zone_sum((truth & valid).astype(float))
    expected = alloc.zone_sum(probability)
    zone_spread = np.stack([alloc.zone_sum(m) for m in single]).std(0)
    error = np.abs(fire - expected)
    result["zone_area_error_km2"] = matched(
        expected.ravel(), zone_spread.ravel(), error.ravel(), np.repeat(np.arange(n), 16),
        narrow_edges(expected.ravel(), 500), n)
    result["zone_rank_correlation_with_error"] = dict(
        Disagreement=float(np.corrcoef(ranks(zone_spread.ravel()), ranks(error.ravel()))[0, 1]),
        ExpectedArea=float(np.corrcoef(ranks(expected.ravel()), ranks(error.ravel()))[0, 1]))

    # Plans: share of the 10 crews that each model alone would place like the ensemble.
    plan = alloc.allocate(expected)
    agreement = np.mean(
        [np.minimum(alloc.allocate(alloc.zone_sum(m)), plan).sum(1) / plan.sum(1) for m in single], axis=0)
    mask = fire.sum(1) > 0
    best = (fire * alloc.CUMULATIVE[alloc.allocate(fire)]).sum(1)[mask]
    got = (fire * alloc.CUMULATIVE[plan]).sum(1)[mask]
    order = np.argsort(agreement[mask], kind="stable")
    third = len(order) // 3
    result["plans"] = dict(
        Tiles=int(mask.sum()), MedianAgreement=float(np.median(agreement[mask])),
        # Step 43 warns below the first of these two.
        AgreementThirds=np.quantile(agreement[mask], [1 / 3, 2 / 3]).round(3).tolist(),
        SuccessByAgreement={label: dict(
            MeanAgreement=float(agreement[mask][i].mean()), OfOracle=float(got[i].sum() / best[i].sum()))
            for label, i in (("lowest third", order[:third]), ("middle third", order[third:-third]),
                             ("highest third", order[-third:]))})
    # The same question for plans, among tiles with a similar expected fire area.
    total = expected.sum(1)[mask]
    result["plan_lost_share_at_similar_fire_size"] = matched(
        total, -agreement[mask], (best - got) / best, np.arange(len(best)),
        np.quantile(total, np.linspace(0, 1, 27)[1:-1]), len(best))
    result["spread_quantiles_of_pixels_with_p_over_10"] = np.quantile(
        s[p >= 0.1], [0.5, 0.9, 0.99]).tolist()

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
