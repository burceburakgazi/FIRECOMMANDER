"""FIRECOMMANDER | Step 45. One-time evaluation of the clean-split models on eval.zarr.

    python src/45_final_clean_eval.py

Everything is frozen beforehand: the 5 reference models (Step 40), the ensemble
threshold (Step 42) and the probability calibration (Step 41). Nothing is fitted
or selected on eval.zarr, and the script refuses to run a second time.
"""
import importlib
import json

import numpy as np
import torch
from sklearn.metrics import average_precision_score

final = importlib.import_module("37_final_eval")
clean = importlib.import_module("40_train_clean")
alloc = importlib.import_module("41_allocation")

NAME, SEEDS = "v5b_n6000", final.SEEDS
OUT = final.ROOT / "outputs" / "final_eval_clean"


def evaluate(split):
    """Score the frozen models on one split; nothing is fitted here."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    frozen = json.loads((clean.RUNS / f"{NAME}_ensemble.json").read_text(encoding="utf-8"))
    threshold = frozen["Ensemble"]["Threshold"]
    with np.load(alloc.OUT / f"{NAME}_seeds{'-'.join(map(str, SEEDS))}" / "calibration.npz") as f:
        calibration = f["x"], f["y"]
    models = alloc.load_models(NAME, SEEDS, device)

    x, truth, valid = final.load(split)
    scores = alloc.predict(models, x, device)
    previous = (x[:, 0] == 1).numpy()

    def pixel(prediction):
        return final.metrics(final.counts(prediction, truth, valid))

    pixels = {
        "U-Net ensemble": dict(
            **pixel(scores >= np.float32(threshold)),
            AP=float(average_precision_score(truth[valid], scores[valid]))),
        "persistence": pixel(previous),
    }
    per_tile = final.counts(scores >= np.float32(threshold), truth, valid)
    rng = np.random.default_rng(0)
    samples = rng.integers(0, len(per_tile), (2000, len(per_tile)))
    dice = [final.metrics(per_tile[sample])["Dice"] for sample in samples]
    pixels["U-Net ensemble"]["Dice95"] = np.percentile(dice, [2.5, 97.5]).tolist()

    fire = alloc.zone_sum((truth & valid).astype(np.float64))
    nearby = torch.nn.functional.max_pool2d(x[:, 0:1].eq(1).float(), 5, stride=1, padding=2)[:, 0]
    risks = {
        "U-Net prediction": alloc.zone_sum(np.interp(scores, *calibration)),
        "persistence (today's fire)": alloc.zone_sum(previous.astype(np.float64)),
        "today's fire + 2 px margin": alloc.zone_sum(nearby.numpy().astype(np.float64)),
    }
    mask = fire.sum(1) > 0
    allocation = []
    for total in (3, 5, alloc.CREWS):
        best = (fire * alloc.CUMULATIVE[alloc.allocate(fire, total)]).sum()
        for name, risk in risks.items():
            value = (fire * alloc.CUMULATIVE[alloc.allocate(risk, total)]).sum()
            allocation.append(dict(Crews=total, Strategy=name, OfOracle=float(value / best)))
        random = fire.sum() * total / alloc.ZONES**2 * alloc.BENEFITS[0]
        allocation.append(dict(Crews=total, Strategy="random zones", OfOracle=float(random / best)))

    return dict(
        Models=[f"{NAME}_seed{seed}" for seed in SEEDS], Threshold=threshold, Tiles=len(x),
        TilesWithFire=int(mask.sum()), ValidPixels=int(valid.sum()),
        FirePixels=int((truth & valid).sum()), Pixel=pixels, Allocation=allocation)


def main():
    if (OUT / "result.json").exists():
        raise SystemExit(f"Already evaluated: {OUT / 'result.json'}")
    result = evaluate("eval")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
