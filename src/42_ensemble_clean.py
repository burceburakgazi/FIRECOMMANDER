"""FIRECOMMANDER | Step 42. Seed spread and 5-model ensemble on the clean dev set.

    python src/42_ensemble_clean.py --name v5b_n6000

The threshold is selected on the threshold split. eval.zarr is not opened.
"""
import argparse
import importlib
import json

import numpy as np
import torch
from sklearn.metrics import average_precision_score

final = importlib.import_module("37_final_eval")
clean = importlib.import_module("40_train_clean")


def evaluate(threshold_scores, dev_scores, threshold_split, dev_split):
    threshold = final.select_threshold(threshold_scores, threshold_split[1], threshold_split[2])
    _, truth, valid = dev_split
    counts = final.counts(dev_scores >= np.float32(threshold), truth, valid)
    return dict(Threshold=threshold, **final.metrics(counts),
                AP=float(average_precision_score(truth[valid], dev_scores[valid])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="v5b_n6000")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(final.SEEDS))
    args = parser.parse_args()

    with np.load(clean.SPLIT, allow_pickle=False) as f:
        splits = [final.load("train", f[k]) for k in ("threshold", "dev")]

    model = final.UNet(in_channels=12, out_channels=1).cuda()
    totals, singles = [0.0, 0.0], []
    for seed in args.seeds:
        path = clean.RUNS / f"{args.name}_seed{seed}" / "model.pth"
        model.load_state_dict(torch.load(path, weights_only=True)["model_state_dict"])
        scores = [clean.predict(model, split[0]) for split in splits]
        totals = [total + score for total, score in zip(totals, scores)]
        singles.append(dict(Seed=seed, **evaluate(*scores, *splits)))
    ensemble = evaluate(*(total / len(args.seeds) for total in totals), *splits)

    dice = np.array([row["Dice"] for row in singles])
    result = dict(
        Name=args.name, Singles=singles, SingleDiceMean=float(dice.mean()),
        SingleDiceStd=float(dice.std(ddof=1)), Ensemble=ensemble)
    path = clean.RUNS / f"{args.name}_ensemble.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
