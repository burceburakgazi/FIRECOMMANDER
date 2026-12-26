"""FIRECOMMANDER | Step 37. Final frozen evaluation on eval.zarr. Inference only.

    python src/37_final_eval.py --check   # reproduce the saved dev500 result only
    python src/37_final_eval.py           # check, then evaluate eval.zarr

Frozen before eval.zarr was opened: five Step 33 V5b checkpoints (seeds 42-46),
mean sigmoid score, threshold selected on threshold500 only. No training.
eval.zarr was consulted by earlier baseline and V1 experiments, so this is not
a pristine test set. No V5 model or threshold was chosen using it.
"""
import argparse
import csv
import hashlib
import importlib
import json
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import zarr
from scipy.ndimage import distance_transform_edt
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parent.parent
NDWS = ROOT / "data" / "raw" / "ndws"
S33 = ROOT / "outputs" / "step33" / "run_main_454513a2c612"
S34 = ROOT / "outputs" / "step34_v3" / "run_main_4c5c42d47929"
OUT = ROOT / "outputs" / "final_eval"

SEEDS = range(42, 47)
THRESHOLD = 0.37
DILATION_RADIUS = 1  # selected on threshold500 in Step 35
DEV_COUNTS = (10678, 12903, 9757, 1984121)  # Step 35 V5b_mean5: TP, FP, FN, TN

data = importlib.import_module("10_ndws_dataloader")
UNet = importlib.import_module("11_unet_model").UNet


def load(split, ids=None):
    """Read samples into memory once, then reuse the training preprocessing."""
    dataset = data.NDWSDataset(NDWS / f"{split}.zarr", data.STATS_PATH)
    keys = data.INPUT_CHANNELS + ["FireMask"]
    if ids is None:
        arrays = {k: np.asarray(dataset.dataset[k][:]) for k in keys}
    else:
        arrays = {
            k: dataset.dataset[k].get_orthogonal_selection((ids, slice(None), slice(None)))
            for k in keys
        }
    dataset.dataset = arrays
    dataset.sample_count = len(arrays["FireMask"])
    items = [dataset[i] for i in range(len(dataset))]
    x, y, valid = (torch.stack(part) for part in zip(*items))
    return x, y[:, 0].numpy() > 0.5, valid[:, 0].numpy() > 0


def models(device):
    refs = json.loads((S34 / "protocol.json").read_text(encoding="utf-8"))["reference_pairs"]
    for seed in SEEDS:
        path = S33 / "pairs" / refs[str(seed)] / "v5b" / "model.pth"
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if (checkpoint["variant"], checkpoint["seed"]) != ("v5b", seed):
            raise ValueError(f"Wrong checkpoint: {path}")
        net = UNet(in_channels=12, out_channels=1)
        net.load_state_dict(checkpoint["model_state_dict"])
        yield net.to(device).eval()


@torch.inference_mode()
def ensemble(x, device):
    total = np.zeros((len(x), 64, 64), dtype=np.float64)
    for net in models(device):
        total += np.concatenate(
            [net(x[i:i + 32].to(device)).sigmoid()[:, 0].cpu().numpy() for i in range(0, len(x), 32)]
        )
    return (total / len(SEEDS)).astype(np.float32)


def counts(prediction, truth, valid):
    """Per-image TP, FP, FN, TN."""
    groups = (prediction & truth, prediction & ~truth, ~prediction & truth, ~prediction & ~truth)
    return np.stack([np.count_nonzero(g & valid, axis=(1, 2)) for g in groups], axis=1)


def metrics(c):
    tp, fp, fn, tn = (int(v) for v in np.atleast_2d(c).sum(0))
    ratio = lambda a, b: a / b if b else 0.0
    return dict(Dice=ratio(2 * tp, 2 * tp + fp + fn), IoU=ratio(tp, tp + fp + fn),
                Precision=ratio(tp, tp + fp), Recall=ratio(tp, tp + fn),
                TP=tp, FP=fp, FN=fn, TN=tn)


def select_threshold(scores, truth, valid):
    grid = np.arange(5, 100) / 100.0
    dice = [metrics(counts(scores >= np.float32(t), truth, valid))["Dice"] for t in grid]
    return float(grid[int(np.argmax(dice))])


def dilation(previous, radius):
    return np.stack([
        distance_transform_edt(p != 1) <= radius if np.any(p == 1) else np.zeros(p.shape, bool)
        for p in previous
    ])


def map_keys(tiles):
    keys = []
    for tile in tiles:
        tile = np.array(tile)
        if not np.isfinite(tile).all() or tile.min() == tile.max():
            keys.append(None)
            continue
        if tile.dtype.kind == "f":
            tile[tile == 0] = 0.0
        keys.append(hashlib.sha256(np.ascontiguousarray(tile).tobytes()).hexdigest())
    return keys


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def check(device, plan):
    x, truth, valid = load("train", plan["threshold_indices"])
    chosen = select_threshold(ensemble(x, device), truth, valid)
    x, truth, valid = load("train", plan["dev500"])
    result = metrics(counts(ensemble(x, device) >= np.float32(THRESHOLD), truth, valid))
    got = tuple(result[k] for k in ("TP", "FP", "FN", "TN"))
    difference = sum(abs(a - b) for a, b in zip(got, DEV_COUNTS))
    print(f"Check | threshold500 -> {chosen:.2f} (expected {THRESHOLD})")
    print(f"Check | dev500 Dice {result['Dice']:.5f} (saved 0.48519) | count difference {difference}")
    if chosen != THRESHOLD or difference > 50:
        raise SystemExit("Reproduction failed. eval.zarr was not opened.")


def plot(path, rows, groups):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, (left, right) = plt.subplots(1, 2, figsize=(13, 4.8), layout="constrained")
    order = sorted(rows, key=lambda r: r["Dice"])
    bars = left.barh([r["Model"] for r in order], [100 * r["Dice"] for r in order], color="#186582")
    left.bar_label(bars, fmt="%.1f", padding=3)
    left.set(title="eval.zarr (1877 images)", xlabel="Dice (%)", xlim=(0, 60))
    names = list(dict.fromkeys(r["Model"] for r in groups))
    position = np.arange(len(names))
    for offset, group, color in ((-0.2, "seen", "#C14D23"), (0.2, "unseen", "#186582")):
        values = [100 * next(r["Dice"] for r in groups if r["Model"] == n and r["Terrain"] == group)
                  for n in names]
        bars = right.bar(position + offset, values, width=0.4, label=f"{group} terrain", color=color)
        right.bar_label(bars, fmt="%.1f", padding=2)
    right.set_xticks(position, names)
    right.set(title="Elevation map seen in training or not", ylabel="Dice (%)", ylim=(0, 60))
    right.legend(frameon=False)
    figure.suptitle("FIRECOMMANDER | Final frozen evaluation", weight="bold")
    figure.savefig(path, dpi=170)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="dev500 reproduction only")
    args = parser.parse_args()
    start = perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)
    with np.load(S33 / "split_plan.npz", allow_pickle=False) as f:
        plan = {k: f[k] for k in f.files}
    check(device, plan)
    if args.check:
        print(f"Done in {perf_counter() - start:.0f}s")
        return

    x, truth, valid = load("eval")
    previous = x[:, 0].numpy()
    scores = ensemble(x, device)
    predictions = {
        "U-Net V5b ensemble": scores >= np.float32(THRESHOLD),
        "Dilation r=1": dilation(previous, DILATION_RADIUS),
        "Persistence": previous == 1,
    }
    per_image = {name: counts(p, truth, valid) for name, p in predictions.items()}
    rows = [dict(Model=name, **metrics(c)) for name, c in per_image.items()]

    # Earlier baselines were scored on the same eval.zarr pixels.
    saved = ROOT / "outputs" / "model_comparison"
    for name, file in (("Logistic Regression", "logistic_regression"),
                       ("Random Forest", "random_forest"), ("XGBoost", "xgboost"),
                       (None, "persistence")):
        with (saved / f"{file}_metrics.csv").open(newline="", encoding="utf-8") as stream:
            old = next(csv.DictReader(stream))
        if int(old["ValidPixels"]) != int(valid.sum()):
            raise ValueError(f"{file}: valid pixel count differs")
        if name:
            rows.append(dict(Model=name, **{k: float(old[k]) for k in ("Dice", "IoU", "Precision", "Recall")},
                             **{k: int(old[k]) for k in ("TP", "FP", "FN", "TN")}))
        elif int(old["TP"]) != next(r["TP"] for r in rows if r["Model"] == "Persistence"):
            raise ValueError("Persistence differs from the saved baseline")

    elevation = zarr.open_group(str(NDWS / "train.zarr"), mode="r")["elevation"]
    ids = plan["train_indices"]
    trained = set(map_keys(elevation.get_orthogonal_selection((ids, slice(None), slice(None))))) - {None}
    evaluation = zarr.open_group(str(NDWS / "eval.zarr"), mode="r")["elevation"]
    keys = map_keys(np.asarray(evaluation[:]))
    seen = np.array([k in trained for k in keys])
    unseen = np.array([k is not None and k not in trained for k in keys])
    groups = [
        dict(Model=name, Terrain=group, Images=int(mask.sum()), **metrics(c[mask]))
        for name, c in per_image.items()
        for group, mask in (("seen", seen), ("unseen", unseen))
    ]

    main_counts = per_image["U-Net V5b ensemble"]
    rng = np.random.default_rng(2026)
    draws = [metrics(main_counts[rng.integers(0, len(x), len(x))])["Dice"] for _ in range(2000)]
    low, high = np.percentile(draws, [2.5, 97.5])
    summary = dict(
        Images=len(x), Threshold=THRESHOLD, Seeds=list(SEEDS),
        Dice=rows[0]["Dice"], DiceLow95=float(low), DiceHigh95=float(high),
        AveragePrecision=float(average_precision_score(truth[valid], scores[valid])),
        SeenImages=int(seen.sum()), UnseenImages=int(unseen.sum()),
        Note="eval.zarr was used by earlier baselines and V1. Image bootstrap ignores fire-event clusters.",
    )

    folder = OUT / datetime.now().strftime("%Y%m%d_%H%M%S")
    folder.mkdir(parents=True)
    write(folder / "comparison.csv", rows)
    write(folder / "terrain_groups.csv", groups)
    (folder / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot(folder / "final_eval.png", rows, groups)

    print("\nModel                  Dice    IoU     Precision Recall")
    for r in sorted(rows, key=lambda r: -r["Dice"]):
        print(f"{r['Model']:<22} {r['Dice']:.4f}  {r['IoU']:.4f}  {r['Precision']:.4f}    {r['Recall']:.4f}")
    for r in groups:
        print(f"{r['Model']:<22} {r['Terrain']:<7} n={r['Images']:<5} Dice={r['Dice']:.4f}")
    print(json.dumps(summary, indent=2))
    print(f"Saved to {folder} | {perf_counter() - start:.0f}s")


if __name__ == "__main__":
    main()
