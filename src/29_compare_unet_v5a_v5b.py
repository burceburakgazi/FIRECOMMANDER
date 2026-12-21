"""FIRECOMMANDER GP1 | Step 29. Compare existing seed-42 V5a and V5b.

Run from the project root: python src/29_compare_unet_v5a_v5b.py
Requires scripts 10, 11 and 28 in src, the two original split files and
checkpoints, train.zarr and the original channel statistics. No optimizer,
no eval.zarr, no changes to saved checkpoints. One fresh folder per run.

saved       = checkpoint as stored, original threshold
bn_fixed    = refresh BatchNorm on training data, retain original threshold
matched     = same refreshed model, reselect threshold on calibration only

The saved V5b already has refreshed BatchNorm. Repeating that step checks
reproducibility. The two runs used different stopping rules. This comparison
cannot isolate a causal effect of positive class weight.
"""
from pathlib import Path
from datetime import datetime
import importlib
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SIZES = {"train_indices": 6000, "early_stop_indices": 500,
         "threshold_indices": 500, "validation_indices": 300}
VARIANTS = ("v5a", "v5b")
STAGES = ("saved", "bn_fixed", "matched")


def checked_splits(folder, length):
    reference = None
    for variant in VARIANTS:
        path = folder / f"unet_{variant}_split_indices.npz"
        with np.load(path, allow_pickle=False) as data:
            split = {}
            for key, size in SIZES.items():
                a = data[key]
                if (a.shape != (size,) or a.dtype.kind not in "iu"
                        or a.min() < 0 or a.max() >= length):
                    raise ValueError(f"Invalid {key} in {path}")
                split[key] = a.astype(np.int64)
        combined = np.concatenate(list(split.values()))
        if np.unique(combined).size != combined.size:
            raise ValueError(f"Duplicate or overlapping indices in {path}")
        if reference is None:
            reference = split
        for key in SIZES:
            if not np.array_equal(reference[key], split[key]):
                raise ValueError(f"V5a and V5b differ in {key} or its order.")
    return reference


def check_checkpoint(ck, variant):
    expected = {"variant": variant, "input_channels": 12, "seed": 42,
                "positive_weight": 15.0 if variant == "v5a" else 3.0,
                "feature_encoding": "original_12", "training_images": 6000,
                "stop_images": 500, "threshold_calibration_images": 500}
    for key, value in expected.items():
        if ck.get(key) != value:
            raise ValueError(f"{variant}: expected {key}={value}, got {ck.get(key)}")
    if variant == "v5b" and not ck.get("bn_updated", False):
        raise ValueError("Expected the completed V5b checkpoint from script 28.")
    t = ck.get("selected_threshold")
    if t is None or not 0 < float(t) < 1 or "model_state_dict" not in ck:
        raise ValueError(f"Incomplete checkpoint: {variant}")


def bn_batches(loader):
    for i, batch in enumerate(loader, 1):
        yield batch[0]
        if i % 100 == 0 or i == len(loader):
            print(f"  BatchNorm {i}/{len(loader)} batches", flush=True)


def predict(api, net, loader, device):
    net.eval()
    records = api.predictions_per_image(net, loader, device)
    if len(records) != len(loader.dataset) or not all(
            np.isfinite(scores).all() for scores, _, _ in records):
        raise ValueError("Missing predictions or non-finite scores.")
    if not any(y.any() for _, y, _ in records):
        raise ValueError("No valid fire labels. Check the NDWS loader and splits.")
    return records


def evaluate(api, output, indices, ck, stage, records, t, cal_dice=None):
    metrics, groups, counts = api.summarize(records, t)
    name = ck["variant"].upper()
    meta = dict(Model=name, Stage=stage, Seed=ck["seed"], BestEpoch=ck["best_epoch"],
                PositiveWeight=ck["positive_weight"], Threshold=t)
    no_fire = next(g for g in groups if g["PreviousFireStatus"] == "previous_no_fire")
    row = {**meta, "Images": len(records), **metrics,
           "PreviousNoFireRecall": no_fire["Recall"],
           "CalibrationDice500": "" if cal_dice is None else cal_dice}
    output["comparison_300"].append(row)
    output["previous_fire_groups_300"].extend({**meta, **g} for g in groups)
    for idx, c in zip(indices, counts):
        output["per_image_300"].append({**meta, "Index": int(idx),
            **dict(zip(("TP", "FP", "FN", "TN"), map(int, c)))})
    print(f"{name} {stage:9} | t={t:.2f} Dice={row['Dice']:.4f} "
          f"IoU={row['IoU']:.4f} Precision={row['Precision']:.4f} "
          f"Recall={row['Recall']:.4f} PrevNoFireRecall={no_fire['Recall']:.4f} "
          f"FP={row['FP']} FN={row['FN']}", flush=True)
    if stage == "saved" and "full_validation_dice" in ck:
        delta = row["Dice"] - float(ck["full_validation_dice"])
        print(f"  Saved checkpoint Dice reproduction delta: {delta:+.6f}")
        if abs(delta) > 0.001:
            print("  WARNING: check data, normalization, device and checkpoint versions.")
    return counts


def compare(api, output, counts):
    rows = output["comparison_300"]
    for stage in STAGES:
        a, b = [r for r in rows if r["Stage"] == stage]
        ca, cb = [counts[variant, stage] for variant in VARIANTS]
        def support(c):
            return np.column_stack((c[:, 0] + c[:, 2], c[:, 1] + c[:, 3]))
        if not np.array_equal(support(ca), support(cb)):
            raise ValueError("Validation pixel counts are not paired.")
        mean, lo, hi = api.paired_bootstrap(cb, ca, n=2000)
        diffs = {"Delta" + k: b[k] - a[k] for k in
                 ("Dice", "IoU", "Precision", "Recall", "PreviousNoFireRecall", "FP", "FN")}
        output["paired_bootstrap_300"].append({
            "Comparison": "V5B_minus_V5A", "Stage": stage, **diffs,
            "Replicates": 2000, "MeanDeltaDice": mean, "Lower95": lo, "Upper95": hi})
        print(f"{stage:9} | Delta Dice={diffs['DeltaDice']:+.4f} "
              f"95% image bootstrap [{lo:+.4f}, {hi:+.4f}] "
              f"Delta FP={diffs['DeltaFP']:+d} Delta FN={diffs['DeltaFN']:+d}")


def plot(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    keys = ["Dice", "IoU", "Precision", "Recall", "PreviousNoFireRecall"]
    labels = ["Dice", "IoU", "Precision", "Recall", "Recall where no fire\nwas observed yesterday"]
    fig, ax = plt.subplots(figsize=(11, 5.2))
    y = np.arange(len(keys))
    for i, r in enumerate(r for r in rows if r["Stage"] == "matched"):
        bars = ax.barh(y + (i - .5) * .34, [r[k] for k in keys], .31,
                       color=("#176686", "#CB5727")[i],
                       label=f"{r['Model']}  (t = {r['Threshold']:.2f})")
        ax.bar_label(bars, fmt="%.4f", padding=5, fontsize=9)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=.2)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.legend(loc="lower right", frameon=False)
    ax.set_title("FIRECOMMANDER   /   V5a and V5b after BatchNorm refresh",
                 loc="left", pad=16, weight="bold")
    ax.set_xlabel("300 reused comparison images   |   Thresholds selected on 500 separate images")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    print("FIRECOMMANDER | STEP 29 | V5A vs V5B | NO RETRAINING")
    src = ROOT / "src"
    training = ROOT / "outputs" / "training"
    models = ROOT / "models"
    paths = [src / s for s in ("10_ndws_dataloader.py", "11_unet_model.py",
                                "28_train_unet_v5b.py")]
    paths += [models / f"unet_{v}.pth" for v in VARIANTS]
    paths += [training / f"unet_{v}_split_indices.npz" for v in VARIANTS]
    paths += [ROOT / "data/raw/ndws/train.zarr",
              ROOT / "data/processed/ndws/preliminary_channel_statistics.csv"]
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        sys.exit("Missing project files. Place this script in src.\n" + "\n".join(missing))
    import torch
    from torch.optim.swa_utils import update_bn
    from torch.utils.data import DataLoader, Subset
    api = importlib.import_module("28_train_unet_v5b")
    UNet = importlib.import_module("11_unet_model").UNet
    NDWS = importlib.import_module("10_ndws_dataloader").NDWSDataset
    api.seed_all(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = api.V5bDataset(NDWS(api.TRAIN_PATH, api.STATS_PATH))
    split = checked_splits(training, len(dataset))
    print("Device:", device)
    print("Matched disjoint indices: 6000 train / 500 stop (unused) / 500 threshold / 300 comparison")
    def loader(key):
        return DataLoader(Subset(dataset, split[key].tolist()), batch_size=8,
                          shuffle=False, num_workers=0, pin_memory=device.type == "cuda")
    train = loader("train_indices")
    calibration = loader("threshold_indices")
    val = loader("validation_indices")
    checkpoints = {}
    for v in VARIANTS:
        ck = torch.load(models / f"unet_{v}.pth", weights_only=True, map_location="cpu")
        check_checkpoint(ck, v)
        checkpoints[v] = ck
    output = {k: [] for k in ("comparison_300", "previous_fire_groups_300", "per_image_300",
                              "thresholds_500", "paired_bootstrap_300")}
    counts = {}
    for v in VARIANTS:
        ck = checkpoints[v]
        print(f"\n{v.upper()} | epoch {ck['best_epoch']} | pos_weight {ck['positive_weight']}")
        net = UNet(in_channels=12, out_channels=1).to(device)
        net.load_state_dict(ck["model_state_dict"], strict=True)
        t = float(ck["selected_threshold"])
        args = (api, output, split["validation_indices"], ck)
        counts[v, "saved"] = evaluate(*args, "saved", predict(api, net, val, device), t)
        print("Refreshing BatchNorm on the 6000 training images only...", flush=True)
        update_bn(bn_batches(train), net, device=device)
        net.eval()
        print("Selecting threshold using the 500 calibration images...", flush=True)
        selected, grid = api.select_threshold(predict(api, net, calibration, device))
        output["thresholds_500"].extend({"Model": v.upper(), **r} for r in grid)
        cal_dice = next(r["Dice"] for r in grid if r["Threshold"] == selected)
        pred = predict(api, net, val, device)
        counts[v, "bn_fixed"] = evaluate(*args, "bn_fixed", pred, t)
        counts[v, "matched"] = evaluate(*args, "matched", pred, selected, cal_dice)
        del net, pred
    print("\nV5B MINUS V5A | 300 REUSED VALIDATION IMAGES")
    compare(api, output, counts)
    folder = ROOT / "outputs" / "validation_analysis" / "step29" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True, exist_ok=False)
    for name, rows in output.items():
        api.save_csv(folder / (name + ".csv"), rows)
    print("CSVs saved to:", folder)
    plot(output["comparison_300"], folder / "v5a_vs_v5b_matched.png")
    print("PNG saved. Original files unchanged. No eval.zarr accessed.")
    print("Research comparison only. Bootstrap resamples images, not independent fire events.")
    print("Different stopping rules remain. This does not isolate the effect of pos_weight.")


if __name__ == "__main__":
    main()
