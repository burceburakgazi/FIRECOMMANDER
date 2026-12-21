"""FIRECOMMANDER | Use the step-30 NDWS cache for V5a to V5e.
From the project root, with this file in src beside 10, 11, 26, 28, 30:
    python src/31_train_fast_v5.py --variant v5b --seed 44
    python src/31_train_fast_v5.py --variant v5c --seed 42
    python src/31_train_fast_v5.py --variant v5c --seed 43 44
Add --check to verify the inputs and forward pass without training.
Each seed is trained independently. V5a now uses the V5b stopping and
BatchNorm protocol. For V5d/e verify that th is in degrees clockwise from
north and image top is north. If train.zarr changed in place, rebuild with
python src/30_fast_ndws.py --rebuild first. Never reads eval.zarr.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import importlib
import json
import os
from pathlib import Path
import shutil
from time import perf_counter
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MOD = importlib.import_module
CHANNELS = dict(v5a=12, v5b=12, v5c=14, v5d=15, v5e=15)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", required=True, choices=tuple(CHANNELS))
    p.add_argument("--seed", nargs="+", type=int, default=[42])
    p.add_argument("--check", action="store_true", help="Validate and exit before training")
    p.add_argument("--cache-dir", type=Path, default=Path(os.getenv(
        "LOCALAPPDATA", str(Path.home()/".cache")))/"FIRECOMMANDER")
    args = p.parse_args()
    if len(set(args.seed)) != len(args.seed) or any(not 0 <= s < 2**32 for s in args.seed):
        p.error("Please use distinct non-negative seeds below 2**32.")
    return args


def get_data(args):
    module = MOD("10_ndws_dataloader")
    source = module.NDWSDataset(api.TRAIN_PATH, api.STATS_PATH)
    parts, ids = fast.splits(api, len(source))
    names = list(module.INPUT_CHANNELS)
    if len(names) != 12 or names[0] != "PrevFireMask" or names[8] != "th":
        raise ValueError("Check channel order in script 10.")
    arrays = {name: source.dataset[name] for name in names + ["FireMask"]}
    path = args.cache_dir / fast.cache_key(api, module, ids, arrays)
    print("Local cache:", path, flush=True)
    checks = [int(i) for part in parts for i in (part[0], part[-1])]
    ref = {i: source[i] for i in checks}
    cached = fast.prepare(source, arrays, ids, ref, path, False)
    # Compute only the extra planes once per invocation. Keep the 12-channel
    # cache read-only. New channels need about 114 or 342 MiB of extra RAM.
    extra = None
    if CHANNELS[args.variant] > 12:
        wind = CHANNELS[args.variant] == 15
        extra = np.empty((len(ids), 3 if wind else 1, 64, 64), dtype=np.float32)
        print("Preparing previous-fire distance and optional raw wind planes...", flush=True)
        for start in range(0, len(ids), 128):
            group = ids[start:start+128]
            if wind:
                raw = fast.block_read(arrays["th"], group)
                east, north = variants.wind_degrees_to_uv(raw)
                extra[start:start+len(group), 1] = east.numpy()
                extra[start:start+len(group), 2] = north.numpy()
            for j in range(start, start + len(group)):
                prev = torch.from_numpy(cached.data[j, 0].copy())
                extra[j, 0] = variants.encode_previous_fire(prev)[2].numpy()
        extra = torch.from_numpy(extra)
    valid = FeatureSet(cached, args.variant, extra, training=False)
    train = FeatureSet(cached, args.variant, extra, training=True)
    # Compare with the original implementation, including raw th read from Zarr.
    baseline = variants.V5Dataset(cached, args.variant, training=False)
    for i in checks:
        for a, b in zip(valid[i], baseline[i]):
            if not torch.equal(a, b):
                raise RuntimeError(f"Script 26 feature check failed at index {i}.")
    print("Feature parity with script 26 passed on 8 sampled images.", flush=True)
    return cached, train, valid, parts, path


class FeatureSet:
    def __init__(self, cached, variant, extra, training):
        self.cached, self.variant, self.extra = cached, variant, extra
        self.augment = training and variant == "v5e"

    def __len__(self):
        return len(self.cached)

    def __getitem__(self, index):
        inputs, target, valid = self.cached[index]
        previous = inputs[0].clone()
        if self.extra is not None:
            planes = self.extra[self.cached.lookup[int(index)]]
            head = torch.stack([(previous == 1).float(), (previous != -1).float(), planes[0]])
            # Preserve channels 1..7. Replace raw feature position 8 only for D/E.
            wind = planes[1:3] if self.variant in ("v5d", "v5e") else inputs[8:9]
            inputs = torch.cat([head, inputs[1:8], wind, inputs[9:]], dim=0)
        if self.augment:
            inputs, target, valid, previous = variants.augment_with_wind(
                inputs, target, valid, previous, int(torch.randint(0, 4, ()).item()),
                bool(torch.rand(()).item() < .5), bool(torch.rand(()).item() < .5))
        if inputs.shape != (CHANNELS[self.variant], 64, 64) or not torch.isfinite(inputs).all():
            raise ValueError(f"Invalid input at index {index}")
        return inputs, target, valid, previous


def train_seed(variant, seed, data):
    from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn, update_bn
    from torch.utils.data import DataLoader, Subset
    started = perf_counter()
    cached, train_data, dataset, parts, cache_path = data
    train_indices, val_indices, stop_indices, calibration_indices = parts
    cfg = variants.VARIANTS[variant]
    channels, weight = CHANNELS[variant], cfg["pos_weight"]
    encoding = "prev3_wind_uv" if cfg["wind_uv"] else "prev3" if cfg["prev3"] else "original_12"
    api.seed_all(seed)
    run = ROOT / "outputs/fast_runs" / datetime.now().strftime(f"{variant}_seed{seed}_%Y%m%d_%H%M%S_%f")
    run.mkdir(parents=True, exist_ok=False)
    train_dir, val_dir, model_dir, plot_dir = [run/k for k in ("training", "validation", "models", "plots")]
    for folder in (train_dir, val_dir, model_dir, plot_dir):
        folder.mkdir()
    reference = ROOT / "outputs/validation_analysis/unet_more_data_v4_metrics.csv"
    if reference.exists():
        shutil.copyfile(reference, val_dir / reference.name)
    print("Isolated output:", run, flush=True)
    metadata = dict(variant=variant, seed=seed, channels=channels, positive_weight=weight,
                    batch_size=api.BATCH_SIZE, max_epochs=api.MAX_EPOCHS,
                    patience=api.DEFAULT_PATIENCE, feature_encoding=encoding,
                    augmentation=cfg["augment"], cache=str(cache_path),
                    torch_version=str(torch.__version__), gpu=torch.cuda.get_device_name(0))
    (run / "run.json").write_text(json.dumps(metadata, indent=2))
    tag = f"unet_{variant}_seed{seed}"
    model_path = model_dir / f"{tag}.pth"
    history_path = train_dir / f"{tag}_history.csv"
    indices_path = train_dir / f"{tag}_split_indices.npz"
    calibration_path = val_dir / f"{tag}_calibration_metrics.csv"
    cal_groups_path = val_dir / f"{tag}_calibration_previous_fire_groups.csv"
    full_path = val_dir / f"{tag}_validation_metrics.csv"
    groups_path = val_dir / f"{tag}_previous_fire_groups.csv"
    thresholds_path = val_dir / f"{tag}_thresholds.csv"
    comparison_path = val_dir / f"{tag}_vs_v4_bootstrap.csv"

    np.savez(
        indices_path,
        train_indices=train_indices,
        validation_indices=val_indices,
        early_stop_indices=stop_indices,
        threshold_indices=calibration_indices,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin = device.type == "cuda"

    def loader(indices, shuffle=False):
        return DataLoader(
            Subset(train_data if shuffle else dataset, indices.tolist()),
            batch_size=api.BATCH_SIZE,
            shuffle=shuffle,
            num_workers=0,
            pin_memory=pin,
            generator=torch.Generator().manual_seed(seed) if shuffle else None,
        )

    train_loader = loader(train_indices, shuffle=True)
    bn_loader = loader(train_indices, shuffle=False)
    stopper_loader = loader(stop_indices)
    calibration_loader = loader(calibration_indices)
    full_loader = loader(val_indices)

    network = model_module.UNet(in_channels=channels, out_channels=1).to(device)
    ema_model = AveragedModel(
        network,
        multi_avg_fn=get_ema_multi_avg_fn(api.EMA_DECAY),
        use_buffers=False,
    ).to(device)
    optimizer = torch.optim.AdamW(
        network.parameters(),
        lr=api.MAX_LR / 25,
        weight_decay=api.WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=api.MAX_LR,
        epochs=api.MAX_EPOCHS,
        steps_per_epoch=len(train_loader),
        pct_start=0.15,
        div_factor=25,
        final_div_factor=1000,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=pin)

    print(f"FIRECOMMANDER - {variant.upper()} CACHED TRAINING")
    print("=" * 56)
    print("Device:", device)
    print("Seed:", seed)
    print("Train images:", len(train_indices))
    print("New early-stopping images:", len(stop_indices))
    print("New threshold-calibration images:", len(calibration_indices))
    print("Historical V4 comparison images (reused):", len(val_indices))
    print("Channels:", channels)
    print("Positive BCE weight:", weight)
    print("Maximum epochs:", api.MAX_EPOCHS, "| Patience:", api.DEFAULT_PATIENCE)
    print("Only train.zarr is used. eval.zarr is NOT accessed.")

    best_loss = float("inf")
    best_epoch = 0
    stale = 0
    history = []

    for epoch in range(1, api.MAX_EPOCHS + 1):
        epoch_start = perf_counter()
        network.train()
        train_losses = []
        skipped_steps = 0
        for inputs, target, valid, _ in train_loader:
            inputs = inputs.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            valid = valid.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=pin):
                logits = network(inputs)
                loss = api.masked_bce_dice(logits, target, valid, weight)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch}.")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(network.parameters(), api.GRAD_CLIP_NORM)
            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= previous_scale:
                scheduler.step()
                ema_model.update_parameters(network)
            else:
                skipped_steps += 1
            train_losses.append(float(loss.detach().item()))

        checkpoint_loss = api.validation_loss(
            ema_model.module, stopper_loader, device, weight
        )
        row = {
            "Epoch": epoch,
            "Seconds": perf_counter() - epoch_start,
            "TrainLoss": float(np.mean(train_losses)),
            "EarlyStopValidationLoss": checkpoint_loss,
            "LearningRate": float(optimizer.param_groups[0]["lr"]),
            "SkippedAMPSteps": skipped_steps,
        }
        history.append(row)
        api.save_csv(history_path, history)
        print(
            f"Epoch {epoch:02d}/{api.MAX_EPOCHS} | Train={row['TrainLoss']:.4f} "
            f"| StopVal={checkpoint_loss:.4f} | LR={row['LearningRate']:.7f} "
            f"| AMP skipped={skipped_steps} | {row['Seconds']:.1f}s", flush=True
        )
        if checkpoint_loss < best_loss - 1e-4:
            best_loss = checkpoint_loss
            best_epoch = epoch
            stale = 0
            torch.save({
                "model_state_dict": ema_model.module.state_dict(),
                "variant": variant,
                "input_channels": channels,
                "selected_threshold": None,
                "best_epoch": epoch,
                "best_stop_loss": checkpoint_loss,
                "training_images": int(len(train_indices)),
                "stop_images": int(len(stop_indices)),
                "threshold_calibration_images": int(len(calibration_indices)),
                "positive_weight": weight,
                "normalization_stats": str(api.STATS_PATH),
                "ema_decay": api.EMA_DECAY,
                "seed": seed,
                "patience": api.DEFAULT_PATIENCE,
                "feature_encoding": encoding,
                "augmentation": cfg["augment"],
            }, model_path)
        else:
            stale += 1
            if stale >= api.DEFAULT_PATIENCE:
                print("Early stopping: no checkpoint-loss improvement for", api.DEFAULT_PATIENCE, "epochs")
                break

    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    chosen = model_module.UNet(in_channels=channels, out_channels=1).to(device)
    chosen.load_state_dict(checkpoint["model_state_dict"], strict=True)
    print(f"\nRestored EMA checkpoint at epoch {best_epoch}; recomputing BatchNorm stats...")
    update_bn(bn_loader, chosen, device=device)
    chosen.eval()

    calibrated_images = api.predictions_per_image(chosen, calibration_loader, device)
    threshold, threshold_rows = api.select_threshold(calibrated_images)
    calibration, cal_groups, cal_image_counts = api.summarize(calibrated_images, threshold)

    full_images = api.predictions_per_image(chosen, full_loader, device)
    overall, groups, new_image_counts = api.summarize(full_images, threshold)

    checkpoint["model_state_dict"] = chosen.state_dict()
    checkpoint["bn_updated"] = True
    checkpoint["selected_threshold"] = threshold
    checkpoint["calibration_dice"] = calibration["Dice"]
    checkpoint["full_validation_dice"] = overall["Dice"]
    torch.save(checkpoint, model_path)

    api.save_csv(thresholds_path, threshold_rows)
    api.save_csv(cal_groups_path, cal_groups)
    api.save_csv(groups_path, groups)
    api.save_csv(calibration_path, [{
        "Model": variant.upper(),
        "Partition": "threshold_calibration_500",
        "Images": api.THRESHOLD_COUNT,
        "Threshold": threshold,
        "BestEpoch": best_epoch,
        "Seed": seed,
        **calibration,
    }])
    api.save_csv(full_path, [{
        "Model": variant.upper(),
        "Partition": "comparison_validation_300",
        "Images": api.V4_VALIDATION_COUNT,
        "Threshold": threshold,
        "BestEpoch": best_epoch,
        "Seed": seed,
        **overall,
    }])

    print(f"\n{variant.upper()} THRESHOLD SELECTION RESULTS (500 images)")
    print(f"Selected threshold: {threshold:.2f} | BestEpoch: {best_epoch}")
    for key in ("Dice", "IoU", "Precision", "Recall", "Accuracy"):
        print(f"  {key}: {calibration[key]:.4f}")
    print("CALIBRATION RECALL BY PREVIOUS FIRE STATUS (500 images)")
    for entry in cal_groups:
        print(f"  {entry['PreviousFireStatus']}: {entry['Recall']:.4f}")

    print("\nHISTORICAL V4 COMPARISON RESULTS (300 images - V4 reference only)")
    for key in ("Dice", "IoU", "Precision", "Recall", "Accuracy"):
        print(f"  {key}: {overall[key]:.4f}")
    print(f"Calibration-to-300 Dice gap: {calibration['Dice'] - overall['Dice']:+.4f}")

    if api.V4_MODEL_PATH.is_file():
        v4_checkpoint = torch.load(api.V4_MODEL_PATH, map_location="cpu", weights_only=True)
        v4_model = model_module.UNet(in_channels=12, out_channels=1).to(device)
        v4_model.load_state_dict(v4_checkpoint["model_state_dict"], strict=True)
        # V4 must receive the original twelve channels, even for C/D/E.
        v4_loader = DataLoader(Subset(api.V5bDataset(cached), val_indices.tolist()),
                               batch_size=api.BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=pin)
        v4_images = api.predictions_per_image(v4_model, v4_loader, device)
        v4_threshold = float(v4_checkpoint.get("selected_threshold", 0.85))
        v4_result, _, v4_image_counts = api.summarize(v4_images, v4_threshold)
        mean, lower, upper = api.paired_bootstrap(new_image_counts, v4_image_counts)
        api.save_csv(comparison_path, [{
            "Comparison": f"{variant.upper()}_minus_V4",
            "Images": api.V4_VALIDATION_COUNT,
            "V5Threshold": threshold,
            "V4Threshold": v4_threshold,
            "V5Dice": overall["Dice"],
            "V4Dice": v4_result["Dice"],
            "DiceDifference": overall["Dice"] - v4_result["Dice"],
            "BootstrapMeanDifference": mean,
            "BootstrapLower95": lower,
            "BootstrapUpper95": upper,
        }])
        print(f"\nV4 reference Dice on same 300 images: {v4_result['Dice']:.4f}")
        print(f"Paired image bootstrap delta Dice ({variant.upper()}-V4): [{lower:+.4f}, {upper:+.4f}]")
        print("NOTE: Image bootstrap does not account for correlation within fire events.")
        print("NOTE: Keep variant selection on calibration_500, not on this 300-image set.")
    else:
        print("V4 checkpoint not present; paired comparison was skipped.")

    # Script 28's plot helper looks up its labels and paths in its own module.
    api.VARIANT, api.VAL_OUTPUT, api.PLOT_OUTPUT = variant, val_dir, plot_dir
    api.create_validation_figures(
        tag, history, threshold_rows, threshold,
        overall, cal_groups, chosen, dataset,
        calibration_indices, cal_image_counts, device
    )
    print("\nPNG figures saved under:", plot_dir)

    print("\nFILES SAVED")
    for path in (
        model_path, indices_path, history_path, calibration_path,
        cal_groups_path, full_path, groups_path, thresholds_path,
    ):
        print(path)
    print("No eval.zarr evaluation. Validation is reused for model research only.")
    print("Completed:", variant.upper(), f"(seed={seed})")
    metadata.update(best_epoch=best_epoch, threshold=threshold, calibration_dice=calibration["Dice"],
                    historical_dice=overall["Dice"], seconds=perf_counter()-started)
    (run / "run.json").write_text(json.dumps(metadata, indent=2))
    print(f"Seed {seed} finished in {metadata['seconds']/60:.2f} min", flush=True)
    return metadata


def check_batch(data, variant):
    _, train, valid, parts, _ = data
    net = model_module.UNet(in_channels=CHANNELS[variant], out_channels=1).cuda().eval()
    with torch.inference_mode():
        for ds, group in ((train, parts[0]), (valid, parts[2])):
            batch = [ds[int(k)] for k in group[:8]]
            x, y, mask, prev = [torch.stack(list(values)) for values in zip(*batch)]
            if x.shape != (8, CHANNELS[variant], 64, 64) or y.shape != (8,1,64,64):
                raise ValueError("Input or target shape mismatch.")
            if not torch.equal(x[:, 0], prev if CHANNELS[variant] == 12 else (prev == 1).float()):
                raise ValueError("Previous mask is inconsistent with features.")
            if mask.shape != y.shape or not torch.isfinite(y).all() or not torch.isfinite(mask).all():
                raise ValueError("Invalid target or validity mask.")
            out = net(x.cuda())
            if out.shape != y.shape or not torch.isfinite(out).all():
                raise ValueError("Unexpected network output.")
    print(f"Batch checks passed: 8 x {CHANNELS[variant]} x 64 x 64 -> 8 x 1 x 64 x 64")


def main():
    global api, variants, fast, torch, model_module
    args = parse_args()
    start = perf_counter()
    torch = MOD("torch")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable. Stopped before a long CPU run.")
    fast = MOD("30_fast_ndws")
    api = MOD("28_train_unet_v5b")
    variants = MOD("26_train_unet_v5_ablations")
    model_module = MOD("11_unet_model")
    print("FIRECOMMANDER | STEP 31 |", args.variant.upper(), "|", torch.cuda.get_device_name(0))
    if CHANNELS[args.variant] == 15:
        print("Wind convention assumed: th in degrees clockwise from N, rows southward.")
    data = get_data(args)
    check_batch(data, args.variant)
    if args.check:
        print("CHECK ONLY. No training or model writes.")
        return
    runs = []
    for seed in args.seed:
        runs.append(train_seed(args.variant, seed, data))
    if len(runs) > 1:
        print("Across seeds in this invocation only (mean +/- sample SD):")
        for name in ("calibration_dice", "historical_dice"):
            scores = [r[name] for r in runs]
            print(f"  {name}: {np.mean(scores):.4f} +/- {np.std(scores, ddof=1):.4f}")
    print(f"Total including preparation: {(perf_counter()-start)/60:.2f} min")


if __name__ == "__main__":
    main()
