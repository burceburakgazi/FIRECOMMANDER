"""FIRECOMMANDER | Step 40. Train V5b on the leak-free Step 39 split.

    python src/40_train_clean.py --seed 42                  # reference, 6000 images
    python src/40_train_clean.py --seed 42 --train-size 0   # whole clean train pool
    python src/40_train_clean.py --seed 42 --augment        # random flips
    python src/40_train_clean.py --seed 42 --drop tmmx vs   # blank input channels
    python src/40_train_clean.py --seed 42 --features       # add derived input channels

Same model, loss, optimizer, schedule, EMA and stopping rule as Step 33 V5b.
Only the data split differs. eval.zarr is not opened.
"""
import argparse
import csv
import importlib
import json
import random
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from sklearn.metrics import average_precision_score
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn, update_bn

final = importlib.import_module("37_final_eval")
base = importlib.import_module("28_train_unet_v5b")
resatt = importlib.import_module("44_attention_unet")
ARCHITECTURES = {
    "unet": final.UNet, "resatt": resatt.ResAttUNet,
    "wide": partial(resatt.ScaledUNet, width=64), "narrow": partial(resatt.ScaledUNet, width=16),
}

ROOT = Path(__file__).resolve().parent.parent
SPLIT = ROOT / "outputs" / "clean_split" / "split_v1.npz"
RUNS = ROOT / "outputs" / "clean_runs"
BATCH = base.BATCH_SIZE


def wind_stats():
    """Mean and std used to normalize the wind direction channel."""
    stats = final.data.pd.read_csv(final.data.STATS_PATH).set_index("channel")
    return float(stats.loc["th", "mean"]), float(stats.loc["th", "std"])


def shift(x, y, m, generator, limit=16):
    """Translate each sample by up to `limit` pixels. Uncovered pixels get the
    training mean as input and are left out of the loss."""
    x2, y2, m2 = torch.zeros_like(x), torch.zeros_like(y), torch.zeros_like(m)
    offsets = torch.randint(-limit, limit + 1, (len(x), 2), generator=generator).tolist()
    size = x.shape[-1]
    for i, (down, right) in enumerate(offsets):
        to = (..., slice(max(down, 0), size + min(down, 0)), slice(max(right, 0), size + min(right, 0)))
        source = (..., slice(max(-down, 0), size + min(-down, 0)), slice(max(-right, 0), size + min(-right, 0)))
        x2[i][to], y2[i][to], m2[i][to] = x[i][source], y[i][source], m[i][source]
    return x2, y2, m2


def focal_dice(logits, target, mask, gamma=2.0):
    """Focal loss on the fire/background pixels plus the same soft Dice term."""
    logits = logits.float()
    bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, target, reduction="none")
    focal = ((1 - torch.exp(-bce)) ** gamma * bce * mask).sum() / mask.sum().clamp_min(1)
    probability = logits.sigmoid() * mask
    overlap = (probability * target * mask).sum((1, 2, 3))
    total = probability.sum((1, 2, 3)) + (target * mask).sum((1, 2, 3))
    return 10 * focal + (1 - (2 * overlap + 1) / (total + 1)).mean()


def add_features(x):
    """Append six channels derived from the normalized 12-channel input:
    wind vector (2), terrain slope along rows and columns (2), and closeness to
    today's fire at two ranges (2)."""
    stats = final.data.pd.read_csv(final.data.STATS_PATH).set_index("channel")
    names = final.data.INPUT_CHANNELS

    def raw(name):
        return x[:, names.index(name)] * float(stats.loc[name, "std"]) + float(stats.loc[name, "mean"])

    bearing, speed = torch.deg2rad(raw("th")), raw("vs")
    elevation = raw("elevation")
    distance = torch.from_numpy(np.stack([
        distance_transform_edt(~fire) if fire.any() else np.full(fire.shape, 1e3)
        for fire in (x[:, 0] == 1).numpy()])).float()
    extra = [
        -torch.sin(bearing) * speed / 5,
        -torch.cos(bearing) * speed / 5,
        (torch.gradient(elevation, dim=1)[0] / 100).clamp(-5, 5),
        (torch.gradient(elevation, dim=2)[0] / 100).clamp(-5, 5),
        torch.exp(-distance / 3),
        torch.exp(-distance / 12),
    ]
    return torch.cat([x, torch.stack(extra, dim=1)], dim=1)


def flip(x, y, m, horizontal, vertical, mean, std):
    """Flip the selected samples and mirror their wind direction to match.

    th is a compass bearing: an east-west flip maps it to -th, a north-south
    flip to 180 - th. Both hold whether row 0 is north or south. 90 degree
    rotations are left out because the tile orientation is not verified.
    """
    th = final.data.INPUT_CHANNELS.index("th")
    degrees = x[:, th] * std + mean
    for chosen, dim, offset in ((horizontal, -1, 0.0), (vertical, -2, 180.0)):
        pick = chosen[:, None, None]
        degrees = torch.where(pick, (offset - degrees) % 360.0, degrees)
        x, y, m = (torch.where(pick[:, None], a.flip(dim), a) for a in (x, y, m))
        degrees = torch.where(pick, degrees.flip(dim), degrees)
    x = x.clone()
    changed = horizontal | vertical
    limit = final.data.CLIP_VALUE
    x[changed, th] = ((degrees[changed] - mean) / std).clamp(-limit, limit)
    return x, y, m


@torch.inference_mode()
def predict(model, x):
    """FP32 sigmoid scores on the CPU."""
    model.eval()
    return np.concatenate([
        model(x[i:i + 32].cuda()).sigmoid()[:, 0].cpu().numpy() for i in range(0, len(x), 32)
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-size", type=int, default=6000, help="0 = whole clean pool")
    parser.add_argument("--augment", action="store_true", help="random horizontal/vertical flips")
    parser.add_argument("--drop", nargs="+", default=[], choices=final.data.INPUT_CHANNELS[1:],
                        help="channels replaced by their training mean")
    parser.add_argument("--features", action="store_true", help="add derived input channels")
    parser.add_argument("--pos-weight", type=float, default=base.POS_WEIGHT, help="BCE weight of fire pixels")
    parser.add_argument("--weight-decay", type=float, default=base.WEIGHT_DECAY)
    parser.add_argument("--arch", choices=list(ARCHITECTURES), default="unet")
    parser.add_argument("--shift", action="store_true", help="random translations")
    parser.add_argument("--focal", action="store_true", help="focal + Dice loss")
    parser.add_argument("--name", default=None)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required.")
    start = perf_counter()

    with np.load(SPLIT, allow_pickle=False) as f:
        plan = {k: f[k] for k in f.files}
    train_ids = plan["train_pool"]
    if args.train_size:
        train_ids = np.sort(np.random.default_rng(4001).choice(train_ids, args.train_size, replace=False))
    name = args.name or f"v5b_n{len(train_ids)}" + ("_flip" if args.augment else "")
    if args.drop and not args.name:
        name += "_no-" + "-".join(args.drop)
    if args.features:
        if args.augment or args.drop:
            raise SystemExit("--features cannot be combined with --augment or --drop.")
        name += "" if args.name else "_feat"
    if not args.name:
        if args.pos_weight != base.POS_WEIGHT:
            name += f"_pw{args.pos_weight:g}"
        if args.weight_decay != base.WEIGHT_DECAY:
            name += f"_wd{args.weight_decay:g}"
        if args.arch != "unet":
            name += f"_{args.arch}"
        name += ("_shift" if args.shift else "") + ("_focal" if args.focal else "")
    dropped = [final.data.INPUT_CHANNELS.index(c) for c in args.drop]

    run = RUNS / f"{name}_seed{args.seed}"
    if (run / "model.pth").exists():  # results are tracked in git, weights are not
        raise SystemExit(f"Already finished: {run}")
    run.mkdir(parents=True, exist_ok=True)

    x, truth, valid = final.load("train", train_ids)
    x[:, dropped] = 0  # 0 is the training mean after normalization
    train_x = x.cuda()
    train_y = torch.from_numpy(truth[:, None]).float().cuda()
    train_m = torch.from_numpy(valid[:, None]).float().cuda()
    del x
    splits = {k: final.load("train", plan[k]) for k in ("stop", "threshold", "dev")}
    for split in splits.values():
        split[0][:, dropped] = 0
    if args.features:
        train_x = add_features(train_x.cpu()).cuda()
        splits = {k: (add_features(v[0]), *v[1:]) for k, v in splits.items()}

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = True
    layout = torch.channels_last
    net = ARCHITECTURES[args.arch](in_channels=train_x.shape[1], out_channels=1).cuda().to(memory_format=layout)
    ema = AveragedModel(net, multi_avg_fn=get_ema_multi_avg_fn(base.EMA_DECAY), use_buffers=False).cuda()
    optimizer = torch.optim.AdamW(net.parameters(), lr=base.MAX_LR / 25, weight_decay=args.weight_decay)
    steps = (len(train_ids) + BATCH - 1) // BATCH
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=base.MAX_LR, epochs=base.MAX_EPOCHS, steps_per_epoch=steps,
        pct_start=0.15, div_factor=25, final_div_factor=1000)
    shuffle = torch.Generator().manual_seed(args.seed)
    flips = torch.Generator("cuda").manual_seed(args.seed)
    wind = wind_stats()
    moves = torch.Generator().manual_seed(args.seed)

    stop_x, stop_truth, stop_valid = splits["stop"]
    grid = np.arange(10, 91, 5) / 100.0
    best, best_epoch, best_state, history = -1.0, 0, None, []
    def training_batch(index):
        """One batch exactly as the network sees it, including augmentation."""
        inputs, target, mask = train_x[index], train_y[index], train_m[index]
        if args.augment:
            pick = torch.rand(2, len(index), device="cuda", generator=flips) < 0.5
            inputs, target, mask = flip(inputs, target, mask, pick[0], pick[1], *wind)
        if args.shift:
            inputs, target, mask = shift(inputs, target, mask, moves)
        return inputs.contiguous(memory_format=layout), target, mask

    for epoch in range(1, base.MAX_EPOCHS + 1):
        net.train()
        total = torch.zeros((), device="cuda")
        for index in torch.randperm(len(train_ids), generator=shuffle).cuda().split(BATCH):
            inputs, target, mask = training_batch(index)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = net(inputs)
                loss = (focal_dice(logits, target, mask) if args.focal
                        else base.masked_bce_dice(logits, target, mask, args.pos_weight))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), base.GRAD_CLIP_NORM)
            optimizer.step()
            schedule.step()
            ema.update_parameters(net)
            total += loss.detach()
        loss = total.item() / steps
        if not np.isfinite(loss):
            raise FloatingPointError("Non-finite loss.")
        scores = predict(ema.module, stop_x)
        score = max(
            final.metrics(final.counts(scores >= t, stop_truth, stop_valid))["Dice"] for t in grid)
        if score > best:
            best, best_epoch = score, epoch
            best_state = {k: v.clone() for k, v in ema.module.state_dict().items()}
        history.append(dict(Epoch=epoch, TrainLoss=loss, StopDice=score))
        print(f"{epoch:02d} loss={loss:.4f} StopDice={score:.4f} best={best_epoch} "
              f"({perf_counter() - start:.0f}s)", flush=True)
        if epoch - best_epoch >= base.DEFAULT_PATIENCE:
            break

    model = ema.module
    model.load_state_dict(best_state)
    # Batch statistics must come from the same kind of input the weights were trained on.
    order = torch.arange(len(train_ids), device="cuda")
    update_bn((training_batch(index)[0] for index in order.split(BATCH)), model)
    x, truth, valid = splits["threshold"]
    threshold = final.select_threshold(predict(model, x), truth, valid)
    x, truth, valid = splits["dev"]
    scores = predict(model, x)
    result = dict(
        Name=name, Seed=args.seed, Augment=args.augment, Dropped=args.drop, Features=args.features,
        Arch=args.arch, Shift=args.shift, Focal=args.focal, PosWeight=args.pos_weight, WeightDecay=args.weight_decay, TrainImages=len(train_ids), BestEpoch=best_epoch,
        Threshold=threshold, **final.metrics(final.counts(scores >= np.float32(threshold), truth, valid)),
        AP=float(average_precision_score(truth[valid], scores[valid])),
        Seconds=round(perf_counter() - start),
    )
    persistence = final.metrics(final.counts(x[:, 0].numpy() == 1, truth, valid))["Dice"]
    result["PersistenceDice"] = persistence

    torch.save(dict(model_state_dict=model.state_dict(), variant="v5b", seed=args.seed,
                    selected_threshold=threshold, split="clean_v1", dropped=args.drop, features=args.features, arch=args.arch), run / "model.pth")
    with (run / "history.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    (run / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
