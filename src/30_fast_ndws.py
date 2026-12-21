"""FIRECOMMANDER step 30 | Local float32 NDWS cache and timing tool.

Place beside scripts 10, 11, 28 and (for compare) 29, in src.
  python src/30_fast_ndws.py probe       # no cache build
  python src/30_fast_ndws.py             # probe, prepare, verify, benchmark
  python src/30_fast_ndws.py compare     # run step 29 with the cache
  python src/30_fast_ndws.py train --seed 43    # isolated V5b replication
The source data must remain unchanged while building/using a cache.
Use --rebuild if train.zarr was changed in place. No eval.zarr is opened.
"""
import argparse
import copy
from datetime import datetime
import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter
from unittest.mock import patch
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
KEYS = ("train_indices", "validation_indices", "early_stop_indices", "threshold_indices")
SHAPE = (14, 64, 64)  # 12 inputs, target, valid mask
MOD = importlib.import_module


def splits(api, length):
    parts = api.read_splits(length)
    ids = np.concatenate(parts)
    if ids.size != 7300 or np.unique(ids).size != ids.size:
        raise ValueError("Expected 7300 non-overlapping V5 indices.")
    for name in ("v5a", "v5b"):
        f = ROOT / "outputs/training" / f"unet_{name}_split_indices.npz"
        if f.exists():
            with np.load(f, allow_pickle=False) as saved:
                for k, a in zip(KEYS, parts):
                    if not np.array_equal(a, saved[k]):
                        raise ValueError(f"Split mismatch in {f}: {k}")
    return parts, np.sort(ids).astype(np.int64)


def cache_key(api, module, ids, arrays):
    h = hashlib.sha256(b"firecommander-ndws-f32-v1")
    h.update(ids.tobytes())
    h.update(Path(module.__file__).read_bytes())
    h.update(api.STATS_PATH.read_bytes())
    h.update(str(api.TRAIN_PATH.resolve()).encode())
    h.update(str(api.TRAIN_PATH.stat().st_mtime_ns).encode())
    for key, array in arrays.items():
        h.update(str((key, array.shape, array.chunks, str(array.dtype))).encode())
        for filename in (".zarray", "zarr.json"):
            p = api.TRAIN_PATH / key / filename
            if p.is_file():
                h.update(p.read_bytes())
    return h.hexdigest()[:20]


def block_read(arr, ids):
    # One orthogonal request per channel. Avoid decompressing a shared
    # Zarr chunk repeatedly for individual images.
    start, stop = int(ids[0]), int(ids[-1]) + 1
    if stop - start == len(ids):
        return np.asarray(arr[start:stop])
    if hasattr(arr, "oindex"):
        return np.asarray(arr.oindex[ids, :, :])
    return np.stack([np.asarray(arr[int(i)]) for i in ids])


def block(source, arrays, ids):
    # Script 10 reads self.dataset[key][index]. Replace only the storage
    # for a private shallow copy, preserving its exact preprocessing logic.
    view = copy.copy(source)
    view.dataset = {key: block_read(arr, ids) for key, arr in arrays.items()}
    result = np.empty((len(ids), *SHAPE), np.float32)
    for j in range(len(ids)):
        x, y, valid = view[j]
        for a, dest in zip((x, y, valid), (result[j,:12], result[j,12:13], result[j,13:])):
            a = a.numpy()
            if a.shape != dest.shape or a.dtype != np.float32:
                raise ValueError("Unexpected tensor shape or dtype from script 10.")
            dest[:] = a
    if not np.isfinite(result).all():
        raise ValueError("Non-finite input, target or validity mask.")
    return result


def verify(data, ids, reference):
    ix = {int(k): j for j, k in enumerate(ids)}
    for i, triplet in reference.items():
        row = data[ix[i]]
        for original, a in zip(triplet, (row[:12], row[12:13], row[13:])):
            if not np.array_equal(original.numpy(), a):
                raise ValueError(f"Sample {i} differs from script 10. Stop and use --rebuild.")


class CachedNDWS:
    """Same indices and (x, y, valid) interface as NDWSDataset."""
    def __init__(self, source, ids, data):
        self.source, self.data = source, data
        self.dataset = source.dataset  # raw wind access for future variants
        self.lookup = {int(k): j for j, k in enumerate(ids)}

    def __len__(self):
        return len(self.source)

    def __getitem__(self, i):
        import torch
        row = torch.from_numpy(self.data[self.lookup[int(i)]].copy())
        return row[:12], row[12:13], row[13:14]


def prepare(source, arrays, ids, ref, folder, rebuild):
    folder.mkdir(parents=True, exist_ok=True)
    final = folder / "normalized.npy"
    staging = folder / "partial.npy"
    progress = folder / "progress.txt"
    pending = folder / "next.txt"
    if rebuild:
        # Only discard unfinished cache data. Replace final only on success.
        for p in (progress, staging, pending):
            p.unlink(missing_ok=True)
    shape = (len(ids), *SHAPE)
    if rebuild or not final.exists():
        offset = 0
        if progress.exists() and staging.exists():
            offset = int(progress.read_text())
            if not 0 <= offset <= len(ids):
                raise ValueError("Invalid resume index. Use --rebuild.")
        if not offset:
            if shutil.disk_usage(folder).free < np.prod(shape)*4 + 300_000_000:
                raise OSError("Need about 2 GB free on the cache drive.")
            target = np.lib.format.open_memmap(staging, mode="w+", dtype=np.float32, shape=shape)
        else:
            target = np.load(staging, mmap_mode="r+", allow_pickle=False)
        if target.shape != shape or target.dtype != np.float32:
            raise ValueError("Staging cache mismatch. Use --rebuild.")
        print(f"Building local cache, starting at {offset}/{len(ids)}. Run only one builder.", flush=True)
        started = perf_counter()
        for first in range(offset, len(ids), 128):
            end = min(first+128, len(ids))
            target[first:end] = block(source, arrays, ids[first:end])
            target.flush()
            pending.write_text(str(end))
            os.replace(pending, progress)
            elapsed = perf_counter() - started
            eta = elapsed * (len(ids)-end) / (end-offset)
            print(f"  {end}/{len(ids)}  elapsed {elapsed:.0f}s  remaining ~{eta/60:.1f} min", flush=True)
        verify(target, ids, ref)
        del target
        os.replace(staging, final)
        progress.unlink(missing_ok=True)
    data = np.load(final, mmap_mode="r", allow_pickle=False)
    if data.shape != shape or data.dtype != np.float32:
        raise ValueError("Cache header mismatch. Use --rebuild.")
    verify(data, ids, ref)
    print(f"Cache verified: {len(ref)} sampled items match exactly, x/y/valid.")
    return CachedNDWS(source, ids, data)


def probe(api, source, parts, torch, cached_run=False):
    # Real training samples, original order within both timings.
    ids = np.random.default_rng(30).choice(parts[0], 24, replace=False)
    t = perf_counter()
    ref = {int(i): source[int(i)] for i in ids}
    sec = perf_counter()-t
    result = {}
    if not cached_run:
        print(f"Original loader: {sec:.2f}s / 24 training images", flush=True)
        result["original_ms_per_8"] = sec*1000/3
    if torch.cuda.is_available():
        # Disposable network, no real checkpoint loaded or saved.
        from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
        net = MOD("11_unet_model").UNet(in_channels=12, out_channels=1).cuda()
        ema = AveragedModel(net, multi_avg_fn=get_ema_multi_avg_fn(api.EMA_DECAY))
        opt = torch.optim.AdamW(net.parameters(), lr=api.MAX_LR/25, weight_decay=api.WEIGHT_DECAY)
        scaler = torch.amp.GradScaler("cuda")
        x, y, mask = [torch.stack(batch).cuda() for batch in zip(*list(ref.values())[:8])]
        def step(x, y, mask):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                loss = api.masked_bce_dice(net(x), y, mask, api.POS_WEIGHT)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), api.GRAD_CLIP_NORM)
            before = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= before:
                ema.update_parameters(net)
        for _ in range(5):
            step(x, y, mask)
        if cached_run:
            from torch.utils.data import DataLoader, Subset
            test_ids = np.random.default_rng(301).choice(parts[0], 320, replace=False)
            loader = DataLoader(Subset(api.V5bDataset(source), test_ids.tolist()),
                                batch_size=8, num_workers=0, pin_memory=True)
            torch.cuda.synchronize()
            t = perf_counter()
            for bx, by, bm, _ in loader:
                step(bx.cuda(non_blocking=True), by.cuda(non_blocking=True), bm.cuda(non_blocking=True))
            torch.cuda.synchronize()
            result["cached_train_step_ms_per_8"] = (perf_counter()-t)*1000/len(loader)
            print("40 cached steps including data transfer. Temporary weights discarded.")
            return ref, result
        torch.cuda.synchronize()
        t = perf_counter()
        for _ in range(20):
            step(x, y, mask)
        torch.cuda.synchronize()
        result["gpu_step_ms_per_8"] = (perf_counter()-t)*1000/20
        print("V5b training step benchmark uses a temporary model, data already on GPU.")
    else:
        print("CUDA unavailable. GPU timing skipped. Check the active Python environment.")
    for key, value in result.items():
        print(f"{key} = {value:.2f}")
    return ref, result


def run_cached(args, api, module, cached):
    # In-process adapter only. No original source files or checkpoints edited.
    def factory(train, stats):
        if Path(train) != api.TRAIN_PATH or Path(stats) != api.STATS_PATH:
            raise RuntimeError("Only the verified NDWS train.zarr is allowed.")
        return cached

    with patch.object(module, "NDWSDataset", factory):
        if args.action == "compare":
            MOD("29_compare_unet_v5a_v5b").main()
        elif args.action == "train":
            run = ROOT / "outputs/fast_runs" / datetime.now().strftime(f"v5b_seed{args.seed}_%Y%m%d_%H%M%S_%f")
            run.mkdir(parents=True, exist_ok=False)
            print("Isolated V5b output:", run, flush=True)
            reference = api.VAL_OUTPUT / "unet_more_data_v4_metrics.csv"
            if reference.is_file():
                (run/"validation").mkdir()
                shutil.copyfile(reference, run/"validation"/reference.name)
            argv = [api.__file__, "--seed", str(args.seed), "--patience", str(api.DEFAULT_PATIENCE)]
            with patch.multiple(api, MODEL_OUTPUT=run/"models", TRAIN_OUTPUT=run/"training",
                                VAL_OUTPUT=run/"validation", PLOT_OUTPUT=run/"plots"), patch.object(sys, "argv", argv):
                api.main()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", default="prepare", choices=("probe", "prepare", "compare", "train"))
    parser.add_argument("--seed", type=int, default=43, help="V5b replication only")
    parser.add_argument("--cache-dir", type=Path, default=Path(os.getenv("LOCALAPPDATA", str(Path.home()/".cache")))/"FIRECOMMANDER")
    parser.add_argument("--rebuild", action="store_true", help="Use if source Zarr contents changed")
    args = parser.parse_args()
    import torch
    api = MOD("28_train_unet_v5b")
    module = MOD("10_ndws_dataloader")
    print("FIRECOMMANDER | Step 30 |", args.action, flush=True)
    print("PyTorch", torch.__version__, "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
    if args.action in ("compare", "train") and not torch.cuda.is_available():
        sys.exit("CUDA unavailable. Stopped to prevent an unintended long CPU run.")
    source = module.NDWSDataset(api.TRAIN_PATH, api.STATS_PATH)
    parts, ids = splits(api, len(source))
    names = list(module.INPUT_CHANNELS) + ["FireMask"]
    arrays = {name: source.dataset[name] for name in names}
    print("Zarr chunk shapes:", {str(a.chunks) for a in arrays.values()}, flush=True)
    folder = args.cache_dir / cache_key(api, module, ids, arrays)
    if args.action in ("probe", "prepare"):
        ref, timing = probe(api, source, parts, torch)
        if args.action == "probe":
            return
    else:
        ref, timing = {}, {}
    # Check additional samples from each partition. No label fitting or tuning.
    for part in parts:
        for idx in (int(part[0]), int(part[-1])):
            if idx not in ref:
                ref[idx] = source[idx]
    print("Local cache:", folder, flush=True)
    cached = prepare(source, arrays, ids, ref, folder, args.rebuild)
    if args.action == "prepare":
        # Warm and then time the same 24 samples. Loader-only ratio, not ETA.
        samples = list(ref)[:24]
        for i in samples:
            cached[i]
        t = perf_counter()
        for _ in range(10):
            for i in samples:
                cached[i]
        timing["cached_warm_ms_per_8"] = (perf_counter()-t)*1000/30
        timing["loader_only_ratio"] = timing["original_ms_per_8"] / max(1e-9, timing["cached_warm_ms_per_8"])
        if torch.cuda.is_available():
            _, measured = probe(api, cached, parts, torch, cached_run=True)
            timing.update(measured)
        print("BENCHMARK | ms per 8 images | loader, GPU and combined timing")
        for key, value in timing.items():
            print(f"{key} = {value:.2f}")
        print("Warm loader speedup does not measure total training speedup.")
        (folder/"benchmark.json").write_text(json.dumps(timing, indent=2))
        print("READY. Use this script with compare or train to activate the cache.")
    else:
        run_cached(args, api, module, cached)


if __name__ == "__main__":
    main()
