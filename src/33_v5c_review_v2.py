"""FIRECOMMANDER | Paired V5b/V5c research comparisons. Keep in src beside 10, 11, 26, 28, 30, 31.

python src/33_v5c_review_v2.py benchmark
python src/33_v5c_review_v2.py existing --seeds 42 43 44
python src/33_v5c_review_v2.py run --seeds 42 --storage gpu --precision bf16
python src/33_v5c_review_v2.py run --seeds 43 44 45 46 --storage gpu --precision bf16
python src/33_v5c_review_v2.py summary

benchmark uses disposable models and training samples only for timing.
existing reports V4 and compatible loss-selected V5b references, plus available pairs.
legacy reads saved Step 32 dev counts and writes uncertainty reports under step33.
run trains both variants from scratch, alternating order by seed.
Use the same flags for all seeds. One process at a time. No eval.zarr.
The extra development split is disjoint by index from the original V5 pool,
not necessarily by event or from older non-V5 research. It is not a final test.
Analysis update only. Step 33 v1 training, data and decision rules are unchanged.
Older pairs remain readable. Missing subgroup AP remains unavailable for old results.
If train.zarr changed in place, first run 30_fast_ndws.py --rebuild.
"""
import argparse
import pickle
import re
from contextlib import contextmanager
from scipy.stats import t as student_t
from sklearn.metrics import average_precision_score
import csv
import gc
import hashlib
import importlib
import json
import os
from datetime import datetime
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.ndimage import distance_transform_edt

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "step33"
# Increment for any scientific change to this script or imported training modules.
PROTOCOL_VERSION = "step33-v1"
PLANNED_SEEDS = (42,43,44,45,46)
RULE = dict(seeds=list(PLANNED_SEEDS), min_delta_dice=0.01, min_positive_pairs=4,
            both_lower_bounds_above_zero=True, bootstrap_replicates=2000,
            primary="dev500", scope="new paired runs only")
MODELS = ("v5b", "v5c")
BINS = ("0<d<=2", "2<d<=5", "5<d<=10", "d>10", "no_observed_fire_in_tile")
FIELDS = ("Dice", "AP", "PrevNoFireAP", "IoU", "Precision", "Recall", "PrevNoFireRecall", "FP", "FN")
MOD = importlib.import_module


def write(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def extra_ids(length, parts):
    used = np.concatenate(parts)
    pool = np.setdiff1d(np.arange(length), used)
    if len(pool) < 500:
        raise ValueError("Need 500 more train.zarr images outside the existing V5 split.")
    return np.sort(np.random.default_rng(320500).choice(pool, 500, replace=False))


def distance_bins(previous):
    # Only group pixels with previous == 0. Unknown observations stay excluded.
    result = np.full(previous.shape, -1, dtype=np.int8)
    candidates = previous == 0
    if np.any(previous == 1):
        d = distance_transform_edt(previous != 1)
        result[candidates] = np.searchsorted([2., 5., 10.], d[candidates], side="left")
    else:
        result[candidates] = 4
    return result


def distance_counts(images, bins, threshold):
    counts = np.zeros((len(BINS), 3), dtype=np.int64)
    if len(images) != len(bins):
        raise ValueError("Image order mismatch")
    for (scores, actual, previous), ids in zip(images, bins):
        if not np.array_equal(ids >= 0, previous == 0):
            raise ValueError("Invalid alignment of previous mask and valid labels")
        pred = scores >= threshold
        for j, match in enumerate((pred & actual, pred & ~actual, ~pred & actual)):
            counts[:,j] += np.bincount(ids[match & (ids >= 0)], minlength=len(BINS))
    return counts


def distance_rows(counts):
    for name, (tp, fp, fn) in zip(BINS, counts.tolist()):
        yield dict(Bin=name, ActualFire=tp+fn, TP=tp, FP=fp, FN=fn,
                   Recall=tp/(tp+fn) if tp+fn else None,
                   Precision=tp/(tp+fp) if tp+fp else None)


def init_data(args):
    global torch, api, toolkit, fast, netmod, variants
    torch = MOD("torch")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required for this script. Check the active .venv.")
    api = MOD("28_train_unet_v5b")
    toolkit = MOD("31_train_fast_v5")
    fast = MOD("30_fast_ndws")
    netmod = MOD("11_unet_model")
    variants = MOD("26_train_unet_v5_ablations")
    toolkit.api, toolkit.torch, toolkit.fast = api, torch, fast
    toolkit.variants, toolkit.model_module = variants, netmod
    args.variant = "v5c"
    cached, _, c, parts, cache = toolkit.get_data(args)
    b = api.V5bDataset(cached)
    sets = dict(v5b=b, v5c=c)
    for v in MODELS:
        toolkit.check_batch((cached, sets[v], sets[v], parts, cache), v)
    print("CUDA:", torch.cuda.get_device_name(0), "| train 6000, stop 500, threshold 500, historical 300")
    return sets, parts, cache


def development(sets, parts, cache):
    source = sets["v5c"].cached.source
    ids = extra_ids(len(source), parts)
    key = hashlib.sha256(ids.tobytes()).hexdigest()[:16]
    folder = cache / ("step32_dev500_" + key)
    arrays = {k: source.dataset[k] for k in list(MOD("10_ndws_dataloader").INPUT_CHANNELS)+["FireMask"]}
    ref = {int(i): source[int(i)] for i in ids[::25]}
    dc = fast.prepare(source, arrays, ids, ref, folder, False)
    return ids, {v: variants.V5Dataset(dc, v, training=False) for v in MODELS}


def cpu_loader(ds, ids):
    from torch.utils.data import DataLoader, Subset
    return DataLoader(Subset(ds, ids.tolist()), batch_size=8, shuffle=False,
                      num_workers=0, pin_memory=True)


def in_vram(ds, ids, channels):
    # Transfer only training data, in chunks. No simultaneous full V5b/V5c copies.
    from torch.utils.data import DataLoader, Subset
    size = len(ids)
    planes = [torch.empty((size, n, 64, 64), dtype=torch.float32, device="cuda")
              for n in (channels, 1, 1)]
    loader = DataLoader(Subset(ds, ids.tolist()), batch_size=64, shuffle=False, num_workers=0)
    pos = 0
    for x,y,m,_ in loader:
        for dest, src in zip(planes,(x,y,m)):
            dest[pos:pos+len(x)].copy_(src)
        pos += len(x)
    if pos != size:
        raise RuntimeError("Incomplete training transfer")
    for j in (0, size//2, size-1):
        for dest, src in zip(planes,ds[int(ids[j])][:3]):
            if not torch.equal(dest[j].cpu(),src):
                raise RuntimeError("CPU/GPU data mismatch")
    return planes


class Batches:
    def __init__(self, ds, ids, planes, seed, shuffle):
        self.ds, self.ids, self.planes = ds, ids, planes
        self.gen = torch.Generator().manual_seed(seed)
        self.shuffle = shuffle

    def __len__(self):
        return (len(self.ids)+7)//8

    def __iter__(self):
        n = len(self.ids)
        order = torch.randperm(n, generator=self.gen) if self.shuffle else torch.arange(n)
        if self.planes is None:
            for x,y,m,_ in cpu_loader(self.ds, self.ids[order.numpy()]):
                yield x,y,m
        else:
            for idx in order.to("cuda").split(8):
                yield tuple(p.index_select(0,idx) for p in self.planes)


class Trainer:
    def __init__(self, v, seed, dtype, last):
        from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
        api.seed_all(seed)
        self.net = netmod.UNet(in_channels=toolkit.CHANNELS[v], out_channels=1).cuda()
        self.last, self.dtype = last, dtype
        if last:
            self.net.to(memory_format=torch.channels_last)
        self.ema = AveragedModel(self.net, multi_avg_fn=get_ema_multi_avg_fn(api.EMA_DECAY),
                                 use_buffers=False).cuda()
        self.opt = torch.optim.AdamW(self.net.parameters(), lr=api.MAX_LR/25, weight_decay=api.WEIGHT_DECAY)
        self.lr = torch.optim.lr_scheduler.OneCycleLR(
            self.opt, max_lr=api.MAX_LR, epochs=api.MAX_EPOCHS, steps_per_epoch=750,
            pct_start=.15, div_factor=25, final_div_factor=1000)
        self.scaler = torch.amp.GradScaler("cuda") if dtype == "fp16" else None
        self.skips = 0

    def step(self, batch):
        x,y,m = (a.to("cuda", non_blocking=True) for a in batch)
        if self.last:
            x = x.contiguous(memory_format=torch.channels_last)
        self.opt.zero_grad(set_to_none=True)
        dtype = torch.bfloat16 if self.dtype == "bf16" else torch.float16
        with torch.amp.autocast("cuda", dtype=dtype):
            logits = self.net(x)
            loss = api.masked_bce_dice(logits, y, m, api.POS_WEIGHT)
        if self.scaler is None:
            loss.backward()
        else:
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.opt)
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), api.GRAD_CLIP_NORM)
        if self.scaler is None:
            self.opt.step()
        else:
            before = self.scaler.get_scale()
            self.scaler.step(self.opt)
            self.scaler.update()
            if self.scaler.get_scale() < before:
                self.skips += 1
                return loss.detach()
        self.lr.step()
        self.ema.update_parameters(self.net)
        return loss.detach()


def bench_cycle(ds, ids, planes, dtype, last, autotune, seed):
    torch.backends.cudnn.benchmark = autotune
    trainer = Trainer("v5c", seed, dtype, last)
    loader = iter(Batches(ds, ids, planes, seed, True))
    total = torch.zeros((), device="cuda")
    for _ in range(32):
        total += trainer.step(next(loader))
    torch.cuda.synchronize()
    start = perf_counter()
    for _ in range(80):
        total += trainer.step(next(loader))
    torch.cuda.synchronize()
    ms = 1000*(perf_counter()-start)/80
    if not np.isfinite(total.item()):
        raise FloatingPointError("Non-finite benchmark loss")
    return ms,trainer.skips


def benchmark(ds, ids, use_gpu, bf, out):
    print("Disposable V5c training benchmark. 32 warm-up + 80 timed steps per trial.")
    planes = in_vram(ds, ids, 14) if use_gpu else None
    configs = [("host","fp16",False,False)]
    storage = "gpu" if use_gpu else "host"
    if use_gpu:
        configs.append(("gpu","fp16",False,False))
    dtype = "bf16" if bf else "fp16"
    if bf:
        configs.append((storage,dtype,False,False))
    configs.extend([(storage,dtype,False,True),(storage,dtype,True,True)])
    rows = []
    for r in (1,2):
        for mode,prec,last,tune in (configs if r==1 else configs[::-1]):
            gc.collect()
            torch.cuda.reset_peak_memory_stats()
            ms,skips = bench_cycle(ds,ids,planes if mode=="gpu" else None,prec,last,tune,41+r)
            row = dict(Trial=r,Storage=mode,AMP=prec,ChannelsLast=last,Autotune=tune,
                       TrainStepMs=ms,TrainOnlySecondsPer750=ms*.75,SkippedIncludingWarmup=skips,
                       PeakMiB=torch.cuda.max_memory_allocated()/2**20)
            rows.append(row)
            print(f"{r} {mode} {prec} last={last} autotune={tune}: {ms:.2f} ms | {ms*.75:.1f}s/750 steps",flush=True)
            write(out/"benchmark.csv",rows)
    print("Training steps only. Excludes validation, data staging, checkpointing and plots.")
    print(out/"benchmark.csv")


def stop_score(model, loader):
    # Global valid-pixel micro-Dice. Stream scores, no CPU readback per batch.
    model.eval()
    grid = torch.arange(10,91,5,device="cuda",dtype=torch.float32)/100
    tp = torch.zeros_like(grid,dtype=torch.int64)
    predicted = torch.zeros_like(tp)
    positive = torch.zeros((),device="cuda",dtype=torch.int64)
    invalid = torch.zeros((),device="cuda",dtype=torch.bool)
    with torch.inference_mode():
        for x,y,m,_ in loader:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = model(x.cuda(non_blocking=True))
            scores = logits.float().sigmoid().reshape(-1,1)
            invalid |= ~torch.isfinite(logits).all()
            valid = m.cuda(non_blocking=True).reshape(-1,1)>0
            actual = (y.cuda(non_blocking=True).reshape(-1,1)>0) & valid
            fire = (scores >= grid) & valid
            tp += (fire & actual).sum(0)
            predicted += fire.sum(0)
            positive += actual.sum()
    if invalid.item() or positive.item()==0:
        raise ValueError("Non-finite validation output or empty positive support")
    dice = (2*tp.double() / (predicted + positive).clamp_min(1)).cpu().numpy()
    j = int(dice.argmax())
    return float(dice[j]), (10+j*5)/100


def fit(v, seed, ds, parts, flags, run):
    from torch.optim.swa_utils import update_bn
    started = perf_counter()
    ids,_,stop,cal = parts
    torch.backends.cudnn.benchmark = flags["autotune"]
    planes = in_vram(ds,ids,toolkit.CHANNELS[v]) if flags["storage"]=="gpu" else None
    train = Batches(ds,ids,planes,seed,True)
    bn = Batches(ds,ids,planes,seed,False)
    if len(train)!=750:
        raise ValueError("Expected exactly 750 training batches")
    val = cpu_loader(ds,stop)
    tr = Trainer(v,seed,flags["precision"],flags["channels_last"])
    history = []
    best, best_epoch = -1.,0
    print(f"{v} seed={seed} {flags}",flush=True)
    for epoch in range(1,api.MAX_EPOCHS+1):
        t = perf_counter()
        total = torch.zeros((),device="cuda")
        before = tr.skips
        tr.net.train()
        for batch in train:
            total += tr.step(batch)
        loss = total.item()/len(train)
        if not np.isfinite(loss):
            raise FloatingPointError("Non-finite loss. Check input data and AMP mode.")
        train_sec = perf_counter()-t
        score, cutoff = stop_score(tr.ema.module,val)
        if score > best:
            best, best_epoch = score,epoch
            torch.save(tr.ema.module.state_dict(),run/"best_ema_state.pth")
        history.append(dict(Epoch=epoch,TrainLoss=loss,StopDice=score,StopGridThreshold=cutoff,
                            TrainSeconds=train_sec,Seconds=perf_counter()-t,Skipped=tr.skips-before))
        write(run/"history.csv",history)
        print(f"{epoch:02d} | loss={loss:.4f} StopDice={score:.4f} best={best_epoch} "
              f"| train={train_sec:.1f}s total={history[-1]['Seconds']:.1f}s", flush=True)
        if epoch-best_epoch >= api.DEFAULT_PATIENCE:
            break
    model = tr.ema.module
    model.load_state_dict(torch.load(run/"best_ema_state.pth",map_location="cpu",weights_only=True))
    update_bn(bn,model,device=torch.device("cuda"))
    model.eval()
    imgs = predict(model,ds,cal)
    threshold,grid = api.select_threshold(imgs)
    write(run/"thresholds_500.csv",grid)
    ck = dict(model_state_dict=model.state_dict(),variant=v,seed=seed,input_channels=toolkit.CHANNELS[v],
              best_epoch=best_epoch,best_stop_dice=best,selected_threshold=threshold,
              bn_updated=True,positive_weight=api.POS_WEIGHT,flags=flags,
              feature_encoding="original_12" if v=="v5b" else "prev3")
    torch.save(ck,run/"model.pth")
    return model,ck,perf_counter()-started


@contextmanager
def fp32_evaluation():
    # Exclude both autocast and TF32 kernels. Restore training defaults on exit.
    cudnn, mm = torch.backends.cudnn, torch.backends.cuda.matmul
    use_new = hasattr(cudnn, "conv") and hasattr(cudnn.conv, "fp32_precision") and hasattr(mm,"fp32_precision")
    left, key = (cudnn.conv,"fp32_precision") if use_new else (cudnn,"allow_tf32")
    old = getattr(left,key), getattr(mm,key)
    value = "ieee" if use_new else False
    try:
        setattr(left,key,value)
        setattr(mm,key,value)
        with torch.inference_mode(), torch.amp.autocast("cuda", enabled=False):
            yield
    finally:
        setattr(left,key,old[0])
        setattr(mm,key,old[1])


def predict(model,ds,ids):
    images=[]
    model.eval()
    with fp32_evaluation():
        for x,y,m,prev in cpu_loader(ds,ids):
            scores=model(x.float().cuda(non_blocking=True)).sigmoid()[:,0].cpu().numpy()
            if scores.dtype!=np.float32:
                raise ValueError("FP32 evaluation required")
            for score,truth,mask,pr in zip(scores,y[:,0].numpy(),m[:,0].numpy(),prev.numpy()):
                use=mask>0
                images.append((score[use], truth[use]>=.5, pr[use].astype(np.int8)))
    if len(images)!=len(ids) or any(not np.isfinite(s).all() for s,_,_ in images):
        raise ValueError("Prediction check failed")
    return images


def existing_paths(v,seed):
    found = []
    root = ROOT/"outputs"/"fast_runs"
    for d in sorted(root.glob(f"{v}_seed{seed}_*"),reverse=True):
        for p in sorted((d/"models").glob(f"unet_{v}*.pth")):
            if (d/"validation"/(p.stem+"_calibration_metrics.csv")).is_file():
                found.append((p,d/"training"/(p.stem+"_split_indices.npz")))
    tag = f"unet_{v}" + ("" if seed==42 else f"_seed{seed}")
    p = ROOT/"models"/(tag+".pth")
    if p.is_file():
        found.append((p,ROOT/"outputs"/"training"/(tag+"_split_indices.npz")))
    return sorted(found, key=lambda item: item[0].stat().st_mtime_ns, reverse=True)


def restore(path, splitfile, v, seed, parts):
    with np.load(splitfile,allow_pickle=False) as f:
        if any(not np.array_equal(f[k],part) for k,part in zip(fast.KEYS,parts)):
            raise ValueError(f"Split mismatch at {splitfile}")
    ck = torch.load(path,map_location="cpu",weights_only=True)
    for k,val in dict(variant=v,seed=seed,input_channels=toolkit.CHANNELS[v],positive_weight=3.,
                      bn_updated=True,patience=12).items():
        if ck.get(k)!=val:
            raise ValueError(f"Incompatible existing checkpoint: {path} ({k})")
    if ck.get("selected_threshold") is None:
        raise ValueError(f"Incomplete checkpoint: {path}")
    if not 0 < float(ck["selected_threshold"]) < 1 or not int(ck["best_epoch"])>0:
        raise ValueError("Invalid saved threshold or epoch")
    model = netmod.UNet(in_channels=toolkit.CHANNELS[v],out_channels=1)
    model.load_state_dict(ck["model_state_dict"],strict=True)
    return model.eval(),ck


def micro_ap(images):
    # Non-interpolated average precision over all valid pixels (not trapezoidal PR area).
    y=np.concatenate([a for _,a,_ in images])
    if not y.any():
        raise ValueError("No positive evaluation pixels")
    return float(average_precision_score(y,np.concatenate([p for p,_,_ in images])))


def previous_no_fire_ap(images):
    """Pixel AP for previous == 0, after the target-validity mask. No scores thresholded."""
    y=np.concatenate([truth[previous==0] for _,truth,previous in images])
    if not y.any():
        return None
    scores=np.concatenate([score[previous==0] for score,_,previous in images])
    return float(average_precision_score(y,scores))


def measure(model, ck, sets, parts, dev, run):
    variant, cutoff = ck["variant"],float(ck["selected_threshold"])
    result = []
    distances = []
    for label,ds,ids in (("dev500",dev[1][variant],dev[0]),
                         ("threshold500",sets[variant],parts[3]),
                         ("historical300",sets[variant],parts[1])):
        images = predict(model,ds,ids)
        overall,groups,individual = api.summarize(images,cutoff)
        g = next(r for r in groups if r["PreviousFireStatus"]=="previous_no_fire")
        bins = []
        for i in ids:
            _,_,valid,prev = ds[int(i)]
            bins.append(distance_bins(prev.numpy())[valid[0].numpy()>0])
        counts = distance_counts(images,bins,cutoff)
        if counts.sum(0).tolist()!=[g[k] for k in ("TP","FP","FN")]:
            raise RuntimeError("Distance counts inconsistent with previous_no_fire")
        row = dict(Partition=label,Model=variant,Seed=int(ck["seed"]),BestEpoch=int(ck["best_epoch"]),
                   Threshold=cutoff,AP=micro_ap(images),PrevNoFireAP=previous_no_fire_ap(images),
                   PrevNoFireRecall=g["Recall"] if g["ActualFirePixels"] else None,**overall)
        result.append(row)
        distances.extend(dict(Partition=label,Model=variant,Seed=int(ck["seed"]),**r)
                         for r in distance_rows(counts))
        write(run/(label+"_groups.csv"),groups)
        np.savez(run/(label+"_counts.npz"),indices=ids,counts=individual)
        print(f"{label} {variant} t={cutoff:.2f} Dice={row['Dice']:.4f} "
              f"AP={row['AP']:.4f} Precision={row['Precision']:.4f} Recall={row['Recall']:.4f} "
              f"PrevNoFireRecall={g['Recall']:.4f} "
              f"PrevNoFireAP={row['PrevNoFireAP'] if row['PrevNoFireAP'] is not None else 'NA'}",flush=True)
    write(run/"metrics.csv",result)
    write(run/"distance.csv",distances)
    return dict(metrics=result,distances=distances)


def paired(records):
    lookup = {(r["Partition"],r["Model"],r["Seed"]):r for r in records}
    rows = []
    for label,seed in sorted({(r["Partition"],r["Seed"]) for r in records}):
        b,c = [lookup.get((label,v,seed)) for v in MODELS]
        if not b or not c:
            continue
        if (b["ValidPixels"],b["ActualFirePixels"])!=(c["ValidPixels"],c["ActualFirePixels"]):
            raise ValueError("Mismatched evaluation support")
        row = dict(Partition=label,Seed=seed)
        for key in FIELDS:
            row[key+"_B"],row[key+"_C"] = b[key],c[key]
            row["Delta"+key] = c[key]-b[key] if None not in (c[key],b[key]) else None
        rows.append(row)
    return rows


def desc(values):
    a = [x for x in values if x is not None]
    return (float(np.mean(a)) if a else None, float(np.std(a,ddof=1)) if len(a)>1 else None)


def report_drift(folder,completed):
    """Record raw source differences, including harmless comment-only edits."""
    rows=[]
    active={pair["v5b"][1].parent for pair in completed.values()}
    for path in sorted(folder.glob("pairs/*/pair.json")):
        meta=json.loads(path.read_text(encoding="utf-8"))
        code=meta.get("code") or {}
        rows.append((path.parent,meta["seed"],code))
    names=sorted({k for _,_,code in rows for k in code})
    audit=[]
    for d,seed,code in rows:
        audit.append(dict(Seed=seed,Pair=d.name,Included=d in active,
                          **{k:code.get(k,"missing") for k in names}))
    write(folder/"code_versions.csv",audit)
    changed=[k for k in names if len({code.get(k) for _,_,code in rows})>1]
    used=[k for k in names if len({code.get(k) for d,_,code in rows if d in active})>1]
    if changed:
        print("WARNING: source hashes differ across recorded pairs:", ", ".join(changed))
    if used:
        print("WARNING: included pairs use different files. Inspect code_versions.csv before interpreting results.")
    if any(not code for _,_,code in rows):
        print("WARNING: missing source hashes for at least one pair.")
    return used


def describe_delta(diffs):
    # Across matched seeds only. No bin is a promotion endpoint.
    avg,sd=desc(diffs)
    n=len(diffs)
    se=low=high=None
    if n>=2:
        se=sd/(n**.5)
        width=float(student_t.ppf(.975,n-1)*se)
        low,high=avg-width,avg+width
    return dict(Mean=avg,SD=sd,SE=se,Low95=low,High95=high,N=n)


def write_notes(folder,drift):
    (folder/"evaluation_notes.txt").write_text(
        "dev500 is reused for model development. Prior inspection cannot be ruled out. "
        "No claim of a blinded or independent final test is made.\n"
        "New paired runs: epoch selection uses FP16 autocast and micro-Dice on stop500. "
        "Threshold selection and reported metrics use FP32 inference. "
        "Archived models retain their saved threshold and original epoch selection.\n"
        "Previous-no-fire average precision pools valid pixels where previous == 0. "
        "Missing older values are left blank, not imputed.\n"
        "Distance bins are exploratory. Delta = V5c minus V5b. Intervals are unadjusted "
        "paired t intervals over seeds, conditional on these images. Undefined values are excluded in pairs. "
        "The distance plane is constant on tiles without observed prior fire. "
        "Feature encoding and learned weights also change. Distance effects cannot be isolated here.\n"
        "Only the overall dev500 Dice rule determines promotion in new runs. "
        "Failure to meet it does not establish equivalence or inferiority. "
        "Image intervals do not correct for event clusters.\n"
        "Reserved indices in split_plan.npz are excluded. Keep them untouched for one final confirmation.\n"
        "Source files differing across included pairs: "+(", ".join(drift) or "none detected")+"\n",
        encoding="utf-8")


def collect(folder):
    # A protocol folder never mixes archived loss-selected runs and new runs.
    completed=latest_pairs(folder)
    if not completed:
        print("No complete paired seeds yet:",folder)
        return
    drift=report_drift(folder,completed)
    write_notes(folder,drift)
    latest = {(v,seed):info[v][0] for seed,info in completed.items() for v in MODELS}
    uncertainty(completed,folder,apply_rule=folder.name.startswith("run_"))
    write(folder/"sources.csv",[dict(Variant=v,Seed=seed,Checkpoint=obj["source"],
          SelectedEpoch=obj["metrics"][0]["BestEpoch"],Threshold=obj["metrics"][0]["Threshold"])
          for (v,seed),obj in latest.items()])
    metrics = [r for obj in latest.values() for r in obj["metrics"]]
    for r in metrics:
        r.setdefault("PrevNoFireAP",None)
    distances = [r for obj in latest.values() for r in obj["distances"]]
    rows = paired(metrics)
    write(folder/"all_metrics.csv",metrics)
    write(folder/"all_distances.csv",distances)
    write(folder/"paired_seeds.csv",rows)
    summary,near,bin_pairs = [],[],[]
    for label in ("dev500","threshold500","historical300"):
        sub = [r for r in rows if r["Partition"]==label]
        if not sub:
            continue
        seeds = [r["Seed"] for r in sub]
        for key in FIELDS:
            supported=[r for r in sub if r["Delta"+key] is not None]
            b,bs = desc([r[key+"_B"] for r in supported])
            c,cs = desc([r[key+"_C"] for r in supported])
            delta,sd = desc([r["Delta"+key] for r in supported])
            summary.append(dict(Partition=label,Metric=key,PairedSeeds=len(supported),
                       V5bMean=b,V5bSD=bs,V5cMean=c,V5cSD=cs,DeltaCminusB=delta,DeltaSD=sd))
            if label=="dev500" and delta is not None:
                print(f"{key:18} B={b:.4f} C={c:.4f} C-B={delta:+.4f}",flush=True)
        for name in BINS:
            part = [r for r in distances if r["Partition"]==label and r["Bin"]==name and r["Seed"] in seeds]
            support = {r["ActualFire"] for r in part}
            if len(support)!=1 or len(part)!=2*len(sub):
                raise ValueError("Distance bin support mismatch")
            denom=sum(r["ActualFire"] for r in distances if r["Partition"]==label and r["Model"]=="v5b" and r["Seed"]==seeds[0])
            rec = dict(Partition=label,Bin=name,PairedSeeds=len(sub),ActualFirePerSeed=part[0]["ActualFire"],
                       ShareOfPreviousNoFirePositives=part[0]["ActualFire"]/denom if denom else None)
            if label=="dev500" and name==BINS[-1] and denom:
                print(f"No observed fire in tile: {part[0]['ActualFire']}/{denom} of previous_no_fire positives")
            for field in ("Recall","Precision","FP","FN"):
                z={(r["Seed"],r["Model"]):r[field] for r in part}
                ok=[q for q in seeds if all(z[q,v] is not None for v in MODELS)]
                vals={v:[z[q,v] for q in ok] for v in MODELS}
                if field in ("Recall","Precision"):
                    rec[field+"Pairs"]=len(ok)
                b,c = (desc(vals[v])[0] for v in MODELS)
                rec[field+"B"],rec[field+"C"] = b,c
                diff=[z[q,"v5c"]-z[q,"v5b"] for q in ok]
                stats=describe_delta(diff)
                rec["Delta"+field]=stats["Mean"]
                if field in ("Recall","Precision"):
                    for item in ("SD","SE","Low95","High95"):
                        rec["Delta"+field+item]=stats[item]
                    for q in seeds:
                        bin_pairs.append(dict(Partition=label,Bin=name,Seed=q,Metric=field,
                                              V5b=z[q,"v5b"],V5c=z[q,"v5c"],
                                              Delta=z[q,"v5c"]-z[q,"v5b"] if q in ok else None))
            near.append(rec)
    write(folder/"summary.csv",summary)
    write(folder/"distance_summary.csv",near)
    write(folder/"distance_seed_deltas.csv",bin_pairs)
    print(f"{folder} | complete pairs: {len(rows)//3} | primary research comparison: dev500")
    if summary:
        plot(folder,rows,near)


def plot(folder,rows,near):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    subset = [r for r in rows if r["Partition"]=="dev500"]
    d = [r for r in near if r["Partition"]=="dev500"]
    fig, axes = plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
    for side,v,color in ((-1,"B","#1c627e"),(1,"C","#b54e22")):
        x = np.arange(len(subset)) + side*.19
        axes[0].bar(x,[r["Dice_"+v] for r in subset],.36,color=color,label="V5"+v.lower())
        y = [a["Recall"+v] if a["Recall"+v] is not None else np.nan for a in d]
        axes[1].bar(np.arange(len(d))+side*.19,y,.36,color=color)
    axes[0].set_xticks(range(len(subset)),[str(r["Seed"]) for r in subset])
    axes[0].set(xlabel="Training seed",title="Micro Dice by paired seed")
    axes[0].legend(frameon=False)
    labels=["(0, 2]","(2, 5]","(5, 10]",">10","No prior\nfire in tile"]
    axes[1].set_xticks(range(len(d)),[f"{t}\nn={r['ActualFirePerSeed']}" for t,r in zip(labels,d)],fontsize=8)
    axes[1].set(title="Recall where no fire was observed yesterday",xlabel="Distance in pixels   /   n = observed fire pixels")
    for ax in axes:
        ax.set_ylim(0,1)
        ax.set_axisbelow(True)
        ax.grid(axis="y",alpha=.2)
    fig.suptitle("FIRECOMMANDER   /   V5b and V5c   /   500 development images",weight="bold")
    fig.savefig(folder/"dev500.png",dpi=170)
    plt.close(fig)


def latest_pairs(folder,legacy=False):
    # New protocol commits the two evaluations atomically, never a half-run.
    records={}
    if legacy:
        files=sorted(folder.glob("runs/*/done.json"))
        for file in files:
            obj=json.loads(file.read_text(encoding="utf-8"))
            if obj["variant"] in MODELS:
                records.setdefault(int(obj["seed"]),{})[obj["variant"]]=(obj,file.parent)
    else:
        for file in sorted(folder.glob("pairs/*/pair.json")):
            meta=json.loads(file.read_text(encoding="utf-8"))
            pair={}
            for v in MODELS:
                d=file.parent/v
                obj=json.loads((d/"done.json").read_text(encoding="utf-8"))
                if obj["variant"]!=v or obj["seed"]!=meta["seed"] or obj["flags"]!=meta["flags"]:
                    raise ValueError(f"Inconsistent pair: {file}")
                pair[v]=(obj,d)
            records[int(meta["seed"])]=pair
    return {k:r for k,r in sorted(records.items()) if all(v in r for v in MODELS)}


def paired_intervals(a, n=2000):
    """a[seed, model, image, TP/FP/FN/TN]. Average within-seed changes of micro Dice."""
    if a.ndim!=4 or a.shape[1:]!=(2,500,4) or not len(a) or np.any(a<0):
        raise ValueError("Expected paired dev500 counts")
    support=np.stack((a[...,0]+a[...,2],a[...,1]+a[...,3]),-1)
    if not np.all(support==support[0,0]):
        raise ValueError("Per-image positive or negative support changed")
    def delta(c):
        den=2*c[...,0]+c[...,1]+c[...,2]
        if (den==0).any():
            raise ValueError("Undefined bootstrap Dice with empty union")
        score=2*c[...,0]/den
        return score[...,1]-score[...,0]
    d=delta(a.sum(axis=2))
    rng=np.random.default_rng(32033)
    # Common draw across both models and all seeds. Chunk to limit RAM.
    boot=[]
    for offset in range(0,n,50):
        idx=rng.integers(0,500,(min(50,n-offset),500))
        mult=np.stack([np.bincount(row,minlength=500) for row in idx])
        c=np.einsum("ri,svij->rsvj",mult,a,optimize=True)
        boot.extend(delta(c).mean(axis=1).tolist())
    lo,mid,hi=np.percentile(boot,[2.5,50,97.5])
    half=None
    if len(d)>1:
        half=float(student_t.ppf(.975,len(d)-1)*d.std(ddof=1)/np.sqrt(len(d)))
    return dict(MeanDelta=float(d.mean()),ImageLow=float(lo),ImageMedian=float(mid),ImageHigh=float(hi),
                SeedLow=float(d.mean()-half) if half is not None else None,
                SeedHigh=float(d.mean()+half) if half is not None else None,
                SeedSD=float(np.std(d,ddof=1)) if half is not None else None,
                PositiveSeeds=int((d>0).sum()),NegativeSeeds=int((d<0).sum()),N=len(d),Draws=n)


def uncertainty(completed,folder,apply_rule=False):
    seeds=sorted(completed)
    if not seeds:
        print("No complete pairs for uncertainty analysis.")
        return
    ref=None
    tables=[]
    selected=[]
    for seed in seeds:
        pair=[]
        for variant in MODELS:
            obj,d=completed[seed][variant]
            with np.load(d/"dev500_counts.npz",allow_pickle=False) as f:
                ids,counts=f["indices"],f["counts"]
            if ids.shape!=(500,) or np.unique(ids).size!=500 or counts.shape!=(500,4) or counts.dtype.kind not in "iu":
                raise ValueError(f"Invalid dev500 file: {d}")
            sort=np.argsort(ids)
            if ref is None:
                ref=ids[sort]
            if not np.array_equal(ids[sort],ref):
                raise ValueError("Different dev500 image IDs across runs")
            if obj.get("metrics"):
                row=next(r for r in obj["metrics"] if r["Partition"]=="dev500")
                if counts.sum(0).tolist()!=[row[k] for k in ("TP","FP","FN","TN")]:
                    raise ValueError(f"Saved metrics do not match per-image counts: {d}")
            pair.append(counts[sort].astype(np.int64))
            selected.append(dict(Seed=seed,Variant=variant,Counts=str(d/"dev500_counts.npz")))
        tables.append(pair)
    r=paired_intervals(np.asarray(tables),RULE["bootstrap_replicates"])
    r["Seeds"]=" ".join(map(str,seeds))
    decision="descriptive_only"
    if apply_rule:
        decision="incomplete_or_different_seed_set"
        if seeds==RULE["seeds"]:
            accepted=(r["MeanDelta"]>=RULE["min_delta_dice"] and r["PositiveSeeds"]>=RULE["min_positive_pairs"]
                      and r["ImageLow"]>0 and r["SeedLow"]>0)
            decision="promotion_criterion_met" if accepted else "insufficient_evidence_to_promote"
    # Descriptive alert only. This leaves the original promotion criterion unchanged.
    alert = r["SeedHigh"] is not None and r["SeedHigh"]<0 and r["ImageHigh"]<0
    r["BothUpperBoundsNegative"]=bool(alert)
    if alert:
        print("WARNING: both conditional Dice intervals lie below zero. Review potential degradation.")
    r["Decision"]=decision
    write(folder/"dev500_uncertainty.csv",[r])
    write(folder/"counts_sources.csv",selected)
    print(f"dev500 C minus B: {r['MeanDelta']:+.4f} | paired image 95% [{r['ImageLow']:+.4f}, {r['ImageHigh']:+.4f}]")
    if r["SeedLow"] is not None:
        print(f"Paired seed t 95% [{r['SeedLow']:+.4f}, {r['SeedHigh']:+.4f}]")
    print("Positive seeds:",r["PositiveSeeds"],"/",r["N"],"|",decision)
    print("Separate conditional intervals. Image bootstrap does not account for shared fire events.")


def reserved(length,parts,ids):
    pool=np.setdiff1d(np.arange(length),np.concatenate([*parts,ids]))
    if len(pool)<500:
        return np.array([],dtype=np.int64)
    return np.sort(np.random.default_rng(330500).choice(pool,500,replace=False))


def protocol(args,flags,parts,ids,reserve):
    # Group by explicit protocol and scientific settings. Code hashes are provenance only.
    data_hash=hashlib.sha256(api.STATS_PATH.read_bytes())
    for a in (*parts,ids,reserve):
        data_hash.update(np.asarray(a,dtype="<i8").tobytes())
    desc=dict(version=PROTOCOL_VERSION,action=args.action,profile=args.profile,
              data=data_hash.hexdigest(),flags=flags,inference="FP32",torch=str(torch.__version__),
              gpu=torch.cuda.get_device_name(0),criterion=RULE)
    key=hashlib.sha256(json.dumps(desc,sort_keys=True).encode()).hexdigest()[:12]
    folder=OUT/(args.action+"_"+args.profile+"_"+key)
    if args.action=="run":
        for old in OUT.glob("run_*/protocol.json"):
            prior=json.loads(old.read_text(encoding="utf-8"))
            if prior["version"]==PROTOCOL_VERSION and prior["profile"]==args.profile and prior!=desc:
                raise SystemExit(f"Profile already locked at {old} with {prior['flags']}. Reuse these settings or set a separate --profile.")
    folder.mkdir(parents=True,exist_ok=True)
    if not (folder/"protocol.json").exists():
        (folder/"protocol.json").write_text(json.dumps(desc,indent=2),encoding="utf-8")
    np.savez(folder/"split_plan.npz",**dict(zip(fast.KEYS,parts)),dev500=ids,reserved_for_future=reserve)
    print("Protocol:",folder,flags,flush=True)
    return folder


def select_archived(v,seed,parts,prefer):
    paths=existing_paths(v,seed)
    if prefer!="newest":
        paths.sort(key=lambda item: (item[0].parent==ROOT/"models")!=(prefer=="local"))
    for path,split in paths:
        try:
            model,ck=restore(path,split,v,seed,parts)
        except (KeyError,ValueError,TypeError,RuntimeError,OSError,EOFError,pickle.UnpicklingError) as exc:
            print(f"WARNING: skipped {path} | {exc}")
            continue
        print(f"Chosen {v} seed {seed}: {path} | threshold {ck['selected_threshold']}",flush=True)
        return path,model,ck
    print(f"No compatible {v} seed {seed} found.")
    return None


def reference_scores(model,ck,ds,ids,name,path):
    pred=predict(model.cuda().eval(),ds,ids)
    threshold=float(ck["selected_threshold"])
    metrics,groups,_=api.summarize(pred,threshold)
    prev=next(g for g in groups if g["PreviousFireStatus"]=="previous_no_fire")
    model.cpu()
    return dict(Reference=name,Checkpoint=str(path),Threshold=threshold,AP=micro_ap(pred),
                PrevNoFireAP=previous_no_fire_ap(pred),PrevNoFireRecall=prev["Recall"] if prev["ActualFirePixels"] else None,**metrics)


def references(folder,dev,parts,seeds,prefer):
    rows=[]
    path=api.V4_MODEL_PATH
    if path.is_file():
        try:
            with np.load(api.V4_SPLIT_PATH,allow_pickle=False) as split:
                for k,expected in zip(("train_indices","validation_indices"),parts[:2]):
                    if not np.array_equal(split[k],expected):
                        raise ValueError("V4 split mismatch")
            ck=torch.load(path,map_location="cpu",weights_only=True)
            if ck.get("training_variant")!="more_data_v4" or not 0<float(ck["selected_threshold"])<1:
                raise ValueError("Unexpected V4 checkpoint")
            model=netmod.UNet(in_channels=12,out_channels=1)
            model.load_state_dict(ck["model_state_dict"],strict=True)
        except (KeyError,ValueError,TypeError,RuntimeError,OSError,EOFError,pickle.UnpicklingError) as exc:
            print(f"WARNING: V4 reference skipped {path}: {exc}")
        else:
            print("V4 reference:",path, "| variant",ck["training_variant"],"| threshold",ck["selected_threshold"])
            rows.append(reference_scores(model,ck,dev[1]["v5b"],dev[0],"V4",path))
    else:
        print("Missing optional V4 reference:",path)
    for s in seeds:
        result=select_archived("v5b",s,parts,prefer)
        if result:
            path,model,ck=result
            rows.append(reference_scores(model,ck,dev[1]["v5b"],dev[0],f"V5b archived seed {s}",path))
    if rows:
        target=folder/("references_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f")+".csv")
        write(target,rows)
        print("Historical checkpoints on dev500 at saved thresholds:",target)
        for r in rows:
            print(f"{r['Reference']}: Dice={r['Dice']:.4f} AP={r['AP']:.4f}")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["benchmark","existing","run","summary","legacy"])
    p.add_argument("--seeds",type=int,nargs="+",default=[42])
    p.add_argument("--storage",choices=["host","gpu"])
    p.add_argument("--precision",choices=["fp16","bf16"])
    p.add_argument("--channels-last",action="store_true")
    p.add_argument("--autotune",action="store_true")
    p.add_argument("--prefer",choices=["local","fast","newest"],default="local",
                   help="Prefer original models/ files, fast_runs files, or newest compatible timestamp")
    p.add_argument("--profile",default="main")
    p.add_argument("--repeat",action="store_true",help="Make another pair instead of skipping completed new seeds")
    p.add_argument("--cache-dir",type=Path,default=Path(os.getenv("LOCALAPPDATA",str(Path.home()/".cache")))/"FIRECOMMANDER")
    args=p.parse_args()
    if not re.fullmatch("[a-zA-Z0-9_-]{1,32}",args.profile):
        p.error("Invalid profile")
    if len(set(args.seeds))!=len(args.seeds) or any(s<0 or s>=2**32 for s in args.seeds):
        p.error("Use distinct seeds in [0, 2^32).")
    if args.action=="legacy":
        found=False
        for d in sorted((ROOT/"outputs"/"step32").glob("*_*")):
            if d.is_dir() and d.name.startswith(("existing_","run_")):
                found=True
                print("Step 32 |",d)
                uncertainty(latest_pairs(d,legacy=True),OUT/"legacy"/d.name)
        if not found:
            print("No step32 paired runs on disk.")
        return
    if args.action=="summary":
        for path in sorted(OUT.glob("*/protocol.json")):
            collect(path.parent)
        return
    if args.action=="run" and (args.storage is None or args.precision is None):
        p.error("For run specify --storage host or gpu and --precision fp16 or bf16.")
    sets,parts,cache=init_data(args)
    gc.collect()
    torch.cuda.empty_cache()
    free=torch.cuda.mem_get_info()[0]/2**30
    native=torch.cuda.is_bf16_supported(including_emulation=False)
    print(f"Free VRAM {free:.2f} GiB | native BF16 {native}")
    if args.precision=="bf16" and not native:
        raise SystemExit("Use --precision fp16 for this device.")
    if args.action=="benchmark":
        gpu=args.storage=="gpu" or (args.storage is None and free>=3.5)
        benchmark(sets["v5c"],parts[0],gpu,native and args.precision!="fp16",
                  OUT/"benchmarks"/datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
        return
    if args.storage=="gpu" and free<3.5 and args.action=="run":
        raise SystemExit("Less than 3.5 GiB free. Close GPU tasks or use --storage host for the whole profile.")
    dev=development(sets,parts,cache)
    reserve=reserved(len(sets["v5c"]),parts,dev[0])
    flags=dict(storage=args.storage,precision=args.precision,channels_last=args.channels_last,autotune=args.autotune)
    if args.action=="existing":
        flags=dict(protocol="archived_loss_selected",prefer=args.prefer,threshold="as_saved")
    folder=protocol(args,flags,parts,dev[0],reserve)
    if args.action=="existing":
        references(folder,dev,parts,args.seeds,args.prefer)
    elif not list(folder.glob("references_*.csv")):
        references(folder,dev,parts,[42,43,44],args.prefer)
    sources={str(Path(m.__file__).name):hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()
             for m in (api,toolkit,variants,fast,netmod,MOD("10_ndws_dataloader"))}
    sources[Path(__file__).name]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    completed=latest_pairs(folder)
    for s in args.seeds:
        if s in completed and args.action=="run" and not args.repeat:
            print("Skipping completed seed",s,"(use --repeat for an intentional new pair)")
            continue
        ready={}
        if args.action=="existing":
            ready={v:select_archived(v,s,parts,args.prefer) for v in MODELS}
            if not all(ready.values()):
                print(f"Seed {s}: skipped entire incompatible/missing pair. No training.")
                continue
        pair=folder/"pairs"/(datetime.now().strftime("%Y%m%d_%H%M%S_%f")+f"_{s}")
        for v in (MODELS if s%2==0 else MODELS[::-1]):
            gc.collect()
            torch.cuda.empty_cache()
            start=perf_counter()
            run=pair/v
            run.mkdir(parents=True)
            print("Output:",run,flush=True)
            if args.action=="existing":
                path,model,ck=ready.pop(v)
                source=str(path)
                model=model.cuda().eval()
                fitted=None
            else:
                source=str(run/"model.pth")
                model,ck,fitted=fit(v,s,sets[v],parts,flags,run)
            obj=measure(model,ck,sets,parts,dev,run)
            obj.update(variant=v,seed=s,flags=flags,source=source,training_seconds=fitted,
                       seconds=perf_counter()-start,pytorch=str(torch.__version__),gpu=torch.cuda.get_device_name(0))
            (run/"done.json").write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf-8")
            print(f"{v} seed={s} finished in {obj['seconds']/60:.2f} min")
            del model,ck
        tmp=pair/"pending.json"
        tmp.write_text(json.dumps(dict(seed=s,flags=flags,code=sources),indent=2),encoding="utf-8")
        tmp.replace(pair/"pair.json")
        collect(folder)
    print("Results:",folder)
    print("No eval.zarr use. Image IDs are disjoint, event independence unverified.")
    print("Threshold500 is tuned. Historical300 is reused. Dev500 is for research only.")


if __name__=="__main__":
    try:
        main()
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            raise SystemExit("CUDA memory exhausted. Close other tasks or use --storage host --profile host for all seeds.") from exc
        raise
