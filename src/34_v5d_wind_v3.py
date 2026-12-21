"""FIRECOMMANDER | Step 34. V5b versus V5d13 (raw direction encoded as sine and cosine).
Place in src beside 33_v5c_review_v2.py. Use one process at a time.
    python src/34_v5d_wind_v3.py check
    python src/34_v5d_wind_v3.py run --seeds 42 43 44 45 46
    python src/34_v5d_wind_v3.py control --seeds 42 43 44 45 46
    python src/34_v5d_wind_v3.py summary
Use the same train.zarr and cache as Step 33. Never mix results after a dataset change.
Reads completed B pairs from Step 33, preserving their splits, seeds, flags and thresholds.
No evaluation-set access. No spatial augmentation, previous mask is unchanged.
V5d13 is separate from the old 15-channel v5d of scripts 26/31.
"""
import shutil
import argparse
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
OUT = ROOT / "outputs" / "step34_v3"
# Increment for any scientific change to this script or imported training modules.
PROTOCOL_VERSION = "step34-wind13-v3"
PLANNED_SEEDS = (42,43,44,45,46)
RULE = dict(seeds=list(PLANNED_SEEDS), min_delta_dice=0.01, min_positive_pairs=4,
            both_lower_bounds_above_zero=True, bootstrap_replicates=2000,
            primary="dev500", scope="Step 33 V5b vs Step 34 V5d13")
MODELS = ("v5b", "v5d13")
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


def cpu_loader(ds, ids):
    from torch.utils.data import DataLoader, Subset
    return DataLoader(Subset(ds, ids.tolist()), batch_size=8, shuffle=False,
                      num_workers=0, pin_memory=True)


def in_vram(ds, ids, channels):
    # Transfer only training data, in chunks. No simultaneous full V5b/V5d13 copies.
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
        self.net = netmod.UNet(in_channels=CHANNELS[v], out_channels=1).cuda()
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
    planes = in_vram(ds,ids,CHANNELS[v]) if flags["storage"]=="gpu" else None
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
    ck = dict(model_state_dict=model.state_dict(),variant=v,seed=seed,input_channels=CHANNELS[v],
              best_epoch=best_epoch,best_stop_dice=best,selected_threshold=threshold,
              bn_updated=True,positive_weight=api.POS_WEIGHT,flags=flags,
              feature_encoding="prev_raw_th_sin_cos",shuffled_direction=(v==CONTROL),
              channel_names=NAMES, wind_unit="degrees", wind_missing="zero_pair", protocol=CONTROL_VERSION if v==CONTROL else PROTOCOL_VERSION)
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
        if label=="dev500" and hasattr(ds,"real_wind"):
            sectors=sector_table(images,ds,ids,cutoff,int(ck["seed"]),variant)
            if any(sum(x[k] for x in sectors)!=g[k] for k in ("TP","FP","FN")):
                raise ValueError("Invalid wind sector counts")
            write(run/"sectors.csv",sectors)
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
            row[key+"_B"],row[key+"_D"] = b[key],c[key]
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
        "V5b results and thresholds are reused unchanged from Step 33.\n"
        "Previous-no-fire average precision pools valid pixels where previous == 0. "
        "Missing older values are left blank, not imputed.\n"
        "Distance bins are exploratory. Delta = V5d13 minus V5b. Intervals are unadjusted "
        "paired t intervals over seeds, conditional on these images. Undefined values are excluded in pairs. "
        "Distance is a diagnostic only. V5d13 keeps the previous-fire mask unchanged.\n"
        "Only the overall dev500 Dice rule determines promotion in new runs. "
        "Failure to meet it does not establish equivalence or inferiority. "
        "Image intervals do not correct for event clusters.\n"
        "Reserved indices in split_plan.npz are excluded. Keep them untouched for one final confirmation.\n"
        "Multiple comparisons share dev500 and B. Intervals are exploratory, without family-wise correction.\n"
        "Control: real minus shuffled D13, one fixed derangement per split, both direction channels together, speed unchanged. "
        "This tests location-specific direction alignment, including its relations to other features, not causation.\n"
        "Sectors use real wind at the nearest observed previous fire pixel. Downwind cosine >=0.5, upwind <=-0.5. "
        "Centroid movement may reflect observation gaps, multiple fires, or extinguished areas. "+ASSUMPTION+"\n"
        "If D13 misses the rule, retain B. Investigate directional changes as exploratory diagnostics only.\n"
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
            c,cs = desc([r[key+"_D"] for r in supported])
            delta,sd = desc([r["Delta"+key] for r in supported])
            summary.append(dict(Partition=label,Metric=key,PairedSeeds=len(supported),
                       V5bMean=b,V5bSD=bs,V5d13Mean=c,V5d13SD=cs,DeltaDminusB=delta,DeltaSD=sd))
            if label=="dev500" and delta is not None:
                print(f"{key:18} B={b:.4f} D={c:.4f} D-B={delta:+.4f}",flush=True)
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
                rec[field+"B"],rec[field+"D"] = b,c
                diff=[z[q,"v5d13"]-z[q,"v5b"] for q in ok]
                stats=describe_delta(diff)
                rec["Delta"+field]=stats["Mean"]
                if field in ("Recall","Precision"):
                    for item in ("SD","SE","Low95","High95"):
                        rec["Delta"+field+item]=stats[item]
                    for q in seeds:
                        bin_pairs.append(dict(Partition=label,Bin=name,Seed=q,Metric=field,
                                              V5b=z[q,"v5b"],V5d13=z[q,"v5d13"],
                                              Delta=z[q,"v5d13"]-z[q,"v5b"] if q in ok else None))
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
    for side,v,color in ((-1,"B","#1c627e"),(1,"D","#b54e22")):
        x = np.arange(len(subset)) + side*.19
        axes[0].bar(x,[r["Dice_"+v] for r in subset],.36,color=color,label=("V5b" if v=="B" else "V5d13"))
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
    fig.suptitle("FIRECOMMANDER   /   V5b and V5d13   /   500 development images",weight="bold")
    fig.savefig(folder/"dev500.png",dpi=170)
    plt.close(fig)


def latest_pairs(folder,models=MODELS):
    records={}
    for file in sorted(folder.glob("pairs/*/pair.json")):
        meta=json.loads(file.read_text(encoding="utf-8"))
        pair={}
        for v in models:
            d=file.parent/v
            obj=json.loads((d/"done.json").read_text(encoding="utf-8"))
            if obj["variant"]!=v or obj["seed"]!=meta["seed"] or obj["flags"]!=meta["flags"]:
                raise ValueError(f"Inconsistent pair: {file}")
            pair[v]=(obj,d)
        records[int(meta["seed"])]=pair
    return {k:r for k,r in sorted(records.items()) if all(v in r for v in models)}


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


def uncertainty(completed,folder,apply_rule=False,models=MODELS):
    seeds=sorted(completed)
    if not seeds:
        print("No complete pairs for uncertainty analysis.")
        return
    ref=None
    tables=[]
    selected=[]
    for seed in seeds:
        pair=[]
        for variant in models:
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
    r["Contrast"]=models[1]+" minus "+models[0]
    r["Multiplicity"]="Exploratory, unadjusted, shared dev500 and B across experiments"
    r["Decision"]=decision
    write(folder/"dev500_uncertainty.csv",[r])
    write(folder/"counts_sources.csv",selected)
    print(f"dev500 {r['Contrast']}: {r['MeanDelta']:+.4f} | paired image 95% [{r['ImageLow']:+.4f}, {r['ImageHigh']:+.4f}]")
    if r["SeedLow"] is not None:
        print(f"Paired seed t 95% [{r['SeedLow']:+.4f}, {r['SeedHigh']:+.4f}]")
    print("Positive seeds:",r["PositiveSeeds"],"/",r["N"],"|",decision)
    print("Separate conditional intervals. Image bootstrap does not account for shared fire events.")


def reserved(length,parts,ids):
    pool=np.setdiff1d(np.arange(length),np.concatenate([*parts,ids]))
    if len(pool)<500:
        return np.array([],dtype=np.int64)
    return np.sort(np.random.default_rng(330500).choice(pool,500,replace=False))


BASE = ROOT / "outputs" / "step33" / "run_main_454513a2c612"
CHANNELS = {"v5b": 12, "v5d13": 13, "v5d13s":13}
ORIGINAL = ["PrevFireMask","NDVI","elevation","erc","pdsi","population","pr","sph","th","tmmn","tmmx","vs"]
NAMES = ORIGINAL[:8] + ["th_sin", "th_cos"] + ORIGINAL[9:]
FLAGS = dict(storage="gpu", precision="bf16", channels_last=True, autotune=True)


# A review threshold for this experiment, not a property of NDWS.
MAX_UNEXPLAINED_FRACTION=0.01
BOUNDARY_EPS_DEG=1e-4


def th_settings(a):
    attrs=getattr(a,"attrs",{})
    unit=str(attrs.get("units",attrs.get("unit",""))).lower().strip()
    missing={-1.0}  # Preserve the explicit convention of v2.
    ambiguous=[]
    for key in ("missing_value","_FillValue","nodata","no_data_value"):
        for val in np.asarray(attrs.get(key,[])).ravel():
            try:
                val=float(val)
            except (ValueError,TypeError):
                continue
            if np.isfinite(val):
                if 0<=val<=360:
                    ambiguous.append(val)
                else:
                    missing.add(val)
    # A Zarr storage default (often 0) is not itself a missing-data declaration.
    return dict(unit=unit,fills=sorted(missing),ambiguous=sorted(set(ambiguous)),
                storage_fill=str(getattr(a,"fill_value",None)),
                scale=str(attrs.get("scale_factor",1)),offset=str(attrs.get("add_offset",0)),
                tolerance=BOUNDARY_EPS_DEG,max_unknown_fraction=MAX_UNEXPLAINED_FRACTION)


def classify(raw,fills):
    x=np.asarray(raw,dtype=np.float64)
    finite=np.isfinite(x)
    fill=np.isin(x,fills)&finite
    outside=finite & ~fill & ((x<0)|(x>360))
    edge=outside & (x>=-BOUNDARY_EPS_DEG) & (x<=360+BOUNDARY_EPS_DEG)
    other=outside & ~edge
    good=finite & ~fill & ~other
    return x,good,fill,edge,other


def encoded(x,good):
    # Clamp only roundoff at a boundary. Invalid values NEVER become angles.
    clean=np.clip(np.where(good,x,0.0),0.,360.)
    a=np.deg2rad(np.where(clean==360,0.,clean))
    return np.stack((np.sin(a)*good,np.cos(a)*good),axis=-3).astype(np.float32)


def encode(raw,fills=(-1.,)):
    x,good,*_=classify(raw,fills)
    return encoded(x,good)


def audit_th(a,ids,values,label,settings):
    finite_min,finite_max=np.inf,-np.inf
    low,high=np.inf,-np.inf
    total=missing=nonfinite=fill_count=edge_count=unknown=affected=0
    examples=[]
    for j in range(0,len(ids),128):
        group=ids[j:j+128]
        raw=fast.block_read(a,group)
        if raw.shape!=(len(group),64,64):
            raise ValueError("Unexpected th shape")
        x,good,fill,edge,other=classify(raw,settings["fills"])
        values[j:j+len(group)]=encoded(x,good)
        finite=np.isfinite(x)
        if finite.any():
            finite_min=min(finite_min,float(x[finite].min()))
            finite_max=max(finite_max,float(x[finite].max()))
        if good.any():
            low=min(low,max(0.,float(x[good].min())))
            high=max(high,min(360.,float(x[good].max())))
        total+=int(x.size)
        missing+=int((~good).sum())
        nonfinite+=int((~finite).sum())
        fill_count+=int(fill.sum())
        edge_count+=int(edge.sum())
        unknown+=int(other.sum())
        affected+=int(other.any(axis=(1,2)).sum())
        if len(examples)<10 and other.any():
            for k in np.flatnonzero(other)[:10]:
                ii,r,c=np.unravel_index(k,x.shape)
                val=float(x[ii,r,c])
                if all(v["value"]!=val for v in examples):
                    examples.append(dict(id=int(group[ii]),row=int(r),col=int(c),value=val))
                if len(examples)==10:
                    break
    report=dict(label=label,settings=settings,total=total,nonfinite=nonfinite,declared_or_minus1=fill_count,
                near_boundary=edge_count,unknown=unknown,affected_images=affected,missing=missing,
                unknown_fraction=unknown/total,examples=examples,
                raw_min=finite_min if np.isfinite(finite_min) else None,
                raw_max=finite_max if np.isfinite(finite_max) else None,
                low=low if np.isfinite(low) else None,high=high if np.isfinite(high) else None)
    problems=[]
    u=settings["unit"]
    if u and u not in ("deg","degrees","degree","°","degrees_true","degree_true","degrees_north",
                       "degrees clockwise from north","degrees clockwise from true north"):
        problems.append("unexpected unit "+u)
    try:
        if float(settings["scale"])!=1 or float(settings["offset"])!=0:
            problems.append("packed values require scale/offset verification")
    except ValueError:
        problems.append("non-numeric scale or offset")
    if settings["ambiguous"]:
        problems.append("explicit missing-value code inside 0..360")
    if high<=2*np.pi or low>=high:
        problems.append("no usable degree range, possibly radians or normalized values")
    if unknown>MAX_UNEXPLAINED_FRACTION*total:
        problems.append("more than 1% unexplained out-of-range values")
    report["problems"]=problems
    return report


def report_th(report,identity):
    path=OUT/"diagnostics"/("th_"+identity+".json")
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    print(f"TH AUDIT {report['label']} raw=[{report['raw_min']}, {report['raw_max']}] "
          f"units={report['settings']['unit'] or 'absent'} fill/-1={report['declared_or_minus1']} "
          f"nonfinite={report['nonfinite']} edge={report['near_boundary']} "
          f"unknown={report['unknown']}/{report['total']} ({report['unknown_fraction']:.6%}) "
          f"affected_images={report['affected_images']}")
    if report["examples"]:
        print("TH EXAMPLES (id,row,col,value):",report["examples"][:5])
    print("TH REPORT:",path,flush=True)
    if report["problems"]:
        raise SystemExit("TH REVIEW REQUIRED: "+" | ".join(report["problems"])+". No training started.")
    if report["unknown"]:
        print("TH WARNING: sparse out-of-range pixels encoded as missing (0,0). Check TH REPORT before training.")


def selftest():
    z=encode(np.array([[0,90,180,270,360,np.nan,-1,359,1.]]))
    np.testing.assert_allclose(z[:,0,:7],[[0,1,0,-1,0,0,0],[1,0,-1,0,1,0,0]],atol=1e-6)
    if not np.linalg.norm(z[:,0,7]-z[:,0,8])<.035:
        raise RuntimeError("Circular wrap check failed")
    z=encode(np.array([[361.,-9999.,-10.,360.00003,-.00001,np.inf]]))
    np.testing.assert_allclose(z[:,0,:],[[0,0,0,0,0,0],[0,0,0,1,1,0]],atol=1e-6)
    print("PASS: cardinal angles, missing values, 359/1 degree wrap.")


SHUFFLE_SEED = 777
CONTROL = "v5d13s"
CONTROL_VERSION = "wind13s-split-derangement-777-v1"
ASSUMPTION = "Unverified north-up grid, columns east, rows south, th clockwise FROM north."
SECTORS = ("downwind","crosswind","upwind","unavailable")


def donors(groups):
    """Same deterministic derangement per partition for every training seed."""
    result = {}
    for k, group in enumerate(groups):
        ids = np.sort(np.asarray(group, dtype=np.int64))
        if len(ids)<2 or len(np.unique(ids))!=len(ids) or set(ids).intersection(result):
            raise ValueError("Need disjoint unique split IDs and at least two samples per split.")
        rng=np.random.default_rng([SHUFFLE_SEED,k])
        for _ in range(1000):
            perm=rng.permutation(ids)
            if (perm!=ids).all():
                break
        else:
            raise RuntimeError("Derangement failed")
        result.update(zip(ids.tolist(),perm.tolist()))
    return result


def wind_planes(cached, ids, folder, label):
    # Step 30 cache path already includes Zarr metadata, source, statistics and loader identity.
    a=cached.dataset["th"]
    settings=th_settings(a)
    unit=settings["unit"]
    identity=hashlib.sha256(b"th-sincos-raw-v3"+ids.astype("<i8").tobytes()+
                            json.dumps(settings,sort_keys=True).encode()).hexdigest()[:16]
    stem=folder/("wind13_"+identity)
    file,info=stem.with_suffix(".npy"),stem.with_suffix(".json")
    if not (file.exists() and info.exists()):
        values=np.empty((len(ids),2,64,64),np.float32)
        report=audit_th(a,ids,values,label,settings)
        report_th(report,identity)
        meta=dict(key=identity,low=report["low"],high=report["high"],missing=report["missing"],
                  digest=hashlib.sha256(values).hexdigest(),audit=report)
        tmp=stem.with_suffix(".partial.npy")
        np.save(tmp,values,allow_pickle=False)
        tmp.replace(file)
        tmp=stem.with_suffix(".partial.json")
        tmp.write_text(json.dumps(meta),encoding="utf-8")
        tmp.replace(info)
        print("Created wind cache:",file)
    else:
        meta=json.loads(info.read_text(encoding="utf-8"))
        values=np.load(file,allow_pickle=False)
        print("Reusing wind cache:",file)
        report_th(meta["audit"],identity)
    if (meta["key"]!=identity or values.shape!=(len(ids),2,64,64) or values.dtype!=np.float32
        or hashlib.sha256(values).hexdigest()!=meta["digest"]):
        raise ValueError(f"Invalid wind cache: {file}")
    print(f"{label} th: {meta['low']:.2f}..{meta['high']:.2f} deg, missing={meta['missing']}, units={unit or 'absent'}")
    if meta["missing"]:
        print("WARNING: missing th -> (0,0). Missingness differs from V5b and moves with shuffled tiles.")
    for j in np.linspace(0,len(ids)-1,8,dtype=int):
        np.testing.assert_allclose(values[j],encode(a[int(ids[j])],settings["fills"]),atol=1e-6,rtol=0)
    return values,meta


class Wind13:
    def __init__(self,cached,ids,label,folder):
        self.cached=cached
        ids=np.sort(np.asarray(ids,dtype=np.int64))
        if len(ids)!=len(cached.lookup) or any(cached.lookup[int(i)]!=j for j,i in enumerate(ids)):
            raise ValueError("Wind/cache row mismatch")
        values,self.meta=wind_planes(cached,ids,folder,label)
        self.wind=torch.from_numpy(values)
        self.mapping=None

    def shuffled(self,mapping):
        from copy import copy
        ds=copy(self)
        ds.mapping=mapping
        return ds

    def __len__(self):
        return len(self.cached)

    def real_wind(self,index):
        return self.wind[self.cached.lookup[int(index)]].numpy()

    def __getitem__(self,index):
        i=int(index)
        x,y,m=self.cached[i]
        donor=i if self.mapping is None else self.mapping[i]
        w=self.wind[self.cached.lookup[donor]]
        return torch.cat((x[:8],w,x[9:]),dim=0),y,m,x[0].clone()


def centroid_shift(prev, target, valid, wind):
    # Restrict both centroids to common observed support. x right, y down.
    visible=(prev!=-1)&valid
    old=(prev==1)&visible
    new=target&visible
    if min(old.sum(),new.sum())<5:
        return "small_or_unknown"
    shift=(np.argwhere(new).mean(0)-np.argwhere(old).mean(0))[::-1]
    length=np.linalg.norm(shift)
    if length<.5:
        return "small_shift"
    known=np.any(wind!=0,axis=0)
    if not known.any():
        return "missing_wind"
    u,v=wind[:,known].mean(1,dtype=np.float64)
    R=np.hypot(u,v)
    if R<.1:
        return "ambiguous_direction"
    return shift/length,np.array([-u,v])/R,R


def alignment(ds,train_ids,folder):
    from collections import Counter
    exclude=Counter()
    shifts,winds,strength=[],[],[]
    for i in train_ids:
        row=ds.cached.data[ds.cached.lookup[int(i)]]
        item=centroid_shift(row[0],row[12]>.5,row[13]>.5,ds.real_wind(i))
        if isinstance(item,str):
            exclude[item]+=1
        else:
            s,w,r=item
            shifts.append(s)
            winds.append(w)
            strength.append(r)
    rec=dict(Scope="train_only",TrainN=len(train_ids),Used=len(shifts),Assumption=ASSUMPTION,
             Excluded=json.dumps(exclude),MinFirePixels=5,MinShift=.5,MinResultant=.1)
    print("TRAIN-ONLY CENTROID DIAGNOSTIC.",ASSUMPTION)
    if len(shifts)>=2:
        S,W=np.asarray(shifts),np.asarray(winds)
        rng=np.random.default_rng(340777)
        n=len(W)
        real=float(np.einsum("ij,ij->",S,W)/n)
        draws=np.array([np.einsum("ij,ij->",S,W[rng.permutation(n)])/n for _ in range(2000)])
        lo,hi=np.percentile(draws,[2.5,97.5])
        rec.update(CosReal=real,NullMean=float(draws.mean()),Delta=float(real-draws.mean()),
                   NullP025=float(lo),NullP975=float(hi),Permutations=len(draws),
                   MedianWindResultant=float(np.median(strength)),CosIfThIsTo=-real)
        print(f"Used {n}/{len(train_ids)} | cos={real:.4f} | shuffled mean={draws.mean():.4f} "
              f"| shuffle reference [{lo:.4f}, {hi:.4f}] | median R={np.median(strength):.3f}")
    else:
        print("Too few eligible tiles for an alignment comparison.")
    print("Excluded:",dict(exclude),"| centroid movement is a proxy only. No selection threshold.")
    write(folder/"wind_alignment_train.csv",[rec])


def sector_codes(prev, wind):
    # Exploratory nearest previous active pixel, using its REAL wind in every arm.
    # Equidistant origins use scipy's returned nearest pixel. No event matching.
    code=np.full(prev.shape,3,np.int8)
    if np.any(prev==1):
        dist,at=distance_transform_edt(prev!=1,return_indices=True)
        y,x=np.indices(prev.shape)
        u,v=wind[:,at[0],at[1]]
        ok=(prev==0)&((u!=0)|(v!=0))
        cos=(-(x-at[1])*u+(y-at[0])*v)/np.maximum(dist,1)
        code[ok]=1
        code[ok&(cos>=.5)]=0
        code[ok&(cos<=-.5)]=2
    code[prev!=0]=-1
    return code


def sector_table(images,real_ds,ids,t,seed,variant):
    totals=np.zeros((4,4),dtype=np.int64)
    for i,(scores,actual,prev) in zip(ids,images):
        row=real_ds.cached.data[real_ds.cached.lookup[int(i)]]
        tags=sector_codes(row[0],real_ds.real_wind(i))[row[13]>.5]
        if not np.array_equal(tags>=0,prev==0):
            raise ValueError("Sector alignment error")
        pred=scores>=t
        for j,flag in enumerate((pred&actual,pred&~actual,~pred&actual,~pred&~actual)):
            totals[:,j]+=np.bincount(tags[(tags>=0)&flag],minlength=4)
    rows=[]
    for name,(tp,fp,fn,tn) in zip(SECTORS,totals.tolist()):
        rows.append(dict(Model=variant,Seed=seed,Sector=name,TP=tp,FP=fp,FN=fn,TN=tn,
                         Precision=tp/(tp+fp) if tp+fp else None,Recall=tp/(tp+fn) if tp+fn else None,
                         FPR=fp/(fp+tn) if fp+tn else None))
    return rows


def extra_tests():
    groups=[np.arange(j,j+7) for j in (0,7,14,21,28)]
    mp=donors(groups)
    if mp!=donors(groups) or any({mp[i] for i in g}!=set(g) or any(mp[i]==i for i in g) for g in groups):
        raise RuntimeError("Cross-split or identity permutation")
    prev=np.zeros((9,9))
    prev[2,2:7]=1
    target=np.roll(prev,2,axis=0)>0
    wind=encode(np.zeros_like(prev))
    s,w,r=centroid_shift(prev,target,np.ones_like(target),wind)
    np.testing.assert_allclose(s@w,1)
    tags=sector_codes(prev,wind)
    np.testing.assert_equal(tags[[0,5,2],[4,4,7]],[2,0,1])
    np.testing.assert_equal(sector_codes(prev,encode(np.full_like(prev,90)))[2,[0,8]],[0,2])
    print("PASS: split-local shuffle, no fixed points, centroid and direction signs under stated assumptions.")


def data(cache_dir):
    global torch,api,netmod,fast
    torch=MOD("torch")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise SystemExit("This Step 33 comparison requires CUDA with native BF16.")
    api,netmod,fast=map(MOD,("28_train_unet_v5b","11_unet_model","30_fast_ndws"))
    loader=MOD("10_ndws_dataloader")
    if list(loader.INPUT_CHANNELS)!=ORIGINAL:
        raise ValueError("Unexpected channel order in step 10")
    source=loader.NDWSDataset(api.TRAIN_PATH,api.STATS_PATH)
    parts,ids=fast.splits(api,len(source))
    dev=extra_ids(len(source),parts)
    reserve=reserved(len(source),parts,dev)
    plan=dict(zip(fast.KEYS,parts),dev500=dev,reserved_for_future=reserve)
    arrays={k:source.dataset[k] for k in ORIGINAL+["FireMask"]}
    path=cache_dir/fast.cache_key(api,loader,ids,arrays)
    sub=path/("step32_dev500_"+hashlib.sha256(dev.tobytes()).hexdigest()[:16])
    print("Using Step 33 cache:",path)
    def get(folder,group,checks,label):
        refs={int(i):source[int(i)] for i in checks}
        cache=fast.prepare(source,arrays,group,refs,folder,False)
        ds=Wind13(cache,group,label,folder)
        for i in checks:
            x,y,m=cache[int(i)]
            X,Y,M,P=ds[int(i)]
            if not (X.shape==(13,64,64) and torch.equal(X[:8],x[:8]) and torch.equal(X[10:],x[9:])
                    and torch.equal(Y,y) and torch.equal(M,m) and torch.equal(P,x[0]) and torch.isfinite(X).all()):
                raise ValueError("Channel parity check failed")
        return {"v5d13":ds}
    sets=get(path,ids,[i for p in parts for i in (p[0],p[-1])],"V5 pool")
    dsets=get(sub,dev,dev[::25],"dev500")
    with torch.inference_mode():
        batch=torch.stack([sets["v5d13"][int(i)][0] for i in parts[0][:8]])
        net=netmod.UNet(in_channels=13,out_channels=1).cuda().eval()
        result=net(batch.cuda())
        if result.shape!=(8,1,64,64) or not torch.isfinite(result).all():
            raise ValueError("Failed 13-channel forward pass")
    print("PASS: unchanged inputs, targets and masks. CUDA forward 8 x 13 x 64 x 64.")
    return sets,parts,(dev,dsets),plan


def verify_base(base,plan,parts,dev):
    # Match the recorded digest, even if the source was renamed locally.
    candidates=list(Path(__file__).parent.glob("33*.py"))
    spec=json.loads((base/"protocol.json").read_text(encoding="utf-8"))
    h=hashlib.sha256(api.STATS_PATH.read_bytes())
    for a in (*parts,dev,plan["reserved_for_future"]):
        h.update(np.asarray(a,dtype="<i8").tobytes())
    for k,v in dict(action="run",flags=FLAGS,version="step33-v1",data=h.hexdigest(),
                    inference="FP32",torch=str(torch.__version__),gpu=torch.cuda.get_device_name(0)).items():
        if spec.get(k)!=v:
            raise ValueError(f"Step 33 protocol mismatch: {k}")
    with np.load(base/"split_plan.npz",allow_pickle=False) as old:
        for k,v in plan.items():
            if not np.array_equal(old[k],v):
                raise ValueError("Step 33 split mismatch: "+k)
    pairs=latest_pairs(base,("v5b",))
    refs={}
    for seed in PLANNED_SEEDS:
        if seed not in pairs:
            raise ValueError(f"Missing Step 33 pair for seed {seed}")
        obj,d=pairs[seed]["v5b"]
        if obj["flags"]!=FLAGS:
            raise ValueError("Step 33 training flags differ")
        meta=json.loads((d.parent/"pair.json").read_text(encoding="utf-8"))
        recorded=[digest for name,digest in meta["code"].items() if name.startswith("33") and name.endswith(".py")]
        if len(recorded)!=1 or not any(hashlib.sha256(p.read_bytes()).hexdigest()==recorded[0] for p in candidates):
            raise ValueError("Step 33 source unavailable or changed. Restore the matching 33*.py used for this baseline.")
        for module in (api,netmod,fast,MOD("10_ndws_dataloader")):
            p=Path(module.__file__)
            if meta["code"].get(p.name)!=hashlib.sha256(p.read_bytes()).hexdigest():
                raise ValueError(f"Step 33 source drift for {p.name}. Check the original file, including line endings.")
        with np.load(d/"dev500_counts.npz",allow_pickle=False) as f:
            counts=f["counts"]
            row=next(r for r in obj["metrics"] if r["Partition"]=="dev500")
            if not np.array_equal(dev,f["indices"]) or counts.shape!=(500,4) or counts.sum(0).tolist()!=[row[k] for k in ("TP","FP","FN","TN")]:
                raise ValueError("Invalid Step 33 dev500 counts")
        print(f"V5b seed {seed} dev500 positives={row['TP']+row['FN']} PrevNoFireAP={row.get('PrevNoFireAP')}")
        refs[seed]=d
    print("PASS: all five matched Step 33 V5b baselines, source hashes, splits and settings.")
    return refs,spec


def baseline_extras(ref,dev,seed,folder):
    # Optional replay for spatial breakdown only. Step 33 aggregate scores stay unchanged.
    info=json.loads((ref/"done.json").read_text(encoding="utf-8"))
    row=next(r for r in info["metrics"] if r["Partition"]=="dev500")
    path=ref/"model.pth"
    if not path.exists():
        print("B checkpoint missing. Skipping optional V5b directional breakdown:",path)
        return
    ck=torch.load(path,map_location="cpu",weights_only=True)
    if (ck["variant"]!="v5b" or ck["seed"]!=seed or ck["input_channels"]!=12 or
        ck["selected_threshold"]!=row["Threshold"] or not ck["bn_updated"] or ck["flags"]!=FLAGS):
        raise ValueError("Mismatched V5b model.pth")
    net=netmod.UNet(in_channels=12,out_channels=1)
    net.load_state_dict(ck["model_state_dict"])
    net=net.cuda().to(memory_format=torch.channels_last).eval()
    ds=dev[1]["v5d13"]
    images=predict(net,api.V5bDataset(ds.cached),dev[0])
    _,_,individual=api.summarize(images,row["Threshold"])
    with np.load(ref/"dev500_counts.npz",allow_pickle=False) as old:
        if not np.array_equal(old["counts"],individual):
            print("WARNING: V5b per-image counts differ on replay. Omitting its optional direction table.")
            return
    write(folder/"sectors.csv",sector_table(images,ds,dev[0],row["Threshold"],seed,"v5b"))
    if row.get("PrevNoFireAP") is None:
        row["PrevNoFireAP"]=previous_no_fire_ap(images)
        (folder/"done.json").write_text(json.dumps(info,allow_nan=False,indent=2),encoding="utf-8")
        print("Backfilled missing dev500 B subgroup AP in Step 34 copy only.")


def train_one(v,seed,sets,parts,dev,run):
    gc.collect()
    torch.cuda.empty_cache()
    if torch.cuda.mem_get_info()[0]/2**30<3.5:
        raise SystemExit("Less than 3.5 GiB free. Close other GPU tasks and rerun.")
    start=perf_counter()
    run.mkdir(parents=True,exist_ok=True)
    model,ck,seconds=fit(v,seed,sets[v],parts,FLAGS,run)
    obj=measure(model,ck,sets,parts,dev,run)
    obj.update(variant=v,seed=seed,flags=FLAGS,source=str(run/"model.pth"),
               training_seconds=seconds,seconds=perf_counter()-start,
               pytorch=str(torch.__version__),gpu=torch.cuda.get_device_name(0))
    tmp=run/"pending.json"
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding="utf-8")
    tmp.replace(run/"done.json")
    print(f"{v} seed={seed} completed in {obj['seconds']/60:.2f} min")


def summaries(folder):
    collect(folder)
    pairs=latest_pairs(folder)
    checks={}
    direction=[]
    for seed,info in pairs.items():
        for obj,d in info.values():
            if (d/"sectors.csv").is_file():
                with (d/"sectors.csv").open(encoding="utf-8") as f:
                    direction.extend(csv.DictReader(f))
        loc=folder/CONTROL_VERSION/str(seed)
        if (loc/"done.json").is_file():
            ctrl=json.loads((loc/"done.json").read_text(encoding="utf-8"))
            if ctrl["seed"]!=seed or ctrl["variant"]!=CONTROL or ctrl["flags"]!=FLAGS:
                raise ValueError("Wrong control metadata")
            checks[seed]={CONTROL:(ctrl,loc),"v5d13":info["v5d13"]}
            with (loc/"sectors.csv").open(encoding="utf-8") as f:
                direction.extend(csv.DictReader(f))
    write(folder/"wind_sectors_dev500.csv",direction)
    if not checks:
        return
    out=folder/CONTROL_VERSION
    uncertainty(checks,out,apply_rule=False,models=(CONTROL,"v5d13"))
    metrics=[]
    for seed,q in checks.items():
        sh,real=[next(r for r in q[v][0]["metrics"] if r["Partition"]=="dev500")
                 for v in (CONTROL,"v5d13")]
        for k in FIELDS:
            x,y=sh.get(k),real.get(k)
            metrics.append(dict(Seed=seed,Metric=k,Aligned=y,Shuffled=x,
                                AlignedMinusShuffled=y-x if None not in (x,y) else None))
    write(out/"wind_control_seeds.csv",metrics)
    write(out/"wind_control_summary.csv",[dict(Metric=k,**describe_delta(
          [r["AlignedMinusShuffled"] for r in metrics if r["Metric"]==k and r["AlignedMinusShuffled"] is not None]))
          for k in FIELDS])
    print("Control is exploratory. Same speed, one fixed direction permutation per split.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("check","run","control","summary","selftest"))
    p.add_argument("--seeds",nargs="+",type=int,choices=PLANNED_SEEDS,default=list(PLANNED_SEEDS))
    p.add_argument("--baseline",type=Path,default=BASE)
    p.add_argument("--cache-dir",type=Path,default=Path(os.getenv("LOCALAPPDATA",str(Path.home()/".cache")))/"FIRECOMMANDER")
    args=p.parse_args()
    if len(set(args.seeds))!=len(args.seeds):
        p.error("Duplicate seed")
    if args.action=="summary":
        for path in sorted(OUT.glob("run_*/protocol.json")):
            summaries(path.parent)
        return
    selftest()
    extra_tests()
    if args.action=="selftest":
        return
    if not (args.baseline/"protocol.json").exists():
        raise SystemExit(f"Step 33 results missing at {args.baseline}. Use --baseline PATH.")
    sets,parts,dev,plan=data(args.cache_dir)
    refs,spec=verify_base(args.baseline,plan,parts,dev[0])
    source=Path(__file__)
    code={source.name:hashlib.sha256(source.read_bytes()).hexdigest()}
    mapping=donors([*parts,dev[0]])
    sets[CONTROL]=sets["v5d13"].shuffled(mapping)
    dev[1][CONTROL]=dev[1]["v5d13"].shuffled(mapping)
    for group,bundle in zip([*parts,dev[0]],[sets]*4+[dev[1]]):
        for i in group[:5]:
            x,y,m,pr=bundle["v5d13"][int(i)]
            X,Y,M,P=bundle[CONTROL][int(i)]
            if not (torch.equal(x[:8],X[:8]) and torch.equal(x[10:],X[10:]) and torch.equal(y,Y)
                    and torch.equal(m,M) and torch.equal(pr,P)
                    and np.array_equal(X[8:10].numpy(),bundle["v5d13"].real_wind(mapping[int(i)]))):
                raise ValueError("Direction shuffle parity failed")
    cfg=dict(version=PROTOCOL_VERSION,baseline=spec,criterion=RULE,flags=FLAGS,
             reference_pairs={str(s):d.parent.name for s,d in refs.items()},channels=NAMES,
             control=CONTROL_VERSION,control_seed=SHUFFLE_SEED,orientation_assumption=ASSUMPTION,
             wind=[a["v5d13"].meta for a in [sets,dev[1]]],
             mapping_hash=hashlib.sha256(np.asarray(sorted(mapping.items()),dtype="<i8").tobytes()).hexdigest())
    key=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()[:12]
    folder=OUT/("run_main_"+key)
    folder.mkdir(parents=True,exist_ok=True)
    print("Output:",folder,flush=True)
    protocol_file=folder/"protocol.json"
    if protocol_file.exists() and json.loads(protocol_file.read_text(encoding="utf-8"))["code"]!=code:
        raise SystemExit("Step 34 source changed. Use the original script or bump PROTOCOL_VERSION for a new experiment.")
    protocol_file.write_text(json.dumps(dict(cfg,code=code),indent=2),encoding="utf-8")
    np.savez(folder/"split_plan.npz",**plan)
    write(folder/"wind_donors.csv",[dict(Split=name,Image=int(i),WindFromImage=mapping[int(i)]) for name,g in
          zip(("train","historical","stop","threshold","dev500"),[*parts,dev[0]]) for i in g])
    alignment(sets["v5d13"],parts[0],folder)
    if args.action=="check":
        print("Ready. No training performed.")
        return
    completed=latest_pairs(folder)
    if args.action=="control" and not set(args.seeds).issubset(completed):
        raise SystemExit("Run aligned seeds first. Missing: "+str(sorted(set(args.seeds)-set(completed))))
    updated=False
    for seed in args.seeds:
        if args.action=="control":
            run=folder/CONTROL_VERSION/str(seed)
            if not (run/"done.json").exists():
                train_one(CONTROL,seed,sets,parts,dev,run)
                summaries(folder)
                updated=True
            continue
        if seed in completed:
            print("Skipping completed seed",seed)
            continue
        pair=folder/"pairs"/(datetime.now().strftime("%Y%m%d_%H%M%S_%f")+f"_{seed}")
        b,run=pair/"v5b",pair/"v5d13"
        b.mkdir(parents=True)
        for name in ("done.json","dev500_counts.npz"):
            shutil.copyfile(refs[seed]/name,b/name)
        print(f"Reusing Step 33 V5b seed {seed} from {refs[seed]}",flush=True)
        torch.backends.cudnn.benchmark=FLAGS["autotune"]
        baseline_extras(refs[seed],dev,seed,b)
        train_one("v5d13",seed,sets,parts,dev,run)
        tmp=pair/"pending.json"
        tmp.write_text(json.dumps(dict(seed=seed,flags=FLAGS,code=code,baseline=str(refs[seed])),indent=2),encoding="utf-8")
        tmp.replace(pair/"pair.json")
        summaries(folder)
        updated=True
    if not updated:
        summaries(folder)
    print("Results:",folder,"| No eval.zarr access. dev500 is reused for research.")


if __name__=="__main__":
    main()
