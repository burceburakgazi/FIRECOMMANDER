"""FIRECOMMANDER Step 36 v2. Save in src and run without arguments.
Audit the established V5 splits and preview grouped V6 budgets. Only elevation
values and array metadata are read from train.zarr. The saved dev500 counts
supply all performance data. No training, selection or split files are written.
"""
import argparse
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
S33 = OUT / "step33" / "run_main_454513a2c612"
S34 = OUT / "step34_v3" / "run_main_4c5c42d47929"
SEEDS = range(42, 47)
KEYS = {"train_indices": ("train",6000), "validation_indices": ("historical",300),
        "early_stop_indices": ("stop",500), "threshold_indices": ("threshold",500),
        "dev500": ("dev500",500), "reserved_for_future": ("reserve",500)}
VERSION = "step36-v2"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        dest = csv.DictWriter(stream, fieldnames=list(rows[0]))
        dest.writeheader()
        dest.writerows(rows)


def check(x, n, size, name):
    x = np.asarray(x)
    if x.shape != (size,) or x.dtype.kind not in "iu" or np.any(x < 0) or np.any(x >= n):
        raise ValueError(f"Unexpected IDs in {name}")
    if np.unique(x).size != size:
        raise ValueError(f"Duplicate IDs in {name}")
    return x.astype(np.int64)


def groups(plan, n, keys=KEYS):
    if set(plan) != set(keys):
        raise ValueError("Unexpected plan fields: "+str(list(plan)))
    used = np.zeros(n, bool)
    g = {}
    for k,(name,size) in keys.items():
        ix = check(plan[k], n, size, name)
        if used[ix].any():
            raise ValueError(f"Cross-partition ID overlap at {name}")
        used[ix] = True
        g[name] = ix
    g["outside_plan"] = np.flatnonzero(~used)
    return g


def load_plan(s33, s34, n):
    files = [s / "split_plan.npz" for s in (s33,s34)]
    with np.load(files[0],allow_pickle=False) as a, np.load(files[1],allow_pickle=False) as b:
        g = groups(a,n)
        if set(a.files)!=set(b.files) or any(not np.array_equal(a[k],b[k]) for k in KEYS):
            raise ValueError("Step 33 and 34 plans differ")
    return g


def history(g, n, folder):
    """Compare saved arrays, including their order. Infer past ML selection from scripts 15-17."""
    train, val = g["train"], g["historical"]
    rows = []
    old_ids = set()
    for tag, name, size in (("V1_V2","unet_improved_v1",1500),
                            ("V3","unet_more_data_v3",3000),
                            ("V4","unet_more_data_v4",6000),
                            ("V5a","unet_v5a",6000),("V5b","unet_v5b",6000)):
        path = folder / (name+"_split_indices.npz")
        if not path.exists():
            rows.append(dict(Experiment=tag,Status="missing_file",TrainOutsideV5=None,
                             ValOutsideHistorical=None,OrderedPrefix=None))
            continue
        with np.load(path,allow_pickle=False) as f:
            t = check(f["train_indices"],n,size,tag)
            v = check(f["validation_indices"],n,300,tag)
            if np.intersect1d(t,v).size:
                raise ValueError(f"Train/validation overlap in {tag}")
            for key,dest in (("early_stop_indices","stop"),("threshold_indices","threshold")):
                if key in f and not np.array_equal(g[dest],f[key]):
                    raise ValueError(f"{tag} does not match {dest}")
        old_ids.update(t.tolist())
        old_ids.update(v.tolist())
        a = int((~np.isin(t,train)).sum())
        b = int((~np.isin(v,val)).sum())
        prefix = np.array_equal(t,train[:size]) and np.array_equal(val,v)
        status = "matched" if a+b==0 else "different"
        rows.append(dict(Experiment=tag,Status=status,TrainOutsideV5=a,
                         ValOutsideHistorical=b,OrderedPrefix=prefix))
    # Step 13 (256) and V1 use torch.randperm with seed 42. V2 reads V1.
    # This is a source-level expectation, not an independently archived pilot split.
    try:
        import torch
    except ImportError:
        pilot = "torch unavailable"
    else:
        ix = torch.randperm(n,generator=torch.Generator().manual_seed(42))[:1800].numpy()
        old_ids.update(ix.tolist())
        pilot = "matched" if np.array_equal(ix,np.r_[train[:1500],val]) else "different"
    # Legacy LR, RF and XGBoost all selected the same 600 + 120 image IDs.
    ml = np.random.default_rng(42).permutation(n)[:720]
    known = old_ids.union(ml.tolist())
    overlaps = []
    for group,ix in g.items():
        overlaps.append(dict(Group=group,Images=len(ix),
                             MLTrainReconstructed=int(np.isin(ix,ml[:600]).sum()),
                             MLValidationReconstructed=int(np.isin(ix,ml[600:]).sum()),
                             PriorUNetIDs=int(np.isin(ix,list(old_ids)).sum()),
                             PriorUnion=int(np.isin(ix,list(known)).sum())))
    return rows,overlaps,known,pilot


def fingerprint(x):
    if not np.isfinite(x).all():
        return "nonfinite"
    if x.min()==x.max():
        return "constant"
    # Canonicalize signed zero, otherwise preserve raw values and precision.
    if x.dtype.kind=="f" and np.any(x==0):
        x = x.copy()
        x[x==0] = 0.0
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def scan(elevation):
    if elevation.ndim!=3 or elevation.shape[1:]!=(64,64) or np.dtype(elevation.dtype).kind not in 'iuf':
        raise ValueError("Expected numeric N x 64 x 64 elevation")
    keys = []
    n = elevation.shape[0]
    step = min(2048,int(elevation.chunks[0]))
    for i in range(0,n,step):
        block = np.asarray(elevation[i:i+step,:,:])
        if block.shape!=(min(step,n-i),64,64):
            raise ValueError("Incomplete elevation block")
        keys.extend(fingerprint(tile) for tile in block)
        print(f"Elevation fingerprints {len(keys)}/{n}",flush=True)
    return np.asarray(keys)


def terrain(g, h, known):
    valid = np.char.str_len(h)==64
    keys = {k:set(h[ix[valid[ix]]]) for k,ix in g.items()}
    public = [k for k in g if k!="reserve"]
    # Never export reserve IDs, fingerprints or per-image matches.
    rows, matrix, detail = [], [], []
    for k in public:
        ix = g[k]
        seq = h[ix[valid[ix]]]
        rows.append(dict(Group=k,Tiles=len(ix),Eligible=len(seq),
                         Constant=int((h[ix]=="constant").sum()),Nonfinite=int((h[ix]=="nonfinite").sum()),
                         DistinctMaps=len(keys[k]),RepeatsWithinGroup=len(seq)-len(keys[k])))
        detail.extend(dict(Image=int(i),Group=k,ElevationKey=h[i]) for i in ix)
        for other in public:
            if k==other:
                continue
            hits = sum(v in keys[other] for v in seq)
            matrix.append(dict(Group=k,Reference=other,Eligible=len(seq),MatchingTiles=hits,
                               MatchPercent=100*hits/len(seq) if len(seq) else None,
                               DistinctMatches=len(keys[other]&keys[k])))
    ids = g["outside_plan"]
    clean = ids[valid[ids]]
    past = set().union(*(keys[k] for k in public if k!="outside_plan"))
    prior_maps = {h[i] for i in known if valid[i]}
    before = [i for i in clean if h[i] not in past]
    after = [i for i in before if h[i] not in keys["reserve"]]
    eligible = [i for i in after if i not in known and h[i] not in prior_maps]
    pool = dict(OutsidePlan=len(ids),ValidElevation=len(clean),
                OutsideMatchingReserve=sum(h[i] in keys["reserve"] for i in clean),
                BeforeReserveFilter=len(before),AfterReserveFilter=len(after),
                AdditionalExcludedByReserve=len(before)-len(after),
                AfterPriorUseAndPriorMapFilter=len(eligible),
                DistinctCandidateMaps=len(set(h[eligible])))
    return rows,matrix,detail,pool,eligible


def preview(eligible,h,targets=(1500,2000)):
    # Two nested exploratory budgets. Use identical deterministic group order.
    # Leave no fragment of the boundary group in the training pool.
    keys, sizes = np.unique(h[eligible],return_counts=True)
    order = np.random.default_rng(3602).permutation(len(keys))
    totals = np.cumsum(sizes[order])
    rows = []
    for target in targets:
        count = int(np.searchsorted(totals,target))+1
        if count>len(keys):
            rows.append(dict(Target=target,DevImages=None,DevMaps=None,ExtraTrainImages=None,
                             TrainPlus6000=None,Status="insufficient_candidates"))
            continue
        dev = set(keys[order[:count]])
        held = [i for i in eligible if h[i] in dev]
        extra = [i for i in eligible if h[i] not in dev]
        if dev.intersection(h[extra]) or len(held)+len(extra)!=len(eligible):
            raise ValueError("Grouped split integrity error")
        rows.append(dict(Target=target,DevImages=len(held),DevMaps=len(dev),ExtraTrainImages=len(extra),
                         TrainPlus6000=6000+len(extra),Status="preview_only"))
    return rows


def load_counts(s33, s34, g, n):
    """Use exactly the V5b runs referenced in Step 34. Align rows by ID."""
    refs = read(s34/"protocol.json")["reference_pairs"]
    ids = np.sort(g["dev500"])
    stack = []
    sources = []
    for seed in SEEDS:
        name = refs[str(seed)]
        if Path(name).name!=name or name in ("..","."):
            raise ValueError("Invalid Step 34 reference")
        pair = s33/"pairs"/name
        path = pair/"v5b"
        manifest = read(pair/"pair.json")
        info = read(path/"done.json")
        if (manifest["seed"]!=seed or info["seed"]!=seed or info["variant"]!="v5b" or
                info["flags"]!=manifest["flags"]):
            raise ValueError(f"V5b source mismatch for seed {seed}")
        with np.load(path/"dev500_counts.npz",allow_pickle=False) as f:
            ix = check(f["indices"],n,len(ids),"dev500 counts")
            order = np.argsort(ix)
            if not np.array_equal(ix[order],ids):
                raise ValueError(f"Unexpected dev500 IDs for {seed}")
            counts = f["counts"]
            if (counts.shape!=(len(ids),4) or counts.dtype.kind not in 'iu' or
                    (counts<0).any() or (counts>4096).any()):
                raise ValueError("Invalid confusion counts")
            counts = counts[order].astype(np.int64)
        row = next(x for x in info["metrics"] if x["Partition"]=="dev500")
        if (counts.sum(1)>4096).any() or counts.sum(0).tolist()!=[row[k] for k in ("TP","FP","FN","TN")]:
            raise ValueError(f"Step 33 counts/metrics mismatch for {seed}")
        stack.append(counts)
        sources.append(dict(Seed=seed,Pair=name))
    c = np.stack(stack)
    support = np.stack([c[:,:,0]+c[:,:,2],c.sum(2)],axis=-1)
    if not np.all(support==support[0]):
        raise ValueError("Mismatched dev500 image support")
    return ids,c,sources


def ratio(n,d):
    return float(n/d) if d else None


def performance(g,h,ids,c):
    train_keys = {v for v in h[g["train"]] if len(v)==64}
    valid = np.char.str_len(h[ids])==64
    matched = np.array([v in train_keys for v in h[ids]])
    selections = {"all":np.ones(len(ids),bool),"matched":matched,
                  "unmatched":valid & ~matched,"unusable_map":~valid}
    detail,summary = [],[]
    scores = {}
    for group,mask in selections.items():
        values = c[:,mask,:]
        metrics = []
        for seed,by_image in zip(SEEDS,values):
            tp,fp,fn,tn = map(int,by_image.sum(axis=0))
            metrics.append(dict(Group=group, Seed=seed, TP=tp,FP=fp,FN=fn,TN=tn,
                                MicroDice=ratio(2*tp,2*tp+fp+fn), Precision=ratio(tp,tp+fp),
                                Recall=ratio(tp,tp+fn)))
        detail.extend(metrics)
        scores[group] = [r["MicroDice"] for r in metrics]
        valid_scores = [v for v in scores[group] if v is not None]
        positives = values[0,:,0]+values[0,:,2]
        total = int(values[0].sum())
        maps = len(set(h[ids[mask]]).difference({"constant","nonfinite"}))
        summary.append(dict(Group=group,Images=int(mask.sum()),DistinctValidMaps=maps,
                            ImagesWithFire=int((positives>0).sum()),FirePixels=int(positives.sum()),
                            ValidPixels=total,FireFraction=ratio(positives.sum(),total),
                            DefinedSeeds=len(valid_scores),
                            MeanMicroDice=float(np.mean(valid_scores)) if valid_scores else None,
                            SeedSD=float(np.std(valid_scores,ddof=1)) if len(valid_scores)>1 else None))
    gaps = [a-b for a,b in zip(scores["matched"],scores["unmatched"]) if a is not None and b is not None]
    diff = dict(DefinedSeeds=len(gaps),MatchedMinusUnmatched=float(np.mean(gaps)) if gaps else None,
                GapSeedSD=float(np.std(gaps,ddof=1)) if len(gaps)>1 else None)
    return detail,summary,diff


def contrasts(folder):
    # Optional direct paired bootstrap contrasts. No indirect inference from marginal intervals.
    if not folder.exists():
        return None
    for file in sorted(folder.glob("*/paired_contrasts.csv"),reverse=True):
        with file.open(encoding="utf-8-sig",newline="") as stream:
            rows = list(csv.DictReader(stream))
        if rows and {"Left","Right","DeltaDice","ImageLow","ImageHigh"}<=set(rows[0]):
            print("Separate Step 35 contrasts, source:",file)
            for r in rows:
                print(f"  {r['Left']} minus {r['Right']}: {r['DeltaDice']}  [{r['ImageLow']}, {r['ImageHigh']}]")
            return str(file)
    return None


def inventory(z):
    meta = {}
    for key in sorted(z.array_keys()):
        a = z[key]
        meta[key] = dict(shape=list(map(int,a.shape)),dtype=str(a.dtype),attrs=sorted(a.attrs.keys()))
    return dict(ArrayMetadata=meta,RootAttributeNames=sorted(z.attrs.keys()),GroupNames=sorted(z.group_keys()))


def run(z, s33, s34, outroot):
    a = z["elevation"]
    n = int(a.shape[0])
    if z["FireMask"].shape!=a.shape:
        raise ValueError("Misaligned grid metadata")
    meta = inventory(z)
    print("Arrays:",list(meta["ArrayMetadata"]))
    print("Root attribute keys:",meta["RootAttributeNames"],"Groups:",meta["GroupNames"])
    print("Elevation attribute keys:",meta["ArrayMetadata"]["elevation"]["attrs"])
    g = load_plan(s33,s34,n)
    print("Plans agree. Disjoint IDs:",{k:len(v) for k,v in g.items()})
    lineage,overlap,known,pilot = history(g,n,outroot/"training")
    for r in lineage:
        print(r["Experiment"],r["Status"],"ordered prefix:",r["OrderedPrefix"])
    print("Pilot and V1 torch split reconstruction:",pilot)
    print("Legacy image selection reconstructed from the documented default seeds and sizes.")
    for row in overlap:
        if row["Group"] in ("outside_plan","reserve","dev500"):
            print(row)
    out = outroot/"step36_v2"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    print("Output:",out)
    write(out/"lineage.csv",lineage)
    write(out/"prior_use.csv",overlap)
    h = scan(a)
    stats,matrix,detail,pool,eligible = terrain(g,h,known)
    write(out/"elevation_summary.csv",stats)
    write(out/"overlap.csv",matrix)
    write(out/"map_keys.csv",detail)
    budgets = preview(eligible,h)
    write(out/"v6_budget_preview.csv",budgets)
    print("Train:",stats[0])
    for row in matrix:
        if row["Reference"]=="train" and row["Group"] in ("dev500","outside_plan"):
            print("Exact elevation overlap:",row)
    print("Pool:",pool)
    for row in budgets:
        print("Budget:",row)
    meta.update(Version=VERSION,PlanSHA256=hashlib.sha256((s34/"split_plan.npz").read_bytes()).hexdigest(),
                TotalImages=n,Pool=pool,PilotReconstruction=pilot,
                Limitations=[
                    "Elevation matches are proxies. A shared map does not identify a fire event.",
                    "Shifted or partially overlapping maps can escape this check.",
                    "No spatial resolution or north-up orientation inferred from tile size.",
                    "Past runs are reconstructed for known scripts only. Preprocessing history and other experiments can differ.",
                    "Reserve elevation is used only for anonymous aggregate exclusions. No reserve target values read.",
                    "A gap can reflect fire size, prevalence, terrain or time. It cannot establish memorization.",
                    "The proposed sizes are dry runs. No new V6 split has been selected or saved."])
    def persist():
        (out/"inventory.json").write_text(json.dumps(meta,indent=2,allow_nan=False),encoding="utf-8")
    persist()
    ids,c,sources = load_counts(s33,s34,g,n)
    detail,summary,diff = performance(g,h,ids,c)
    write(out/"dev500_by_seed.csv",detail)
    write(out/"dev500_by_overlap.csv",summary)
    write(out/"dev500_gap.csv",[diff])
    write(out/"counts_sources.csv",sources)
    for r in summary:
        print(r["Group"],"images",r["Images"],"maps",r["DistinctValidMaps"],
              "fire pixels",r["FirePixels"],"mean V5b micro Dice",r["MeanMicroDice"])
    print("Descriptive gap:",diff)
    if not diff["DefinedSeeds"]:
        print("Gap unavailable. At least one group has no defined Dice.")
    print("Exact map overlap and Dice gaps cannot establish event leakage or memorization.")
    print("Only aggregate reserve figures exported. No training or eval.zarr access.")
    meta["Step35OptionalSource"] = contrasts(outroot/"step35_v2")
    persist()
    print("Saved:",out)
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--step33",type=Path,default=S33)
    p.add_argument("--step34",type=Path,default=S34)
    args=p.parse_args()
    import zarr
    run(zarr.open_group(str(ROOT/"data"/"raw"/"ndws"/"train.zarr"),mode="r"),args.step33,args.step34,OUT)
