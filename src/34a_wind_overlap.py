"""Optional read-only audit after 34_v5d_wind_v3.py check, and again after run.
Reads saved arrays, split IDs and prediction counts. No training or GPU needed.
Only the audit CSVs are written, in a timestamped directory outside run folders.
"""
from pathlib import Path
import os, json, csv, argparse, hashlib
from datetime import datetime
import numpy as np

ROOT=Path(__file__).resolve().parent.parent
BASE=ROOT/"outputs"/"step34_v3"
PARTS=("train_indices","validation_indices","early_stop_indices","threshold_indices")
LABELS=("train6000","historical300","stop500","threshold500")

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def save(path,rows):
    if not rows: return
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def ratio(a,b):
    return a/b if b else None

def percentage(a,b):
    return f"{100*a/b:.3f}%" if b else "NA"

def scan(folder,meta,ids,labels):
    p=folder/("wind13_"+meta["key"]+".npy")
    wind=np.load(p,mmap_mode="r",allow_pickle=False)
    data=np.load(folder/"normalized.npy",mmap_mode="r",allow_pickle=False)
    if (wind.shape!=(len(ids),2,64,64) or data.shape!=(len(ids),14,64,64)
        or hashlib.sha256(wind).hexdigest()!=meta["digest"]):
        raise ValueError(f"Unexpected cache: {folder}")
    s=meta["audit"]["settings"]
    key=hashlib.sha256(b"th-sincos-raw-v3"+np.asarray(ids,dtype="<i8").tobytes()+
                       json.dumps(s,sort_keys=True).encode()).hexdigest()[:16]
    if key!=meta["key"]: raise ValueError("Different wind image order")
    rows=[]
    for j,i in enumerate(ids):
        miss=(wind[j,0]==0)&(wind[j,1]==0)
        valid=data[j,13]>.5
        fire=valid&(data[j,12]>.5)
        prev=data[j,0]==1
        new=fire&(data[j,0]==0)
        rows.append(dict(Partition=labels[int(i)],Image=int(i),Missing=int(miss.sum()),
                         Valid=int(valid.sum()),ValidMissing=int((valid&miss).sum()),
                         Fire=int(fire.sum()),FireMissing=int((fire&miss).sum()),
                         PreviousFire=int(prev.sum()),PreviousFireMissing=int((prev&miss).sum()),
                         PrevNoFirePositive=int(new.sum()),PrevNoFirePositiveMissing=int((new&miss).sum()),
                         BClippedAt5OnMissing=int((miss&(np.abs(data[j,8])>=5)).sum())))
    if sum(r["Missing"] for r in rows)!=meta["missing"]:
        raise ValueError("Missing pixel count differs from Step 34")
    return rows

def summarize(rows,label):
    subset=[r for r in rows if r["Partition"]==label]
    s={k:sum(r[k] for r in subset) for k in subset[0] if k not in ("Partition","Image")}
    bad=[r for r in subset if r["Missing"]]
    s.update(Partition=label,Images=len(subset),Affected=len(bad),
             FireInAffected=sum(r["Fire"] for r in bad),MaxMissingInImage=max(r["Missing"] for r in subset))
    print(f"{label} | tiles affected {len(bad)}/{len(subset)} | fire directly overlapping missing th "
          f"{s['FireMissing']}/{s['Fire']} ({percentage(s['FireMissing'],s['Fire'])}) | "
          f"fire anywhere on affected tiles {percentage(s['FireInAffected'],s['Fire'])}")
    print(f"  Previous fire overlap {s['PreviousFireMissing']}/{s['PreviousFire']} | "
          f"previous-no-fire positives overlap {s['PrevNoFirePositiveMissing']}/{s['PrevNoFirePositive']} | "
          f"V5b th at +/-5 among missing {s['BClippedAt5OnMissing']}/{s['Missing']}")
    return s

def subsets(run,devrows,config):
    devrows=sorted(devrows,key=lambda r:r['Image'])
    ids=np.array([r['Image'] for r in devrows])
    bad=np.array([r['Missing']>0 for r in devrows])
    pos=np.array([r['Fire'] for r in devrows])
    valid=np.array([r['Valid'] for r in devrows])
    rows=[]
    pairs={}
    for file in sorted(run.glob("pairs/*/pair.json")):
        meta=read(file)
        pairs[int(meta["seed"])]=file.parent
    for seed,location in pairs.items():
        if location.name.split("_")[-1]!=str(seed): raise ValueError("Pair ID mismatch")
        if Path(read(location/"pair.json")["baseline"]).parent.name!=config["reference_pairs"][str(seed)]:
            raise ValueError("Different Step 33 reference")
        for model in ("v5b","v5d13"):
            with np.load(location/model/"dev500_counts.npz",allow_pickle=False) as f:
                idx=f["indices"]
                order=np.argsort(idx)
                c=f["counts"][order]
                if (not np.array_equal(idx[order],ids) or c.shape!=(len(ids),4) or
                    not np.array_equal(c[:,0]+c[:,2],pos) or not np.array_equal(c.sum(1),valid)):
                    raise ValueError("Wrong dev images or label support")
            for label,keep in (("full",np.ones_like(bad)),("unaffected",~bad),("affected",bad)):
                t,p,n,z=map(int,c[keep].sum(0))
                rows.append(dict(Seed=seed,Model=model,Group=label,Images=int(keep.sum()),TP=t,FP=p,FN=n,TN=z,
                                 Dice=ratio(2*t,2*t+p+n),Precision=ratio(t,t+p),Recall=ratio(t,t+n)))
    for label in ("full","unaffected","affected"):
        diffs=[]
        for seed in pairs:
            scores={r['Model']:r['Dice'] for r in rows if r['Group']==label and r['Seed']==seed}
            if None not in scores.values():
                diffs.append(scores["v5d13"]-scores["v5b"])
        if diffs:
            print(f"dev500 {label}: paired seeds={len(diffs)}, mean Dice D-B={np.mean(diffs):+.5f}")
    return rows

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,default=BASE/"run_main_4c5c42d47929")
    p.add_argument("--cache",type=Path,default=Path(os.getenv("LOCALAPPDATA",str(Path.home()/".cache")))/"FIRECOMMANDER"/"4150fcc2f511f994a4f8")
    args=p.parse_args()
    cfg=read(args.run/"protocol.json")
    if cfg["version"]!="step34-wind13-v3": raise ValueError("Requires Step 34 v3")
    with np.load(args.run/"split_plan.npz",allow_pickle=False) as plan:
        ids=np.sort(np.concatenate([plan[k] for k in PARTS])).astype(np.int64)
        dev=plan["dev500"]
        labels={int(i):lbl for k,lbl in zip(PARTS,LABELS) for i in plan[k]}
        if len(ids)!=7300 or len(dev)!=500 or len(np.unique(np.r_[ids,dev]))!=7800:
            raise ValueError("Unexpected or overlapping IDs")
    sub=args.cache/("step32_dev500_"+hashlib.sha256(dev.tobytes()).hexdigest()[:16])
    rows=scan(args.cache,cfg["wind"][0],ids,labels)
    devrows=scan(sub,cfg["wind"][1],dev,{int(i):"dev500" for i in dev})
    allrows=rows+devrows
    summary=[summarize(allrows,label) for label in (*LABELS,"dev500")]
    scores=subsets(args.run,devrows,cfg)
    out=BASE/"overlap"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    save(out/"split_overlap.csv",summary)
    save(out/"affected_tiles.csv",[r for r in allrows if r["Missing"]])
    save(out/"dev500_sensitivity.csv",scores)
    print("Exploratory only. Primary comparison stays on all 500 images.")
    if not scores: print("No finished V5d13 pairs yet. Repeat after training for Dice sensitivity.")
    print(out)

if __name__=="__main__":
    main()
