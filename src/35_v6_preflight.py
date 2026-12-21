"""FIRECOMMANDER | Step 35, exploratory diagnostics on the Step 34 v3 splits.
Save beside 34_v5d_wind_v3.py. Run: python src/35_v6_preflight.py
No optimization or retraining. Uses CUDA for FP32 inference. Does not train a control.
Only threshold500 selects ensemble thresholds and dilation radius. Keep dev500 exploratory.
"""
import argparse
import importlib
import json
import os
import hashlib
from datetime import datetime
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.ndimage import distance_transform_edt
from sklearn.metrics import average_precision_score

ROOT=Path(__file__).resolve().parent.parent
RUN=ROOT/"outputs"/"step34_v3"/"run_main_4c5c42d47929"
RADII=tuple(range(6))
REPEATS=10
SEEDS=tuple(range(42,47))
B,D="v5b","v5d13"


def loadjson(p):
    return json.loads(p.read_text(encoding="utf-8"))


def geometry(ds,ids):
    previous=[]; truth=[]; valid=[]; clean=[]
    for i in ids:
        row=ds.cached.data[ds.cached.lookup[int(i)]]
        previous.append(row[0].astype(np.int8))
        truth.append(row[12]>.5)
        valid.append(row[13]>.5)
        clean.append(not np.any(np.all(ds.real_wind(i)==0,axis=0)))
    return tuple(map(np.asarray,(previous,truth,valid,clean)))


def distances(prev):
    return np.stack([distance_transform_edt(p!=1) if np.any(p==1)
                     else np.full(p.shape,np.inf) for p in prev])


def counts(pred,y,ok):
    def n(x):return np.count_nonzero(x,axis=(1,2))
    tp=n(pred&y&ok)
    pp=n(pred&ok)
    pos=n(y&ok)
    return np.stack((tp,pp-tp,pos-tp,n(ok)-pos-pp+tp),axis=1)


def dice(c):
    t,p,n=np.moveaxis(np.asarray(c)[...,:3],-1,0)
    den=2*t+p+n
    return np.divide(2.*t,den,out=np.full(np.shape(t),np.nan),where=den>0)


def metrics(pred,g,score=None):
    prev,y,ok,_=g
    c=counts(pred,y,ok)
    t,p,n,z=map(int,c.sum(0))
    sub=ok&(prev==0)
    den=int((sub&y).sum())
    return dict(Dice=float(dice(c.sum(0))),IoU=t/(t+p+n) if t+p+n else None,
                Precision=t/(t+p) if t+p else None,Recall=t/(t+n) if t+n else None,
                PrevNoFireRecall=int((sub&y&pred).sum())/den if den else None,
                AP=float(average_precision_score(y[ok],score[ok])) if score is not None else None,
                PrevNoFireAP=float(average_precision_score(y[sub],score[sub])) if score is not None and den else None,
                TP=t,FP=p,FN=n,TN=z),c


def choose_radius(g):
    dist=distances(g[0])
    rows=[dict(Radius=k,**metrics(dist<=k,g)[0]) for k in RADII]
    # Tie goes to the smaller radius. Previous unknown is not a source pixel.
    return max(rows,key=lambda r:r["Dice"])["Radius"],rows


def select_threshold(a,g):
    y,ok=g[1:3]
    s,t=a[ok],y[ok]
    pos=int(t.sum())
    if not pos:raise ValueError("No threshold positives")
    best=-1
    for cutoff in np.round(np.arange(5,100)*.01,2):
        mask=s>=cutoff
        d=2*np.count_nonzero(mask&t)/(np.count_nonzero(mask)+pos)
        if d>best: best,chosen=d,float(cutoff)
    return chosen,best


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def prepare(m,folder,cache):
    cfg=loadjson(folder/"protocol.json")
    if cfg['version']!='step34-wind13-v3' or sha(Path(m.__file__)) not in cfg['code'].values():
        raise ValueError("Use the original Step 34 v3 file and its results.")
    sets,parts,dev,plan=m.data(cache)
    refs,base=m.verify_base(m.BASE,plan,parts,dev[0])
    if base!=cfg["baseline"] or cfg['flags']!=m.FLAGS:
        raise ValueError("Protocol mismatch")
    with np.load(folder/"split_plan.npz",allow_pickle=False) as f:
        if not all(np.array_equal(f[k],a) for k,a in plan.items()):
            raise ValueError("Step 34 split mismatch")
    pairs=m.latest_pairs(folder)
    if set(pairs)!=set(SEEDS):raise ValueError("Expected five complete Step 34 v3 pairs")
    for seed in SEEDS:
        if refs[seed].parent.name!=cfg['reference_pairs'][str(seed)]:
            raise ValueError("Baseline changed since Step 34")
        for path in (refs[seed],pairs[seed][D][1]):
            if not (path/"model.pth").is_file():raise FileNotFoundError(path/"model.pth")
    cal=sets[D]; test=dev[1][D]
    if cfg["wind"]!=[cal.meta,test.meta]:raise ValueError("Wind cache differs from Step 34")
    mapping=m.donors([*parts,dev[0]])
    if hashlib.sha256(np.asarray(sorted(mapping.items()),dtype='<i8').tobytes()).hexdigest()!=cfg['mapping_hash']:
        raise ValueError("Step 34 shuffle mismatch")
    m.torch.backends.cudnn.benchmark=m.FLAGS["autotune"]
    return refs,pairs,cal,parts[3],test,dev[0],mapping


def forward(m,net,ds,ids):
    batches=[]
    with m.fp32_evaluation():
        for x,_,_,_ in m.cpu_loader(ds,ids):
            batches.append(net(x.float().cuda(non_blocking=True)).sigmoid()[:,0].cpu().numpy())
    scores=np.concatenate(batches)
    if scores.dtype!=np.float32 or not np.all(np.isfinite(scores)) or scores.shape!=(len(ids),64,64):
        raise ValueError("Invalid FP32 scores")
    return scores


def restore(m,path,v,seed):
    ck=m.torch.load(path/"model.pth",map_location="cpu",weights_only=True)
    obj=loadjson(path/"done.json")
    row=next(r for r in obj['metrics'] if r['Partition']=='dev500')
    channels=m.CHANNELS[v]
    if (ck["seed"]!=seed or ck["variant"]!=v or ck["input_channels"]!=channels or
        not ck["bn_updated"] or ck["flags"]!=m.FLAGS or ck["selected_threshold"]!=row["Threshold"]
        or obj["seed"]!=seed or obj["variant"]!=v or ck.get("shuffled_direction",False)):
        raise ValueError(f"Wrong checkpoint at {path}")
    net=m.netmod.UNet(in_channels=channels,out_channels=1)
    net.load_state_dict(ck["model_state_dict"])
    return net.cuda().to(memory_format=m.torch.channels_last).eval(),float(ck["selected_threshold"])


def shuffle_ids(ids,rng):
    if len(ids)<2:raise ValueError("Need at least two clean images")
    for _ in range(1000):
        perm=rng.permutation(ids)
        if np.all(perm!=ids):
            return dict(zip(ids.tolist(),perm.tolist()))
    raise RuntimeError("Could not generate a derangement")


def effect(a,b,threshold,g):
    p,y,ok,_=g
    pred=a>=threshold; sh=b>=threshold
    x=counts(pred,y,ok).sum(0)
    z=counts(sh,y,ok).sum(0)
    changed=ok&(pred!=sh)
    diff=np.abs(a-b)
    return dict(RealDice=float(dice(x)),ShuffledDice=float(dice(z)),
                RealMinusShuffled=float(dice(x)-dice(z)),MeanAbsScoreChange=float(diff[ok].mean()),
                MeanAbsOnFire=float(diff[y&ok].mean()) if (y&ok).any() else None,
                Flips=int(changed.sum()),FlipFraction=float(changed.sum()/ok.sum()),
                ChangedOnFire=int((changed&y).sum()),ShuffleExtraFP=int(z[1]-x[1]),
                ShuffleExtraFN=int(z[2]-x[2]))


def resample(candidates,baseline):
    # Compare fixed candidates to mean of the five fixed B models, not a selected seed.
    # Reuse image draws for every candidate. Conditional on the trained models.
    names=list(candidates)
    stack=np.stack([*baseline,*candidates.values()])
    n=stack.shape[1]; k=len(baseline)
    if not np.all(stack[:,:,0]+stack[:,:,2]==stack[0,:,0]+stack[0,:,2]):
        raise ValueError("Positive supports differ")
    rng=np.random.default_rng(35001)
    w=np.stack([np.bincount(rng.integers(0,n,n),minlength=n) for _ in range(2000)])
    draws=dice(np.einsum("ji,mic->jmc",w,stack,optimize=True))
    actual=dice(stack.sum(1))
    rows=[]
    for i,name in enumerate(names,k):
        delta=draws[:,i]-draws[:,:k].mean(1)
        lo,hi=np.nanpercentile(delta,[2.5,97.5])
        rows.append(dict(Model=name,DeltaVsMeanB=actual[i]-actual[:k].mean(),ImageLow=lo,ImageHigh=hi))
    return rows


def execute(args):
    m=importlib.import_module("34_v5d_wind_v3")
    start=perf_counter()
    refs,pairs,cal,cids,dev,ids,mapping=prepare(m,args.run,args.cache_dir)
    out=ROOT/"outputs"/"step35"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    print("Output:",out,flush=True)
    cg=geometry(cal,cids); dg=geometry(dev,ids)
    ok=dg[-1]; cleanids=ids[ok]; clean=tuple(x[ok] for x in dg)
    rng=np.random.default_rng(35002)
    perms=[shuffle_ids(cleanids,rng) for _ in range(args.repeats)]
    np.savez(out/"permutations.npz",clean_ids=cleanids,donors=np.array([[p[i] for i in cleanids] for p in perms]))
    print(f"Clean-direction subset {len(cleanids)}/{len(ids)} | {len(perms)} permutations shared across seeds")
    rows=[]; candidates={}; single={B:[],D:[]}; changes=[]; calibrations=[]; sectors=[]
    def report(name,cutoff,g,pred,scores=None):
        row,c=metrics(pred,g,scores)
        rows.append(dict(Model=name,ThresholdOrRadius=cutoff,**row))
        print(f"{name:<24} Dice={row['Dice']:.5f} FP={row['FP']} FN={row['FN']}",flush=True)
        return c
    radius,table=choose_radius(cg)
    m.write(out/"radius_threshold500.csv",table)
    dist=distances(dg[0])
    candidates["Persistence"]=report("Persistence",0,dg,dist==0)
    candidates["Dilation"]=report("Dilation",radius,dg,dist<=radius)
    sums={v:[np.zeros_like(g[1],dtype=np.float64) for g in (cg,dg)] for v in (B,D)}
    for seed in SEEDS:
        for v,path in ((B,refs[seed]),(D,pairs[seed][D][1])):
            net,t=restore(m,path,v,seed)
            a,b=(m.api.V5bDataset(x.cached) for x in (cal,dev)) if v==B else (cal,dev)
            real=forward(m,net,b,ids)
            c=report(f"{v}_{seed}",t,dg,real>=t,real)
            with np.load(path/"dev500_counts.npz",allow_pickle=False) as old:
                if not np.array_equal(ids,old['indices']) or not np.array_equal(c,old['counts']):
                    raise ValueError(f"Step 34 per-image replay mismatch: {v} seed {seed}. Check FP32, cache and checkpoints.")
            single[v].append(c)
            sums[v][0]+=forward(m,net,a,cids)
            sums[v][1]+=real
            # Compare spatial sectors under the same real-wind definition as Step 34.
            imgs=[(s[mask],y[mask],p[mask]) for s,mask,y,p in zip(real,dg[2],dg[1],dg[0])]
            sectors.extend(m.sector_table(imgs,dev,ids,t,seed,v))
            if v==D:
                mixed=forward(m,net,dev.shuffled(mapping),ids)
                changes.append(dict(Seed=seed,Group="full_fixed777",Draw=0,**effect(real,mixed,t,dg)))
                for j,perm in enumerate(perms,1):
                    mixed=forward(m,net,dev.shuffled(perm),cleanids)
                    changes.append(dict(Seed=seed,Group="clean",Draw=j,**effect(real[ok],mixed,t,clean)))
                m.write(out/"permutation_details.csv",changes)
                print(f"Seed {seed} wind permutations finished | elapsed {perf_counter()-start:.1f}s",flush=True)
            del net
    for name,models in (("V5b_mean5",[B]),("V5d13_mean5",[D]),("Combined_mean10",[B,D])):
        a,b=[(sum(sums[v][k] for v in models)/(len(models)*len(SEEDS))).astype(np.float32) for k in (0,1)]
        t,score=select_threshold(a,cg)
        calibrations.append(dict(Model=name,Threshold=t,Threshold500Dice=score))
        candidates[name]=report(name,t,dg,b>=t,b)
    m.write(out/"threshold_choices.csv",calibrations)
    m.write(out/"dev500_metrics.csv",rows)
    m.write(out/"sectors.csv",sectors)
    diffs=resample(candidates,single[B])
    m.write(out/"paired_vs_mean_b.csv",diffs)
    for r in diffs:
        print(f"{r['Model']} minus mean V5b Dice={r['DeltaVsMeanB']:+.5f} image 95% [{r['ImageLow']:+.5f},{r['ImageHigh']:+.5f}]")
    summary=[]
    for group in ("full_fixed777","clean"):
        r=[x for x in changes if x['Group']==group]
        vals=[np.mean([x["RealMinusShuffled"] for x in r if x["Seed"]==seed]) for seed in SEEDS]
        row=dict(Group=group,Images=len(ids) if group=="full_fixed777" else len(cleanids),
                 DrawsPerSeed=len(r)//5,**m.describe_delta(vals))
        for key in ("RealDice","ShuffledDice","MeanAbsScoreChange","MeanAbsOnFire","Flips","FlipFraction","ChangedOnFire","ShuffleExtraFP","ShuffleExtraFN"):
            a=[x[key] for x in r if x[key] is not None]
            row[key]=float(np.mean(a)) if a else None
        summary.append(row)
        print(f"{group}: real minus shuffled={row['Mean']:+.5f}, mean flips={row['Flips']:.1f}, mean absolute score change={row['MeanAbsScoreChange']:.6f}")
    m.write(out/"permutation_summary.csv",summary)
    (out/"notes.txt").write_text(
        f"Inputs {args.run}\nScript SHA256 {sha(Path(__file__))}\n"
        "Exploratory dev500. No eval.zarr, reserved IDs or training. Thresholds and radius selected only on threshold500. "
        "Euclidean dilation from previous==1 within each tile. Unknown previous pixels are not sources. Invalid targets excluded. "
        "Ensembles average sigmoid scores without asserting calibration. The shuffled control holds all weights, speed, and thresholds fixed. "
        "Full shuffle moves missingness. Clean shuffles use only tiles with complete wind. Direction shuffling can break weather correlations. "
        "Permutation intervals use five seed means, conditional on the shared shuffles and images. Flips count pixels, not events. "
        "Image bootstrap conditional on fitted models, unadjusted for multiple comparisons or fire clusters. "
        "Sectors assume north-up and clockwise FROM, unverified.\n",encoding="utf-8")
    print(f"Done in {(perf_counter()-start)/60:.2f} min | {out}")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path,default=RUN)
    p.add_argument("--cache-dir",type=Path,default=Path(os.getenv("LOCALAPPDATA",str(Path.home()/".cache")))/"FIRECOMMANDER")
    p.add_argument("--repeats",type=int,default=REPEATS)
    args=p.parse_args()
    if args.repeats<1:p.error("--repeats must be positive")
    execute(args)
