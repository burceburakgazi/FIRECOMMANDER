"""FIRECOMMANDER | Step 35, exploratory diagnostics on the Step 34 v3 splits.
Save beside 34_v5d_wind_v3.py. Run: python src/35_v6_preflight_v2.py
No optimization or retraining. Uses CUDA for FP32 inference. Does not train a control.
Only threshold500 selects thresholds, radius and shift. Optional --all-channels tests all B inputs. Keep dev500 exploratory.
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
    # Histogram over the same 95 cutoffs, using >= and the smallest threshold on ties.
    grid=np.arange(5,100,dtype=np.float64)/100.
    bins=np.searchsorted(grid.astype(s.dtype),s,side="right")
    pp=np.bincount(bins,minlength=96)[1:][::-1].cumsum()[::-1]
    tp=np.bincount(bins[t],minlength=96)[1:][::-1].cumsum()[::-1]
    values=(2.*tp)/(pp+pos)
    j=int(np.argmax(values))
    return float(grid[j]),float(values[j])


def replay_audit(ids,old_ids,old,c,scores,t,g,model,seed,strict=False):
    """The L1 distance of count tables is not a pixelwise flip count."""
    if not np.array_equal(ids,old_ids) or len(np.unique(ids))!=len(ids):
        raise ValueError(f"Image IDs or order differ for {model}/{seed}")
    if old.shape!=c.shape or old.dtype.kind not in 'iu' or (old<0).any() or (old>g[1].shape[1]*g[1].shape[2]).any():
        raise ValueError("Invalid saved counts")
    diff=c.astype(np.int64)-old.astype(np.int64)
    if np.any(diff[:,0]!=-diff[:,2]) or np.any(diff[:,1]!=-diff[:,3]):
        raise ValueError(f"Positive/negative support changed for {model}/{seed}")
    l1=int(np.abs(diff).sum())
    # Counts must be explainable by predictions within the *same image and class*
    # on the appropriate side of the threshold. This is necessary, not sufficient.
    nearby=(np.abs(scores.astype(np.float64)-t)<=1e-6)&g[2]
    near=counts(scores>=t,g[1],nearby)
    plausible=bool(np.all(diff<=near))
    status="exact_counts" if not l1 else ("warn" if plausible and l1<=50 and not strict else "review")
    return dict(Model=model,Seed=seed,Status=status,CountL1=l1,MinChangedLabels=l1//2,
                ChangedTables=int(np.any(diff!=0,axis=1).sum()),NearThreshold=int(nearby.sum()),
                WithinMarginCapacity=plausible,ReplayDiceMinusSaved=float(dice(c.sum(0))-dice(old.sum(0))))


class ReplacePlane:
    """Swap one normalized B input. Keep targets, validity and original group labels."""
    def __init__(self,ds,mapping,index):
        self.ds,self.mapping,self.index=ds,mapping,index
    def __len__(self):
        return len(self.ds)
    def __getitem__(self,i):
        x,y,valid,prev=self.ds[int(i)]
        out=x.clone()
        out[self.index]=self.ds[self.mapping[int(i)]][0][self.index]
        return out,y,valid,prev


def sensitivity(single,g):
    summary=[]; detail=[]
    for name,keep in (("full",np.ones_like(g[3])),("clean",g[3]),("affected",~g[3])):
        ds=[]
        for j,seed in enumerate(SEEDS):
            b,d=(float(dice(single[v][j][keep].sum(0))) for v in (B,D))
            if np.isfinite(b+d):
                ds.append(d-b)
                detail.append(dict(Group=name,Seed=seed,B=b,D=d,DminusB=d-b))
        summary.append(dict(Group=name,Images=int(keep.sum()),FirePixels=int((g[1]&g[2])[keep].sum()),
                        DefinedPairs=len(ds),DeltaMean=float(np.mean(ds)) if ds else None,
                        DeltaSD=float(np.std(ds,ddof=1)) if len(ds)>1 else None))
        print("Sensitivity:",summary[-1])
    return summary,detail


def shifted_distances(ds,ids,prev,shift):
    # Source-local, real direction only. A zero pair leaves the source in place.
    # Pad the grid to allow a disk centred outside the tile to intersect it.
    if shift==0:
        return distances(prev)
    n,h,w=prev.shape
    out=np.full(prev.shape,np.inf,dtype=float)
    pad=int(np.ceil(abs(shift)))
    for j,i in enumerate(ids):
        y,x=np.nonzero(prev[j]==1)
        if not len(x): continue
        u,v=ds.real_wind(int(i))[:,y,x]
        xx=pad+x+np.rint(-shift*u).astype(int)
        yy=pad+y+np.rint( shift*v).astype(int)
        src=np.zeros((h+2*pad,w+2*pad),bool)
        src[yy,xx]=True
        out[j]=distance_transform_edt(~src)[pad:pad+h,pad:pad+w]
    return out


def choose_shift(ds,ids,g):
    rows=[]
    for shift in (0,1,2,3):
        a=shifted_distances(ds,ids,g[0],shift)
        for k in RADII:
            rows.append(dict(Shift=shift,Radius=k,**metrics(a<=k,g)[0]))
    best=max(rows,key=lambda r:r["Dice"])
    return best,rows


def mixtures():
    # At k=5, hold the 5 seed IDs fixed. One checkpoint per seed, no duplicate seed.
    from itertools import combinations
    for v in (B,D):
        for k in range(1,6):
            for chosen in combinations(SEEDS,k):
                yield tuple((v,i) for i in chosen)
    for n_b in (2,3):
        for b in combinations(SEEDS,n_b):
            yield tuple((B if i in b else D,i) for i in SEEDS)


def average(models,bank,split):
    total=np.zeros_like(bank[models[0]][split],dtype=np.float64)
    for model in models:total+=bank[model][split]
    return (total/len(models)).astype(np.float32)


def ensemble_table(bank,cg,dg):
    rows=[]
    for models in mixtures():
        a=average(models,bank,0)
        threshold,calibration=select_threshold(a,cg)
        b=average(models,bank,1)
        c=counts(b>=threshold,dg[1],dg[2]).sum(0)
        k=len(models)
        nb=sum(v==B for v,s in models)
        rows.append(dict(K=k,B=nb,D=k-nb,Members=" ".join(f"{v}_{s}" for v,s in models),
                         Threshold=threshold,ThresholdDice=calibration,DevDice=float(dice(c))))
    aggregate=[]
    for key in sorted({(r['K'],r['B'],r['D']) for r in rows}):
        val=[r["DevDice"] for r in rows if (r["K"],r["B"],r["D"])==key]
        aggregate.append(dict(K=key[0],B=key[1],D=key[2],Subsets=len(val),MeanDice=float(np.mean(val)),
                              SubsetSD=float(np.std(val,ddof=1)) if len(val)>1 else None))
    return rows,aggregate


def plot_sizes(out,summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,(a,b)=plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
    for field,name,col in (("B","V5b","#186582"),("D","V5d13","#C14D23")):
        r=[x for x in summary if x[field]==x['K']]
        a.plot([x["K"] for x in r],[100*x["MeanDice"] for x in r],"o-",label=name,color=col)
    a.set(xticks=list(range(1,6)),xlabel="Number of models",ylabel="Mean dev500 Dice (%)",title="All within-family subsets")
    a.legend(frameon=False)
    five=[x for x in summary if x["K"]==5][::-1]
    for j,r in enumerate(five):
        color=("#186582" if r["B"]==5 else "#C14D23" if r["D"]==5 else "#665798")
        b.scatter(j,100*r["MeanDice"],s=60,color=color)
    b.set_xticks(np.arange(len(five)),[f"{r['B']} B + {r['D']} D" for r in five])
    b.set(title="Five distinct seeds per ensemble",ylabel="Mean dev500 Dice (%)")
    lo,hi=a.get_ylim();l,h=b.get_ylim()
    low=min(lo,l); high=max(hi,h)
    for ax in (a,b):
        ax.set_ylim(low,high)
        ax.grid(axis="y",alpha=.2)
    fig.suptitle("FIRECOMMANDER  /  Exploratory ensemble comparison",weight="bold")
    fig.savefig(out/"ensemble_size.png",dpi=160)
    plt.close(fig)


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
        info,dpath=pairs[seed][D]
        manifest=loadjson(dpath.parent/"pair.json")
        if manifest["code"]!=cfg["code"] or Path(manifest["baseline"]).parent.name!=refs[seed].parent.name:
            raise ValueError(f"Different Step 34 source or paired baseline for seed {seed}")
        row=next(r for r in info["metrics"] if r["Partition"]=="dev500")
        with np.load(dpath/"dev500_counts.npz",allow_pickle=False) as f:
            if f["counts"].sum(0).tolist()!=[row[k] for k in ("TP","FP","FN","TN")]:
                raise ValueError(f"Step 34 saved counts differ from its metrics for seed {seed}")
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
    out=ROOT/"outputs"/"step35_v2"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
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
    best,grid=choose_shift(cal,cids,cg)
    m.write(out/"shift_threshold500.csv",grid)
    m.write(out/"selected_shift.csv",[best])
    shifted=shifted_distances(dev,ids,dg[0],best["Shift"])
    candidates["WindDilation"]=report("WindDilation",best["Radius"],dg,shifted<=best["Radius"])
    print("Wind baseline: shift",best["Shift"],"radius",best["Radius"],"| north-up and FROM assumed.")
    bank={}; replay=[]
    indices=list(range(12)) if args.all_channels else [8]
    # Check every model before permutation or ensembling.
    for seed in SEEDS:
        for v,path in ((B,refs[seed]),(D,pairs[seed][D][1])):
            net,t=restore(m,path,v,seed)
            a,b=(m.api.V5bDataset(x.cached) for x in (cal,dev)) if v==B else (cal,dev)
            real=forward(m,net,b,ids)
            c=report(f"{v}_{seed}",t,dg,real>=t,real)
            with np.load(path/"dev500_counts.npz",allow_pickle=False) as old:
                audit=replay_audit(ids,old["indices"],old["counts"],c,real,t,dg,v,seed,args.strict)
            replay.append(audit)
            m.write(out/"replay_audit.csv",replay)
            print(f"  Replay {v} {seed}: {audit['Status']} L1={audit['CountL1']} minimum flips={audit['MinChangedLabels']}",flush=True)
            single[v].append(c)
            bank[v,seed]=(forward(m,net,a,cids),real,t)
            # Compare spatial sectors under the same real-wind definition as Step 34.
            imgs=[(s[mask],y[mask],p[mask]) for s,mask,y,p in zip(real,dg[2],dg[1],dg[0])]
            sectors.extend(m.sector_table(imgs,dev,ids,t,seed,v))
            del net
    if any(r["Status"]=="review" for r in replay):
        raise SystemExit(f"Replay requires review. No comparisons released. See {out/'replay_audit.csv'}")
    if any(r["Status"]=="warn" for r in replay):
        print("WARNING: small replay differences. All primary analyses below use recomputed counts.")
    ss,det=sensitivity(single,dg)
    m.write(out/"subset_summary.csv",ss)
    m.write(out/"subset_by_seed.csv",det)
    for name,models in (("V5b_mean5",[B]),("V5d13_mean5",[D]),("Combined_mean10",[B,D])):
        members=[(v,q) for v in models for q in SEEDS]
        a,b=[average(members,bank,k) for k in (0,1)]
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
    contrasts=[]
    for left,right in (("WindDilation","Dilation"),("V5d13_mean5","V5b_mean5"),("Combined_mean10","V5b_mean5")):
        delta=resample({left:candidates[left]},[candidates[right]])[0]
        contrasts.append(dict(Left=left,Right=right,DeltaDice=delta["DeltaVsMeanB"],
                              ImageLow=delta["ImageLow"],ImageHigh=delta["ImageHigh"]))
    m.write(out/"paired_contrasts.csv",contrasts)
    print("Evaluating 82 pre-specified subsets, no ranking or winner selection...",flush=True)
    combinations,curve=ensemble_table(bank,cg,dg)
    m.write(out/"ensemble_subsets.csv",combinations)
    m.write(out/"ensemble_size.csv",curve)
    plot_sizes(out,curve)
    for r in curve:
        print(f"  k={r['K']} B={r['B']} D={r['D']} subsets={r['Subsets']} mean Dice={r['MeanDice']:.5f}")
    # Reopen one model at a time to keep the GPU footprint low.
    for seed in SEEDS:
        for v,path in ((B,refs[seed]),(D,pairs[seed][D][1])):
            net,t=restore(m,path,v,seed)
            real=bank[v,seed][1]
            base_ds=m.api.V5bDataset(dev.cached) if v==B else dev
            for index in (indices if v==B else [8]):
                channel=m.ORIGINAL[index]
                def swapped(mp):
                    return ReplacePlane(base_ds,mp,index) if v==B else dev.shuffled(mp)
                if index==8:
                    mixed=forward(m,net,swapped(mapping),ids)
                    changes.append(dict(Model=v,Channel=channel,Seed=seed,Group="full_fixed777",Draw=0,**effect(real,mixed,t,dg)))
                for j,perm in enumerate(perms,1):
                    mixed=forward(m,net,swapped(perm),cleanids)
                    changes.append(dict(Model=v,Channel=channel,Seed=seed,Group="clean",Draw=j,**effect(real[ok],mixed,t,clean)))
                print(f"{v} seed {seed} {channel} complete | {perf_counter()-start:.1f}s",flush=True)
            m.write(out/"permutation_details.csv",changes)
            del net
    summary=[]
    for v,channel,group in sorted({(x["Model"],x["Channel"],x["Group"]) for x in changes}):
        r=[x for x in changes if (x["Model"],x["Channel"],x["Group"])==(v,channel,group)]
        vals=[np.mean([x["RealMinusShuffled"] for x in r if x["Seed"]==seed]) for seed in SEEDS]
        row=dict(Model=v,Channel=channel,Group=group,Images=len(ids) if group=="full_fixed777" else len(cleanids),
                 DrawsPerSeed=len(r)//5,**m.describe_delta(vals))
        for key in ("RealDice","ShuffledDice","MeanAbsScoreChange","MeanAbsOnFire","Flips","FlipFraction","ChangedOnFire","ShuffleExtraFP","ShuffleExtraFN"):
            a=[x[key] for x in r if x[key] is not None]
            row[key]=float(np.mean(a)) if a else None
        summary.append(row)
        print(f"{v} {channel} {group}: real minus shuffled={row['Mean']:+.5f}, mean flips={row['Flips']:.1f}, mean absolute score change={row['MeanAbsScoreChange']:.6f}")
    m.write(out/"permutation_summary.csv",summary)
    (out/"notes.txt").write_text(
        f"Inputs {args.run}\nScript SHA256 {sha(Path(__file__))}\n"
        "Exploratory dev500. No eval.zarr, reserved IDs or training. Thresholds and radius selected only on threshold500. "
        "Euclidean dilation from previous==1 within each tile. Unknown previous pixels are not sources. Invalid targets excluded. "
        "Ensembles average sigmoid scores without asserting calibration. Mixed quintets contain exactly one member per seed. "
        "Subset SD is descriptive: overlapping subsets are dependent. Never choose the best subset on dev500. "
        "Shifted dilation uses source-local wind, 0 to 3 pixels rounded on each axis, zero for missing direction. "
        "Replay L1 is the count discrepancy, not pixel identity. L1/2 is a minimum count of changed labels. "
        "Small nonzero differences must pass an exploratory L1 <= 50 and local 1e-6 boundary check. "
        "Permutations hold weights and thresholds fixed. Sensitivity to corruption is not a causal estimate. "
        f"All B channels={args.all_channels}, repeats={args.repeats}, strict replay={args.strict}. "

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
    p.add_argument("--all-channels",action="store_true",help="Also permute the other 11 B inputs within the clean subset.")
    p.add_argument("--strict",action="store_true",help="Require exact per-image replay counts.")
    args=p.parse_args()
    if args.repeats<1:p.error("--repeats must be positive")
    execute(args)
