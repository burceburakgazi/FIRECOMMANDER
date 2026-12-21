"""FIRECOMMANDER Step 36. Run from src beside the Step 34 script.
Read only train.zarr metadata and non-reserved elevation tiles. No label values,
training, threshold fitting or new split selection. Requires numpy and zarr.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from datetime import datetime
import numpy as np

ROOT=Path(__file__).resolve().parent.parent
STEP34=ROOT/'outputs'/'step34_v3'/'run_main_4c5c42d47929'/'split_plan.npz'
STEP33=ROOT/'outputs'/'step33'/'run_main_454513a2c612'/'split_plan.npz'
KEYS={'train_indices':('train',6000),'validation_indices':('historical',300),
      'early_stop_indices':('stop',500),'threshold_indices':('threshold',500),
      'dev500':('dev500',500),'reserved_for_future':('reserve',500)}

def groups(plan,n,keys=KEYS):
    used=np.zeros(n,bool)
    answer={}
    if set(plan)!=set(keys):
        raise ValueError(f"Unexpected plan keys {list(plan)}. Expected {list(keys)}")
    for k,(name,size) in keys.items():
        a=plan[k]
        if a.ndim!=1 or a.dtype.kind not in 'iu' or a.size!=size:
            raise ValueError(f"Check {k} shape, type and expected size {size}")
        if (a>=n).any() or (a<0).any() or np.unique(a).size!=size or used[a].any():
            raise ValueError("Invalid or overlapping IDs in "+k)
        used[a]=True
        answer[name]=np.sort(a.astype(np.int64))
    answer['outside_plan']=np.flatnonzero(~used)
    return answer

def fingerprint(tile):
    if not np.isfinite(tile).all():return 'nonfinite'
    if np.min(tile)==np.max(tile):return 'constant'
    return hashlib.sha256(np.ascontiguousarray(tile).tobytes()).hexdigest()

def audit(a,g):
    # Request only eligible indices in ascending order, grouped by first-axis chunk.
    eligible={int(i):name for name,ids in g.items() if name!='reserve' for i in ids}
    ids=np.array(sorted(eligible),dtype=np.int64)
    stride=min(int(a.chunks[0]),2048)
    records=[]
    for start in range(0,a.shape[0],stride):
        ix=ids[(ids>=start)&(ids<start+stride)]
        if not ix.size:continue
        tiles=np.asarray(a.oindex[ix,:,:])
        if tiles.shape!=(len(ix),64,64):raise ValueError('Unexpected elevation block')
        for i,tile in zip(ix,tiles):
            records.append((int(i),eligible[int(i)],fingerprint(tile)))
        print(f"Checked {len(records)}/{len(ids)} elevation tiles",flush=True)
    if len(records)!=len(eligible):raise ValueError('Missing rows')
    return records

def tables(records,g):
    names=[k for k in g if k!='reserve']
    values={name:[] for name in names}
    for i,name,key in records:values[name].append(key)
    valid={name:{h for h in hs if len(h)==64} for name,hs in values.items()}
    summary=[]; matrix=[]
    for name,hs in values.items():
        matched=[h for h in hs if len(h)==64]
        summary.append(dict(Group=name,Tiles=len(hs),Constant=hs.count('constant'),
                            Nonfinite=hs.count('nonfinite'),DistinctMaps=len(valid[name]),
                            RepeatsWithinGroup=len(matched)-len(valid[name])))
        for other in names:
            if other!=name:
                matrix.append(dict(Group=name,Reference=other,Eligible=len(matched),
                                   MatchingTiles=sum(h in valid[other] for h in matched),
                                   DistinctMatches=len(valid[name]&valid[other])))
    prior=set().union(*(valid[name] for name in names if name!='outside_plan'))
    pool=[h for h in values['outside_plan'] if len(h)==64 and h not in prior]
    return summary,matrix,len(pool),len(set(pool))

def save(out,name,rows):
    with (out/name).open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def main():
    import zarr
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,default=STEP34)
    args=p.parse_args()
    data=ROOT/'data'/'raw'/'ndws'/'train.zarr'
    z=zarr.open_group(str(data),mode='r')
    a=z['elevation']
    if a.shape[1:]!=(64,64) or z['FireMask'].shape!=a.shape:raise ValueError("Check grid shape")
    with np.load(args.plan,allow_pickle=False) as plan:
        g=groups(plan,a.shape[0])
        if STEP33.is_file():
            with np.load(STEP33,allow_pickle=False) as prev:
                if any(not np.array_equal(plan[k],prev[k]) for k in KEYS):
                    raise ValueError("Step 33 and 34 plans differ")
            print('Step 33 and 34 split plans match.')
    meta=dict(Plan=str(args.plan),PlanSHA256=hashlib.sha256(args.plan.read_bytes()).hexdigest(),
              SplitSizes={k:len(v) for k,v in g.items()},RootAttributeNames=sorted(z.attrs.keys()),
              ArrayShapes={k:list(map(int,z[k].shape)) for k in sorted(z.array_keys())},
              GroupNames=sorted(z.group_keys()))
    print('Disjoint image IDs:',meta['SplitSizes'])
    print('Available arrays:',list(meta['ArrayShapes']))
    print('Metadata keys:',meta['RootAttributeNames'],'Groups:',meta['GroupNames'])
    records=audit(a,g)
    summary,matrix,pool,unique=tables(records,g)
    out=ROOT/'outputs'/'step36'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True)
    save(out,'elevation_summary.csv',summary)
    save(out,'overlap.csv',matrix)
    save(out,'map_keys.csv',[dict(Image=i,Group=name,ElevationKey=key) for i,name,key in records])
    meta.update(OutsidePlanWithoutKnownMapMatch=pool,DistinctOutsideMapsWithoutKnownMatch=unique)
    (out/'inventory.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    for r in matrix:
        if r['Reference']=='train':
            print(f"{r['Group']} exact elevation match to train: {r['MatchingTiles']}/{r['Eligible']} eligible tiles")
    print(f"Outside plan, no exact match to any checked V5 partition: {pool} tiles, {unique} distinct maps.")
    print("Constant and nonfinite maps excluded. Exact maps are location proxies only.")
    print("Neither event independence nor absence of partial overlap is established.")
    print("Outside-plan IDs may have been used in earlier work. No split selected.")
    print("Reserve IDs checked for disjointness only. No reserve tile analysis or eval.zarr access.")
    print("Saved:",out)

if __name__=='__main__':main()
