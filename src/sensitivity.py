"""Secondary analyses. Run after run.py, in the same environment."""
import csv
import gzip
from collections import defaultdict
from pathlib import Path

import numpy as np

from run import ROOT, PAIRS, SEEDS, REPEATS, graph_views, parts, fit_cca, kernels
from run import graph_score, draw, threshold, auc, save_csv


def rows(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path,'rt',newline='') as f:
        yield from csv.DictReader(f)


def matched(data, result):
    summary = []
    raw = []
    metric = {(r['pair'],int(r['seed'])):r for r in rows(result/'metrics.csv') if r['batch']=='8'}
    for k,(left,right) in enumerate(PAIRS):
        pair = left+'-'+right
        lx,rx = graph_views(data,left),graph_views(data,right)
        a,b,n = [np.concatenate([u,v]) for u,v in zip(lx,rx)]
        n1,n2 = len(lx[2]),len(rx[2])
        for seed in SEEDS:
            train, _, _, id_pool, test_id, od_pool, test_od = parts(n1,n2,seed)
            test = np.r_[test_id,test_od]
            label = np.r_[np.zeros(len(test_id)),np.ones(len(test_od))]
            za,zb,_ = fit_cca(a,b,train)
            rng = np.random.default_rng([seed,k,8001])
            left_by_size, right_by_size = defaultdict(list),defaultdict(list)
            for pool,by_size in [(id_pool,left_by_size),(od_pool,right_by_size)]:
                for g in pool:
                    by_size[n[g]].append(g)
            common = sorted(left_by_size.keys() & right_by_size.keys())
            flips, auc_left, auc_right = [], [], []
            cutoff=float(metric[pair,seed]['dynamic_threshold'])
            for rep in range(REPEATS):
                l,r = [],[]
                for size in common:
                    keep = min(len(left_by_size[size]),len(right_by_size[size]))
                    l.extend(rng.permutation(left_by_size[size])[:keep])
                    r.extend(rng.permutation(right_by_size[size])[:keep])
                assert np.array_equal(n[l],n[r])
                # The same seven pair slots are used in both peer sets of a target.
                pick = draw(rng,len(test),len(l),7)
                sl = graph_score(*kernels(za,zb,test,l),pick)
                sr = graph_score(*kernels(za,zb,test,r),pick)
                flips.append((sl>cutoff)!=(sr>cutoff))
                auc_left.append(auc(label,sl))
                auc_right.append(auc(label,sr))
                for i,g in enumerate(test):
                    raw.append(dict(pair=pair,seed=seed,repeat=rep,graph=(left+':'+str(g+1)
                        if g<n1 else right+':'+str(g-n1+1)),ood=int(label[i]),
                        id_score=sl[i],ood_score=sr[i],threshold=cutoff))
            f = np.stack(flips)
            summary.append(dict(pair=pair,seed=seed,batch=8,matched_pairs=len(l),pool_per_source=len(id_pool),
                                coverage=len(l)/len(id_pool),trials=f.size,flips=int(f.sum()),flip=f.mean(),
                                flip_id=f[:,label==0].mean(),flip_ood=f[:,label==1].mean(),
                                id_auc=np.mean(auc_left),ood_auc=np.mean(auc_right)))
    save_csv(result/'matched.csv',summary)
    with gzip.open(result/'matched-scores.csv.gz','wt',newline='') as f:
        w=csv.DictWriter(f,raw[0].keys())
        w.writeheader()
        w.writerows(raw)


def clipped(result):
    all_cal = defaultdict(list)
    lookup = defaultdict(list)
    for r in rows(result/'calibration.csv'):
        if r['batch']=='16':
            all_cal[r['pair'],r['seed']].append([float(r['dynamic']),float(r['frozen'])])
    for r in rows(result/'scores.csv.gz'):
        if r['batch']=='16':
            lookup[r['pair'],r['seed']].append([float(r[key]) for key in ('ood','id','ood_score','frozen')])
    summary = []
    for key, records in lookup.items():
        calibration = np.array(all_cal[key])
        arr = np.array(records).reshape(REPEATS,-1,4)
        label = arr[0,:,0]
        base = arr[:,:,3]
        assert np.array_equal(arr[:,:,0], np.broadcast_to(label,arr[:,:,0].shape))
        assert np.array_equal(base,np.broadcast_to(base[0],base.shape))
        for cap in (0., .25, .5, 1., float('inf')):
            cal = calibration[:,1] + np.clip(calibration[:,0]-calibration[:,1],-cap,cap)
            cutoff = threshold(cal)
            left = base+np.clip(arr[:,:,1]-base,-cap,cap)
            right = base+np.clip(arr[:,:,2]-base,-cap,cap)
            certified = (base[0]+cap<=cutoff) | (base[0]-cap>cutoff)
            flip = (left>cutoff)!=(right>cutoff)
            assert not np.any(flip[:,certified])
            row=dict(pair=key[0],seed=key[1],batch=16,cap=cap,threshold=cutoff,certified=certified.mean(),
                     flips=int(flip.sum()),trials=flip.size,flip=flip.mean())
            for name,score in [('id',left),('ood',right)]:
                row[name+'_auc'] = np.mean([auc(label,s) for s in score])
                row[name+'_fpr'] = (score[:,label==0]>cutoff).mean()
                row[name+'_tpr'] = (score[:,label==1]>cutoff).mean()
            summary.append(row)
    save_csv(result/'clipped.csv',summary)


def descriptor_overlaps(data, result):
    """Filter exact matches of the topology descriptors used by the fitted encoder."""
    target = defaultdict(dict)
    for r in rows(result/'targets.csv'):
        if r['batch']=='16':
            target[r['pair'],r['seed']][r['graph']]=r
    splits = defaultdict(list)
    for r in rows(result/'splits.csv'):
        if r['role'] in ('train','calibration','cal_peers','test_ID_peers','test_OOD_peers'):
            splits[r['pair'],r['seed']].append((r['role'],r['graph']))
    summary = []
    for left,right in PAIRS:
        fingerprint = {}
        for db in (left,right):
            a,b,_=graph_views(data,db)
            for i,vec in enumerate(np.c_[a,b]):
                # Round at 12 decimals to absorb changes in floating sum order.
                fingerprint[f'{db}:{i+1}']=tuple(np.round(vec,12))
        for seed in SEEDS:
            pair=left+'-'+right
            key=(pair,str(seed))
            other={fingerprint[g] for _,g in splits[key]}
            train={fingerprint[g] for role,g in splits[key] if role=='train'}
            for label in ('0','1'):
                r=[v for v in target[key].values() if v['ood']==label]
                kept=[v for v in r if fingerprint[v['graph']] not in other]
                summary.append(dict(pair=pair,seed=seed,ood=label,original=len(r),kept=len(kept),
                        train_matches=sum(fingerprint[v['graph']] in train for v in r),
                        flips=sum(int(v['flips']) for v in kept),trials=sum(int(v['trials']) for v in kept)))
    save_csv(result/'descriptor-overlap.csv',summary)


def bootstrap(result):
    group = defaultdict(lambda:defaultdict(lambda:np.zeros(4)))
    for r in rows(result/'targets.csv'):
        if r['batch']=='16':
            group[r['pair'],r['ood']][r['graph']] += np.array([float(r[k]) for k in
                ('flips','iid_flips','ood_same_flips','trials')])
    rng = np.random.default_rng(137)
    output = []
    for left,right in PAIRS:
        pair=left+'-'+right
        estimates, obs, num_unique = [], [], []
        for label in ('0','1'):
            values=np.array(list(group[pair,label].values()))
            num_unique.append(len(values))
            boot = []
            for _ in range(2000):
                nom = values[rng.integers(len(values),size=len(values))].sum(0)
                boot.append(nom[:3]/nom[3])
            estimates.append(boot)
            total=values.sum(0)
            obs.append(total[:3]/total[3])
        b = np.mean(estimates,axis=0)
        o = np.mean(obs,axis=0)
        for name,sample,point in [('flip',b[:,0],o[0]),('id_same',b[:,1],o[1]),
                ('ood_same',b[:,2],o[2]),('flip_minus_id_same',b[:,0]-b[:,1],o[0]-o[1])]:
            low,high=np.quantile(sample,[.025,.975])
            output.append(dict(pair=pair,quantity=name,estimate=point,lower=low,upper=high,
                              unique_id=num_unique[0],unique_ood=num_unique[1],resamples=len(b)))
    save_csv(result/'intervals.csv',output)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',default=ROOT/'data',type=Path)
    p.add_argument('--output',default=ROOT/'results',type=Path)
    args=p.parse_args()
    bootstrap(args.output)
    clipped(args.output)
    matched(args.data,args.output)
    descriptor_overlaps(args.data,args.output)
