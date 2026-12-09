"""Replay frozen HGOOD exports using the study's held-out split and companion draws."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from run import ROOT, BATCHES, PAIRS, REPEATS, SEEDS, auc, draw, graph_score, kernels, threshold


def replay(export_path, splits_path, pair, seed, batch, dest):
    with np.load(export_path, allow_pickle=False) as data:
        ids = data['graph_ids'].astype(str).tolist()
        trained = data['train_ids'].astype(str).tolist()
        vectors = [data[k].astype(float) for k in ('g_f','g_s')]
        static = data['static_score'].astype(float)
        mu, sd = (float(data[k].item()) for k in ('g_mean','g_std'))
    if len(set(ids))!=len(ids) or vectors[0].shape!=vectors[1].shape:
        raise ValueError('Duplicate identifiers or mismatched graph vectors')
    if any(x.ndim!=2 or len(x)!=len(ids) for x in vectors) or static.shape!=(len(ids),):
        raise ValueError('Expected a vector pair and one static score for every ID')
    if not all(np.isfinite(x).all() for x in [*vectors,static,mu,sd]) or sd<=0:
        raise ValueError('Nonfinite values or invalid training standard deviation')
    for i,x in enumerate(vectors):
        norms = np.linalg.norm(x,axis=1,keepdims=True)
        if np.any(norms==0):
            raise ValueError('Upstream zero-length vector: inspect the checkpoint')
        vectors[i] = x/norms
    by_id = {g:i for i,g in enumerate(ids)}
    roles = {}
    with open(splits_path,newline='') as f:
        for r in csv.DictReader(f):
            if r['pair']==pair and r['seed']==str(seed):
                roles.setdefault(r['role'],[]).append(by_id[r['graph']])
    if sorted(ids[i] for i in roles['train'])!=sorted(trained):
        raise ValueError('Checkpoint training IDs must match this split')
    roles = {key:np.array(v) for key,v in roles.items()}
    target = np.r_[roles['test_ID'],roles['test_OOD']]
    label = np.r_[np.zeros(len(roles['test_ID']),int),np.ones(len(roles['test_OOD']),int)]
    pool = np.r_[roles['test_ID_peers'],roles['test_OOD_peers']]
    cal,cp = roles['calibration'],roles['cal_peers']
    p = batch-1
    ix = ['-'.join(v) for v in PAIRS].index(pair)
    rng = np.random.default_rng([seed,ix,batch])
    ref = rng.choice(roles['train'],p,replace=False)
    assert np.array_equal(ref,roles['frozen_B'+str(batch)])
    ck = kernels(*vectors,cal,cp)
    tk = kernels(*vectors,target,pool)
    def combine(component,indices):
        return static[indices]+(component-mu)/sd
    cal_live = graph_score(*ck,draw(rng,len(cal),len(cp),p))
    cutoff = threshold(combine(cal_live,cal))
    fixed = []
    for indices in (cal,target):
        graph_term=graph_score(*kernels(*vectors,indices,ref),np.tile(np.arange(p),(len(indices),1)))
        fixed.append(combine(graph_term,indices))
    fixed_thr=threshold(fixed[0])
    names = ['id','id2','mixed','ood','ood2']
    a,b = len(roles['test_ID_peers']),len(roles['test_OOD_peers'])
    dest.mkdir(parents=True,exist_ok=True)
    prefix = f'{pair}-{seed}-B{batch}'
    comparisons = []
    aucs = []
    with gzip.open(dest/(prefix+'-scores.csv.gz'),'wt',newline='') as f:
        w=csv.writer(f)
        w.writerow(['repeat','graph','ood_target','threshold','frozen_threshold','frozen_full',
                    *[s+'_graph' for s in names],*[s+'_full' for s in names]])
        for rep in range(REPEATS):
            component=[]
            for n_ood in [0,0,p//2,p,p]:
                li=draw(rng,len(target),a,p-n_ood)
                ri=draw(rng,len(target),b,n_ood)+a
                component.append(graph_score(*tk,np.c_[li,ri]))
            full=[combine(score,target) for score in component]
            dec=[s>cutoff for s in full]
            comparisons.append([np.mean(dec[0]!=dec[3]),np.mean(dec[0]!=dec[1])])
            aucs.append([auc(label,full[0]),auc(label,full[3])])
            for j,t in enumerate(target):
                w.writerow([rep,ids[t],label[j],cutoff,fixed_thr,fixed[1][j],
                            *[s[j] for s in component],*[s[j] for s in full]])
    result=dict(pair=pair,seed=seed,batch=batch,targets=len(target),paired_trials=len(target)*REPEATS,
                flip=float(np.mean(comparisons,axis=0)[0]),id_same=float(np.mean(comparisons,axis=0)[1]),
                id_auc=float(np.mean(aucs,axis=0)[0]),ood_auc=float(np.mean(aucs,axis=0)[1]),
                frozen_auc=float(auc(label,fixed[1])),dynamic_threshold=float(cutoff),
                export_sha256=hashlib.sha256(export_path.read_bytes()).hexdigest())
    (dest/(prefix+'-summary.json')).write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('export',type=Path)
    p.add_argument('--pair',required=True,choices=['-'.join(v) for v in PAIRS])
    p.add_argument('--seed',required=True,type=int,choices=SEEDS)
    p.add_argument('--batch',default=16,type=int,choices=BATCHES)
    p.add_argument('--splits',default=ROOT/'results/splits.csv',type=Path)
    p.add_argument('--out',required=True,type=Path)
    args=p.parse_args()
    print(json.dumps(replay(args.export,args.splits,args.pair,args.seed,args.batch,args.out),indent=2))
