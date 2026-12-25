"""Rank audits and independent training banks for the archived B=16 graph fits."""
import argparse
import csv
from collections import defaultdict

import numpy as np

from run import PAIRS, REPEATS, ROOT, SEEDS, draw, graph_score, kernels, save_csv, threshold

H200 = ROOT / 'experiments/h200-nvl'
HDFS = ROOT / 'experiments/hdfs-event-time/scores'
OUT = ROOT / 'results/ranking-banks'
SPLIT = ROOT / 'results/splits.csv'
METRICS = ('auroc', 'ap', 'recall', 'fpr')


def metrics(scores, cutoff, pos, neg):
    """Exact weighted ROC area and non-interpolated AP, including score ties."""
    if not np.isfinite(scores).all():
        raise ValueError('Non-finite scores')
    order = np.argsort(-scores)
    start = np.r_[0, 1 + np.flatnonzero(np.diff(scores[order]))]
    tp = np.add.reduceat(pos[order], start).astype(float)
    fp = np.add.reduceat(neg[order], start).astype(float)
    p, n = tp.sum(), fp.sum()
    roc = (tp @ (n - np.cumsum(fp) + .5*fp)) / (p*n)
    ap = (tp @ (np.cumsum(tp) / np.cumsum(tp+fp))) / p
    alarm = scores > cutoff
    return dict(auroc=roc, ap=ap, recall=pos[alarm].sum()/p, fpr=neg[alarm].sum()/n)


def views(data):
    vectors = []
    for key in ('g_f', 'g_s'):
        x = data[key].astype(float)
        vectors.append(x / np.linalg.norm(x, axis=1, keepdims=True))
    return vectors


def banks(vectors, static, mu, sd, pool, cal, targets, pos, neg, record, rng, hdfs=False):
    # Repeated training signatures on HDFS retain their empirical multiplicity.
    rows = np.r_[np.unique(cal), targets]
    cal_idx = np.unique(cal, return_inverse=True)[1]
    row, col, diag = kernels(*vectors, rows, pool)
    for k in (15, 64, 128, len(pool)):
        if k < len(pool):
            weights = np.zeros((len(pool), 100))
            for j in range(100):
                weights[rng.choice(len(pool), k, replace=False), j] = 15 / k
            policy = 'bank_' + str(k)
        else:
            weights = np.full((len(pool), 1), 15 / k)
            policy = 'bank_all'
        term = .5 * (np.log(row @ weights) + np.log(col @ weights)) - diag[:, None]
        full = static[rows, None] + (term - mu)/sd
        for j, scores in enumerate(full.T):
            sample = scores[cal_idx]
            tau = np.quantile(sample, .95, method='higher') if hdfs else threshold(sample)
            record(policy, j, scores[-len(targets):], tau, pos, neg)


def tu_case(base, split, detector, ix, seed, rows):
    pair = '-'.join(PAIRS[ix])
    tag = f'{pair}-{seed}'
    with np.load(base / (tag + '.npz')) as d:
        ids = {g: i for i, g in enumerate(d['graph_ids'])}
        trained = d['train_ids'].tolist()
        vectors = views(d)
        static, mu, sd = d['static_score'], d['g_mean'].item(), d['g_std'].item()
    roles = defaultdict(list)
    with split.open() as stream:
        for r in csv.DictReader(stream):
            if r['pair'] == pair and int(r['seed']) == seed:
                roles[r['role']].append(ids[r['graph']])
    roles = {k: np.array(v) for k,v in roles.items()}
    train = roles['train']
    assert [ids[g] for g in trained] == train.tolist()
    cal, cp = roles['calibration'], roles['cal_peers']
    left, right = roles['test_ID_peers'], roles['test_OOD_peers']
    target = np.r_[roles['test_ID'], roles['test_OOD']]
    assert len(np.unique(np.r_[train, cal, cp, left, right, target])) == sum(
        map(len, [train,cal,cp,left,right,target]))
    pos = np.isin(target, roles['test_OOD']).astype(int)
    neg = 1 - pos
    rng = np.random.default_rng([seed,ix,16])
    assert np.array_equal(rng.choice(train,15,replace=False), roles['frozen_B16'])
    cal_term = graph_score(*kernels(*vectors,cal,cp),draw(rng,len(cal),len(cp),15))
    cutoff = threshold(static[cal] + (cal_term-mu)/sd)

    def record(policy, repeat, scores, tau, positive=pos, negative=neg):
        rows.append(dict(detector=detector,pair=pair,seed=seed,policy=policy,repeat=repeat,
                         cutoff=tau, **metrics(scores,tau,positive,negative)))

    def live(component):
        return static[target] + (component-mu)/sd

    tk = kernels(*vectors,target,np.r_[left,right])
    n = len(target)
    counts = {'id':0,'id2':0,'mixed':7,'ood':15,'ood2':15}
    for j in range(REPEATS):
        predictions = {}
        for policy, k in counts.items():
            peers = np.c_[draw(rng,n,len(left),15-k),draw(rng,n,len(right),k)+len(left)]
            score = live(graph_score(*tk,peers))
            predictions[policy] = score > cutoff
            record(policy,j,score,cutoff)
        rows[-2]['source_flip'] = np.mean(predictions['id'] != predictions['ood'])
        rows[-2]['same_flip'] = np.mean(predictions['id'] != predictions['id2'])

    extra = np.random.default_rng([2188,ix,seed])
    for rate in (1,5,10):
        for j in range(REPEATS):
            k = extra.binomial(15,rate/100,size=n)
            # Draw both ordered lists without replacement, then take disjoint prefixes.
            a = np.argsort(extra.random((n,len(left))),axis=1)[:,:15]
            b = np.argsort(extra.random((n,len(right))),axis=1)[:,:15]+len(left)
            peers = np.where(np.arange(15)[None,:] < k[:,None],b,a)
            record('rate_'+str(rate), j, live(graph_score(*tk,peers)), cutoff)
    # Size-normalization is a constant shift for equally sized panels.
    # Only ranks are interpreted here. Source grouping needs oracle labels.
    for policy in ('joint','by_source'):
        component = np.empty(n)
        groups = [np.arange(n)] if policy == 'joint' else [np.flatnonzero(pos), np.flatnonzero(neg)]
        for group in groups:
            a,b,d = kernels(*vectors,target[group],target[group])
            np.fill_diagonal(a,0)
            np.fill_diagonal(b,0)
            component[group] = .5*(np.log(a.sum(1))+np.log(b.sum(1))) - d + np.log(15/(len(group)-1))
        record(policy,0,live(component),cutoff)
    banks(vectors,static,mu,sd,train,cal,target,pos,neg,record,
          np.random.default_rng([1313,ix,seed]))


def hdfs_case(seed, rows):
    name = 'hgood' if seed == 41 else f'hgood-seed-{seed}'
    with np.load(HDFS/'block-index.npz') as idx, np.load(HDFS/name/'raw-alarms.npz') as a, \
         np.load(HDFS/name/'calibration.npz') as c, np.load(HDFS/(name+'-vectors.npz')) as d:
        test = a['test_row_indices']
        labels = idx['label'][test].astype(int)
        pattern = idx['pattern']
        train = pattern[idx['train_sample']]
        assert not idx['label'][idx['train_sample']].any()
        cal = pattern[c['row_index']]
        targets, inverse = np.unique(pattern[test],return_inverse=True)
        pos = np.bincount(inverse,weights=labels)
        neg = np.bincount(inverse,weights=1-labels)

        def record(policy,j,scores,tau,positive,negative):
            rows.append(dict(detector='HGOOD',pair='HDFS',seed=seed,policy=policy,repeat=j,
                             cutoff=tau,**metrics(scores,tau,positive,negative)))

        record('natural',0,a['natural_scores'],np.quantile(c['scores'],.95,method='higher'),
               labels,1-labels)
        banks(views(d), d['static'], d['g_mean'].item(), d['g_std'].item(), train,
              cal,targets,pos,neg,record,np.random.default_rng([1313,3,seed]),hdfs=True)


def summarize(rows, output):
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[k] for k in ('detector','pair','seed','policy'))].append(row)
        row.setdefault('source_flip','')
        row.setdefault('same_flip','')
    means = []
    for (det,pair,seed,policy), values in grouped.items():
        entry = dict(detector=det,pair=pair,seed=seed,policy=policy,n=len(values))
        for key in METRICS:
            a = [v[key] for v in values]
            entry[key] = np.mean(a)
            entry[key+'_sd'] = np.std(a,ddof=1) if len(a)>1 else ''
        for key in ('source_flip','same_flip'):
            known = [v[key] for v in values if v[key] != '']
            entry[key] = np.mean(known) if known else ''
        means.append(entry)
    output.mkdir(exist_ok=True,parents=True)
    save_csv(output/'per_draw.csv',rows)
    save_csv(output/'per_fit.csv',means)
    by_pair = defaultdict(list)
    for row in means:
        by_pair[(row['detector'],row['pair'],row['policy'])].append(row)
    summary = []
    for (det,pair,policy),values in by_pair.items():
        entry = dict(detector=det,pair=pair,policy=policy,fits=len(values))
        for key in (*METRICS,'recall_sd','source_flip','same_flip'):
            known = [r[key] for r in values if r[key] != '']
            entry[key] = np.mean(known) if known else ''
        summary.append(entry)
    save_csv(output/'summary.csv',summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['main','goodd','horizon','hdfs'])
    mode = parser.parse_args().mode
    rows = []
    if mode == 'hdfs':
        for seed in SEEDS:
            hdfs_case(seed, rows)
    else:
        base,split,detector = {
            'main':(H200/'hgood/full/exports',SPLIT,'HGOOD'),
            'goodd':(H200/'external/bank-exports',SPLIT,'GOOD-D'),
            'horizon':(ROOT/'results/horizon/exports',ROOT/'results/horizon/splits.csv','HGOOD-val')
        }[mode]
        for i in range(len(PAIRS)):
            for seed in SEEDS:
                tu_case(base,split,detector,i,seed,rows)
    summarize(rows,OUT/mode)
