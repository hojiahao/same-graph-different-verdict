"""Paired graph-component audit. Needs Python >=3.10 and NumPy >=1.24."""
import argparse
import csv
import gzip
import hashlib
import json
import math
import platform
import zipfile
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PAIRS = [("AIDS", "DHFR"), ("BZR", "COX2"), ("ENZYMES", "PROTEINS")]
SEEDS = [17, 41, 73]
BATCHES = [8, 16, 32]
REPEATS = 12
TEMPERATURE = 0.2
ALPHA = 0.05
RIDGE = 0.1
DIM = 6


def graph_views(data_path, name):
    """Unlabeled, undirected simple graphs in TU archive order."""
    with zipfile.ZipFile(data_path / (name + ".zip")) as z:
        prefix = next(p[:-len('graph_indicator.txt')] for p in z.namelist() if p.endswith('_graph_indicator.txt'))
        group = np.fromstring(z.read(prefix + "graph_indicator.txt"), sep=" ", dtype=int) - 1
        n = np.bincount(group)
        starts = np.r_[0, np.cumsum(n)[:-1]]
        assert np.all(group == np.repeat(np.arange(len(n)), n))
        adjacent = [[set() for _ in range(count)] for count in n]
        with z.open(prefix + "A.txt") as edges:
            for line in edges:
                u, v = (int(s) - 1 for s in line.split(b","))
                g = group[u]
                assert group[v] == g
                if u != v:
                    a, b = u - starts[g], v - starts[g]
                    adjacent[g][a].add(b)
                    adjacent[g][b].add(a)
    return adjacency_views(adjacent)


def adjacency_views(adjacent):
    """Two structural views of a stream of undirected simple adjacency lists."""
    a_view, b_view, sizes = [], [], []
    for adj in adjacent:
        sizes.append(len(adj))
        degree = np.array([len(row) for row in adj])
        counts = np.bincount(np.minimum(degree, 6), minlength=7)
        a_view.append([np.log1p(len(adj)), np.log1p(degree.sum() / 2),
                       np.log1p(degree.max()), degree.std(), *(counts / len(adj))])
        reach2, reach3, triangles = [], [], []
        for i, first in enumerate(adj):
            second = set().union(*(adj[j] for j in first)) - first - {i}
            third = set().union(*(adj[j] for j in second)) - second - first - {i}
            reach2.append(len(second))
            reach3.append(len(third))
            triangles.append(sum(len(first & adj[j]) for j in first) / 2)
        # Raw sums retain scale, while quantiles retain local variation.
        b_features = []
        for x in (reach2, reach3, triangles):
            b_features.extend(np.log1p([np.sum(x), np.mean(x), np.std(x), np.max(x),
                                       *np.quantile(x, [.25, .5, .75])]))
        b_view.append(b_features)
    return np.asarray(a_view), np.asarray(b_view), np.asarray(sizes, dtype=int)


def whitener(x):
    cov = x.T @ x / (len(x) - 1) + RIDGE * np.eye(x.shape[1])
    w, v = np.linalg.eigh(cov)
    return (v * (1 / np.sqrt(w))) @ v.T


def fit_cca(a, b, train):
    standard = []
    for x in (a, b):
        mu, sd = x[train].mean(0), x[train].std(0)
        standard.append((mu, np.where(sd > 1e-9, sd, 1.0)))
    a, b = [(x - mu) / sd for x, (mu, sd) in zip((a, b), standard)]
    wa, wb = whitener(a[train]), whitener(b[train])
    cross = a[train].T @ b[train] / (len(train) - 1)
    u, s, vt = np.linalg.svd(wa @ cross @ wb, full_matrices=False)
    pa, pb = wa @ u[:, :DIM], wb @ vt.T[:, :DIM]
    embedding = []
    for z in (a @ pa, b @ pb):
        norm = np.linalg.norm(z, axis=1, keepdims=True)
        embedding.append(z / np.maximum(norm, 1e-12))
    state = dict(a_mean=standard[0][0], a_sd=standard[0][1], b_mean=standard[1][0],
                 b_sd=standard[1][1], proj_a=pa, proj_b=pb, correlations=s[:DIM])
    return embedding[0], embedding[1], state


def graph_score(row, col, diag, peers):
    # Each peer row is a different companion set for that target.
    r = np.take_along_axis(row, peers, axis=1).sum(axis=1)
    c = np.take_along_axis(col, peers, axis=1).sum(axis=1)
    return .5 * (np.log(r) + np.log(c)) - diag


def kernels(za, zb, target, pool):
    row = np.exp(za[target] @ zb[pool].T / TEMPERATURE)
    col = np.exp(zb[target] @ za[pool].T / TEMPERATURE)
    diag = (za[target] * zb[target]).sum(axis=1) / TEMPERATURE
    return row, col, diag


def draw(rng, rows, candidates, size):
    # Independent uniform sampling without replacement within each target batch.
    if not size:
        return np.empty((rows, 0), dtype=int)
    keys = rng.random((rows, candidates))
    if size > candidates:
        raise ValueError("Insufficient disjoint companions")
    return np.argpartition(keys, size - 1, axis=1)[:, :size]


def threshold(s):
    k = min(math.ceil((len(s) + 1) * (1 - ALPHA)), len(s))
    return np.sort(s)[k - 1]


def auc(y, s):
    neg = np.sort(s[y == 0])
    pos = s[y == 1]
    lo = np.searchsorted(neg, pos, side="left")
    hi = np.searchsorted(neg, pos, side="right")
    return np.mean((lo + hi) / (2 * len(neg)))


def parts(n1, n2, seed):
    rng = np.random.default_rng(seed)
    ntrain, ncal, nc = n1 // 2, 15 * n1 // 100, n1 // 10
    train, cal, cal_pool, id_pool, test = np.split(rng.permutation(n1),
                    np.cumsum([ntrain, ncal, nc, nc]))
    other = n1 + rng.permutation(n2)
    # Balance targets; use a source-uniform sample of equal pool size.
    assert len(other) >= len(test) + len(id_pool)
    return train, cal, cal_pool, id_pool, test, other[:nc], other[nc:nc + len(test)]


def save_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def numeric(values):
    return [format(float(v), ".17g") for v in values]


def experiment(pair, index, dataset, seed, output, writer, summaries, splitrows, targets, calibration):
    left, right = pair
    pairname = left + '-' + right
    n1, n2 = len(dataset[left][2]), len(dataset[right][2])
    a, b, n = [np.concatenate([x, y]) for x, y in zip(dataset[left], dataset[right])]
    train, cal, cal_pool, id_pool, test_id, od_pool, test_od = parts(n1, n2, seed)
    groups = dict(train=train, calibration=cal, cal_peers=cal_pool, test_ID_peers=id_pool,
                  test_ID=test_id, test_OOD_peers=od_pool, test_OOD=test_od)
    used = np.concatenate(list(groups.values()))
    assert len(np.unique(used)) == len(used)
    def raw_id(i):
        return f"{left}:{i + 1}" if i < n1 else f"{right}:{i - n1 + 1}"
    for role, indices in groups.items():
        splitrows.extend(dict(pair=pairname, seed=seed, role=role, graph=raw_id(i)) for i in indices)
    test = np.r_[test_id, test_od]
    labels = np.r_[np.zeros(len(test_id), int), np.ones(len(test_od), int)]
    za, zb, model = fit_cca(a, b, train)
    np.savez(output / 'models' / f'{pairname}-{seed}.npz', **model)
    peerpool = np.r_[id_pool, od_pool]
    nk = len(id_pool)
    tk = kernels(za, zb, test, peerpool)
    ck = kernels(za, zb, cal, cal_pool)
    size_center = np.median(np.log(n[train]))
    size_score = abs(np.log(n[test]) - size_center)
    size_thr = threshold(abs(np.log(n[cal]) - size_center))
    for batch in BATCHES:
        rng = np.random.default_rng([seed, index, batch])
        p = batch - 1
        # Rows of the frozen reference bank are sampled once for this split and B.
        ref = rng.choice(train, p, replace=False)
        splitrows.extend(dict(pair=pairname, seed=seed, role=f'frozen_B{batch}', graph=raw_id(i)) for i in ref)
        bank_scores = []
        for indices in (cal, test):
            bank_scores.append(graph_score(*kernels(za, zb, indices, ref),
                np.tile(np.arange(p), (len(indices), 1))))
        frozen_thr, frozen = threshold(bank_scores[0]), bank_scores[1]
        dynamic_cal = graph_score(*ck, draw(rng, len(cal), len(cal_pool), p))
        dyn_thr = threshold(dynamic_cal)
        for j,i in enumerate(cal):
            calibration.append(dict(pair=pairname, seed=seed, batch=batch, graph=raw_id(i),
                                    dynamic=dynamic_cal[j], frozen=bank_scores[0][j]))
        names = ['id', 'id2', 'mixed', 'ood', 'ood2', 'frozen', 'size']
        scores = {name: [] for name in names}
        perm_max, perm_flips = 0., 0
        for rep in range(REPEATS):
            for name, od_count in zip(names[:5], [0, 0, p // 2, p, p]):
                pi = draw(rng, len(test), len(id_pool), p - od_count)
                po = draw(rng, len(test), len(od_pool), od_count) + nk
                peers = np.concatenate((pi, po), axis=1)
                s = graph_score(*tk, peers)
                scores[name].append(s)
                if name == 'mixed':
                    perm = graph_score(*tk, peers[:, ::-1])
                    perm_max = max(perm_max, np.max(abs(perm - s)))
                    perm_flips += int(np.count_nonzero((perm > dyn_thr) != (s > dyn_thr)))
            scores['frozen'].append(frozen)
            scores['size'].append(size_score)
            for j, i in enumerate(test):
                writer.writerow([pairname, seed, batch, rep, raw_id(i), labels[j], n[i],
                                *numeric([scores[key][-1][j] for key in names]),
                                *numeric([dyn_thr, frozen_thr, size_thr])])
        mat = {key: np.stack(v) for key,v in scores.items()}
        decisions = {key: v > (frozen_thr if key == 'frozen' else size_thr if key == 'size' else dyn_thr)
                     for key, v in mat.items()}
        flip = decisions['id'] != decisions['ood']
        iid = decisions['id'] != decisions['id2']
        ood_same = decisions['ood'] != decisions['ood2']
        for j, i in enumerate(test):
            targets.append(dict(pair=pairname, seed=seed, batch=batch, graph=raw_id(i), ood=labels[j],
                    trials=REPEATS, flips=int(flip[:,j].sum()), iid_flips=int(iid[:,j].sum()),
                    ood_same_flips=int(ood_same[:,j].sum()),
                    mean_delta=np.mean(mat['ood'][:,j]-mat['id'][:,j])))
        row = dict(pair=pairname, seed=seed, batch=batch, targets=len(test), id_targets=len(test_id),
                   trials=flip.size, flips=int(flip.sum()), flip=flip.mean(),
                   id_same=iid.mean(), ood_same=ood_same.mean(), any_flip=flip.any(0).mean(),
                   flip_id=flip[:,labels==0].mean(), flip_ood=flip[:,labels==1].mean(),
                   up=((~decisions['id']) & decisions['ood']).mean(),
                   down=(decisions['id'] & (~decisions['ood'])).mean(),
                   mean_delta=np.mean(mat['ood']-mat['id']), perm_max=perm_max,
                   perm_flips=perm_flips, dynamic_threshold=dyn_thr, frozen_threshold=frozen_thr,
                   size_threshold=size_thr)
        for name in ['id','mixed','ood','frozen','size']:
            ds = decisions[name]
            row[name+'_fpr'] = ds[:,labels==0].mean()
            row[name+'_tpr'] = ds[:,labels==1].mean()
            row[name+'_auc'] = np.mean([auc(labels, s) for s in mat[name]])
        summaries.append(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', default=ROOT/'data', type=Path)
    parser.add_argument('--output', default=ROOT/'results', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/'models').mkdir(exist_ok=True)
    dataset, hashes = {}, {}
    for pair in PAIRS:
        for name in pair:
            dataset[name] = graph_views(args.data, name)
            hashes[name] = hashlib.sha256((args.data/(name+'.zip')).read_bytes()).hexdigest()
    summaries, splits, targets, calibration = [], [], [], []
    with gzip.open(args.output/'scores.csv.gz', 'wt', newline='') as f:
        writer = csv.writer(f)
        writer.writerow('pair seed batch repeat graph ood nodes id id2 mixed ood_score ood2 frozen size dynamic_threshold frozen_threshold size_threshold'.split())
        for index, pair in enumerate(PAIRS):
            for seed in SEEDS:
                experiment(pair,index,dataset,seed,args.output,writer,summaries,splits,targets,calibration)
                print(*pair, seed, flush=True)
    save_csv(args.output/'metrics.csv',summaries)
    save_csv(args.output/'splits.csv',splits)
    save_csv(args.output/'targets.csv',targets)
    save_csv(args.output/'calibration.csv',calibration)
    manifest = dict(python=platform.python_version(), numpy=np.__version__, pairs=PAIRS, seeds=SEEDS,
                    batch_sizes=BATCHES, repeats=REPEATS, temperature=TEMPERATURE,
                    alpha=ALPHA, ridge=RIDGE, dimensions=DIM, archives_sha256=hashes,
                    dataset_graph_counts={k:len(x[2]) for k,x in dataset.items()},
                    source_url_template='https://www.chrsmrrs.com/graphkerneldatasets/{name}.zip',
                    hgood_commit='609ec1f5ca12a42f8e81e12b8400e9db19f2cfbc')
    (args.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')


if __name__ == '__main__':
    main()
