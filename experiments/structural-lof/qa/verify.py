"""Cross-check structurally scored TU batches, using independent target-LOF and a full RNG replay."""
import argparse
import sys
import csv
import gzip
import math
from pathlib import Path
from collections import defaultdict, Counter
import zipfile

import numpy as np

EXPERIMENT = Path(__file__).resolve().parents[1]
STUDY = EXPERIMENT.parents[1]
sys.path.insert(0, str(EXPERIMENT))
PAIRS = ('AIDS-DHFR', 'BZR-COX2', 'ENZYMES-PROTEINS')
CONDS = ('id', 'id2', 'mixed', 'ood', 'ood2')


def direct_lof(ds):
    size = len(ds)
    neighborhoods = []
    radii = []
    for i in range(size):
        row = sorted((float(v), j) for j, v in enumerate(ds[i]) if j != i)
        radius = row[4][0]
        radii.append(radius)
        neighborhoods.append([j for v, j in row if v <= radius])
    dens = [
        1.0 / (math.fsum(max(radii[j], float(ds[i][j])) for j in js) / len(js) + 1.e-10)
        for i, js in enumerate(neighborhoods)
    ]
    return math.fsum(dens[j] / dens[0] for j in neighborhoods[0]) / len(neighborhoods[0])


def synthetic():
    from replay import lof_target

    rng = np.random.default_rng(110)
    count = 0
    for coords in [rng.normal(size=(16, 6)), rng.integers(-2, 2, (16, 4)),
                   np.zeros((16, 4)), np.eye(16), np.r_[np.zeros((14, 2)), np.ones((2, 2))]]:
        dist = np.array([[math.dist(p, q) for p in coords] for q in coords])
        for i in range(len(coords)):
            ids = [i] + [j for j in range(len(coords)) if j != i]
            actual = float(lof_target(dist, np.array([i]), np.array([ids[1:]]))[0])
            expected = direct_lof(dist[np.ix_(ids, ids)])
            assert math.isclose(actual, expected, rel_tol=5.e-14), (actual, expected)
            count += 1
    print(
        'tie-free, discrete, zero, equidistant, repeated-descriptor synthetic targets:',
        count,
        'passed',
        flush=True)


def structure(source):
    zf = STUDY / 'data' / f'{source}.zip'
    with zipfile.ZipFile(zf) as z:
        f = next(x for x in z.namelist() if x.endswith('_graph_indicator.txt'))
        group = list(map(int, z.read(f).split()))
        degrees = [0] * len(group)
        found = set()
        for row in z.read(f.replace('graph_indicator.txt', 'A.txt')).splitlines():
            u, v = sorted(int(x) - 1 for x in row.split(b','))
            if u != v and (u, v) not in found:
                found.add((u, v))
                degrees[u] += 1
                degrees[v] += 1
    deg = defaultdict(list)
    for g, d in zip(group, degrees):
        deg[g].append(d)
    features = []
    for g in range(1, max(group) + 1):
        d = np.array(deg[g])
        hist = np.bincount(np.minimum(d, 6), minlength=7)
        features.append([np.log1p(len(d)), np.log1p(sum(d) / 2.),
                        np.log1p(max(d)), np.std(d), *(hist / len(d))])
    return features


def check(split, names, features, pair_index, seed):
    prefix = f'{PAIRS[pair_index]}-{seed}-B16'
    raw = EXPERIMENT / 'results/raw'
    with np.load(raw / (prefix + '-memberships.npz')) as archive:
        memberships = {k: archive[k] for k in archive.files}
        names = list(names)
        assert tuple(names) == tuple(memberships['names'])
        names_to_index = {x: i for i, x in enumerate(names)}
        def role(k): return np.array([names_to_index[x] for x in split[k]])
        target = np.r_[role('test_ID'), role('test_OOD')]
        np.testing.assert_array_equal(target, memberships['target'])
        rng = np.random.default_rng([seed, pair_index, 16])
        np.testing.assert_array_equal(
            role('frozen_B16'), rng.choice(
                role('train'), 15, replace=False))

        def top(pool, n, k):
            if k == 0:
                return np.empty((n, 0), dtype=int)
            return pool[np.argsort(rng.random((n, len(pool))), axis=1)[:, :k]]
        cal = role('calibration')
        cal_memberships = top(role('cal_peers'), len(cal), 15)
        assert np.array_equal(
            np.sort(
                cal_memberships, axis=1), np.sort(
                memberships['calibration_peers'], axis=1))
        for rep in range(12):
            for ci, nout in enumerate((0, 0, 7, 15, 15)):
                peer = np.c_[top(role('test_ID_peers'), len(target), 15 - nout),
                             top(role('test_OOD_peers'), len(target), nout)]
                assert np.array_equal(np.sort(peer, axis=1), np.sort(
                    memberships['peers'][rep, ci], axis=1))
        features = np.array(features)
        np.testing.assert_allclose(features[role('train')].mean(
            axis=0), memberships['feature_mean'], rtol=1.e-12, atol=1.e-14)
        scales = features[role('train')].std(axis=0)
        np.testing.assert_allclose(scales, memberships['feature_sd'], rtol=1.e-12, atol=1.e-14)
        z = (features - features[role('train')].mean(axis=0)) / np.where(scales > 1.e-9, scales, 1.)

        def scalar(t, others):
            a = z[np.r_[t, others]]
            # Match the coordinate-order accumulation specified by the
            # Euclidean-distance implementation.

            def euclid(p, q):
                ss = 0.0
                for i, j in zip(p, q):
                    dx = float(i) - float(j)
                    ss += dx * dx
                return math.sqrt(ss)
            ds = [[euclid(p, q) for p in a] for q in a]
            return direct_lof(ds)

        def pass_score(actual, wanted):
            assert math.isclose(actual, wanted, rel_tol=1.e-9, abs_tol=2.e-10), (actual, wanted)
        raw_checks = 0
        for i in (0, len(cal) // 2, len(cal) - 1):
            pass_score(
                scalar(
                    cal[i],
                    memberships['calibration_peers'][i]),
                memberships['calibration_live'][i])
            pass_score(scalar(cal[i], memberships['fixed']), memberships['calibration_fixed'][i])
            raw_checks += 2
        rank = min(len(cal), math.ceil(0.95 * (len(cal) + 1))) - 1
        limits = [sorted(memberships[k])[rank] for k in ('calibration_live', 'calibration_fixed')]
        c = Counter()
        tkeys = set()
        h = STUDY / 'experiments/h200-nvl/hgood/full/replay' / (prefix + '-scores.csv.gz')
        with gzip.open(raw / (prefix + '-scores.csv.gz'), 'rt') as g, gzip.open(h, 'rt') as r:
            for j, (a, b) in enumerate(zip(csv.DictReader(g), csv.DictReader(r), strict=True)):
                rep, idx = divmod(j, len(target))
                t = target[idx]
                label = idx >= len(split['test_ID'])
                assert (
                    str(rep), names[t], str(
                        int(label))) == (
                    b['repeat'], b['graph'], b['ood_target']) == (
                    a['repeat'], a['graph'], a['ood_target'])
                assert (float(a['threshold']), float(a['frozen_threshold'])) == tuple(limits)
                y = [float(a[k + '_full']) > limits[0] for k in CONDS]
                c['switches'] += y[0] != y[3]
                c['redraws'] += y[0] != y[1]
                c['trials'] += 1
                c['id_trials'] += not label
                c['ood_trials'] += label
                c['id1fp'] += not label and y[0]
                c['oodfp'] += not label and y[3]
                c['id1tp'] += label and y[0]
                c['oodtp'] += label and y[3]
                tkeys.add(a['graph'])
                if (rep, idx) in ((0, 0), (0, len(split['test_ID'])),
                                  (5, len(target) - 1), (11, len(target) // 3)):
                    for ci, k in enumerate(CONDS):
                        pass_score(scalar(t, memberships['peers']
                                   [rep, ci, idx]), float(a[k + '_full']))
                        raw_checks += 1
                    pass_score(scalar(t, memberships['fixed']), float(a['frozen_full']))
                    raw_checks += 1
        assert len(tkeys) == len(target) and c['trials'] == len(target) * 12
        print(prefix,
              'cases',
              c['trials'],
              'unique targets',
              len(tkeys),
              'peer sets',
              len(target) * 12 * 5,
              'independent score checks',
              raw_checks,
              'counts',
              {k: int(v) for k,
               v in c.items()},
              flush=True)
    return c, tkeys


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--full', action='store_true')
    args = p.parse_args()
    synthetic()
    if not args.full:
        return
    with (STUDY / 'results/splits.csv').open() as f:
        splits = defaultdict(lambda: defaultdict(list))
        for x in csv.DictReader(f):
            splits[x['pair'], int(x['seed'])][x['role']].append(x['graph'])
    for pi, pair in enumerate(PAIRS):
        names = []
        rows = []
        for src in pair.split('-'):
            feats = structure(src)
            names.extend(f'{src}:{i + 1}' for i in range(len(feats)))
            rows += feats
        total = Counter()
        targets = set()
        for seed in (17, 41, 73):
            c, t = check(splits[pair, seed], names, rows, pi, seed)
            total += c
            targets |= t
        with (EXPERIMENT / 'results/decision-summary.csv').open() as f:
            observed = next(row for row in csv.DictReader(
                f) if row['pair'] == pair and row['seed'] == 'pooled')
        for key, field in zip(('trials', 'switches', 'redraws', 'id1fp', 'oodfp', 'id1tp', 'oodtp'), (
                'trials', 'flips', 'redraw_flips', 'id_fp_before', 'id_fp_after', 'ood_tp_before', 'ood_tp_after')):
            assert int(observed[field]) == total[key]
        print('pooled', pair, 'unique', len(targets), 'counts',
              {k: int(v) for k, v in total.items()}, flush=True)


if __name__ == '__main__':
    main()
