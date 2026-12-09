"""Paired partial peer replacements, using existing complete HGOOD exports."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from run import ROOT, REPEATS, graph_score, kernels

BATCH = 16
PEERS = BATCH - 1
COUNTS = [0, 1, 3, 7, 15]


def trial(export, out):
    pair, seed_str = export.stem.rsplit('-', 1)
    seed = int(seed_str)
    full = ROOT / 'results/full'
    frozen = json.loads((full / 'replay' / f'{export.stem}-B16-summary.json').read_text())
    if hashlib.sha256(export.read_bytes()).hexdigest() != frozen['export_sha256']:
        raise ValueError('Wrong export for saved threshold')
    cutoff = frozen['dynamic_threshold']
    with np.load(export) as data:
        ids = data['graph_ids'].astype(str)
        pos = {g: i for i, g in enumerate(ids)}
        a, b = [data[k].astype(float) for k in ('g_f', 'g_s')]
        static = data['static_score']
        mean, sd = float(data['g_mean']), float(data['g_std'])
    roles = {}
    with (ROOT / 'results/splits.csv').open() as f:
        for r in csv.DictReader(f):
            if (r['pair'], r['seed']) == (pair, seed_str):
                roles.setdefault(r['role'], []).append(pos[r['graph']])
    targets = roles['test_ID'] + roles['test_OOD']
    pool = roles['test_ID_peers'] + roles['test_OOD_peers']
    n, m = len(roles['test_ID_peers']), len(roles['test_OOD_peers'])
    if n < 2 * PEERS or m < PEERS:
        raise ValueError('Insufficient peers for disjoint panels')
    label = np.arange(len(targets)) >= len(roles['test_ID'])
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    b /= np.linalg.norm(b, axis=1, keepdims=True)
    kernel = kernels(a, b, targets, pool)
    rng = np.random.default_rng([120929, seed, sum(pair.encode())])
    id_panels, ood_panels, outcomes = [], [], []
    for rep in range(REPEATS):
        # The ordered sample keeps the replaced slots nested across all k.
        panels = np.argsort(rng.random((len(targets), n)), axis=1)[:, :2*PEERS]
        ood = np.argsort(rng.random((len(targets), m)), axis=1)[:, :PEERS] + n
        id_panels.append(panels)
        ood_panels.append(ood)
        row = []
        for k in COUNTS:
            scores = []
            for replacement in [panels[:, PEERS:], ood]:
                peers = np.column_stack((replacement[:, :k], panels[:, k:PEERS]))
                component = graph_score(*kernel, peers)
                scores.append(static[targets] + (component-mean)/sd)
            row.append(scores)
        outcomes.append(row)
    scores = np.array(outcomes)
    dec = scores > cutoff
    normal = dec[:, 0, 0, :]
    assert np.array_equal(normal, dec[:, 0, 1, :])
    before_correct = normal == label
    np.savez_compressed(out / f'{export.stem}.npz', target_ids=ids[targets], pool_ids=ids[pool],
                        label=label, id_panels=np.array(id_panels, np.int16),
                        ood_panels=np.array(ood_panels, np.int16), cutoff=cutoff, scores=scores,
                        counts=COUNTS, arms=['id_replacement', 'ood_replacement'])
    per_target = []
    for i, k in enumerate(COUNTS):
        switched = dec[:, i, 1, :] != normal
        within = dec[:, i, 0, :] != normal
        for j, t in enumerate(targets):
            per_target.append((pair, seed, k, ids[t], int(label[j]), REPEATS, switched[:, j].sum(),
                               within[:, j].sum(), (switched[:, j] & before_correct[:, j]).sum()))
    return per_target


def main():
    out = ROOT / 'results/followup/replacements'
    rows = []
    for f in sorted((ROOT / 'results/full/exports').glob('*.npz')):
        rows.extend(trial(f, out))
    fields = ('pair', 'seed', 'k', 'graph', 'is_ood', 'n', 'switch_flips', 'redraw_flips', 'switch_new_errors')
    with (out / 'by-target.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(rows)
    with (out / 'summary.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['pair', 'k', 'n', 'switch_flips', 'redraw_flips', 'switch_new_errors',
                         'switch_pct', 'redraw_pct', 'excess_pp', 'excess_lo', 'excess_hi'])
        for pair in sorted({r[0] for r in rows}):
            for k in COUNTS:
                groups = {}
                for pp, _, kk, gid, label, *x in rows:
                    if (pp, kk) == (pair, k):
                        groups.setdefault((label, gid), np.zeros(4, dtype=int))[:] += x
                n, sw, rd, new = np.sum(list(groups.values()), axis=0)
                bs = np.zeros((5000, 2))
                rng = np.random.default_rng(4561)
                for label in (0, 1):
                    g = np.array([v for (y, _), v in sorted(groups.items()) if label == y])
                    for s in range(0, len(bs), 100):
                        sample = g[rng.integers(0, len(g), (100, len(g)))].sum(axis=1)
                        bs[s:s+100, 0] += sample[:, 1] - sample[:, 2]
                        bs[s:s+100, 1] += sample[:, 0]
                ci = np.quantile(100 * bs[:, 0] / bs[:, 1], [.025, .975])
                writer.writerow([pair, k, n, sw, rd, new, 100*sw/n, 100*rd/n, 100*(sw-rd)/n, *ci])


if __name__ == '__main__':
    main()
