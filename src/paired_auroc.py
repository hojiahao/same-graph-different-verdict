"""Paired, class-stratified target bootstrap for the detector-by-panel contrast."""
import csv

import numpy as np

from ranking_banks import H200, OUT, views
from run import PAIRS, REPEATS, ROOT, SEEDS, graph_score, kernels

EXPORTS = {'main': H200 / 'hgood/full/exports', 'goodd': H200 / 'external/bank-exports'}
B = 5000


def archived_areas(folder):
    with (OUT / folder / 'per_draw.csv').open() as data:
        return {(row['pair'], int(row['seed']), row['policy'], int(row['repeat'])):
                float(row['auroc']) for row in csv.DictReader(data)
                if row['policy'] in ('id', 'ood')}


def fit_contrast(pair, seed, reference):
    tag = f'{pair}-{seed}'
    with np.load(H200 / 'external/audit' / f'{tag}.raw.npz') as audit:
        ids, target, labels = audit['graph_ids'], audit['target'], audit['labels']
        assert list(audit['arm']) == ['id', 'id2', 'ood']
        panels = audit['peers'][:, [0, 2]]
    assert len(panels) == REPEATS
    positive, negative = labels == 1, labels == 0
    graph_ids = ids[target]
    assert len(set(graph_ids)) == len(target)
    # Each entry is a positive-negative graph pair's mean contribution to
    # HGOOD minus GOOD-D AUROC. The same comparison is reused in every draw.
    delta = np.zeros((2, positive.sum(), negative.sum()))
    for folder, root in EXPORTS.items():
        with np.load(root / f'{tag}.npz') as data:
            assert np.array_equal(ids, data['graph_ids'])
            vectors = views(data)
            base = data['static_score'][target]
            mu, sd = data['g_mean'].item(), data['g_std'].item()
        kernel = kernels(*vectors, target, np.arange(len(ids)))
        sign = 1 if folder == 'main' else -1
        for repeat, arms in enumerate(panels):
            for arm, name in enumerate(('id', 'ood')):
                score = base + (graph_score(*kernel, arms[arm]) - mu) / sd
                if not np.isfinite(score).all():
                    raise ValueError(f'Nonfinite scores in {tag}')
                difference = score[positive, None] - score[None, negative]
                win = (difference > 0) + 0.5 * (difference == 0)
                expected = reference[folder][pair, seed, name, repeat]
                np.testing.assert_allclose(win.mean(), expected, rtol=0, atol=1e-12)
                delta[arm] += sign * win / REPEATS
    return graph_ids[positive], graph_ids[negative], delta


def weights(rng, groups):
    universe = sorted(set().union(*groups))
    positions = {graph: i for i, graph in enumerate(universe)}
    counts = rng.multinomial(len(universe), np.full(len(universe), 1 / len(universe)), size=B)
    for group in groups:
        selected = counts[:, [positions[g] for g in group]]
        total = selected.sum(axis=1, keepdims=True)
        if not total.all():
            raise ValueError("A resample omitted one class from a fit.")
        yield selected / total


def summarize(index, pair, reference):
    fits = [fit_contrast(pair, seed, reference) for seed in SEEDS]
    rng = np.random.default_rng([20271229, index])
    # Resample each distinct target once per replicate, even if several fits
    # used it. Preserve equal fit weights by normalizing within fit and class.
    pos = weights(rng, [p for p, _, _ in fits])
    neg = weights(rng, [n for _, n, _ in fits])
    per_fit = []
    boot = np.zeros((2, B))
    for (_, _, delta), wp, wn in zip(fits, pos, neg, strict=True):
        per_fit.append(delta.mean(axis=(1, 2)))
        for arm in range(2):
            boot[arm] += ((wp @ delta[arm]) * wn).sum(axis=1) / len(fits)
    id_gap, ood_gap = np.array(per_fit).T
    for name, values, draws in [('ID', id_gap, boot[0]), ('OOD', ood_gap, boot[1]),
                                ('OOD-ID', ood_gap - id_gap, boot[1] - boot[0])]:
        lo, hi = np.quantile(draws, [0.025, 0.975])
        omitted = [np.delete(values, i).mean() for i in range(len(values))]
        yield [pair, name, *values, values.mean(), lo, hi, *omitted]


if __name__ == '__main__':
    reference = {folder: archived_areas(folder) for folder in EXPORTS}
    rows = []
    for index, names in enumerate(PAIRS):
        rows.extend(summarize(index, '-'.join(names), reference))
    dest = ROOT / 'rerun' / 'paired-auroc.csv'
    dest.parent.mkdir(exist_ok=True)
    with dest.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['pair', 'panel', *[f'seed_{s}' for s in SEEDS],
                         'mean', 'lower', 'upper', *[f'omit_{s}' for s in SEEDS]])
        writer.writerows(rows)
    with (OUT / 'paired-auroc.csv').open() as archive:
        saved = list(csv.reader(archive))[1:]
    for row, expected in zip(rows, saved, strict=True):
        assert row[:2] == expected[:2]
        np.testing.assert_allclose(row[2:], np.asarray(expected[2:], dtype=float),
                                   rtol=0, atol=1e-10)
    print(dest.read_text())
