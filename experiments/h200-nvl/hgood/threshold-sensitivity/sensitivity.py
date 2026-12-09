"""Recalibrate the complete H200 HGOOD B=16 live score on its original ID draws."""
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
HGOOD = OUT.parent
STUDY = HGOOD.parents[2]
sys.path.insert(0, str(STUDY / 'src'))

from full_ablation import read_scores
from full_size_match import ARMS, digest, graph_counts
from full_summary import FIELDS, summarize
from run import PAIRS, SEEDS, draw, graph_score, kernels, save_csv

BATCH = 16
ALPHAS = (0.025, 0.05, 0.10)


def calibration_draws(export_path, roles, index, seed):
    with np.load(export_path, allow_pickle=False) as export:
        ids = export['graph_ids'].astype(str)
        lookup = {gid: i for i, gid in enumerate(ids)}
        np.testing.assert_array_equal(export['train_ids'], roles['train'])
        ix = {role: np.array([lookup[g] for g in names]) for role, names in roles.items()}
        vectors = [export[name].astype(float) for name in ('g_f', 'g_s')]
        vectors = [v / np.linalg.norm(v, axis=1, keepdims=True) for v in vectors]
        cal, peers = ix['calibration'], ix['cal_peers']
        rng = np.random.default_rng([seed, index, BATCH])
        bank = rng.choice(ix['train'], BATCH - 1, replace=False)
        np.testing.assert_array_equal(bank, ix['frozen_B16'])
        selected = draw(rng, len(cal), len(peers), BATCH - 1)
        graph = graph_score(*kernels(*vectors, cal, peers), selected)
        scores = export['static_score'].astype(float)[cal] + (graph - float(export['g_mean'])) / float(export['g_std'])
        if not np.isfinite(scores).all():
            raise ValueError('Nonfinite ID calibration scores')
        return scores, ids[peers[selected]]


def verify_primary(row, baseline):
    original = baseline[row['pair'], str(row['seed'])]
    for key in ('unique_targets', *FIELDS):
        if row[key] != int(original[key]):
            raise ValueError(f"Published {key} differs at 5% for {row['pair']}, seed {row['seed']}")


def main():
    manifest = STUDY / 'results/splits.csv'
    splits = defaultdict(lambda: defaultdict(list))
    with manifest.open() as stream:
        for row in csv.DictReader(stream):
            splits[row['pair'], int(row['seed'])][row['role']].append(row['graph'])
    original = HGOOD / 'decision-summary.csv'
    with original.open() as stream:
        baseline = {(r['pair'], r['seed']): r for r in csv.DictReader(stream) if int(r['batch']) == BATCH}
    cutoffs, calibration, results = [], [], []
    sources = {manifest, original}
    for index, pair_ids in enumerate(PAIRS):
        pair = '-'.join(pair_ids)
        pooled = {a: defaultdict(lambda: np.zeros(len(FIELDS), dtype=np.int64)) for a in ALPHAS}
        for seed in SEEDS:
            roles = splits[pair, seed]
            targets = roles['test_ID'] + roles['test_OOD']
            labels = [0] * len(roles['test_ID']) + [1] * len(roles['test_OOD'])
            stem = f'{pair}-{seed}'
            full = HGOOD / 'full'
            export = full / 'exports' / (stem + '.npz')
            replay = full / 'replay' / (stem + '-B16-scores.csv.gz')
            summary = full / 'replay' / (stem + '-B16-summary.json')
            sources.update((export, replay, summary))
            meta = json.loads(summary.read_text())
            if digest(export) != meta['export_sha256']:
                raise ValueError(f'Unexpected export for {stem}')
            cal, draws = calibration_draws(export, roles, index, seed)
            for gid, score, peers in zip(roles['calibration'], cal, draws):
                calibration.append(dict(pair=pair, seed=seed, graph=gid, live_score=score, ID_peers='|'.join(peers)))
            test = read_scores(replay, targets, labels)
            archived_cutoff = meta['dynamic_threshold']
            np.testing.assert_array_equal(test['threshold'], np.full_like(test['threshold'], archived_cutoff))
            scores = np.stack([test[arm + '_full'] for arm in ARMS])
            for alpha in ALPHAS:
                rank = min(math.ceil((1 - alpha) * (len(cal) + 1)), len(cal))
                recalculated = float(np.sort(cal)[rank - 1])
                cutoff = recalculated
                if alpha == 0.05:
                    np.testing.assert_allclose(recalculated, archived_cutoff, rtol=2e-13, atol=2e-13)
                    cutoff = archived_cutoff
                cutoffs.append(dict(pair=pair, seed=seed, alpha=alpha, calibration_ID=len(cal), rank=rank,
                                    recalculated_cutoff=recalculated, cutoff_used=cutoff))
                counts = graph_counts(scores, cutoff, targets, np.array(labels))
                counts = {gid: values[:len(FIELDS)] for gid, values in counts.items()}
                result = dict(alpha=alpha, **summarize(pair, BATCH, seed, counts))
                if alpha == 0.05:
                    verify_primary(result, baseline)
                results.append(result)
                for gid, values in counts.items():
                    pooled[alpha][gid] += values
        for alpha in ALPHAS:
            result = dict(alpha=alpha, **summarize(pair, BATCH, 'pooled', pooled[alpha]))
            if alpha == 0.05:
                verify_primary(result, baseline)
            results.append(result)
    save_csv(OUT / 'calibration.csv', calibration)
    save_csv(OUT / 'cutoffs.csv', cutoffs)
    save_csv(OUT / 'summary.csv', results)
    save_csv(OUT / 'inputs.csv', [dict(path=p.relative_to(STUDY), sha256=digest(p)) for p in sorted(sources)])


if __name__ == '__main__':
    main()
