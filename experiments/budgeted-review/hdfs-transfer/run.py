"""Replay the previously specified hourly review rule against stored HDFS scores."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
HDFS = HERE.parents[1] / 'hdfs-event-time'
sys.path.insert(0, str(HDFS / 'src'))
from replay import Scorer

DATA = HDFS / 'scores'
MODELS = {41: 'hgood', 17: 'hgood-seed-17', 73: 'hgood-seed-73'}


def write_rows(path, rows):
    with path.open('w', newline='') as f:
        out = csv.DictWriter(f, fieldnames=rows[0])
        out.writeheader()
        out.writerows(rows)


def replay(seed, model, index, bank):
    with np.load(DATA / (model + '-vectors.npz')) as z:
        scorer = Scorer(z['g_f'], z['g_s'], z['static'], z['g_mean'], z['g_std'])
    # Deduplicate equal patterns only for computation, preserving every block in the tally.
    num_patterns = len(scorer.f)
    inputs = np.empty((num_patterns, 16), dtype=int)
    inputs[:, 0] = np.arange(num_patterns)
    inputs[:, 1:] = index['pattern'][bank]
    flat = inputs.ravel()
    by_pattern = scorer.score(flat, np.arange(len(flat)))[::16]
    with np.load(DATA / model / 'calibration.npz') as z:
        cal = z['row_index']
    assert np.all(index['role'][cal] == 1) and np.all(index['label'][cal] == 0)
    cutoff_fixed = np.quantile(by_pattern[index['pattern'][cal]], .95, method='higher')
    cutoff_live = json.loads((DATA / model / 'metadata.json').read_text())['cutoff']
    with np.load(DATA / model / 'raw-alarms.npz') as z:
        test, first = z['test_row_indices'], z['natural_scores']
    assert np.all(index['role'][test] == 2) and set(bank).isdisjoint(test)
    second = by_pattern[index['pattern'][test]]
    initial = first > cutoff_live
    fixed = second > cutoff_fixed
    hours = index['ready'][test] // 3600
    labels = index['label'][test].astype(bool)
    chosen = np.zeros(len(test), dtype=bool)
    random_draw = np.zeros(len(test), dtype=bool)
    probability = np.zeros(len(test))
    tie_key = np.random.default_rng(20261210).random(len(first))
    uniform_rng = np.random.default_rng(20261211)
    groups = []
    for hour in np.unique(hours):
        ids = np.flatnonzero(initial & (hours == hour))
        k = len(ids) // 20
        by_margin = np.lexsort((tie_key[ids], first[ids] - cutoff_live))
        chosen[ids[by_margin[:k]]] = True
        random_draw[uniform_rng.choice(ids, size=k, replace=False)] = True
        if len(ids):
            probability[ids] = k / len(ids)
        groups.append(dict(seed=seed,hour=int(hour),blocks=int(np.sum(hours==hour)),alerts=len(ids),budget=k))
    rows = []
    for method, route in [('no_review',np.zeros(len(first))),('random_expectation',probability),
                          ('random_realized',random_draw),('closest_margin',chosen)]:
        def count(mask):
            value = route[mask & ~fixed].sum()
            return float(value) if method == 'random_expectation' else int(value)
        cleared, lost = count(initial & ~labels), count(initial & labels)
        fp, tp = int(np.sum(initial & ~labels)), int(np.sum(initial & labels))
        rows.append(dict(seed=seed,policy=method,hours=len(groups),normal=int(np.sum(~labels)),
             abnormal=int(labels.sum()),before_fp=fp,before_tp=tp,reviews=round(float(route.sum())),
             cleared_fp=cleared,lost_tp=lost,after_fp=fp-cleared,after_tp=tp-lost,
             recall_before=tp/labels.sum(),recall_after=(tp-lost)/labels.sum(),live_cutoff=cutoff_live,fixed_cutoff=cutoff_fixed))
    np.savez_compressed(HERE/f'alert-decisions-{seed}.npz',test_row_indices=test[initial],review_hour=hours[initial],
        live_margin=first[initial]-cutoff_live,fixed_margin=second[initial]-cutoff_fixed,
        closest_review=chosen[initial],random_review=random_draw[initial],label=labels[initial])
    return rows, groups


def main():
    with np.load(DATA / 'block-index.npz') as z:
        index = dict(z)
    bank = np.random.default_rng(41).choice(index['train_sample'], size=15, replace=False)
    assert np.all(index['role'][bank] == 0) and np.all(index['label'][bank] == 0)
    write_rows(HERE/'reference-blocks.csv',[dict(row_index=i,block_id=index['block'][i]) for i in bank])
    results, hours = [], []
    for seed, model in MODELS.items():
        rows, groups = replay(seed,model,index,bank)
        results.extend(rows)
        hours.extend(groups)
    write_rows(HERE/'summary.csv',results)
    write_rows(HERE/'queues.csv',hours)


if __name__ == '__main__':
    main()
