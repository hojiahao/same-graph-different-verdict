"""Summarize paired detector decisions, clustering repeated targets across seeds."""
import argparse
import csv
import gzip
from collections import defaultdict
from pathlib import Path

import numpy as np

from run import ROOT, SEEDS


FIELDS = ('trials', 'flips', 'redraw_flips', 'corrected', 'introduced',
          'id_trials', 'id_fp_before', 'id_fp_after', 'ood_trials', 'ood_tp_before', 'ood_tp_after')


def read_scores(path):
    by_graph = {}
    with gzip.open(path, 'rt', newline='') as stream:
        for r in csv.DictReader(stream):
            gid, label, cutoff = r['graph'], int(r['ood_target']), float(r['threshold'])
            before, after, redraw = (float(r[k + '_full']) > cutoff for k in ('id', 'ood', 'id2'))
            outcome = [1, before != after, before != redraw,
                       before != label and after == label, before == label and after != label,
                       not label, not label and before, not label and after,
                       label, label and before, label and after]
            key = (label, gid)
            if key not in by_graph:
                by_graph[key] = np.zeros(len(FIELDS), dtype=np.int64)
            by_graph[key] += outcome
    return by_graph


def summarize(pair, batch, seed, graph_counts):
    counts = sum(graph_counts.values())
    n, changed, redraw = counts[:3]
    assert changed == counts[3] + counts[4] and n == counts[5] + counts[8]
    vals = np.zeros(5000)
    draws = np.zeros(5000)
    rng = np.random.default_rng(824109)
    for label in (0, 1):
        group = np.array([v[:3] for (y, g), v in sorted(graph_counts.items()) if y == label])
        for i in range(0, len(vals), 100):
            # All repeats and every seed in which this target appears travel together.
            index = rng.integers(0, len(group), size=(100, len(group)))
            sampled = group[index].sum(axis=1)
            vals[i:i+100] += sampled[:, 1] - sampled[:, 2]
            draws[i:i+100] += sampled[:, 0]
    lo, hi = np.quantile(100 * vals / draws, [.025, .975])
    return dict(pair=pair, batch=batch, seed=seed, unique_targets=len(graph_counts),
                **dict(zip(FIELDS, map(int, counts))),
                flip_pct=100*changed/n, redraw_pct=100*redraw/n,
                excess_pp=100*(changed-redraw)/n, excess_lo=lo, excess_hi=hi)


def main(source, out):
    groups = defaultdict(dict)
    for f in sorted(source.glob('*-scores.csv.gz')):
        pair, seed, token = f.name.removesuffix('-scores.csv.gz').rsplit('-', 2)
        groups[pair, int(token[1:])][int(seed)] = read_scores(f)
    rows = []
    for (pair, batch), seeds in sorted(groups.items()):
        pooled = defaultdict(lambda: np.zeros(len(FIELDS), dtype=np.int64))
        for seed, counts in sorted(seeds.items()):
            rows.append(summarize(pair, batch, seed, counts))
            for gid, data in counts.items():
                pooled[gid] += data
        if set(seeds) == set(SEEDS):
            rows.append(summarize(pair, batch, 'pooled', pooled))
    if not rows:
        raise ValueError('No complete score files')
    with out.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, default=ROOT/'results/full/replay')
    p.add_argument('--out', type=Path, default=ROOT/'results/full/decision-summary.csv')
    a = p.parse_args()
    main(a.source, a.out)
