"""Replay the original capped confirmation rule on archived structural LOF scores."""
import csv
import gzip
import hashlib
import itertools
import random
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from replay import POLICIES, select_for_review, tally_key

PROJECT = HERE.parents[2]
RAW = PROJECT / 'experiments/structural-lof/results/raw'
DEST = HERE / 'results'


def run():
    files = sorted(RAW.glob('*-B16-scores.csv.gz'))
    assert len(files) == 9
    DEST.mkdir(exist_ok=True)
    summaries = defaultdict(tally_key)
    selections_file = DEST / 'selected.csv'
    with selections_file.open('w', newline='') as out:
        detail = csv.writer(out)
        detail.writerow(['pair', 'seed', 'repeat', 'peers', 'policy', 'graph',
                         'initial', 'fixed', 'initial_threshold', 'fixed_threshold',
                         'ood_target', 'withdrawn'])
        for path in files:
            pair, seed = path.name.removesuffix('-B16-scores.csv.gz').rsplit('-', 1)
            with gzip.open(path, 'rt') as f:
                repeats = 0
                for repeat, block in itertools.groupby(csv.DictReader(f), key=lambda r: r['repeat']):
                    queue = list(block)
                    repeats += 1
                    assert len(queue) == len({r['graph'] for r in queue})
                    cuts = {(r['threshold'], r['frozen_threshold']) for r in queue}
                    assert len(cuts) == 1
                    live_cut, fixed_cut = map(float, cuts.pop())
                    for peers in ('id', 'ood'):
                        scores = [float(r[peers + '_full']) for r in queue]
                        rng = random.Random(f'review-v1/{pair}/{seed}/{repeat}/{peers}/20')
                        policies = select_for_review(scores, live_cut, 20, 10, rng)
                        for name in POLICIES:
                            probabilities, selected = policies[name]
                            for i, row in enumerate(queue):
                                initial_alert = scores[i] > live_cut
                                fixed = float(row['frozen_full'])
                                withdrawn = initial_alert and fixed <= fixed_cut
                                label = int(row['ood_target'])
                                if i in selected:
                                    detail.writerow([pair, seed, repeat, peers, name, row['graph'],
                                                     scores[i], fixed, live_cut, fixed_cut, label, int(withdrawn)])
                                for group in (seed, 'pooled'):
                                    counts = summaries[pair, group, peers, name]
                                    counts['ood_trials' if label else 'id_trials'] += 1
                                    counts['live_tp' if label else 'live_fp'] += initial_alert
                                    counts['reviews'] += i in selected
                                    if withdrawn:
                                        side = 'tp_lost' if label else 'fp_cleared'
                                        counts['drawn_' + side] += i in selected
                                        counts['expected_' + side] += probabilities.get(i, 0.)
                assert repeats == 12
    summary_file = DEST / 'summary.csv'
    with summary_file.open('w', newline='') as f:
        out = csv.writer(f)
        out.writerow(['pair','seed','peers','policy',*tally_key(),'drawn_fpr','drawn_recall'])
        for key, c in sorted(summaries.items()):
            out.writerow([*key, *c.values(), (c['live_fp']-c['drawn_fp_cleared'])/c['id_trials'],
                          (c['live_tp']-c['drawn_tp_lost'])/c['ood_trials']])
    inputs = [HERE / 'PROTOCOL.md', HERE / 'run.py', HERE.parent/'replay.py', *files,
              selections_file, summary_file]
    (HERE/'SHA256SUMS').write_text(''.join(
        f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(PROJECT)}\n' for p in inputs))


if __name__ == '__main__':
    run()
