"""Count judgments susceptible to a specified score-minus-cutoff perturbation."""
import argparse
import json

import numpy as np

from prepare_scores import OUT
from replay import N_PERMUTATIONS, Scorer, random_order, writecsv


def run(name, radius):
    dest = OUT / name
    with np.load(OUT / 'block-index.npz') as index, np.load(dest / 'raw-alarms.npz') as raw:
        ids = raw['test_row_indices']
        patterns = index['pattern'][ids]
        times = index['ready'][ids]
        truth = index['label'][ids].astype(bool)
        natural = raw['natural_order']
        scores = raw['natural_scores']
    with np.load(OUT / f'{name}-vectors.npz') as z:
        scorer = Scorer(z['g_f'], z['g_s'], z['static'], z['g_mean'], z['g_std'])
    cutoff = json.loads((dest/'metadata.json').read_text())['cutoff']
    protected = np.abs(scores-cutoff) <= radius
    result = []
    for mode,order_name in ((1,'global'),(2,'within-hour')):
        total = np.zeros(2,dtype=np.int64)
        for rep in range(N_PERMUTATIONS):
            order = random_order(mode,rep,natural,times)
            margin = np.abs(scorer.score(patterns,order)-cutoff) <= radius
            total += [np.count_nonzero(margin & ~truth),np.count_nonzero(margin & truth)]
        for k, mask in enumerate((~truth,truth)):
            count = np.count_nonzero(protected & mask)
            shuffled = total[k] / N_PERMUTATIONS
            result.append(dict(mode=order_name,label=k,score_minus_cutoff_radius=radius,
                               natural_in_band=count,shuffled_mean_in_band=shuffled,
                               max_abs_rate_difference_change_per_1000=1000*(count+shuffled)/mask.sum()))
    writecsv(dest/'score-margin.csv',result)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('--radius',default=1e-4,type=float)
    args=parser.parse_args()
    run(args.name,args.radius)
