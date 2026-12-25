"""Run the prespecified finite-queue policy on archived natural HDFS alerts."""
from pathlib import Path
from random import Random
import csv

import numpy as np

from policy import choose_reviews

HERE = Path(__file__).resolve().parent


def write(name, rows):
    with (HERE/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def replay(seed):
    with np.load(HERE.parent/'hdfs-transfer'/f'alert-decisions-{seed}.npz') as f:
        x=dict(f)
    rows, decisions = [], []
    for hour in np.unique(x['review_hour']):
        ids = np.flatnonzero(x['review_hour']==hour)
        margin = x['live_margin'][ids]
        rng = Random(f'finite-queue20261210/{seed}/{hour}')
        selected, pool, bound = choose_reviews(margin,rng)
        k=len(selected)
        tight = pool[:k]
        uniform = rng.sample(range(len(ids)),k)
        for name, pick in [('finite_bound',selected),('closest_same_k',tight),('uniform_same_k',uniform)]:
            ix = ids[np.asarray(pick,dtype=int)]
            withdrawn = x['fixed_margin'][ix] <= 0
            # Outcome labels are consulted only after each policy has finalized its draw.
            label = x['label'][ix]
            rows.append(dict(seed=seed,hour=int(hour),policy=name,initial_alerts=len(ids),pool_size=len(pool),
                reviews=k,worst_case_withdrawal_risk=float(bound) if name=='finite_bound' else '',
                before_tp=int(np.sum(x['label'][ids])),cleared_fp=int(np.sum(withdrawn & ~label)),
                lost_tp=int(np.sum(withdrawn & label))))
            decisions.extend(dict(seed=seed,hour=int(hour),policy=name,row_index=int(x['test_row_indices'][i]),
                withdrawn=int(x['fixed_margin'][i]<=0),label=int(x['label'][i])) for i in ix)
    return rows,decisions


def main():
    queues,records=[],[]
    for s in (41,17,73):
        q,r=replay(s)
        queues.extend(q)
        records.extend(r)
    write('queues.csv',queues)
    write('reviewed.csv',records)
    rows=[]
    for s in (41,17,73):
        for policy in ('finite_bound','closest_same_k','uniform_same_k'):
            batch=[r for r in queues if r['seed']==s and r['policy']==policy]
            totals={k:sum(r[k] for r in batch) for k in ('initial_alerts','reviews','before_tp','cleared_fp','lost_tp')}
            rows.append(dict(seed=s,policy=policy,**totals))
    write('summary.csv',rows)


if __name__=='__main__':
    main()
