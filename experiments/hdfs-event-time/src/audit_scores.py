"""Recount all archived verdicts independently and check primary scores with direct HGOOD."""
import argparse
import csv
import gzip
import json
import numpy as np
from prepare_scores import OUT


def audit_counts(name):
    dest = OUT / name
    with np.load(OUT/'block-index.npz') as index, np.load(dest/'raw-alarms.npz') as raw:
        ids = raw['test_row_indices']
        truth = index['label'][ids].astype(bool)
        tau = json.loads((dest/'metadata.json').read_text())['cutoff']
        nat = raw['natural_scores']>tau
        with (dest/'replays.csv').open() as f:
            replays = list(csv.DictReader(f))
        with (dest/'summary.csv').open() as f:
            summaries = list(csv.DictReader(f))
        checks = 0
        for j,mode in enumerate(['global','within-hour']):
            cum = np.zeros(len(ids),dtype='int32')
            for rep,bits in enumerate(raw[mode]):
                decision = np.unpackbits(bits,count=len(ids)).astype(bool)
                row = replays[j*100+rep]
                assert row['mode']==mode and int(row['rep'])==rep
                assert int(row['fp'])==np.count_nonzero(decision & ~truth)
                assert int(row['fn'])==np.count_nonzero(~decision & truth)
                cum += decision
                checks += 1
            for i,(ng,gt) in enumerate([(False,False),(True,True)]):
                mask = truth==gt
                nat_wrong = (~nat if ng else nat) & mask
                shuffled_wrong = ((100-cum) if ng else cum)*mask
                delta = (int(nat_wrong.sum())-shuffled_wrong.sum()/100) / mask.sum()*1000
                r=summaries[j*2+i]
                assert int(r['denominator'])==int(mask.sum())
                assert np.isclose(delta,float(r['difference_per_1000']),rtol=0,atol=1e-10)
        return dict(test_blocks=len(truth),replications_checked=checks,summary_entries_checked=4)


def check_near_threshold(name):
    from fit_detectors import encode_graph
    from full_train import load_checkpoint
    from full_export import components
    from replay import Scorer,random_order
    import torch
    torch.set_num_threads(1)
    model,state=load_checkpoint(OUT/f'{name}-checkpoint.pt',optimized=False)
    with gzip.open(OUT/'pattern-index.jsonl.gz','rt') as f:
        specs=[json.loads(row) for row in f]
    with np.load(OUT/'block-index.npz') as index,np.load(OUT/name/'raw-alarms.npz') as raw:
        ids=raw['test_row_indices']
        patterns=index['pattern'][ids]
        times=index['ready'][ids]
        natural=raw['natural_order']
        vocab=int(index['vocab'])
    with np.load(OUT/f'{name}-vectors.npz') as z:
        scorer=Scorer(z['g_f'],z['g_s'],z['static'],z['g_mean'],z['g_std'])
    cutoff=json.loads((OUT/name/'metadata.json').read_text())['cutoff']
    details=[]
    with torch.inference_mode():
        for mode,order in [('natural',natural),('global_rep0',random_order(1,0,natural,times)),
                           ('within_hour_rep0',random_order(2,0,natural,times))]:
            replayed=scorer.score(patterns,order)
            groups=order.reshape(-1,16)
            margins=np.min(np.abs(replayed[groups]-cutoff),axis=1)
            for group in groups[np.argsort(margins,kind='stable')[:5]]:
                graphlist=[encode_graph(specs[i],vocab) for i in patterns[group]]
                direct=components(model,state,graphlist,'cpu',True)['full']
                error=float(np.max(np.abs(direct-replayed[group])))
                details.append(dict(mode=mode,minimum_margin=float(np.min(np.abs(replayed[group]-cutoff))),
                                    max_absolute_error=error,alarm_mismatches=int(np.count_nonzero(
                                        (direct.astype(float)>cutoff)!=(replayed[group]>cutoff)))))
    return dict(verdicts_checked=len(details)*16,max_absolute_error=max(r['max_absolute_error'] for r in details),
                total_mismatches=sum(r['alarm_mismatches'] for r in details),batches=details)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('name')
    args=parser.parse_args()
    result=dict(recount=audit_counts(args.name))
    if args.name.startswith('hgood'):
        result['near_threshold']=check_near_threshold(args.name)
    (OUT/args.name/'audit.json').write_text(json.dumps(result,indent=2)+'\n')
    for group in result.values():
        print({k:v for k,v in group.items() if k!='batches'})
