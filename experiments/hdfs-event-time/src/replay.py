"""Replay complete natural and shuffled batches using the same frozen scores and cutoffs."""
import argparse
import csv
import gzip
import json
import time

import numpy as np

from prepare_scores import OUT

BATCH = 16
N_PERMUTATIONS = 100


class Scorer:
    """Directed cross-view kernels shared across identical graph signatures."""
    def __init__(self, first, second, static, g_mean, g_std):
        first, second = np.asarray(first,dtype=float), np.asarray(second,dtype=float)
        self.f = first / np.linalg.norm(first,axis=1,keepdims=True)
        self.s = second / np.linalg.norm(second,axis=1,keepdims=True)
        self.static = np.asarray(static)
        self.mean = float(g_mean)
        self.std = float(g_std)
        self.lut = None
        if len(self.f) <= 2500:
            self.lut = np.exp(5.0*(self.f @ self.s.T))
        if self.std <= 0 or not all(np.isfinite(x).all() for x in (self.f,self.s,self.static)):
            raise ValueError("Nonfinite scorer or nonpositive scale")

    def score(self, patterns, order):
        res = np.empty(len(order))
        if len(order)%BATCH:
            raise ValueError("Incomplete replay batch")
        for start in range(0,len(order),2048):
            pos = order[start:start+2048]
            p = patterns[pos].reshape(-1,BATCH)
            if self.lut is None:
                sim = np.exp(5.*(self.f[p] @ self.s[p].transpose(0,2,1)))
            else:
                sim = self.lut[p[:,:,None],p[:,None,:]]
            pos_sim = sim.diagonal(axis1=1,axis2=2)
            score = 0.5*(np.log(sim.sum(axis=1)-pos_sim)+np.log(sim.sum(axis=2)-pos_sim))-np.log(pos_sim)
            res[pos] = self.static[patterns[pos]] + (score.ravel()-self.mean)/self.std
        return res


def natural_order(times, seed):
    return np.lexsort((np.random.default_rng(seed).random(len(times)), times))


def random_order(mode, rep, natural, times):
    rng = np.random.default_rng(np.random.SeedSequence([20261209,mode,rep]))
    if mode == 1:
        return rng.permutation(len(times))
    hours = times[natural]//3600
    boundaries = np.r_[0, np.flatnonzero(hours[1:]!=hours[:-1])+1, len(hours)]
    result = natural.copy()
    for start, end in zip(boundaries[:-1],boundaries[1:]):
        rng.shuffle(result[start:end])
    return result


def ci(times, mask, difference, width):
    _, group = np.unique(times//width,return_inverse=True)
    num = np.bincount(group, weights=mask*difference)
    den = np.bincount(group, weights=mask)
    rng = np.random.default_rng([20261209,width])
    ix = rng.integers(0,len(den),size=(2000,len(den)))
    n = den[ix].sum(axis=1)
    stats = num[ix].sum(axis=1)[n>0] / n[n>0]*1000
    if len(stats) == 0:
        return [None,None]
    return list(np.percentile(stats,[2.5,97.5]))


def writecsv(path, rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def main(model):
    t = time.monotonic()
    dest = OUT / model
    dest.mkdir(exist_ok=True)
    with np.load(OUT/'block-index.npz') as z:
        index = dict(z)
    with np.load(OUT/f'{model}-vectors.npz') as z:
        scorer = Scorer(z['g_f'],z['g_s'],z['static'],z['g_mean'],z['g_std'])
    is_cal = np.flatnonzero((index['role']==1)&(index['label']==0))
    test = np.flatnonzero(index['role']==2)
    for a in (is_cal,test):
        if len(a)<BATCH:
            raise ValueError('Insufficient complete calibration/test batches')
    cal = is_cal[:len(is_cal)//BATCH*BATCH]
    test = test[:len(test)//BATCH*BATCH]
    patterns, y, times = (index[k][test] for k in ('pattern','label','ready'))
    cal_order = natural_order(index['ready'][cal],41)
    cal_scores = scorer.score(index['pattern'][cal],cal_order)
    cutoff = float(np.quantile(cal_scores,.95,method='higher'))
    static_cal = scorer.static[index['pattern'][cal]]
    static_cutoff = float(np.quantile(static_cal,.95,method='higher'))
    static_y = scorer.static[patterns] > static_cutoff
    natural = natural_order(times,41)
    score = scorer.score(patterns,natural)
    natural_alarm = score > cutoff
    control_info = dict(cutoff=static_cutoff,fp=int(static_y[y==0].sum()),fn=int((~static_y[y==1]).sum()), across_order_mismatches=0)
    tie_rows = []
    for seed in (17,41,73):
        flag = scorer.score(patterns,natural_order(times,seed))>cutoff
        tie_rows.append(dict(seed=seed,fp=int(flag[y==0].sum()),fn=int((~flag[y==1]).sum()),
                             changed_vs_seed_41=int((natural_alarm!=flag).sum())))
    writecsv(dest/'tie-sensitivity.csv',tie_rows)
    packed = {}
    results, runs = [], []
    np.savez_compressed(dest/'calibration.npz',row_index=cal,ordered_positions=cal_order,scores=cal_scores)
    outcome = {}
    for mode,name in ((1,'global'),(2,'within-hour')):
        alarms = np.empty((N_PERMUTATIONS,(len(test)+7)//8),dtype='uint8')
        alarm_turns = np.zeros(len(test),dtype=np.int32)
        group_counts = []
        for rep in range(N_PERMUTATIONS):
            order = random_order(mode,rep,natural,times)
            now = scorer.score(patterns,order)>cutoff
            # Independently scatter the target-only control back into its original row order.
            control = np.empty_like(static_y)
            control[order] = scorer.static[patterns[order]]>static_cutoff
            if (control!=static_y).any():
                raise AssertionError("Target-only scoring changed with its companions")
            alarms[rep] = np.packbits(now)
            alarm_turns += now
            counts = (int(now[y==0].sum()),int((~now[y==1]).sum()))
            group_counts.append(counts)
            runs.append(dict(mode=name,rep=rep,normal=len(y)-int(y.sum()),anomaly=int(y.sum()),fp=counts[0],fn=counts[1]))
        packed[name]=alarms
        outcome[name]=alarm_turns
        p = alarm_turns/N_PERMUTATIONS
        for truth,metric in ((0,'false_positives'),(1,'false_negatives')):
            mask = y==truth
            n = int(mask.sum())
            error = natural_alarm if truth==0 else ~natural_alarm
            error_p = p if truth==0 else 1.-p
            diff = error.astype(float)-error_p
            count_natural = int(error[mask].sum())
            count_shuf = float(error_p[mask].sum())
            ci15 = ci(times,mask,diff,900)
            ci60 = ci(times,mask,diff,3600)
            results.append(dict(mode=name, metric=metric,denominator=n,natural_count=count_natural,
                                shuffled_mean_count=count_shuf,
                                natural_per_1000=1000*count_natural/n if n else None,
                                shuffled_per_1000=1000*count_shuf/n if n else None,
                                difference_per_1000=1000*(count_natural-count_shuf)/n if n else None,
                                low_15min=ci15[0],high_15min=ci15[1],low_60min=ci60[0],high_60min=ci60[1],
                                shuffle_mc_se_per_1000=1000*np.std(np.array(group_counts)[:,truth],ddof=1)/np.sqrt(N_PERMUTATIONS)/n if n else None,
                                mean_natural_only_error_count=float((error*(1.-error_p))[mask].sum()),
                                mean_shuffle_only_error_count=float(((~error)*error_p)[mask].sum())))
        print(model, name, results[-2:], flush=True)
    np.savez_compressed(dest/'raw-alarms.npz',test_row_indices=test, natural_scores=score, natural_order=natural,
                        static_alarms=np.packbits(static_y), **packed)
    writecsv(dest/'summary.csv',results)
    writecsv(dest/'replays.csv',runs)
    with gzip.open(dest/'per-graph.csv.gz','wt',newline='') as f:
        w=csv.writer(f)
        w.writerow(['block_id','ready_ts','label','natural_score','natural_alarm','global_alarm_count_100','within_hour_alarm_count_100','static_control_alarm'])
        for i in range(len(test)):
            w.writerow([f"blk_{index['block'][test[i]]}",times[i],y[i],score[i],int(natural_alarm[i]),outcome['global'][i],outcome['within-hour'][i],int(static_y[i])])
    cal_span=[int(index['ready'][cal][0]),int(index['ready'][cal][-1])]
    meta=dict(model=model,calibration_count=len(cal),calibration_interval=cal_span,calibration_excluded_tail=len(is_cal)-len(cal),
              nominal_fpr=0.05,empirical_calibration_fpr=float((cal_scores>cutoff).mean()),cutoff=cutoff,
              test_count=len(test),test_excluded_tail=int((index['role']==2).sum())-len(test),
              test_interval=[int(times.min()),int(times.max())],static_control=control_info,
              n_unique_test_graphs=len(np.unique(patterns)),elapsed_seconds=time.monotonic()-t,
              time_bins_15min=len(np.unique(times//900)),time_bins_60min=len(np.unique(times//3600)),
              numpy=np.__version__)
    (dest/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(model,meta,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model',choices=['hgood','structural'])
    parser.add_argument('--model-seed',type=int,default=41)
    args=parser.parse_args()
    name=f'hgood-seed-{args.model_seed}' if args.model=='hgood' and args.model_seed!=41 else args.model
    main(name)
