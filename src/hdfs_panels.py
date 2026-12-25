"""HDFS counterfactuals on disjoint blocks. Only the natural replay follows event time."""
import numpy as np

from ranking_banks import HDFS, OUT, metrics, summarize, views
from run import SEEDS, REPEATS


def sample_indices(rng, size, rows, k):
    """Uniform ordered draws with distinct IDs within each panel."""
    sample = rng.integers(size, size=(rows,k))
    if k > 1:
        todo = np.arange(rows)
        while len(todo):
            dup = np.any(np.diff(np.sort(sample[todo],axis=1),axis=1)==0,axis=1)
            todo = todo[dup]
            sample[todo] = rng.integers(size, size=(len(todo),k))
    return sample


def run():
    with np.load(HDFS/'block-index.npz') as d:
        pattern, role, label = d['pattern'], d['role'], d['label']
        test = np.flatnonzero(role==2)
        test = test[:len(test)//16*16]
        cal = np.flatnonzero((role==1)&(label==0))
        cal = cal[:len(cal)//16*16]
        train = np.flatnonzero((role==0)&(label==0))
    target = pattern[test]
    y = label[test].astype(int)
    controls = []
    freq = np.bincount(pattern[train],minlength=pattern.max()+1)
    control = -np.log1p(freq)
    tau = np.quantile(control[pattern[cal]],.95,method='higher')
    controls.append(dict(detector='frequency',pair='HDFS',seed='all',policy='training_normals',
                         repeat=0,cutoff=tau,**metrics(control[target],tau,y,1-y)))
    fits = {}
    for seed in SEEDS:
        name = 'hgood' if seed == 41 else f'hgood-seed-{seed}'
        with np.load(HDFS/(name+'-vectors.npz')) as d, np.load(HDFS/name/'calibration.npz') as c:
            f,s = views(d)
            kernel = np.exp((f @ s.T)*5)
            tau = np.quantile(c['scores'],.95,method='higher')
            fits[seed] = kernel, d['static'], d['g_mean'].item(), d['g_std'].item(), tau
    # Match each target with companions from the opposite deterministic half.
    # Binomial prevalence is fixed per arm. The target mixture stays empirical.
    halves = np.array_split(np.random.default_rng(1119).permutation(len(test)),2)
    for j in range(REPEATS):
        for arm,rate in (('id',0),('rate_1',.01),('rate_5',.05),('rate_10',.10),
                         ('mixed',None),('ood',1)):
            rng = np.random.default_rng([7219,j])
            scores = {seed:np.empty(len(test)) for seed in SEEDS}
            for indices,pool in [halves,halves[::-1]]:
                normal = pool[y[pool]==0]
                outlier = pool[y[pool]==1]
                for first in range(0,len(indices),8192):
                    chunk = indices[first:first+8192]
                    count = 7 if rate is None else rng.binomial(15,rate,size=len(chunk))[:,None]
                    a = normal[sample_indices(rng,len(normal),len(chunk),15)]
                    b = outlier[sample_indices(rng,len(outlier),len(chunk),15)]
                    peers = target[np.where(np.arange(15)<count,b,a)]
                    g = target[chunk]
                    for seed,(k,static,mu,sd,tau) in fits.items():
                        r = k[g[:,None],peers].sum(axis=1)
                        c = k[peers,g[:,None]].sum(axis=1)
                        term = .5*(np.log(r)+np.log(c))-np.log(k[g,g])
                        scores[seed][chunk] = static[g]+(term-mu)/sd
            for seed,score in scores.items():
                tau = fits[seed][-1]
                controls.append(dict(detector='HGOOD',pair='HDFS',seed=seed,policy=arm,repeat=j,
                                     cutoff=tau,**metrics(score,tau,y,1-y)))
        print(f'{j+1}/{REPEATS}',flush=True)
    summarize(controls, OUT/'hdfs-panels')


if __name__ == '__main__':
    run()
