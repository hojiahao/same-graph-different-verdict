"""Per-target and sparse-support outputs built from complete saved trial arrays."""
import csv
import gzip
from collections import defaultdict

import numpy as np


def save(path, rows):
    rows = iter(rows)
    first = next(rows)
    stream = gzip.open if path.suffix == '.gz' else open
    with stream(path, 'wt', newline='') as f:
        w = csv.DictWriter(f, fieldnames=first)
        w.writeheader()
        w.writerow(first)
        w.writerows(rows)


def bootstrap_by_target(counts, entropy=824109):
    """Counts are (panels, event1, ...) and keys identify original targets and labels."""
    samples = np.zeros((5000, len(next(iter(counts.values())))), dtype=np.int64)
    rng = np.random.default_rng(entropy)
    for label in (0, 1):
        group = np.array([v for (y, graph), v in sorted(counts.items()) if y == label])
        for start in range(0, len(samples), 100):
            idx = rng.integers(len(group), size=(100, len(group)))
            samples[start:start+100] += group[idx].sum(axis=1)
    return samples


def certificates(dest, fits):
    indices = tuple(f'{arm}_{field}' for arm in ('id','ood')
                    for field in ('susceptible', 'finite_certified','blind_certified'))
    fields = ('panels', *indices, 'certified_in_both_arms')
    per_graph, intervals = [], []
    pooled = defaultdict(dict)
    replicates = {}
    for stem in fits:
        pair, seed = stem.rsplit('-', 1)
        counts = defaultdict(lambda: np.zeros(len(fields), np.int64))
        with gzip.open(dest / 'panels' / (stem + '.csv.gz'), 'rt', newline='') as f:
            for row in csv.DictReader(f):
                key = int(row['label']), row['graph']
                counts[key] += [1, *(int(row[k]) for k in fields[1:])]
        for (label, graph), vals in counts.items():
            per_graph.append(dict(pair=pair, seed=seed, label=label, graph=graph, **dict(zip(fields, vals))))
            key = label, graph
            pooled[pair][key] = pooled[pair].get(key, 0) + vals
    for pair, counts in pooled.items():
        sample = bootstrap_by_target(counts)
        total = np.sum(list(counts.values()), axis=0)
        rates = 100*sample[:, 1:] / sample[:, :1]
        replicates[pair] = rates
        bounds = np.quantile(rates, [.025, .975], axis=0)
        for i, field in enumerate(fields[1:]):
            intervals.append(dict(pair=pair, metric=field, panels=int(total[0]), events=int(total[i+1]),
                                  estimate_pct=100*total[i+1]/total[0], lo95=bounds[0,i], hi95=bounds[1,i],
                                  unique_targets=len(counts), resamples=5000, entropy=824109))
    save(dest / 'by-target.csv', per_graph)
    save(dest / 'intervals.csv', intervals)
    np.savez_compressed(dest / 'bootstrap.npz', metrics=fields[1:], **replicates)


def replacement_directions(dest, fits):
    rows, summaries = [], []
    cells = defaultdict(dict)
    for stem in fits:
        pair, seed = stem.rsplit('-', 1)
        with np.load(dest / (stem + '.npz')) as raw:
            flags = raw['scores'] > raw['cutoff']
            start = flags[:, 0, 0, :]
            label = raw['label']
            for i, k in enumerate(raw['counts']):
                for a, arm in enumerate(raw['arms']):
                    end = flags[:, i, a, :]
                    changed = start != end
                    corrected = changed & (end == label)
                    introduced = changed & (start == label)
                    assert np.array_equal(corrected | introduced, changed)
                    for j, graph in enumerate(raw['target_ids']):
                        vals = np.array([len(start), changed[:,j].sum(), corrected[:,j].sum(), introduced[:,j].sum()])
                        graph_key = int(label[j]), str(graph)
                        for s in (seed, 'pooled'):
                            key = pair, s, int(k), str(arm)
                            cells[key][graph_key] = cells[key].get(graph_key, 0) + vals
                        rows.append(dict(pair=pair, seed=seed, k=k, arm=arm, label=graph_key[0], graph=graph_key[1],
                                         trials=vals[0], flips=vals[1], corrected=vals[2], introduced=vals[3]))
    for (pair, seed, k, arm), by_graph in cells.items():
        t = np.sum(list(by_graph.values()), axis=0)
        summaries.append(dict(pair=pair, seed=seed, k=k, arm=arm, unique_targets=len(by_graph), trials=t[0],
                              flips=t[1], corrected=t[2], introduced=t[3], flip_pct=100*t[1]/t[0]))
    save(dest / 'directions-by-target.csv.gz', rows)
    save(dest / 'directions.csv', summaries)


def size_availability(dest):
    with (dest / 'support.csv').open() as f:
        rows = list(csv.DictReader(f))
    available, groups = [], defaultdict(list)
    for r in rows:
        key = r['pair'],int(r['batch']),r['condition']
        groups[key].append(r)
        n, required = int(r['slots']), int(r['batch'])-1
        available.append(dict(pair=key[0], batch=key[1], condition=key[2], seed=r['seed'], slots=n,
                              required_slots=required, feasible_seeds=r['seed'] if n>=required else '',
                              feasible_model_count=int(n>=required),
                              outcome='estimated' if n>=required else 'not estimable: insufficient slots'))
    for (pair,batch,condition), line in groups.items():
        contributing = [r['seed'] for r in line if int(r['feasible'])]
        available.append(dict(pair=pair, batch=batch, condition=condition, seed='pooled', slots='',
                              required_slots=batch-1, feasible_seeds=','.join(contributing),
                              feasible_model_count=len(contributing),
                              outcome='estimated' if contributing else 'not estimable: no feasible model'))
    save(dest / 'availability.csv', available)


def ablation(dest, fits, full):
    import sys
    sys.path.insert(0, str(full.parents[1] / 'src'))
    from matched_recall import false_alarm_at_recall
    per_graph, roc, intervals = [], [], []
    pooled = defaultdict(dict)
    sources = ('id','id2','mixed','ood','ood2','frozen')
    for stem in fits:
        pair, seed = stem.rsplit('-', 1)
        name = stem + '-B16-scores.csv.gz'
        for model, path in [('graph_only', dest/'graph-only'/name), ('complete', full/'replay'/name)]:
            groups, counts = defaultdict(list), defaultdict(lambda: np.zeros(4, np.int64))
            with gzip.open(path, 'rt', newline='') as f:
                for row in csv.DictReader(f):
                    groups[int(row['repeat'])].append(row)
                    cutoff = float(row['threshold'])
                    a, b, c, d = (float(row[s+'_full'])>cutoff for s in ('id','id2','ood','ood2'))
                    counts[int(row['ood_target']),row['graph']] += [1, a != c, a != b, c != d]
            for key, vals in counts.items():
                label, graph = key
                per_graph.append(dict(pair=pair, seed=seed, model=model, label=label, graph=graph, trials=vals[0],
                                      source_flips=vals[1], id_redraw_flips=vals[2], ood_redraw_flips=vals[3]))
                pooled[pair,model][key] = pooled[pair,model].get(key, 0) + vals
            for rep, rows in groups.items():
                labels = [int(r['ood_target']) for r in rows]
                for s in sources:
                    fpr = false_alarm_at_recall([float(r[s+'_full']) for r in rows], labels, .8)
                    roc.append(dict(pair=pair, seed=seed, model=model, repeat=rep, peer_source=s, recall=.8, FPR=fpr))
    for (pair,model), counts in pooled.items():
        samples = bootstrap_by_target(counts)
        total = np.sum(list(counts.values()), axis=0)
        delta = 100 * (samples[:,1]-samples[:,2]) / samples[:,0]
        lo,hi = np.quantile(delta,[.025,.975])
        intervals.append(dict(pair=pair,model=model,unique_targets=len(counts),trials=total[0],source_flips=total[1],
                              id_redraw_flips=total[2],ood_redraw_flips=total[3],excess_pp=100*(total[1]-total[2])/total[0],
                              lo95=lo,hi95=hi,resamples=5000))
    save(dest / 'by-target.csv', per_graph)
    save(dest / 'matched-recall-both-models.csv', roc)
    save(dest / 'intervals.csv', intervals)


def supplement(follow, fits, full):
    certificates(follow/'one-swap', fits)
    replacement_directions(follow/'replacements', fits)
    size_availability(follow/'size-match')
    ablation(follow/'ablation', fits, full)
