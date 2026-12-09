"""Fit frozen HGOOD on early normal blocks or construct the structural baseline."""
import argparse
import gzip
import json
import sys
import time

import numpy as np

from prepare_scores import OUT, ROOT

sys.path.insert(0, str(ROOT.parents[1] / "src"))


def encode_graph(spec, vocab):
    import torch
    from torch_geometric.data import Data
    nodes, edges = spec
    n = len(nodes)
    positions = {event: i for i, (event, count) in enumerate(nodes)}
    x = np.zeros((n, vocab + 1), np.float32)
    for i, (event, count) in enumerate(nodes):
        x[i, event] = 1.
        x[i, vocab] = np.log1p(count)
    pairs = [(positions[a], positions[b]) for a, b, count in edges for _ in range(count)]
    links = np.asarray(pairs, dtype=np.int64).reshape(-1, 2).T.copy()
    matrix = np.zeros((n,n), np.float64)
    for a, b, count in edges:
        matrix[positions[a],positions[b]] = count
    degree = matrix.sum(axis=1)
    walk = matrix / np.maximum(1.,degree[:,None])
    power = walk.copy()
    structural = np.zeros((n,32), np.float32)
    for i in range(16):
        structural[:,i] = np.diag(power)
        power = power @ walk
    structural[np.arange(n), 16 + np.minimum(15,degree.astype(int))] = 1.
    return Data(x=torch.from_numpy(x), x_s=torch.from_numpy(structural), edge_index=torch.from_numpy(links))


def fit_hgood(index, specs, seed=41):
    import torch
    from full_train import train, load_checkpoint
    from full_export import components
    name = 'hgood' if seed == 41 else f'hgood-seed-{seed}'
    config = dict(pair='HDFS-v1', seed=seed, epochs=40, threads=1, clusters=2,
                  alpha=0.2, layers=5, hidden_dim=16, lr=1e-4, batch_size=64, rw_dim=16, dg_dim=16)
    dest = OUT / f'{name}-checkpoint.pt'
    vocab = int(index['vocab'])
    ix = index['train_sample']
    pid = index['pattern']
    train_ids = ['blk_' + str(i) for i in index['block'][ix]]
    graphs = {}
    for pos, (gid, pattern_id) in enumerate(zip(train_ids, pid[ix])):
        graph = encode_graph(specs[pattern_id], vocab)
        graph.idx = pos
        graphs[gid] = graph
    train(config, torch.device('cpu'), dest, prepared_split=({'train':train_ids}, graphs))
    model, state = load_checkpoint(dest)
    stat = state['stats']
    results = {k: [] for k in ('b','n','cross','g_f','g_s')}
    t = time.monotonic()
    with torch.inference_mode():
        for offset in range(0,len(specs),64):
            group = [encode_graph(spec,vocab) for spec in specs[offset:offset+64]]
            vals = components(model, state, group, 'cpu', False)
            for k in results:
                results[k].append(vals[k])
        vals = {k:np.concatenate(v) for k,v in results.items()}
        static = sum((vals[k].astype(float)-stat[k]['mean'])/stat[k]['std'] for k in ('b','n','cross'))
        if not np.isfinite(static).all():
            raise ValueError("Nonfinite HGOOD static score")
        # Compare direct upstream graph score with the accelerated diagnostic on sampled normal training inputs.
        from replay import Scorer
        scorer = Scorer(vals['g_f'], vals['g_s'], static, stat['g']['mean'], stat['g']['std'])
        query = pid[ix[:64]]
        accelerated = scorer.score(query, np.arange(len(query)))
        direct = np.concatenate([components(model, state, [graphs[g] for g in train_ids[i:i+16]], 'cpu', True)['full']
                                 for i in range(0,len(query),16)])
        discrepancy = float(np.max(np.abs(direct-accelerated)))
        if not np.allclose(direct,accelerated,rtol=5e-5,atol=5e-4):
            raise ValueError(f"Direct HGOOD score check failed, max difference {discrepancy}")
        np.savez_compressed(OUT / f'{name}-vectors.npz', static=static, g_mean=stat['g']['mean'],
                            g_std=stat['g']['std'], **vals)
        print(f"Encoded {len(specs)} distinct graphs in {time.monotonic()-t:.3f}s. Direct-score parity max abs {discrepancy:.8g}")


def fit_structural(index, specs):
    from replay import Scorer
    vocab = int(index['vocab'])
    first = np.zeros((len(specs), vocab))
    second = np.zeros_like(first)
    for i, (nodes, edges) in enumerate(specs):
        for event, count in nodes:
            first[i,event] = count
        for a,b,count in edges:
            if a!=b:
                second[i,b] += count
        if not second[i].any():
            second[i] = first[i]
    for view in (first,second):
        view[:] = np.sqrt(view/view.sum(axis=1, keepdims=True))
    pids = index['pattern'][index['train_sample']]
    freq = np.bincount(pids,minlength=len(specs))
    # Constant shared normalizer vanishes after training mean subtraction.
    static = -np.log(freq+1.)
    standard = max(static[pids].std(),1e-6)
    static = (static-static[pids].mean()) / standard
    order = np.random.default_rng(41).permutation(len(pids))[:len(pids)//16*16]
    score = Scorer(first, second, np.zeros(len(specs)), 0.,1.).score(pids[order],np.arange(len(order)))
    np.savez_compressed(OUT / 'structural-vectors.npz', g_f=first, g_s=second, static=static,
                        g_mean=score.mean(), g_std=max(score.std(),1e-6))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["hgood","structural"])
    parser.add_argument('--model-seed',type=int,default=41)
    args=parser.parse_args()
    with gzip.open(OUT/'pattern-index.jsonl.gz','rt') as f:
        patterns = [json.loads(line) for line in f]
    with np.load(OUT/'block-index.npz') as z:
        if args.model == 'hgood':
            fit_hgood(dict(z), patterns, args.model_seed)
        else:
            fit_structural(dict(z), patterns)
