"""Select HGOOD's training horizon using ID graphs, without scoring test data."""
import argparse
import csv
import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from run import ROOT, PAIRS, SEEDS, save_csv

OUT = ROOT / 'results/horizon'
HORIZONS = (50, 100, 200, 400)
CASES = [('-'.join(parts), seed) for parts in PAIRS for seed in SEEDS]


def path(pair, seed, epochs):
    return OUT / 'checkpoints' / f'{pair}-{seed}-{epochs}.pt'


def fit(job):
    pair, seed, epochs = job
    dest = path(*job)
    if dest.exists():
        return
    dest.parent.mkdir(exist_ok=True, parents=True)
    args = [sys.executable, str(ROOT / 'src/full_train.py'), '--pair', pair,
            '--seed', str(seed), '--alpha', '0.2', '--epochs', str(epochs),
            '--device', 'cuda', '--out', str(dest)]
    with dest.with_suffix('.log').open('w') as log:
        subprocess.run(args, stdout=log, stderr=subprocess.STDOUT, check=True)
    print(f'fit {dest.name}', flush=True)


def prepare():
    with (ROOT / 'results/splits.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    validation = []
    retained = []
    for pair, seed in CASES:
        subset = [r for r in rows if r['pair'] == pair and int(r['seed']) == seed]
        peers = [r['graph'] for r in subset if r['role'] == 'cal_peers']
        held = set(peers[:len(peers)//2])
        assert len(peers) - len(held) >= 15
        for r in subset:
            if r['graph'] in held:
                assert r['role'] == 'cal_peers'
                validation.append(dict(r, role='train'))
            else:
                retained.append(r)
    # The loader's train_only mode restricts preprocessing to these ID graphs.
    save_csv(OUT / 'validation_only.csv', validation)
    save_csv(OUT / 'splits.csv', retained)


def select():
    import torch
    from full_train import load_checkpoint
    from full_data import load_split
    from full_export import components, export
    from replay_full import replay

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    (OUT / 'exports').mkdir(exist_ok=True)
    prepare()
    decisions = []
    with torch.inference_mode():
        for pair, seed in CASES:
            roles, graphs = load_split(pair, seed, train_only=True, splits_path=OUT/'validation_only.csv')
            samples = [graphs[g] for g in roles['train']]
            losses = {}
            for epochs in HORIZONS:
                model, ck = load_checkpoint(path(pair, seed, epochs), 'cuda')
                assert not set(ck['train_ids']).intersection(graphs)
                assert ck['config']['alpha'] == .2 and ck['config']['epochs'] == epochs
                scores = components(model, ck, samples, 'cuda', include_graph=True)
                losses[f'loss_{epochs}'] = sum(float(scores[k].mean()) for k in ('b','g','n','cross'))
            chosen = min(HORIZONS, key=lambda e: losses[f'loss_{e}'])
            decisions.append(dict(pair=pair, seed=seed, validation=len(samples), **losses, selected=chosen))
        save_csv(OUT / 'selection.csv', decisions)
        print(json.dumps(decisions, allow_nan=False), flush=True)
        for row in decisions:
            pair, seed = row['pair'], row['seed']
            checkpoint = path(pair, seed, row['selected'])
            model, ck = load_checkpoint(checkpoint, 'cuda')
            roles, graphs = load_split(pair, seed, splits_path=OUT/'splits.csv')
            assert roles['train'] == ck['train_ids']
            dest = OUT/'exports'/f'{pair}-{seed}.npz'
            export(model, ck, graphs, 'cuda', dest, hashlib.sha256(checkpoint.read_bytes()).hexdigest())
            print(replay(dest, OUT/'splits.csv', pair, seed, 16, OUT/'replay'), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs', type=int, default=1)
    parser.add_argument('--skip-fit', nargs='*', default=[], help='Filenames of fits already in progress')
    parser.add_argument('--fit-only', action='store_true')
    args = parser.parse_args()
    jobs = [(p,s,e) for e in reversed(HORIZONS) for p,s in CASES
            if path(p,s,e).name not in args.skip_fit]
    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        list(executor.map(fit, jobs))
    if not args.fit_only:
        select()
