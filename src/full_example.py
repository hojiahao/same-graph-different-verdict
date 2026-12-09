"""Directly score the first paired change in the study's BZR–COX2 example split."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import torch

from full_data import load_split
from full_export import RAW_TERMS, companion_draws, components
from full_train import load_checkpoint
from run import ROOT


@torch.inference_mode()
def example(out, device):
    pair, seed, batch = 'BZR-COX2', 41, 16
    checkpoint_path = out / 'checkpoints' / f'{pair}-{seed}.pt'
    model, checkpoint = load_checkpoint(checkpoint_path, device, optimized=False)
    roles, graphs = load_split(pair, seed)
    targets = roles['test_ID'] + roles['test_OOD']
    scores_file = out / 'replay' / f'{pair}-{seed}-B{batch}-scores.csv.gz'
    with gzip.open(scores_file, 'rt', newline='') as stream:
        rows = csv.DictReader(stream)
        for i, gid in enumerate(targets):
            row = next(rows)
            if row['graph'] != gid or row['repeat'] != '0':
                raise ValueError('Target order does not match the first repetition')
            cutoff = float(row['threshold'])
            if (float(row['id_full']) > cutoff) != (float(row['ood_full']) > cutoff):
                break
        else:
            raise ValueError('No paired change in the first repetition')
    truth = bool(int(row['ood_target']))
    settings = {}
    for _, source, peer_matrix in companion_draws(pair, seed, batch, roles, 1):
        if source not in ('id', 'ood'):
            continue
        peers = peer_matrix[i].tolist()
        scores = components(model, checkpoint, [graphs[g] for g in [gid, *peers]], device,
                            include_graph=True)
        direct = {k: float(scores[k][0]) for k in (*RAW_TERMS, 'g', 'full')}
        cached = float(row[f'{source}_full'])
        flagged = direct['full'] > cutoff
        if flagged != (cached > cutoff):
            raise ValueError('Witness decision disagrees with the replay')
        settings[source] = dict(peers=peers, direct=direct, replay_full=cached, cutoff=cutoff,
                                predicted_ood=flagged, correct=flagged == truth)
    record = dict(pair=pair, seed=seed, batch=batch, repeat=0, target=gid, target_is_ood=truth,
                  ordinal_in_manifest_test_targets=i + 1,
                  selection='First test target in manifest order with an ID/OOD peer decision change in repetition zero.',
                  settings=settings, change='corrected' if settings['ood']['correct'] else 'introduced_error',
                  checkpoint_sha256=hashlib.sha256(checkpoint_path.read_bytes()).hexdigest())
    (out / 'paired-example.json').write_text(json.dumps(record, allow_nan=False, indent=2) + '\n')
    print(json.dumps(record, allow_nan=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'results/full')
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    example(args.out, torch.device(args.device))
