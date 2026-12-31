"""Export a frozen HGOOD checkpoint, replay the paired audit, and check direct inference."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Batch

from full_train import load_checkpoint
from replay_full import replay
from run import BATCHES, PAIRS, REPEATS, ROOT, draw, graph_score, kernels


SOURCES = ('id', 'id2', 'mixed', 'ood', 'ood2')
RAW_TERMS = ('b', 'n', 'cross')


def components(model, checkpoint, graphs, device, include_graph):
    batch = Batch.from_data_list(graphs).to(device)
    b, hyper_b, gf, gs, nf, ns, *_ = model(
        batch.x, batch.x_s, batch.edge_index, batch.batch, batch.num_graphs)
    graph_cluster = checkpoint['graph_cluster']
    hyper_cluster = checkpoint['hyper_cluster']
    scores = dict(
        b=model.scoring_b(b, graph_cluster),
        n=model.calc_loss_n(nf, ns, batch.batch),
        cross=(model.scoring_cross_modal(b, hyper_cluster['centroids']) +
               model.scoring_cross_modal(hyper_b, graph_cluster['centroids'])),
    )
    if include_graph:
        scores['g'] = model.calc_loss_g(gf, gs)
        # Keep upstream precision and addition order in the independent test.
        stats = checkpoint['stats']
        standardized = {k: (v - stats[k]['mean']) / stats[k]['std'] for k, v in scores.items()}
        scores['full'] = standardized['b'] + standardized['g'] + standardized['n'] + standardized['cross']
    return {k: v.detach().cpu().numpy() for k, v in dict(scores, g_f=gf, g_s=gs).items()}


def export(model, checkpoint, graphs, device, dest, checkpoint_sha):
    graph_ids = list(graphs)
    collected = {key: [] for key in (*RAW_TERMS, 'g_f', 'g_s')}
    # Bound memory of the upstream all-node contrastive matrix.
    for offset in range(0, len(graph_ids), 8):
        group = [graphs[g] for g in graph_ids[offset:offset + 8]]
        outputs = components(model, checkpoint, group, device, include_graph=False)
        for key, value in outputs.items():
            if not np.isfinite(value).all():
                raise ValueError(f'Nonfinite {key} for {graph_ids[offset:offset + 8]}')
            collected[key].append(value)
    values = {key: np.concatenate(rows) for key, rows in collected.items()}
    stats = checkpoint['stats']
    for key in (*RAW_TERMS, 'g'):
        if stats[key]['std'] <= 0 or not np.isfinite(list(stats[key].values())).all():
            raise ValueError(f'Invalid training statistics for {key}')
    static = sum((values[k].astype(float) - stats[k]['mean']) / stats[k]['std'] for k in RAW_TERMS)
    np.savez_compressed(dest, graph_ids=graph_ids, train_ids=checkpoint['train_ids'],
                        static_score=static, g_mean=stats['g']['mean'], g_std=stats['g']['std'],
                        checkpoint_sha256=checkpoint_sha, **values)


def companion_draws(pair, seed, batch_size, roles, repetitions):
    """Reproduce the reference bank and the exact per-target test draws."""
    p = batch_size - 1
    pair_index = ['-'.join(pair) for pair in PAIRS].index(pair)
    rng = np.random.default_rng([seed, pair_index, batch_size])
    reference = rng.choice(roles['train'], p, replace=False)
    if list(reference) != roles[f'frozen_B{batch_size}']:
        raise ValueError('Reference bank does not match the split')
    draw(rng, len(roles['calibration']), len(roles['cal_peers']), p)
    n = len(roles['test_ID']) + len(roles['test_OOD'])
    id_pool = np.asarray(roles['test_ID_peers'])
    ood_pool = np.asarray(roles['test_OOD_peers'])
    for rep in range(repetitions):
        yield rep, 'frozen', np.broadcast_to(reference, (n, p))
        for name, n_ood in zip(SOURCES, (0, 0, p // 2, p, p)):
            left = id_pool[draw(rng, n, len(id_pool), p - n_ood)]
            right = ood_pool[draw(rng, n, len(ood_pool), n_ood)]
            yield rep, name, np.column_stack((left, right))


def validate(model, checkpoint, graphs, roles, device, export_path, replay_dir, batches):
    pair, seed = (checkpoint['config'][k] for k in ('pair', 'seed'))
    with np.load(export_path, allow_pickle=False) as data:
        exported = dict(data)
    lookup = {g: i for i, g in enumerate(exported['graph_ids'])}
    vectors = [exported[k].astype(float) for k in ('g_f', 'g_s')]
    vectors = [x / np.linalg.norm(x, axis=1, keepdims=True) for x in vectors]
    targets = roles['test_ID'] + roles['test_OOD']
    records = []
    for batch in batches:
        scores_file = replay_dir / f'{pair}-{seed}-B{batch}-scores.csv.gz'
        with gzip.open(scores_file, 'rt', newline='') as f:
            reader = csv.DictReader(f)
            rows = [next(reader) for _ in targets]
        if [r['graph'] for r in rows] != targets or any(r['repeat'] != '0' for r in rows):
            raise ValueError('Replay graph order does not match the split')
        for _, source, peer_matrix in companion_draws(pair, seed, batch, roles, 1):
            cutoff = float(rows[0]['frozen_threshold' if source == 'frozen' else 'threshold'])
            totals = np.asarray([float(r[f'{source}_full']) for r in rows])
            # Check the same ID/OOD targets across every intervention and the
            # most decision-sensitive target in each actual first-repetition condition.
            probes = sorted({0, len(roles['test_ID']), int(np.argmin(np.abs(totals - cutoff)))})
            for i in probes:
                gid, peers = targets[i], peer_matrix[i].tolist()
                idx = lookup[gid]
                raw = components(model, checkpoint, [graphs[g] for g in [gid, *peers]],
                                 device, include_graph=True)
                expected = {k: float(exported[k][idx]) for k in RAW_TERMS}
                if source == 'frozen':
                    target_kernels = kernels(*vectors, [idx], [lookup[g] for g in peers])
                    expected['g'] = float(graph_score(*target_kernels, np.arange(batch - 1)[None, :])[0])
                else:
                    expected['g'] = float(rows[i][f'{source}_graph'])
                expected['full'] = float(totals[i])
                direct = {k: float(raw[k][0]) for k in expected}
                direct_decision = direct['full'] > cutoff
                replay_decision = expected['full'] > cutoff
                max_errors = {k: abs(direct[k] - value) for k, value in expected.items()}
                close = all(np.isclose(direct[k], v, rtol=2e-5, atol=2e-4) for k, v in expected.items())
                records.append(dict(batch=batch, source=source, target=gid, peers=peers, cutoff=cutoff,
                                    direct=direct, replay=expected, absolute_errors=max_errors,
                                    scores_close=bool(close), direct_decision=direct_decision,
                                    replay_decision=replay_decision))
    return dict(checks=len(records), rtol=2e-5, atol=2e-4,
                score_mismatches=sum(not r['scores_close'] for r in records),
                decision_mismatches=sum(r['direct_decision'] != r['replay_decision'] for r in records),
                max_abs_errors={k: max(r['absolute_errors'][k] for r in records)
                                for k in (*RAW_TERMS, 'g', 'full')}, records=records)


def check_margins(model, checkpoint, graphs, roles, device, replay_dir, batches, radius):
    """Directly revisit decisions nearer the threshold than the observed probe error."""
    pair, seed = (checkpoint['config'][k] for k in ('pair', 'seed'))
    targets = roles['test_ID'] + roles['test_OOD']
    records = []
    for batch in batches:
        replay_file = replay_dir / f'{pair}-{seed}-B{batch}-scores.csv.gz'
        with gzip.open(replay_file, 'rt', newline='') as stream:
            rows = csv.DictReader(stream)
            for rep, source, peer_matrix in companion_draws(pair, seed, batch, roles, REPEATS):
                if source == 'frozen':
                    block = [next(rows) for _ in targets]
                    if rep:  # Fixed-bank scores repeat verbatim.
                        continue
                for i, row in enumerate(block):
                    score = float(row[f'{source}_full'])
                    cutoff = float(row['frozen_threshold' if source == 'frozen' else 'threshold'])
                    if abs(score - cutoff) > radius:
                        continue
                    gid, peers = targets[i], peer_matrix[i].tolist()
                    if row['graph'] != gid or int(row['repeat']) != rep:
                        raise ValueError('Replay row does not match the rebuilt companion draw')
                    actual = components(model, checkpoint, [graphs[g] for g in [gid, *peers]],
                                        device, include_graph=True)
                    direct = float(actual['full'][0])
                    records.append(dict(batch=batch, repeat=rep, source=source, target=gid,
                                        peers=peers, direct=direct, replay=score, cutoff=cutoff,
                                        direct_decision=direct > cutoff, replay_decision=score > cutoff))
    return dict(radius=radius, checks=len(records), records=records,
                decision_mismatches=sum(r['direct_decision'] != r['replay_decision'] for r in records))


@torch.inference_mode()
def run(checkpoint_path, out, device, batches, margins_only=False, splits_path=ROOT / 'results/splits.csv'):
    from full_data import load_split
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, checkpoint = load_checkpoint(checkpoint_path, device, optimized=False)
    model.eval()
    config = checkpoint['config']
    pair, seed = config['pair'], config['seed']
    roles, graphs = load_split(pair, seed, rw_dim=config.get('rw_dim', 16),
                               dg_dim=config.get('dg_dim', 16), splits_path=splits_path)
    if list(checkpoint['train_ids']) != roles['train']:
        raise ValueError('Ordered checkpoint training IDs differ from the held-out split')
    for name in ('exports', 'score-parity', 'replay'):
        (out / name).mkdir(parents=True, exist_ok=True)
    prefix = f'{pair}-{seed}'
    export_path = out / 'exports' / f'{prefix}.npz'
    report_path = out / 'score-parity' / f'{prefix}.json'
    checkpoint_sha = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    if margins_only:
        report = json.loads(report_path.read_text())
        if report['checkpoint_sha256'] != checkpoint_sha or report['export_sha256'] != hashlib.sha256(export_path.read_bytes()).hexdigest():
            raise ValueError('Previous score parity report belongs to a different checkpoint or export')
    else:
        export(model, checkpoint, graphs, device, export_path, checkpoint_sha)
        for batch in batches:
            replay(export_path, splits_path, pair, seed, batch, out / 'replay')
        report = validate(model, checkpoint, graphs, roles, device, export_path, out / 'replay', batches)
        report.update(pair=pair, seed=seed, checkpoint_sha256=checkpoint_sha,
                      export_sha256=hashlib.sha256(export_path.read_bytes()).hexdigest())
    margins = check_margins(model, checkpoint, graphs, roles, device, out / 'replay', batches,
                            report['max_abs_errors']['full'])
    report['margin_audit'] = margins
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k not in ('records', 'margin_audit')},
                     allow_nan=False), flush=True)
    print(json.dumps({k: v for k, v in margins.items() if k != 'records'}), flush=True)
    if report['score_mismatches'] or report['decision_mismatches'] or margins['decision_mismatches']:
        raise ValueError('Direct HGOOD and cached replay disagree; inspect the parity report')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--out', type=Path, default=ROOT / 'results/full')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--batches', type=int, nargs='+', choices=BATCHES, default=BATCHES)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--margins-only', action='store_true',
                        help='Revisit near-threshold rows of an existing verified export and replay')
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    run(args.checkpoint, args.out, torch.device(args.device), args.batches, args.margins_only)
