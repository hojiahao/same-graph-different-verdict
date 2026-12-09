"""Verify the saved matched draws and redo one ID arm on the identical strict-design support."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from full_size_match import graph_counts, summary_row
from full_summary import FIELDS
from run import REPEATS, ROOT, TEMPERATURE, save_csv


def score(targets, peer_rows, data):
    """Direct float64 dot products of saved target and peer rows in bounded chunks."""
    result = np.empty(len(targets))
    gf, gs = data['g_f'], data['g_s']
    for begin in range(0, len(targets), 64):
        part = slice(begin, begin + 64)
        t, p = targets[part], peer_rows[part]
        row = np.einsum('td,tpd->tp', gf[t], gs[p]) / TEMPERATURE
        column = np.einsum('td,tpd->tp', gs[t], gf[p]) / TEMPERATURE
        diag = np.einsum('td,td->t', gf[t], gs[t]) / TEMPERATURE
        result[part] = (np.log(np.exp(row).sum(1)) + np.log(np.exp(column).sum(1))) / 2 - diag
    return result


def resample_id(template, seed, batch, candidates, size):
    rng = np.random.default_rng([164098, seed, batch])
    peers = np.full(template.shape, -1, dtype=int)
    for s in np.unique(template):
        pool = candidates[size[candidates] == s]
        multiplicity = np.sum(template == s, axis=1)
        for n in np.unique(multiplicity[multiplicity > 0]):
            rows = np.flatnonzero(multiplicity == n)
            position = np.argmax(template[rows] == s, axis=1)[:, None] + np.arange(n)
            indices = rng.random((len(rows), len(pool))).argsort(axis=1)[:, :n]
            peers[rows[:, None], position] = pool[indices]
    np.testing.assert_array_equal(size[peers], template)
    if np.any(peers < 0) or np.any(np.diff(np.sort(peers, axis=1), axis=1) == 0):
        raise ValueError('Incomplete or repeated additional ID peers')
    return peers


def redraw_difference(pair, batch, seed, graph_counts):
    """Resample the actual joint per-target counts in the two redraw conditions."""
    totals = np.sum(list(graph_counts.values()), axis=0)
    boot = np.zeros((5000, 3), dtype=int)
    rng = np.random.default_rng(824109)
    for label in (0, 1):
        group = np.array([v for (y, gid), v in sorted(graph_counts.items()) if y == label])
        for start in range(0, len(boot), 100):
            indices = rng.integers(0, len(group), size=(100, len(group)))
            boot[start:start+100] += group[indices].sum(axis=1)
    lower, upper = np.quantile(100 * (boot[:, 1] - boot[:, 2]) / boot[:, 0], [.025, .975])
    trials, strict, independent = map(int, totals)
    return dict(pair=pair, batch=batch, seed=seed, trials=trials, disjoint_id_redraw_flips=strict,
                independent_id_redraw_flips=independent, disjoint_minus_independent_pp=100*(strict-independent)/trials,
                lower=lower, upper=upper)


def check(root, out):
    by_seed = defaultdict(lambda: defaultdict(list))
    with (root / 'results/splits.csv').open(newline='') as f:
        for row in csv.DictReader(f):
            by_seed[row['pair'], int(row['seed'])][row['role']].append(row['graph'])
    checks, additional, overlap_rows = [], {}, []
    for path in sorted([*out.glob('*-matched.npz'), *out.glob('*-disjoint_id.npz')]):
        prefix, b_token, condition = path.stem.rsplit('-', 2)
        pair, seed = prefix.rsplit('-', 1)
        batch, seed = int(b_token[1:]), int(seed)
        with np.load(root / 'results/full/exports' / (prefix + '.npz')) as f:
            model = dict(f)
        with np.load(path) as f:
            raw = dict(f)
        np.testing.assert_array_equal(model['graph_ids'], raw['graph_ids'])
        for k in ('g_f','g_s'):
            x = model[k].astype(float)
            model[k] = x / np.linalg.norm(x, axis=1, keepdims=True)
        ct = float(raw['threshold'])
        targets = raw['target_indices']
        repeated = np.tile(targets, REPEATS)
        gids = raw['graph_ids']
        node_counts = raw['node_counts']
        lookup = {gi: i for i, gi in enumerate(gids)}
        roles = by_seed[pair, seed]
        np.testing.assert_array_equal(gids[targets], roles['test_ID'] + roles['test_OOD'])
        verify_radius = json.loads((root / 'results/full/score-parity' / (prefix + '.json')).read_text())['max_abs_errors']['full']
        complete_error, graph_error, close_count, total = 0., 0., 0, 0
        for ai, arm in enumerate(raw['arms']):
            rows = raw['peer_indices'][ai].reshape(-1, batch - 1)
            role = 'test_ID_peers' if arm.startswith('id') else 'test_OOD_peers'
            if (np.any(~np.isin(gids[np.unique(rows)], roles[role])) or
                    np.any(np.diff(np.sort(rows, axis=1), axis=1) == 0)):
                raise ValueError(f'Invalid peer identities: {path}, {arm}')
            np.testing.assert_array_equal(node_counts[rows], raw['node_count_template'].reshape(rows.shape))
            graph = score(repeated, rows, model)
            full = model['static_score'][repeated] + (graph - model['g_mean']) / model['g_std']
            expected = raw['complete_scores'][ai].ravel()
            np.testing.assert_allclose(full, expected, atol=1e-9, rtol=1e-12)
            np.testing.assert_array_equal(full > ct, expected > ct)
            graph_error = max(graph_error, np.max(abs(graph - raw['graph_scores'][ai].ravel())))
            complete_error = max(complete_error, np.max(abs(full - expected)))
            close_count += int(np.sum(abs(full - ct) <= verify_radius))
            total += len(full)
        checks.append(dict(file=path.name, decisions=total, max_abs_graph_error=graph_error,
                           max_abs_full_error=complete_error, decision_mismatches=0,
                           prior_direct_forward_observed_error=verify_radius, scores_within_that_radius=close_count))
        if condition != 'disjoint_id':
            continue
        np.testing.assert_array_equal(raw['id_overlap'], 0)
        id_pool = np.array([lookup[gid] for gid in roles['test_ID_peers']])
        id2 = resample_id(raw['node_count_template'].reshape(-1, batch - 1), seed, batch, id_pool, node_counts)
        graph = score(repeated, id2, model)
        full = model['static_score'][repeated] + (graph - model['g_mean']) / model['g_std']
        original = raw['complete_scores']
        independent = original.copy()
        independent[1] = full.reshape(original.shape[1:])
        strict_counts, independent_counts = [
            graph_counts(scores, ct, gids[targets], raw['ood_target']) for scores in (original, independent)]
        comparison = {k:np.array([v[0], v[2], independent_counts[k][2]]) for k, v in strict_counts.items()}
        additional[pair, batch, seed] = independent_counts, comparison
        before = raw['peer_indices'][0].reshape(id2.shape)
        overlap = (before[:, :, None] == id2[:, None, :]).sum(axis=(1, 2))
        overlap_rows.append(dict(pair=pair, seed=seed, batch=batch, trials=len(before),
                                 shared_slots=int(overlap.sum()), slots=id2.size,
                                 shared_fraction=overlap.sum()/id2.size))
        np.savez_compressed(out / (prefix + '-' + b_token + '-additional-id2.npz'),
                            parent_raw_file=path.name, id2_indices=id2.reshape(raw['peer_indices'][1].shape),
                            id2_graph=graph.reshape(original.shape[1:]), id2_full=independent[1],
                            id_overlap=overlap.reshape(original.shape[1:]), rng_entropy=[164098,seed,batch])
    all_summaries, changes = [], []
    groups = defaultdict(dict)
    for (pair,batch,seed), result in additional.items():
        groups[pair,batch][seed] = result
    for (pair,batch), seeds in groups.items():
        for seed in [*sorted(seeds), 'pooled']:
            chosen = sorted(seeds) if seed == 'pooled' else [seed]
            count = defaultdict(lambda: np.zeros(len(FIELDS) + 1, dtype=int))
            difference = defaultdict(lambda: np.zeros(3, dtype=int))
            for s in chosen:
                for by_target, aggregate in zip(seeds[s], (count, difference)):
                    for k, v in by_target.items():
                        aggregate[k] += v
            all_summaries.append(summary_row(pair,batch,seed,'independent_id_on_disjoint_support',count,chosen))
            changes.append(redraw_difference(pair, batch, seed, difference))
    save_csv(out / 'verification.csv', checks)
    save_csv(out / 'additional-redraw-summary.csv', all_summaries)
    save_csv(out / 'additional-redraw-difference.csv', changes)
    save_csv(out / 'additional-redraw-overlap.csv', overlap_rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--out', type=Path, default=ROOT/'results/followup/size-match')
    args = parser.parse_args()
    check(args.root, args.out)
