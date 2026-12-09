"""Exhaustive one-peer perturbations of the stored complete-HGOOD base panels."""
import argparse
import csv
import gzip
import hashlib
import json
import platform
import sys
from collections import Counter
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from run import TEMPERATURE, kernels, save_csv

ARMS = ('id', 'ood')
GUARD = 1e-10
PEERS = 15


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def totals(row_sum, col_sum, diag, static, mu, sd):
    return static + (.5 * (np.log(row_sum) + np.log(col_sum)) - diag - mu) / sd


def bound(row, col, old, eligible, rs, cs, args, blind=False):
    lower, upper = [], []
    for k, base_sum in ((row, rs), (col, cs)):
        low, high = (np.exp(-1 / TEMPERATURE), np.exp(1 / TEMPERATURE)) if blind else (
            np.min(k[eligible]), np.max(k[eligible]))
        lower.append(base_sum - np.max(k[old]) + low)
        upper.append(base_sum - np.min(k[old]) + high)
    return totals(*lower, *args) - GUARD, totals(*upper, *args) + GUARD


def direct_scores(old, eligible, target, pool, vectors, static, mu, sd):
    """Rebuild full peer lists, fresh dot products and fifteen-term sums."""
    a, b = vectors
    row = np.exp((b[pool] @ a[target]) / TEMPERATURE)
    col = np.exp((a[pool] @ b[target]) / TEMPERATURE)
    diag = np.dot(a[target], b[target]) / TEMPERATURE
    grid = np.broadcast_to(old, (len(old), len(eligible), len(old))).copy()
    for slot in range(len(old)):
        grid[slot, :, slot] = eligible
    return static + ((np.log(row[grid].sum(axis=-1)) + np.log(col[grid].sum(axis=-1))) / 2 - diag - mu) / sd


def summarize(pair, seed, counter):
    row = dict(pair=pair, seed=seed, **counter)
    for arm in ARMS:
        for metric in ('sampled_cross', 'susceptible', 'finite_certified', 'blind_certified'):
            key = f'{arm}_{metric}'
            row[key + '_pct'] = 100 * row[key] / row['panels']
        row[f'{arm}_uniform_cross_pct'] = 100 * row[f'{arm}_crossing_swaps'] / row[f'{arm}_legal_swaps']
        stable = row['panels'] - row[f'{arm}_susceptible']
        row[f'{arm}_certified_fraction_of_exact_stable'] = row[f'{arm}_finite_certified'] / stable if stable else ''
        susceptible_swaps = row[f'{arm}_legal_swaps'] * row[f'{arm}_susceptible'] // row['panels']
        row[f'{arm}_uniform_cross_pct_given_susceptible'] = (
            100 * row[f'{arm}_crossing_swaps'] / susceptible_swaps if susceptible_swaps else '')
    return row


def audit(stem, dest):
    pair, seed = stem.rsplit('-', 1)
    results = ROOT / 'results'
    export_path = results / 'full/exports' / (stem + '.npz')
    replay_path = results / 'full/replay' / (stem + '-B16-summary.json')
    panels_path = results / 'followup/replacements' / (stem + '.npz')
    meta = json.loads(replay_path.read_text())
    assert sha(export_path) == meta['export_sha256']
    with np.load(export_path) as f:
        index = {v: i for i, v in enumerate(f['graph_ids'].tolist())}
        vectors = [f[k].astype(float) for k in ('g_f', 'g_s')]
        vectors = [v / np.linalg.norm(v, axis=1, keepdims=True) for v in vectors]
        mu, sd = (float(f[k].item()) for k in ('g_mean', 'g_std'))
        statics = f['static_score']
    assert sd > 0
    with np.load(panels_path) as f:
        p = dict(f)
    target_ids, pool_ids = p['target_ids'], p['pool_ids']
    targets = np.array([index[x] for x in target_ids])
    pool = np.array([index[x] for x in pool_ids])
    with (results / 'splits.csv').open(newline='') as stream:
        roles = {}
        for line in csv.DictReader(stream):
            if (line['pair'], line['seed']) == (pair, seed):
                roles.setdefault(line['role'], []).append(line['graph'])
    assert target_ids.tolist() == roles['test_ID'] + roles['test_OOD']
    assert pool_ids.tolist() == roles['test_ID_peers'] + roles['test_OOD_peers']
    n_id = len(roles['test_ID_peers'])
    assert not set(targets) & set(pool) and len(set(pool)) == len(pool)
    assert len(roles['test_ID']) == sum(~p['label'])
    cutoff = float(p['cutoff'].item())
    assert cutoff == meta['dynamic_threshold']
    assert p['counts'].tolist()[:2] == [0, 1]
    assert p['arms'].tolist() == ['id_replacement', 'ood_replacement']
    all_rows, all_cols, diagonals = kernels(*vectors, targets, pool)
    repeats = len(p['id_panels'])
    counts, witnesses = Counter(), {}
    verify = dict(stem=stem, export_sha256=sha(export_path), panels_sha256=sha(panels_path),
                  max_base_error=0., max_sampled_error=0., max_direct_error=0.,
                  min_abs_exact_margin=float('inf'), direct_swaps=0, sampled_swaps=0,
                  checks_direct_panels=0)
    with gzip.open(dest / 'panels' / (stem + '.csv.gz'), 'wt', newline='') as sink:
        writer = None
        for rep in range(repeats):
            for j, target in enumerate(targets):
                old = p['id_panels'][rep, j, :PEERS]
                assert len(set(old)) == PEERS and np.all((old >= 0) & (old < n_id))
                available = np.ones(n_id, dtype=bool)
                available[old] = False
                same = np.flatnonzero(available)
                cross = np.arange(n_id, len(pool))
                row, col = all_rows[j], all_cols[j]
                rs, cs = row[old].sum(), col[old].sum()
                args = (diagonals[j], statics[target], mu, sd)
                base = totals(rs, cs, *args)
                archived_base = p['scores'][rep, 0, 0, j]
                verify['max_base_error'] = max(verify['max_base_error'], abs(base - archived_base))
                assert abs(base - archived_base) <= GUARD and (base > cutoff) == (archived_base > cutoff)
                before = bool(base > cutoff)
                direct_panel = (rep in (0, repeats - 1) and j in (0, len(targets) - 1))
                verify['checks_direct_panels'] += int(direct_panel)
                result = dict(repeat=rep, graph=str(target_ids[j]), label=int(p['label'][j]), base=base,
                              base_flag=int(before), cutoff=cutoff)
                susceptible_arms = []
                counts['panels'] += 1
                for ai, (arm, eligible) in enumerate(zip(ARMS, (same, cross))):
                    scores = totals(rs - row[old, None] + row[eligible],
                                    cs - col[old, None] + col[eligible], *args)
                    assert np.all(np.isfinite(scores))
                    flags = scores > cutoff
                    changed = flags != before
                    n_flip = int(changed.sum())
                    susceptible = bool(n_flip)
                    susceptible_arms.append(susceptible)
                    lo, hi = float(scores.min()), float(scores.max())
                    verify['min_abs_exact_margin'] = min(verify['min_abs_exact_margin'], abs(scores - cutoff).min())
                    bounds = bound(row, col, old, eligible, rs, cs, args)
                    blind = bound(row, col, old, eligible, rs, cs, args, blind=True)
                    assert bounds[0] <= lo <= hi <= bounds[1] and blind[0] <= lo <= hi <= blind[1]
                    finite_cert, blind_cert = [l > cutoff if before else h <= cutoff for l, h in (bounds, blind)]
                    assert not ((finite_cert or blind_cert) and susceptible)
                    admitted = p['id_panels'][rep, j, PEERS] if arm == 'id' else p['ood_panels'][rep, j, 0]
                    candidate = np.flatnonzero(eligible == admitted).item()
                    sampled = float(scores[0, candidate])
                    reference = p['scores'][rep, 1, ai, j]
                    sample_cross = (sampled > cutoff) != before
                    assert abs(sampled - reference) <= GUARD and (sampled > cutoff) == (reference > cutoff)
                    assert not sample_cross or susceptible
                    verify['max_sampled_error'] = max(verify['max_sampled_error'], abs(sampled - reference))
                    verify['sampled_swaps'] += 1
                    if direct_panel:
                        direct = direct_scores(old, eligible, target, pool, vectors, statics[target], mu, sd)
                        verify['max_direct_error'] = max(verify['max_direct_error'], np.max(abs(scores - direct)))
                        assert np.all(abs(scores - direct) <= GUARD) and np.array_equal(flags, direct > cutoff)
                        verify['direct_swaps'] += direct.size
                    fields = dict(legal_swaps=scores.size, crossing_swaps=n_flip, sampled_cross=int(sample_cross),
                                  susceptible=int(susceptible), finite_certified=int(finite_cert),
                                  blind_certified=int(blind_cert), false_certificates=int(finite_cert and susceptible),
                                  false_blind_certificates=int(blind_cert and susceptible))
                    for k, v in fields.items():
                        counts[arm + '_' + k] += v
                    fields.update(exact_lo=lo, exact_hi=hi, finite_lo=bounds[0], finite_hi=bounds[1],
                                  blind_lo=blind[0], blind_hi=blind[1], sampled_score=sampled)
                    result.update({arm + '_' + k: v for k, v in fields.items()})
                    if susceptible and arm not in witnesses:
                        slot, new_position = np.argwhere(changed)[0]
                        witnesses[arm] = dict(pair=pair, seed=int(seed), arm=arm, repeat=rep, target=str(target_ids[j]),
                                              label=int(p['label'][j]), base_peers=pool_ids[old].tolist(), cutoff=cutoff,
                                              base_score=float(base), slot=int(slot), removed=str(pool_ids[old[slot]]),
                                              added=str(pool_ids[eligible[new_position]]),
                                              changed_score=float(scores[slot, new_position]))
                id_sus, ood_sus = susceptible_arms
                for k, v in (('both_susceptible', id_sus and ood_sus), ('only_id', id_sus and not ood_sus),
                             ('only_ood', ood_sus and not id_sus), ('neither', not id_sus and not ood_sus)):
                    counts[k] += int(v)
                both_certified = bool(result['id_finite_certified'] and result['ood_finite_certified'])
                assert not both_certified or (not id_sus and not ood_sus)
                counts['certified_in_both_arms'] += int(both_certified)
                result['certified_in_both_arms'] = int(both_certified)
                if writer is None:
                    writer = csv.DictWriter(sink, fieldnames=result)
                    writer.writeheader()
                writer.writerow(result)
    return counts, list(witnesses.values()), verify


def run(dest):
    (dest / 'panels').mkdir(parents=True, exist_ok=True)
    rows, witnesses, checks = [], [], []
    for pair in ('AIDS-DHFR', 'BZR-COX2'):
        pooled = Counter()
        for seed in (17, 41, 73):
            count, examples, verify = audit(f'{pair}-{seed}', dest)
            pooled.update(count)
            rows.append(summarize(pair, seed, count))
            witnesses.extend(examples)
            checks.append(verify)
        rows.append(summarize(pair, 'pooled', pooled))
    save_csv(dest / 'summary.csv', rows)
    save_csv(dest / 'verification.csv', checks)
    (dest / 'witnesses.json').write_text(json.dumps(witnesses, indent=2) + '\n')
    info = dict(code_sha256=sha(Path(__file__)), protocol_sha256=sha(OUT / 'PROTOCOL.md'),
                run_py_sha256=sha(ROOT / 'src/run.py'), split_sha256=sha(ROOT / 'results/splits.csv'),
                numpy=np.__version__, python=platform.python_version(), guard_score_units=GUARD)
    (dest / 'run.json').write_text(json.dumps(info, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT)
    run(parser.parse_args().output)
