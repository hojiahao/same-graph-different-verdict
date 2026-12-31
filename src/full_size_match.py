"""Replay frozen complete HGOOD scores under exact node-count-matched peer interventions."""
import argparse
import csv
import gzip
import hashlib
import json
import platform
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from full_summary import FIELDS, read_scores, summarize
from run import PAIRS, REPEATS, ROOT, SEEDS, draw, graph_score, kernels, save_csv, threshold

ARMS = ('id', 'id2', 'ood', 'ood2')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def graph_sizes(data, archive_manifest, names=('AIDS', 'DHFR', 'BZR', 'COX2')):
    sizes = {}
    for name in names:
        path = data / (name + '.zip')
        if digest(path) != archive_manifest['archives_sha256'][name]:
            raise ValueError(f'TU archive hash mismatch for {name}')
        with zipfile.ZipFile(path) as z:
            entry, = [f for f in z.namelist() if f.endswith('_graph_indicator.txt')]
            node_graph = np.fromstring(z.read(entry), dtype=int, sep=' ')
        counts = np.bincount(node_graph, minlength=archive_manifest['dataset_graph_counts'][name] + 1)
        if counts[0] or np.any(counts[1:] == 0) or len(counts) != 1 + archive_manifest['dataset_graph_counts'][name]:
            raise ValueError(f'Invalid original graph IDs in archive {name}')
        sizes.update({f'{name}:{i}': count for i, count in enumerate(counts[1:], 1)})
    return sizes


def make_peer_sets(rng, pool_sizes, n_id, slots, targets, batch, disjoint):
    """Draw independent rows and conditional arm permutations. Return local pool indices."""
    nrows, p = REPEATS * targets, batch - 1
    templates = np.sort(slots[draw(rng, nrows, len(slots), p)], axis=1)
    peers = np.full((4, nrows, p), -1, dtype=int)
    forced = np.zeros(nrows, dtype=int)
    singleton = np.zeros(nrows, dtype=int)
    for size in np.unique(slots):
        ids = np.flatnonzero(pool_sizes[:n_id] == size)
        oods = n_id + np.flatnonzero(pool_sizes[n_id:] == size)
        multiplicity = np.sum(templates == size, axis=1)
        forced += np.maximum(0, 2 * multiplicity - len(ids))
        singleton += multiplicity * (len(ids) == 1)
        for count in np.unique(multiplicity[multiplicity > 0]):
            rows = np.flatnonzero(multiplicity == count)
            start = np.argmax(templates[rows] == size, axis=1)
            cols = start[:, None] + np.arange(count)
            def permuted(candidates):
                return candidates[rng.random((len(rows), len(candidates))).argsort(axis=1)]
            left = permuted(ids)
            peers[0, rows[:, None], cols] = left[:, :count]
            peers[1, rows[:, None], cols] = left[:, count:2 * count] if disjoint else permuted(ids)[:, :count]
            for arm in (2, 3):
                peers[arm, rows[:, None], cols] = permuted(oods)[:, :count]
    if np.any(peers < 0) or np.any(np.diff(np.sort(peers, axis=2), axis=2) == 0):
        raise ValueError('Incomplete peer draw or graph duplicated within a batch')
    if not np.all(pool_sizes[peers] == templates[None, :, :]):
        raise ValueError('Actual size histograms differ')
    overlap = (peers[0, :, :, None] == peers[1, :, None, :]).sum(axis=(1, 2))
    if np.any(overlap < forced) or (disjoint and np.any(overlap)):
        raise ValueError('Invalid observed ID overlap')
    return (peers.reshape(4, REPEATS, targets, p), templates.reshape(REPEATS, targets, p),
            np.array([overlap, forced, singleton]).reshape(3, REPEATS, targets))


def graph_counts(scores, cutoff, targets, labels):
    id_first, id_second, ood_first, ood_second = scores > cutoff
    cross = id_first != ood_first
    # Preserve full_summary.FIELDS ordering before appending the second OOD-arm comparison.
    fields = [np.ones_like(cross), cross, id_first != id_second, cross & (ood_first == labels),
              cross & (id_first == labels), np.broadcast_to(labels == 0, cross.shape),
              (labels == 0) & id_first, (labels == 0) & ood_first,
              np.broadcast_to(labels == 1, cross.shape), (labels == 1) & id_first,
              (labels == 1) & ood_first, ood_first != ood_second]
    totals = np.stack(fields, axis=-1).sum(axis=0)
    return {(int(label), str(gid)): counts for label, gid, counts in zip(labels, targets, totals)}


def summary_row(pair, batch, seed, condition, graph_data, constituent):
    core = {k: v[:len(FIELDS)] for k, v in graph_data.items()}
    out = summarize(pair, batch, seed, core)
    out.update(condition=condition, contributing_seeds=','.join(map(str, constituent)))
    out['source_flips'] = out.pop('flips')
    out['id_redraw_flips'] = out.pop('redraw_flips')
    out['ood_redraw_flips'] = int(sum(v[-1] for v in graph_data.values()))
    out['ood_redraw_pct'] = 100 * out['ood_redraw_flips'] / out['trials']
    return out


def archived_data(replay_dir, prefix, labels, targets, cutoff):
    path = replay_dir / (prefix + '-scores.csv.gz')
    with gzip.open(path, 'rt', newline='') as f:
        block = list(csv.DictReader(f))
    if (len(block) != len(targets) * REPEATS or
            any(int(r['repeat']) != i // len(targets) or r['graph'] != targets[i % len(targets)] or
                int(r['ood_target']) != labels[i % len(targets)] or float(r['threshold']) != cutoff
                for i, r in enumerate(block))):
        raise ValueError(f'Archived cutoff or target ordering differs for {prefix}')
    scores = np.array([[float(r[arm + '_full']) for r in block] for arm in ARMS]).reshape(4, REPEATS, -1)
    counts = graph_counts(scores, cutoff, targets, labels)
    archived = read_scores(path)
    if not all(np.array_equal(v[:len(FIELDS)], archived[k]) for k, v in counts.items()):
        raise ValueError(f'Archived raw counts mismatch in {prefix}')
    return counts


def analyze(export_path, pair_idx, pair, seed, roles, sizes, full, out, diagnostics, distributions, inputs):
    with np.load(export_path, allow_pickle=False) as archive:
        export = dict(archive)
    graph_ids = export['graph_ids'].astype(str)
    lookup = {gid: i for i, gid in enumerate(graph_ids)}
    role = {k: np.array([lookup[g] for g in graphs]) for k, graphs in roles.items()}
    if list(export['train_ids']) != list(graph_ids[role['train']]) or len(lookup) != len(graph_ids):
        raise ValueError('Unexpected export graph IDs')
    distinct_roles = ['train', 'calibration', 'cal_peers', 'test_ID', 'test_OOD', 'test_ID_peers', 'test_OOD_peers']
    assigned = np.concatenate([role[k] for k in distinct_roles])
    if len(assigned) != len(np.unique(assigned)):
        raise ValueError('Overlap between held-out roles')
    size = np.array([sizes[g] for g in graph_ids])
    test = np.r_[role['test_ID'], role['test_OOD']]
    labels = np.r_[np.zeros(len(role['test_ID']), int), np.ones(len(role['test_OOD']), int)]
    pool = np.r_[role['test_ID_peers'], role['test_OOD_peers']]
    n_id = len(role['test_ID_peers'])
    pool_sizes = size[pool]
    zs = [export[k].astype(float) for k in ('g_f', 'g_s')]
    zs = [x / np.linalg.norm(x, axis=1, keepdims=True) for x in zs]
    tk = kernels(*zs, test, pool)
    cal = role['calibration']
    ck = kernels(*zs, cal, role['cal_peers'])
    sha = digest(export_path)
    static, mu, sd = (np.asarray(export[k], dtype=float) for k in ('static_score', 'g_mean', 'g_std'))
    if sd <= 0 or not all(np.isfinite(x).all() for x in (*zs, static, mu, sd)):
        raise ValueError('Invalid score parameters')
    by_size = [(int(s), int(np.sum(pool_sizes[:n_id] == s)), int(np.sum(pool_sizes[n_id:] == s)))
               for s in np.unique(pool_sizes)]
    for s, a, b in by_size:
        distributions.append(dict(pair=pair, seed=seed, size=s, id_count=a, ood_count=b,
                                  slots=min(a, b), disjoint_id_slots=min(a // 2, b)))
    counts = {}
    for batch in (8, 16):
        prefix = f'{pair}-{seed}-B{batch}'
        replay_dir = full / 'replay'
        replay_path = replay_dir / (prefix + '-summary.json')
        meta = json.loads(replay_path.read_text())
        if meta['export_sha256'] != sha:
            raise ValueError(f'{prefix} export hash differs from the archived replay')
        rng = np.random.default_rng([seed, pair_idx, batch])
        ref = rng.choice(role['train'], batch - 1, replace=False)
        np.testing.assert_array_equal(ref, role[f'frozen_B{batch}'])
        cal_graph = graph_score(*ck, draw(rng, len(cal), len(role['cal_peers']), batch - 1))
        cutoff = float(meta['dynamic_threshold'])
        np.testing.assert_allclose(cutoff, threshold(static[cal] + (cal_graph - mu) / sd), rtol=1e-13)
        archive_counts = archived_data(replay_dir, prefix, labels, graph_ids[test], cutoff)
        counts[batch, 'full_pool'] = archive_counts
        np.testing.assert_allclose(np.sum(list(archive_counts.values()), axis=0)[1:3] /
                                   (REPEATS * len(test)), [meta['flip'], meta['id_same']])
        inputs.append(dict(pair=pair, seed=seed, batch=batch, threshold=cutoff,
                           export_sha256=sha, checkpoint_sha256=str(export['checkpoint_sha256']),
                           replay_summary_sha256=digest(replay_path),
                           replay_scores_sha256=digest(replay_dir / (prefix + '-scores.csv.gz'))))
        for disjoint, condition in ((False, 'matched'), (True, 'disjoint_id')):
            capacity = np.array([min(a // 2 if disjoint else a, b) for s, a, b in by_size])
            slots = np.repeat([s for s, a, b in by_size], capacity)
            d = dict(pair=pair, seed=seed, batch=batch, condition=condition, id_pool=n_id, ood_pool=len(pool)-n_id,
                     eligible_id=sum(a for (s, a, b), c in zip(by_size, capacity) if c),
                     eligible_ood=sum(b for (s, a, b), c in zip(by_size, capacity) if c),
                     sizes=int(np.count_nonzero(capacity)), slots=len(slots), id_slot_fraction=len(slots) / n_id,
                     ood_slot_fraction=len(slots) / (len(pool)-n_id), feasible=int(len(slots) >= batch - 1),
                     id_shared_slots='', id_forced_slots='', id_singleton_slots='', id_shared_fraction='',
                     id_forced_fraction='', id_singleton_fraction='', rows_with_forced_id='', trials='')
            diagnostics.append(d)
            if not d['feasible']:
                continue
            entropy = [164097, seed, pair_idx, batch, int(disjoint)]
            peers, templates, overlap = make_peer_sets(np.random.default_rng(entropy), pool_sizes, n_id, slots,
                                                        len(test), batch, disjoint)
            raw_graph = np.array([[graph_score(*tk, rows) for rows in arm] for arm in peers])
            scores = static[test] + (raw_graph - mu) / sd
            raw_file = out / (prefix + '-' + condition + '.npz')
            np.savez_compressed(raw_file, arms=ARMS, graph_ids=graph_ids, node_counts=size,
                                target_indices=test, ood_target=labels, peer_indices=pool[peers],
                                node_count_template=templates, graph_scores=raw_graph, complete_scores=scores,
                                threshold=cutoff, id_overlap=overlap[0], minimum_id_overlap=overlap[1],
                                id_singleton_slots=overlap[2], rng_entropy=entropy)
            total_slots = templates.size
            observed, forced, single = map(int, overlap.sum(axis=(1, 2)))
            d.update(id_shared_slots=observed, id_forced_slots=forced, id_singleton_slots=single,
                     id_shared_fraction=observed/total_slots, id_forced_fraction=forced/total_slots,
                     id_singleton_fraction=single/total_slots, rows_with_forced_id=int((overlap[1] > 0).sum()),
                     trials=REPEATS * len(test))
            counts[batch, condition] = graph_counts(scores, cutoff, graph_ids[test], labels)
            if not disjoint:
                independent = np.array([np.roll(arm, -offset, axis=0) for offset, arm in enumerate(scores)])
                np.testing.assert_array_equal(np.sort(independent, axis=1), np.sort(scores, axis=1))
                counts[batch, 'independent_templates'] = graph_counts(independent, cutoff, graph_ids[test], labels)
    return counts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--out', type=Path, default=ROOT / 'results/followup/size-match')
    args = p.parse_args()
    root, out = args.root, args.out
    out.mkdir(parents=True, exist_ok=True)
    full = root / 'results/full'
    manifest = json.loads((root / 'results/manifest.json').read_text())
    sizes = graph_sizes(root / 'data', manifest)
    all_roles = defaultdict(lambda: defaultdict(list))
    split_file = root / 'results/splits.csv'
    with split_file.open(newline='') as f:
        for r in csv.DictReader(f):
            all_roles[r['pair'], int(r['seed'])][r['role']].append(r['graph'])
    results, support, distributions, inputs = [], [], [], []
    pooled = defaultdict(dict)
    for idx, (left, right) in enumerate(PAIRS[:2]):
        pair = f'{left}-{right}'
        for seed in SEEDS:
            data = analyze(full / 'exports' / f'{pair}-{seed}.npz', idx, pair, seed, all_roles[pair, seed],
                           sizes, full, out, support, distributions, inputs)
            for (batch, condition), counts in data.items():
                pooled[pair, batch, condition][seed] = counts
                results.append(summary_row(pair, batch, seed, condition, counts, [seed]))
    for (pair, batch, condition), group in pooled.items():
        counts = defaultdict(lambda: np.zeros(len(FIELDS) + 1, dtype=int))
        for by_target in group.values():
            for key, val in by_target.items():
                counts[key] += val
        results.append(summary_row(pair, batch, 'pooled', condition, counts, sorted(group)))
    save_csv(out / 'summary.csv', results)
    save_csv(out / 'support.csv', support)
    save_csv(out / 'size-strata.csv', distributions)
    metadata = dict(python=platform.python_version(), numpy=np.__version__, arm_order=ARMS, repeats=REPEATS,
                    npz_peer_index='zero-based index into graph_ids', npz_score_axes=['arm','repeat','target'],
                    independent_template_repeat_offsets=[0,1,2,3], bootstrap_seed=824109, bootstrap_repeats=5000,
                    split_sha256=digest(split_file), archive_sha256={k: manifest['archives_sha256'][k]
                    for k in ('AIDS','DHFR','BZR','COX2')}, program_sha256=digest(Path(__file__)), inputs=inputs)
    (out / 'manifest.json').write_text(json.dumps(metadata, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
