"""Compute paired transductive local density scores on the original TU redraws."""
import argparse
import csv
import gzip
import hashlib
import json
import platform
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import scipy
from scipy.spatial.distance import pdist, squareform

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
from full_summary import main as summarize_original
from run import PAIRS, REPEATS, SEEDS, auc, draw, graph_score, graph_views, kernels, save_csv, threshold

BATCH = 16
K = 5
CONDITIONS = ("id", "id2", "mixed", "ood", "ood2")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lof_target(distances, target, companions):
    members = np.column_stack((target, companions))
    local = distances[members[:, :, None], members[:, None, :]]
    diag = np.arange(members.shape[1])
    local[:, diag, diag] = np.inf
    kth = np.partition(local, K - 1, axis=2)[:, :, K - 1]
    neighbors = local <= kth[:, :, None]
    counts = neighbors.sum(axis=2)
    reach = np.maximum(local, kth[:, None, :])
    mean_reach = np.where(neighbors, reach, 0.0).sum(axis=2) / counts
    density = 1.0 / (mean_reach + 1e-10)
    result = (neighbors[:, 0] * density).sum(axis=1) / counts[:, 0] / density[:, 0]
    if not np.isfinite(result).all():
        raise ArithmeticError("Nonfinite density score")
    return result


def hgood_reference(pair, seed, archive, names, target, pool):
    export = archive / "exports" / f"{pair}-{seed}.npz"
    with np.load(export) as data:
        lookup = {name: i for i, name in enumerate(data["graph_ids"].astype(str))}
        target_idx = np.array([lookup[names[i]] for i in target])
        pool_idx = np.array([lookup[names[i]] for i in pool])
        views = []
        for key in ("g_f", "g_s"):
            x = data[key].astype(float)
            views.append(x / np.linalg.norm(x, axis=1, keepdims=True))
    score_file = archive / "replay" / f"{pair}-{seed}-B16-scores.csv.gz"
    scores = np.zeros((REPEATS, len(target), len(CONDITIONS)))
    with gzip.open(score_file, "rt", newline="") as stream:
        records = csv.DictReader(stream)
        for rep in range(REPEATS):
            for j, idx in enumerate(target):
                record = next(records)
                assert record["graph"] == names[idx] and int(record["repeat"]) == rep
                scores[rep, j] = [float(record[name + "_graph"]) for name in CONDITIONS]
        assert next(records, None) is None
    return kernels(*views, target_idx, pool_idx), scores, sha256(score_file)


def run_split(pair_ix, names, features, seed, all_roles, output, archive):
    pair = "-".join(PAIRS[pair_ix])
    by_name = {name: idx for idx, name in enumerate(names)}
    roles = {role: np.array([by_name[name] for name in rows])
             for role, rows in all_roles[pair, seed].items()}
    train, cal, cal_pool = (roles[key] for key in ("train", "calibration", "cal_peers"))
    id_pool, ood_pool = roles["test_ID_peers"], roles["test_OOD_peers"]
    target = np.r_[roles["test_ID"], roles["test_OOD"]]
    all_used = np.r_[train, cal, cal_pool, id_pool, ood_pool, target]
    assert len(np.unique(all_used)) == len(all_used)
    y = np.r_[np.zeros(len(roles["test_ID"]), int), np.ones(len(roles["test_OOD"]), int)]
    mu, sd = features[train].mean(axis=0), features[train].std(axis=0)
    dist = squareform(pdist((features - mu) / np.where(sd > 1e-9, sd, 1.0)))
    rng = np.random.default_rng([seed, pair_ix, BATCH])
    fixed = rng.choice(train, BATCH - 1, replace=False)
    np.testing.assert_array_equal(fixed, roles["frozen_B16"])
    cp = cal_pool[draw(rng, len(cal), len(cal_pool), BATCH - 1)]
    live_cal = lof_target(dist, cal, cp)
    fixed_cal = lof_target(dist, cal, np.broadcast_to(fixed, (len(cal), len(fixed))))
    live_thr, fixed_thr = threshold(live_cal), threshold(fixed_cal)
    fixed_scores = lof_target(dist, target, np.broadcast_to(fixed, (len(target), len(fixed))))
    pool = np.r_[id_pool, ood_pool]
    original_kernels, original_scores, archived_hash = hgood_reference(
        pair, seed, archive, names, target, pool)
    raw_dir = output / "raw"
    base = f"{pair}-{seed}-B16"
    all_peers = np.empty((REPEATS, len(CONDITIONS), len(target), BATCH - 1), dtype=np.int32)
    score_matrix = np.empty(all_peers.shape[:3])
    parity = 0.0
    reorder = 0.0
    reorder_flips = 0
    with gzip.open(raw_dir / (base + "-scores.csv.gz"), "wt", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["repeat", "graph", "ood_target", "threshold", "frozen_threshold",
                         "frozen_full", *[name + "_full" for name in CONDITIONS]])
        for rep in range(REPEATS):
            for idx, n_ood in enumerate((0, 0, 7, 15, 15)):
                in_part = draw(rng, len(target), len(id_pool), BATCH - 1 - n_ood)
                out_part = draw(rng, len(target), len(ood_pool), n_ood) + len(id_pool)
                peer_idx = np.column_stack((in_part, out_part))
                h_scores = graph_score(*original_kernels, peer_idx)
                parity = max(parity, np.abs(h_scores - original_scores[rep, :, idx]).max())
                peers = pool[peer_idx]
                all_peers[rep, idx] = peers
                score = lof_target(dist, target, peers)
                score_matrix[rep, idx] = score
                reordered = lof_target(dist, target, peers[:, ::-1])
                np.testing.assert_allclose(score, reordered, rtol=1e-13, atol=1e-13)
                reorder = max(reorder, np.abs(score - reordered).max())
                reorder_flips += np.count_nonzero((score > live_thr) != (reordered > live_thr))
            for j, graph in enumerate(target):
                writer.writerow([rep, names[graph], y[j], live_thr, fixed_thr, fixed_scores[j],
                                 *score_matrix[rep, :, j]])
    if parity > 1e-6 or reorder_flips:
        raise AssertionError(f"HGOOD archive max error {parity}, LOF order flips {reorder_flips}")
    np.savez_compressed(raw_dir / (base + "-memberships.npz"), names=np.array(names),
                        conditions=np.array(CONDITIONS), train=train, calibration=cal,
                        calibration_peers=cp, calibration_live=live_cal,
                        calibration_fixed=fixed_cal, fixed=fixed, target=target, peers=all_peers,
                        feature_mean=mu, feature_sd=sd)
    row = dict(pair=pair, seed=seed, targets=len(y), paired_trials=REPEATS * len(y),
               live_cutoff=live_thr, fixed_cutoff=fixed_thr,
               archive_parity_max_abs=parity, archive_sha256=archived_hash,
               order_parity_max_abs=reorder, order_verdict_changes=int(reorder_flips))
    for idx, cond in enumerate(CONDITIONS):
        scr = score_matrix[:, idx, :]
        row[cond + "_auc"] = np.mean([auc(y, batch) for batch in scr])
        row[cond + "_fpr"] = (scr[:, y == 0] > live_thr).mean()
        row[cond + "_recall"] = (scr[:, y == 1] > live_thr).mean()
    row.update(fixed_auc=auc(y, fixed_scores),
               fixed_fpr=(fixed_scores[y == 0] > fixed_thr).mean(),
               fixed_recall=(fixed_scores[y == 1] > fixed_thr).mean())
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "results")
    args = parser.parse_args()
    out = args.output
    (out / "raw").mkdir(parents=True, exist_ok=True)
    source = ROOT / "experiments/h200-nvl/hgood/full"
    roles = defaultdict(lambda: defaultdict(list))
    splits = ROOT / "results/splits.csv"
    with splits.open(newline="") as stream:
        for r in csv.DictReader(stream):
            roles[r["pair"], int(r["seed"])][r["role"]].append(r["graph"])
    manifest = json.loads((ROOT / "results/manifest.json").read_text())
    rows = []
    for i, pair in enumerate(PAIRS):
        names, features = [], []
        for name in pair:
            assert sha256(ROOT / "data" / (name + ".zip")) == manifest["archives_sha256"][name]
            x, _, _ = graph_views(ROOT / "data", name)
            assert x.shape[1] == 11
            names.extend(f"{name}:{j+1}" for j in range(len(x)))
            features.append(x)
        for seed in SEEDS:
            rows.append(run_split(i, names, np.concatenate(features), seed, roles, out, source))
            print("-".join(pair), seed, "complete", flush=True)
    save_csv(out / "diagnostics.csv", rows)
    summarize_original(out / "raw", out / "decision-summary.csv")
    metadata = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                    archives_sha256=manifest["archives_sha256"], splits_sha256=sha256(splits),
                    protocol_sha256=sha256(HERE / "PROTOCOL.md"), script_sha256=sha256(Path(__file__)),
                    peers=15, k=K, threshold_alpha=0.05, repeats=REPEATS,
                    bootstrap_seed=824109, bootstrap_replicates=5000)
    (out / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
