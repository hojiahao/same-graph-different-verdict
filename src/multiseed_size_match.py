"""Compare source switches and ID redraws at identical companion node counts.

    python -B src/multiseed_size_match.py --multiseed results/multiseed \
        --output results/multiseed-size-match

Each eligible split supplies seven slots for two disjoint ID panels and one
OOD panel. An additional independent ID draw uses the very same template.
Both detectors share every panel. All rates and intervals are fractions.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from full_size_audit import resample_id, score
from full_size_match import graph_sizes, make_peer_sets
from multiseed import ALL_SEEDS, MODELS, NAMES, digest, require_splits
from panel_response import summarize_uncertainty
from ranking_banks import views
from run import ROOT, draw, graph_score, kernels, save_csv, threshold

BATCH = 8
ARMS = ("id", "switch", "independent", "disjoint")


def matched_draws(sizes, left, right, targets, seed, index):
    pool = np.r_[left, right]
    counts = np.array([sizes[g] for g in pool])
    n_id = len(left)
    # A slot requires two distinct ID graphs and one OOD graph of that size.
    a, b = np.bincount(counts[:n_id]), np.bincount(counts[n_id:])
    common = min(len(a), len(b))
    capacity = np.minimum(a[:common] // 2, b[:common])
    slots = np.repeat(np.arange(common), capacity)
    available = np.flatnonzero(capacity)
    support = dict(pair=NAMES[index], seed=seed, id_pool=n_id, ood_pool=len(right),
                   id_eligible=a[available].sum(), ood_eligible=b[available].sum(),
                   sizes=len(available), slots=len(slots), feasible=int(len(slots) >= BATCH - 1),
                   mean_independent_overlap="")
    if not support["feasible"]:
        return support, None
    rng = np.random.default_rng([164097, seed, index, BATCH, 1])
    peers, template, _ = make_peer_sets(rng, counts, n_id, slots, targets, BATCH, True)
    independent = resample_id(template.reshape(-1, BATCH-1), seed, BATCH, np.arange(n_id), counts)
    panels = np.stack([peers[0], peers[2], independent.reshape(template.shape), peers[1]])
    shared = panels[0, ..., :, None] == panels[2, ..., None, :]
    support["mean_independent_overlap"] = shared.sum(axis=(-2, -1)).mean()
    return support, panels


def evaluate(folder, split_hash, key, index, groups, panels):
    pair, seed, model = key["pair"], key["seed"], key["model"]
    stem = f"{pair}-{seed}"
    path = folder / "exports" / f"{stem}.npz"
    record = json.loads((folder / "runs" / f"{stem}.json").read_text())
    if (record["reused"] or record["smoke"] or record["split_sha256"] != split_hash
            or any(record[name] != value for name, value in key.items())
            or record["export_sha256"] != digest(path)):
        raise ValueError(f"Unexpected training record for {path}")
    with np.load(path) as data:
        ids = data["graph_ids"]
        lookup = {name: i for i, name in enumerate(ids)}
        if len(lookup) != len(ids) or data["checkpoint_sha256"].item() != record["checkpoint_sha256"]:
            raise ValueError(f"Invalid IDs or checkpoint in {path}")
        np.testing.assert_array_equal(groups["train"], data["train_ids"])
        role = {r: np.array([lookup[g] for g in names]) for r, names in groups.items()}
        vectors = views(data)
        static = data["static_score"].astype(float)
        mu, sd = data["g_mean"].item(), data["g_std"].item()
    cal, cp = role["calibration"], role["cal_peers"]
    rng = np.random.default_rng([seed, index, BATCH])
    np.testing.assert_array_equal(rng.choice(role["train"], BATCH-1, replace=False), role["frozen_B8"])
    calibration = graph_score(*kernels(*vectors, cal, cp), draw(rng, len(cal), len(cp), BATCH-1))
    cutoff = threshold(static[cal] + (calibration - mu) / sd)
    target = np.r_[role["test_ID"], role["test_OOD"]]
    labels = np.isin(target, role["test_OOD"])
    pool = np.r_[role["test_ID_peers"], role["test_OOD_peers"]]
    kernel = kernels(*vectors, target, pool)
    terms = np.array([[graph_score(*kernel, rows) for rows in arm] for arm in panels])
    scores = static[target] + (terms - mu) / sd
    if sd <= 0 or not np.isfinite(cutoff) or not np.isfinite(scores).all():
        raise ValueError(f"Invalid score scale in {path}")
    alerts = scores > cutoff
    # Verify every decision from explicit target–companion dot products.
    rows = np.broadcast_to(target, scores.shape).ravel()
    peers = pool[panels].reshape(len(rows), BATCH - 1)
    direct = score(rows, peers, dict(g_f=vectors[0], g_s=vectors[1]))
    direct = (static[rows] + (direct - mu) / sd).reshape(scores.shape)
    np.testing.assert_allclose(direct, scores, rtol=0, atol=1e-10)
    np.testing.assert_array_equal(direct > cutoff, alerts)
    flips = alerts[0] != alerts[1:]
    total = flips.sum(axis=(1, 2))
    row = dict(**key, trials=flips[0].size, switch=total[0], independent=total[1],
               disjoint=total[2], cutoff=cutoff, direct_max_abs=np.max(np.abs(scores - direct)),
               export_sha256=record["export_sha256"])
    rates = flips.mean(axis=1)
    fit = (ids[target], labels, (rates[:1] - rates[1:]).T)
    return row, fit, scores


def experiment(root, output):
    split = root / "splits.csv"
    require_splits(split, prepare=False)
    split_hash = digest(split)
    manifest = json.loads((ROOT / "results/manifest.json").read_text())
    sizes = graph_sizes(ROOT / "data", manifest, manifest["dataset_graph_counts"])
    roles = defaultdict(lambda: defaultdict(list))
    with split.open() as stream:
        for row in csv.DictReader(stream):
            roles[row["pair"], int(row["seed"])][row["role"]].append(row["graph"])
    output.mkdir(parents=True, exist_ok=True)
    supports, trials, summaries = [], [], []
    for index, pair in enumerate(NAMES):
        fits = defaultdict(list)
        for seed in ALL_SEEDS:
            groups = roles[pair, seed]
            left, right = groups["test_ID_peers"], groups["test_OOD_peers"]
            targets = groups["test_ID"] + groups["test_OOD"]
            support, panels = matched_draws(sizes, left, right, len(targets), seed, index)
            supports.append(support)
            if panels is None:
                continue
            raw = {}
            for model in MODELS:
                key = dict(pair=pair, seed=seed, model=model)
                row, fit, scores = evaluate(root / model, split_hash, key, index, groups, panels)
                trials.append(row)
                fits[model].append(fit)
                raw[model] = scores
                raw[model + "_cutoff"] = row["cutoff"]
            np.savez_compressed(output / f"{pair}-{seed}.npz", arms=ARMS, targets=targets,
                                pool=left + right, peers=panels.astype(np.int32), **raw)
        for model, subset in fits.items():
            key = dict(pair=pair, model=model, fits=len(subset))
            if len(subset) == 1:
                for j, control in enumerate(ARMS[2:]):
                    value = subset[0][2][:, j].mean()
                    summaries.append(dict(**key, control=control, mean=value, fit_min=value,
                                          fit_max=value, lower="", upper=""))
            else:
                for summary in summarize_uncertainty(subset, index):
                    summaries.append(dict(**key, **summary))
    save_csv(output / "support.csv", supports)
    save_csv(output / "trials.csv", trials)
    save_csv(output / "crossed.csv", summaries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--multiseed", type=Path, default=ROOT / "results/multiseed")
    parser.add_argument("--output", type=Path, default=ROOT / "results/multiseed-size-match")
    args = parser.parse_args()
    experiment(args.multiseed, args.output)
