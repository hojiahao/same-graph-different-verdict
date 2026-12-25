"""Test-time standardization as a diagnostic of a different batch effect.

Run python3 src/normalization_audit.py --data data. In addition to the six
archives in data/SHA256SUMS download IMDB-BINARY.zip and REDDIT-BINARY.zip from
https://www.chrsmrrs.com/graphkerneldatasets/. The original three pairs reuse
the archived LOF memberships. The social-network split and draws use the same
generator with pair index 3. Labels of the individual TU datasets are unused.
"""
import argparse
import csv
import gzip
import hashlib
import json
import platform
from collections import defaultdict
from pathlib import Path

import numpy as np
import sklearn
from sklearn.metrics import average_precision_score

from full_summary import read_scores, summarize
from run import PAIRS, REPEATS, ROOT, SEEDS, auc, draw, graph_views, parts, save_csv, threshold


SOCIAL = ("IMDB-BINARY", "REDDIT-BINARY")
CHECKSUMS = {
    "IMDB-BINARY": "b291ec8b26d85c70faa2ba0a2433e1f407ed2ef5d0fc072d36b9a95e49a1bb27",
    "REDDIT-BINARY": "982dc64ddade42a6365ba9c93f5080d0b9d315df0df492b57fd9fbb7e40dbe16",
}
BATCH = 16
EPSILON = 1e-5
CONDITIONS = ("id", "id2", "mixed", "ood", "ood2")
ROLES = ("train", "calibration", "cal_peers", "test_ID_peers",
         "test_ID", "test_OOD_peers", "test_OOD")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def anomaly(x, target, panel):
    """Mean squared coordinate after centering and population scaling.

    A one-dimensional panel gives a shared training reference. With two
    dimensions each target uses its own test batch (including the target).
    """
    reference = x[panel]
    mu = reference.mean(axis=-2)
    var = reference.var(axis=-2)
    return np.mean((x[target] - mu) ** 2 / (var + EPSILON), axis=1)


def new_panels(index, seed, groups):
    train, cal, cal_pool, id_pool, test_id, ood_pool, test_ood = groups
    rng = np.random.default_rng([seed, index, BATCH])
    # Match the RNG consumption of run.experiment, including its unused bank.
    rng.choice(train, BATCH - 1, replace=False)
    cp = cal_pool[draw(rng, len(cal), len(cal_pool), BATCH - 1)]
    n = len(test_id) + len(test_ood)
    panels = np.empty((REPEATS, len(CONDITIONS), n, BATCH - 1), dtype=int)
    for r in range(REPEATS):
        for j, k in enumerate((0, 0, 7, 15, 15)):
            a = id_pool[draw(rng, n, len(id_pool), BATCH - 1 - k)]
            b = ood_pool[draw(rng, n, len(ood_pool), k)]
            panels[r, j] = np.column_stack((a, b))
    return cp, panels


def replace_overlap(first, second, pool, rng):
    """Preserve the independent redraw's non-overlapping companions."""
    result = second.copy()
    for i, row in enumerate(result):
        shared = np.isin(row, first[i])
        if shared.any():
            available = pool[~np.isin(pool, np.r_[first[i], row])]
            row[shared] = rng.choice(available, int(shared.sum()), replace=False)
    return result


def compare(index, pair, names, x, groups, seed, out, *, score=anomaly):
    train, cal, cal_pool, id_pool, test_id, ood_pool, test_ood = groups
    target = np.r_[test_id, test_ood]
    y = np.r_[np.zeros(len(test_id), int), np.ones(len(test_ood), int)]
    assert len(np.unique(np.concatenate(groups))) == sum(map(len, groups))
    prefix = f"{pair}-{seed}-B{BATCH}"
    if index < len(PAIRS):
        archive = ROOT / "experiments/structural-lof/results/raw" / (prefix + "-memberships.npz")
        with np.load(archive, allow_pickle=False) as data:
            for key, expected in (("names", names), ("conditions", CONDITIONS),
                                  ("target", target), ("train", train), ("calibration", cal)):
                np.testing.assert_array_equal(data[key], expected)
            cp = data["calibration_peers"]
            peers = data["peers"]
    else:
        cp, peers = new_panels(index, seed, groups)
    assert np.isin(cp, cal_pool).all()
    assert np.isin(peers[:, :2], id_pool).all() and np.isin(peers[:, 3:], ood_pool).all()
    assert (np.isin(peers[:, 2], ood_pool).sum(axis=-1) == 7).all()
    assert (np.diff(np.sort(peers, axis=-1), axis=-1) > 0).all()

    cutoff = threshold(score(x, cal, np.column_stack((cal, cp))))
    fixed_cutoff = threshold(score(x, cal, train))
    fixed = score(x, target, train)
    rng = np.random.default_rng([39173, index, seed])
    scores = {key: [] for key in (*CONDITIONS, "disjoint")}
    for panels in peers:
        disjoint = replace_overlap(panels[0], panels[1], id_pool, rng)
        assert not (panels[0][:, :, None] == disjoint[:, None, :]).any()
        for key, panel in zip(scores, [*panels, disjoint]):
            scores[key].append(score(x, target, np.column_stack((target, panel))))
    for key in scores:
        scores[key] = np.array(scores[key])
        assert np.isfinite(scores[key]).all()
    path = out / (prefix + "-scores.csv.gz")
    with gzip.open(path, "wt", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["repeat", "graph", "ood_target", "threshold", "fixed_threshold",
                         "fixed", *[key + "_full" for key in scores]])
        for r in range(REPEATS):
            for j, graph in enumerate(target):
                writer.writerow([r, names[graph], y[j], cutoff, fixed_cutoff,
                                 fixed[j], *[a[r, j] for a in scores.values()]])
    counts = read_scores(path)
    separate = (scores["id"] > cutoff) != (scores["disjoint"] > cutoff)
    alternative = {k: v.copy() for k, v in counts.items()}
    for j, graph in enumerate(target):
        alternative[y[j], names[graph]][2] = separate[:, j].sum()

    scores["fixed"] = fixed[None, :]
    metrics = {}
    for key in ("id", "mixed", "ood", "fixed"):
        s = scores[key]
        decisions = s > (fixed_cutoff if key == "fixed" else cutoff)
        metrics[key + "_auc"] = np.mean([auc(y, v) for v in s])
        metrics[key + "_ap"] = np.mean([average_precision_score(y, v) for v in s])
        metrics[key + "_fpr"] = decisions[:, y == 0].mean()
        metrics[key + "_recall"] = decisions[:, y == 1].mean()
    return counts, alternative, metrics


def summarize_split(pair, seed, counts, disjoint_counts, ranking):
    stats = summarize(pair, BATCH, seed, counts)
    other = summarize(pair, BATCH, seed, disjoint_counts)
    for key in ("redraw_flips", "redraw_pct", "excess_pp", "excess_lo", "excess_hi"):
        stats["disjoint_" + key] = other[key]
    return dict(**stats, **ranking)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "results/independent")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    split_path = ROOT / "results/splits.csv"
    roles = defaultdict(lambda: defaultdict(list))
    with split_path.open(newline="") as f:
        for row in csv.DictReader(f):
            roles[row["pair"], int(row["seed"])][row["role"]].append(row["graph"])
    checks = json.loads((ROOT / "results/manifest.json").read_text())["archives_sha256"]
    checks.update(CHECKSUMS)
    rows, social_roles = [], []
    for i, pair in enumerate([*PAIRS, SOCIAL]):
        label = "-".join(pair)
        names, features = [], []
        for name in pair:
            if digest(args.data / (name + ".zip")) != checks[name]:
                raise ValueError(f"Unexpected TU archive for {name}")
            a, _, _ = graph_views(args.data, name)
            names.extend(f"{name}:{j+1}" for j in range(len(a)))
            features.append(a)
        x = np.concatenate(features)
        pooled, disjoint, rankings = {}, {}, []
        for seed in SEEDS:
            groups = parts(len(features[0]), len(features[1]), seed)
            for role, indices in zip(ROLES, groups):
                ids = [names[g] for g in indices]
                if pair == SOCIAL:
                    social_roles.extend(dict(pair=label, seed=seed, role=role, graph=g) for g in ids)
                else:
                    assert ids == roles[label, seed][role]
            counts, alt, scores = compare(i, label, names, x, groups, seed, args.output)
            for book, results in ((pooled, counts), (disjoint, alt)):
                for key, vals in results.items():
                    book[key] = book.get(key, 0) + vals
            rankings.append(scores)
            rows.append(summarize_split(label, seed, counts, alt, scores))
            print(label, seed, rows[-1]["excess_pp"], flush=True)
        averages = {key: np.mean([s[key] for s in rankings]) for key in rankings[0]}
        rows.append(summarize_split(label, "pooled", pooled, disjoint, averages))
        save_csv(args.output / "summary.csv", rows)
    save_csv(args.output / "social-splits.csv", social_roles)
    manifest = dict(python=platform.python_version(), numpy=np.__version__, sklearn=sklearn.__version__,
                    sha256=checks, splits_sha256=digest(split_path), script_sha256=digest(Path(__file__)),
                    seeds=SEEDS, repeats=REPEATS, batch=BATCH, epsilon=EPSILON,
                    features="run.graph_views first view (11 coordinates), population variance",
                    fixed_reference="All training IDs; threshold recalibrated on held-out ID targets",
                    ranking="Per redraw AUROC and noninterpolated AP, then average across draws and seeds",
                    bootstrap="5000 target-cluster draws, stratified by source, seed 824109",
                    source_url_template="https://www.chrsmrrs.com/graphkerneldatasets/{name}.zip")
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
