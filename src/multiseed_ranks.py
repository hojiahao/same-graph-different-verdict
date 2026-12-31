"""Paired HGOOD and GOOD-D ranking with the ten newly trained TU fits.

python -B src/multiseed_ranks.py --multiseed results/multiseed --output rerun/ranks

Rates use balanced target classes. A gap is HGOOD minus GOOD-D. The change
is the OOD-panel gap minus the ID-panel gap. Each fit and draw receives equal
weight. The crossed percentile interval resamples fits and class-stratified
target IDs, keeping each target's draws together across detectors and fits.
Companion draws are fixed. Mixed panels (seven OOD companions) are descriptive.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from full_ablation import read_scores
from multiseed import ALL_SEEDS, MODELS, NAMES, digest
from normalization_audit import new_panels
from paired_auroc import B, weights
from panel_response import roles_for
from ranking_banks import metrics, views
from run import REPEATS, ROOT, graph_score, kernels, save_csv

PANELS = ("id", "ood", "mixed")
METRICS = ("auroc", "ap")


def paired_scores(root, index, seed):
    """Replay shared panels and compare both arms to each detector's saved scores."""
    pair = NAMES[index]
    stem = f"{pair}-{seed}"
    split = root / "splits.csv"
    scores = []
    for model in MODELS:
        folder = root / model
        export = folder / "exports" / f"{stem}.npz"
        record = json.loads((folder / "runs" / f"{stem}.json").read_text())
        if record["reused"] or record["smoke"] or record["split_sha256"] != digest(split):
            raise ValueError(f"Expected a new full fit on the common splits: {export}")
        if digest(export) != record["export_sha256"]:
            raise ValueError(f"Changed export: {export}")
        with np.load(export) as data:
            if not scores:
                ids = data["graph_ids"]
                groups = roles_for(split, pair, seed, ids)
                train, _, _, left, neg, right, pos = groups
                if len(pos) != len(neg):
                    raise ValueError("Balanced targets required for stratified AP")
                target = np.r_[neg, pos]
                y = np.isin(target, pos).astype(int)
                pool = np.r_[left, right]
                lookup = np.full(len(ids), -1)
                lookup[pool] = np.arange(len(pool))
                _, sample = new_panels(index, seed, groups)
                panels = lookup[sample[:, [0, 3, 2]]]
                if np.any(panels < 0):
                    raise ValueError("Companion outside test pool")
            np.testing.assert_array_equal(data["graph_ids"], ids)
            np.testing.assert_array_equal(data["train_ids"], ids[train])
            kernel = kernels(*views(data), target, pool)
            static = data["static_score"][target]
            mu, sd = data["g_mean"].item(), data["g_std"].item()
        saved = read_scores(folder / "replay" / f"{stem}-B16-scores.csv.gz",
                            ids[target].tolist(), y.tolist())
        arms = []
        for j, name in enumerate(PANELS):
            term = np.stack([graph_score(*kernel, batch) for batch in panels[:, j]])
            score = saved[name + "_full"]
            np.testing.assert_allclose(static + (term - mu) / sd, score, atol=1e-10, rtol=0)
            arms.append(score)
        scores.append(arms)
    return ids[neg], ids[pos], np.asarray(scores)


def resampled_ranks(scores, wn, wp):
    """Weighted AUROC and non-interpolated AP for one draw of each panel.

    Sort the two classes separately. At every positive, count the negative
    mass strictly above and at or above its score. AUROC splits ties, while
    AP adds the entire tied group before evaluating its precision.
    """
    n = wn.shape[1]
    neg_order = np.argsort(-scores[:n])
    pos_order = np.argsort(-scores[n:])
    neg = -scores[:n][neg_order]
    pos = -scores[n:][pos_order]
    above = np.searchsorted(neg, pos, side="left")
    through = np.searchsorted(neg, pos, side="right")
    tied = np.searchsorted(pos, pos, side="right") - 1
    mass = wp[:, pos_order].T
    tp = mass.cumsum(axis=0)[tied]
    fp = np.vstack((np.zeros(len(wn)), wn[:, neg_order].T.cumsum(axis=0)))
    losses = (mass * (fp[above] + fp[through])).sum(axis=0) / 2
    alerts = tp + fp[through]
    precision = np.divide(tp, alerts, out=np.zeros_like(tp), where=alerts > 0)
    return np.array([1 - losses, (mass * precision).sum(axis=0)])


def crossed(fits, index):
    # Same RNG and class order as panel_response.summarize_uncertainty.
    rng = np.random.default_rng([71056, index])
    n = len(fits)
    fit_mass = rng.multinomial(n, np.full(n, 1 / n), size=B) / n
    negative = weights(rng, [fit[0] for fit in fits])
    positive = weights(rng, [fit[1] for fit in fits])
    out = np.zeros((2, len(MODELS), len(METRICS), B))
    for i, ((_, _, scores), wn, wp) in enumerate(zip(fits, negative, positive, strict=True)):
        active = fit_mass[:, i] > 0
        wn, wp = wn[active], wp[active]
        for model, arms in enumerate(scores):
            for panel, draws in enumerate(arms[:2]):
                values = sum(resampled_ranks(s, wn, wp) for s in draws) / REPEATS
                estimates = out[panel, model]
                estimates[:, active] += values * fit_mass[active, i]
    return out


def comparisons(values):
    for j, metric in enumerate(METRICS):
        for i, model in enumerate(MODELS):
            yield f"{model}_{metric}", values[i, j]
        yield f"gap_{metric}", values[0, j] - values[1, j]


def analyze(root, index, seeds, tables):
    pair = NAMES[index]
    fits = [paired_scores(root, index, seed) for seed in seeds]
    per_fit = []
    for seed, (neg, pos, scores) in zip(seeds, fits, strict=True):
        y = np.r_[np.zeros(len(neg)), np.ones(len(pos))]
        trial = np.empty((len(PANELS), len(MODELS), len(METRICS), REPEATS))
        for p, panel in enumerate(PANELS):
            key = dict(pair=pair, seed=seed, panel=panel)
            for r in range(REPEATS):
                for i, s in enumerate(scores[:, p, r]):
                    ranks = metrics(s, 0, y, 1-y)
                    trial[p, i, :, r] = [ranks[k] for k in METRICS]
                tables["per_draw"].append(dict(**key, repeat=r, **dict(comparisons(trial[p, :, :, r]))))
            tables["per_fit"].append(dict(**key, **dict(comparisons(trial[p].mean(axis=-1)))))
        per_fit.append(trial.mean(axis=-1))
    point = np.stack(per_fit, axis=-1)
    boot = crossed(fits, index)
    for panel, observed, simulated in (("id", point[0], boot[0]), ("ood", point[1], boot[1]),
                                       ("ood-id", point[1]-point[0], boot[1]-boot[0])):
        intervals = dict(comparisons(simulated))
        for name, row in comparisons(observed):
            lo, hi = np.quantile(intervals[name], [0.025, 0.975])
            tables["crossed"].append(dict(pair=pair, panel=panel, measure=name, fits=len(fits),
                                          mean=row.mean(), lower=lo, upper=hi,
                                          fit_min=row.min(), fit_max=row.max()))
    for j, metric in enumerate(METRICS):
        gaps = point[:2, 0, j] - point[:2, 1, j]
        gaps[np.abs(gaps) < 1e-14] = 0
        a, b = gaps
        total = gaps.sum(axis=1, keepdims=True)
        # Column zero uses all fits. Each later column omits one matched fit.
        contrasts = np.column_stack((total, total - gaps))
        contrasts[np.abs(contrasts) < 1e-14] = 0
        reversed_order = contrasts[0] * contrasts[1] < 0
        tables["reversals"].append(dict(pair=pair, metric=metric, fits=len(fits),
                                        hgood_to_goodd=np.sum((a > 0) & (b < 0)),
                                        goodd_to_hgood=np.sum((a < 0) & (b > 0)),
                                        tie_either=np.sum((a == 0) | (b == 0)),
                                        mean_reversal=int(reversed_order[0]),
                                        omissions_reversing=np.sum(reversed_order[1:])))
    print(pair, "checked", len(fits), "paired fits", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--multiseed", type=Path, default=ROOT / "results/multiseed")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", choices=ALL_SEEDS, default=ALL_SEEDS)
    args = parser.parse_args()
    if len(args.seeds) != len(set(args.seeds)) or len(args.seeds) < 2:
        parser.error("Choose at least two distinct seeds")
    default = args.multiseed / "ranks" if tuple(args.seeds) == ALL_SEEDS else ROOT / "rerun/ranks"
    dest = args.output or default
    tables = defaultdict(list)
    for index in range(len(NAMES)):
        analyze(args.multiseed, index, args.seeds, tables)
    dest.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        save_csv(dest / f"{name}.csv", rows)


if __name__ == "__main__":
    main()
