"""Source mixtures, ID negative controls, and paired uncertainty across fits."""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from normalization_audit import ROLES, new_panels, replace_overlap
from paired_auroc import B, EXPORTS, archived_areas, weights
from ranking_banks import H200, SPLIT, views
from run import PAIRS, REPEATS, ROOT, SEEDS, draw, graph_score, kernels, save_csv, threshold

M = 15
PARTITIONS = 256


def roles_for(path, pair, seed, ids):
    lookup = {g: i for i, g in enumerate(ids)}
    groups = defaultdict(list)
    with path.open() as f:
        for row in csv.DictReader(f):
            if row["pair"] == pair and int(row["seed"]) == seed:
                groups[row["role"]].append(lookup[row["graph"]])
    roles = [np.asarray(groups[r], dtype=int) for r in ROLES]
    assigned = np.concatenate(roles)
    assert all(map(len, roles)) and len(np.unique(assigned)) == len(assigned)
    return roles


def auc_grid(scores, labels):
    """AUROC[i,j]: independently assign i OOD peers to positives, j to negatives."""
    pos = scores[:, labels]
    matrix = []
    for negative in scores[:, ~labels]:
        order = np.sort(negative)
        left = np.searchsorted(order, pos, side="left")
        right = np.searchsorted(order, pos, side="right")
        matrix.append((left + right).mean(axis=1) / (2 * len(order)))
    return np.array(matrix).T


def mixture_curve(kernel, offset, scale, labels, panels, cutoff, rng, known):
    stats = np.zeros((M + 1, 2))
    areas = np.zeros((M + 1, M + 1))
    flags = []
    for rep, (left, second, right, separate) in enumerate(panels):
        # Randomize slot order within each archived set before using prefixes.
        a = rng.permuted(left, axis=1)
        b = rng.permuted(right, axis=1)
        scores = np.stack([offset + graph_score(*kernel, np.c_[a[:, k:], b[:, :k]]) / scale
                           for k in range(M + 1)])
        grid = auc_grid(scores, labels)
        if known:
            np.testing.assert_allclose([grid[0, 0], grid[M, M]], known[rep], atol=1e-12, rtol=0)
        areas += grid / REPEATS
        alerts = scores > cutoff
        for i, mask in enumerate((~labels, labels)):
            stats[:, i] += alerts[:, mask].mean(axis=1) / REPEATS
        first, switched = alerts[[0, M]]
        redraw, disjoint = [offset + graph_score(*kernel, x) / scale > cutoff
                            for x in (second, separate)]
        flags.append([first != x for x in (switched, redraw, disjoint)])
    # Integrate the binomial law, conditional on the sampled panels for each count.
    curve = []
    for step in range(101):
        p = step / 100
        w = np.array([math.comb(M, k) * p**k * (1-p)**(M-k) for k in range(M + 1)])
        fpr, tpr = w @ stats
        curve.append(dict(rho=p, fpr=fpr, recall=tpr, auroc=w @ areas @ w))
    return curve, np.asarray(flags)


def random_split(kernel, offset, scale, cutoff, pool, rng):
    """For each Monte Carlo draw use one new random ID partition for all targets."""
    n = len(pool) // 2
    assert n >= 2*M and len(pool) == 2*n
    rows = len(offset)
    counts = []
    for _ in range(PARTITIONS):
        a, b = np.split(rng.permutation(pool), 2)
        ordered = rng.permuted(draw(rng, rows, n, 2*M), axis=1)
        first, disjoint = np.split(a[ordered], 2, axis=1)
        redraw = a[draw(rng, rows, n, M)]
        other = b[draw(rng, rows, n, M)]
        flags = [offset + graph_score(*kernel, arm) / scale > cutoff
                 for arm in (first, other, redraw, disjoint)]
        counts.append([np.count_nonzero(flags[0] != x) for x in flags[1:]])
    return np.asarray(counts)


def summarize_uncertainty(fits, index):
    """Crossed bootstrap: share target multiplicities across all sampled fits."""
    rng = np.random.default_rng([71056, index])
    fit_weights = rng.multinomial(len(fits), np.full(len(fits), 1 / len(fits)), size=B) / len(fits)
    boot = np.zeros((B, len(fits), 2))
    for positive in (False, True):
        groups = [ids[y == positive] for ids, y, _ in fits]
        for i, ((_, y, diffs), w) in enumerate(zip(fits, weights(rng, groups), strict=True)):
            boot[:, i] += 0.5 * (w @ diffs[y == positive])
    draws = (boot * fit_weights[:, :, None]).sum(axis=1)
    for j, comparator in enumerate(("independent", "disjoint")):
        by_fit = [d[:, j].mean() for _, _, d in fits]
        lo, hi = np.quantile(draws[:, j], [.025, .975])
        yield dict(control=comparator, mean=np.mean(by_fit), fit_min=min(by_fit),
                   fit_max=max(by_fit), lower=lo, upper=hi)


def experiment(args):
    split = args.multiseed / "splits.csv" if args.multiseed else SPLIT
    if args.multiseed:
        with split.open() as f:
            seeds = sorted({int(r["seed"]) for r in csv.DictReader(f)})
    else:
        seeds = SEEDS
    tables = defaultdict(list)
    for folder, detector in (("main", "hgood"), ("goodd", "goodd")):
        base = args.multiseed / detector / "exports" if args.multiseed else EXPORTS[folder]
        reference = None if args.multiseed else archived_areas(folder)
        for ix, pair_names in enumerate(PAIRS):
            pair = "-".join(pair_names)
            fits = []
            tag = dict(detector=detector, pair=pair)
            for seed in seeds:
                key = dict(**tag, seed=seed)
                stem = f"{pair}-{seed}"
                with np.load(base / f"{stem}.npz") as d:
                    ids, static, vectors = d["graph_ids"], d["static_score"], views(d)
                    mu, scale = d["g_mean"].item(), d["g_std"].item()
                    groups = roles_for(split, pair, seed, ids)
                    train, cal, _, a, neg, b, pos = groups
                    np.testing.assert_array_equal(ids[train], d["train_ids"])
                assert scale > 0 and len(pos) == len(neg)
                target = np.r_[neg, pos]
                y = np.isin(target, pos)
                cp, sample = new_panels(ix, seed, groups)
                panels = sample[:, [0, 1, 3]]
                expected = []
                if reference:
                    with np.load(H200 / "external/audit" / f"{stem}.raw.npz") as old:
                        for name, values in (("graph_ids", ids), ("target", target),
                                             ("cal_peers", cp), ("peers", panels)):
                            np.testing.assert_array_equal(old[name], values)
                    expected = [[reference[pair, seed, policy, r] for policy in ("id", "ood")]
                                for r in range(REPEATS)]
                all_indices = np.arange(len(ids))
                scores = graph_score(*kernels(*vectors, cal, all_indices), cp)
                cutoff = threshold(static[cal] + (scores - mu) / scale)
                kernel = kernels(*vectors, target, all_indices)
                offset = static[target] - mu / scale
                rng = np.random.default_rng([39173, ix, seed])
                disjoint = np.stack([replace_overlap(c, r, a, rng) for c, r, _ in panels])
                assert not (panels[:, 0, :, :, None] == disjoint[:, :, None, :]).any()
                curve, flips = mixture_curve(kernel, offset, scale, y,
                                             np.concatenate((panels, disjoint[:, None]), axis=1),
                                             cutoff, np.random.default_rng([5828, ix, seed]), expected)
                tables["curve"].extend(dict(**key, **row) for row in curve)
                sw, ind, dis = flips.sum(axis=(0, 2))
                tables["trials"].append(dict(**key, n=len(target)*REPEATS, switch=sw,
                                             independent=ind, disjoint=dis, cutoff=cutoff))
                per_target = flips.mean(axis=0)
                fits.append((ids[target], y, (per_target[:1] - per_target[1:]).T))
                for cls, mask in (("ID", ~y), ("OOD", y)):
                    sums = []
                    for source, pool in (("ID", a), ("OOD", b)):
                        directions = [mat[mask][:, pool].mean(axis=1) for mat in kernel[:2]]
                        sums.append(np.log(directions).sum(axis=0) / (2 * scale))
                        tables["kernels"].append(dict(**key, target=cls, source=source,
                                                      forward=directions[0].mean(),
                                                      reverse=directions[1].mean()))
                    shift = sums[1] - sums[0]
                    tables["shifts"].append(dict(**key, target=cls, mean=shift.mean(),
                                                 fraction_positive=np.mean(shift > 0)))
                # Reserve 20 ID targets for BZR so both null pools contain >=30 IDs.
                extra = max(0, 4*M - len(a))
                pool = np.r_[a, neg[:extra]]
                assert not np.isin(target[extra:], pool).any()
                null = random_split(tuple(x[extra:] for x in kernel), offset[extra:], scale,
                                    cutoff, pool, np.random.default_rng([45671, ix, seed]))
                for i, (s, r, u) in enumerate(null):
                    tables["null-draws"].append(dict(**key, split=i, n=len(target)-extra,
                                                     switch=s, independent=r, disjoint=u))
                for j, control in enumerate(("independent", "disjoint"), 1):
                    excess = (null[:, 0] - null[:, j]) / (len(target)-extra)
                    tables["null"].append(dict(**key, control=control, pool=len(pool)//2,
                                               mean=excess.mean(), mcse=excess.std(ddof=1)/math.sqrt(PARTITIONS)))
            for row in summarize_uncertainty(fits, ix):
                tables["crossed"].append(dict(**tag, **row))
            print(detector, pair, "verified", len(fits), "fits", flush=True)
    args.output.mkdir(exist_ok=True, parents=True)
    for name, rows in tables.items():
        save_csv(args.output / (name + ".csv"), rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--multiseed", type=Path, help="New fits with splits.csv and both detector folders")
    parser.add_argument("--output", type=Path, default=ROOT / "rerun/panel-response")
    experiment(parser.parse_args())
