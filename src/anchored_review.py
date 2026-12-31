"""Lock a reference-review list on the initial ID panel before two interventions."""
import argparse
import csv
from pathlib import Path

import numpy as np

from budget_review import BUDGETS, METRICS, ROUTERS, outcomes, ranks, summarize
from multiseed import ALL_SEEDS, MODELS, NAMES
from normalization_audit import new_panels, replace_overlap
from paired_auroc import B as BOOTSTRAPS
from run import ROOT, graph_score, kernels, save_csv, threshold
from source_forecast import DATA, alert_chance, archived_fit, pool_stats
from swap_fallback import B, bounds, panel_values


BASELINES = (*ROUTERS, "directed")


def priorities(live, cutoff, kernel, offset, scale, initial, right, lottery):
    """Rank without reading test labels, future panels, or fixed-bank scores."""
    contribution = panel_values(kernel, initial)
    interval = tuple(side[..., 0] for side in bounds(contribution, offset, scale))
    order = ranks(live, interval, cutoff, lottery)
    stats = pool_stats([x[:, right] for x in kernel[:2]])
    alert, hard = alert_chance(stats, (0., 0.), B, offset, scale, cutoff)
    # Use the very same candidate pool and initial decision, without modeling
    # the variability of the two kernel sums or correcting the log means.
    raw = offset + 0.5 * (np.log(B*stats[1]) + np.log(B*stats[2])) / scale
    np.testing.assert_array_equal(raw > cutoff, hard)
    directed = np.where(live > cutoff, cutoff-raw, raw-cutoff)
    order["directed"] = np.argsort(np.lexsort((lottery, -directed), axis=-1), axis=-1)
    switched = np.where(live > cutoff, 1-alert, alert)
    if not np.all((0 <= switched) & (switched <= 1)):
        raise ValueError("Invalid flip probabilities")
    order["forecast"] = np.argsort(np.lexsort((lottery, -switched), axis=-1), axis=-1)
    return order, switched


def record(rows, key, name, budget, flags, positive, route, expected):
    first, switch, redraw = flags
    reviewed = int(route.sum())
    rows.append(dict(**key, policy=name, budget=budget, trials=first.size,
                     positives=first[:, positive].size,
                     switch=int(np.count_nonzero(first != switch)),
                     disjoint=int(np.count_nonzero(first != redraw)),
                     id_tp=int(first[:, positive].sum()), id_fp=int(first[:, ~positive].sum()),
                     ood_tp=int(switch[:, positive].sum()), ood_fp=int(switch[:, ~positive].sum()),
                     id_reviews=reviewed, ood_reviews=reviewed,
                     expected_switch_rate=float(np.where(route, 0, expected).mean())))


def replay(model, index, seed, reference, rows):
    pair = NAMES[index]
    vec, static, mu, scale, groups, sha = archived_fit(model, pair, seed)
    if sha != reference["source_sha256"]:
        raise ValueError("Input differs from the source-forecast replay")
    train, cal, _, left, neg, right, pos = groups
    target = np.r_[neg, pos]
    if len(neg) != len(pos) or scale <= 0:
        raise ValueError("Expected balanced targets and positive training scale")
    cp, sample = new_panels(index, seed, groups)
    all_ids = np.arange(len(static))
    calibration = graph_score(*kernels(*vec, cal, all_ids), cp)
    cutoff = threshold(static[cal] + (calibration-mu)/scale)
    kernel = kernels(*vec, target, all_ids)
    offset = static[target] - (kernel[2] + mu)/scale

    def score(panels):
        terms = np.stack([graph_score(*kernel, panel) for panel in panels])
        return static[target] + (terms-mu)/scale

    initial = sample[:, 0]
    live = score(initial)
    lottery = np.random.default_rng([59302, index, seed]).random(live.shape)
    order, prob = priorities(live, cutoff, kernel, offset, scale, initial, right, lottery)

    # The complete ordering is fixed. Only now score the alternative panels.
    rng = np.random.default_rng([39173, index, seed])
    separate = np.stack([replace_overlap(c, r, left, rng) for c, r in sample[:, :2]])
    if np.any(initial[..., :, None] == separate[..., None, :]):
        raise ValueError("Disjoint replacement retained a companion")
    original = np.stack((live, score(sample[:, 3]), score(separate))) > cutoff
    bank = np.random.default_rng([seed, index, B]).choice(train, B, replace=False)

    def fixed(indices):
        panels = np.broadcast_to(np.arange(B), (len(indices), B))
        term = graph_score(*kernels(*vec, indices, bank), panels)
        return static[indices] + (term-mu)/scale

    bank_cutoff = threshold(fixed(cal))
    bank_call = fixed(target) > bank_cutoff
    positive = np.isin(target, pos)
    first, switch, redraw = original
    checks = dict(predicted_switch=prob.mean(), switch=(switch != first).mean(),
                  redraw=(redraw != first).mean(), fixed_recall=bank_call[positive].mean(),
                  fixed_fpr=bank_call[~positive].mean(), id_recall=first[:, positive].mean(),
                  id_fpr=first[:, ~positive].mean(), switched_recall=switch[:, positive].mean(),
                  switched_fpr=switch[:, ~positive].mean())
    for name, actual in checks.items():
        np.testing.assert_allclose(actual, float(reference[name]), atol=1e-12, rtol=0)
    key = dict(detector=model, pair=pair, seed=seed, cutoff=cutoff, bank_cutoff=bank_cutoff)
    record(rows, key, "live", 0, original, positive, np.zeros_like(first), prob)
    record(rows, key, "fixed", 100, np.broadcast_to(bank_call, original.shape),
           positive, np.ones_like(first), prob)
    contrasts = []
    for budget in BUDGETS:
        count = budget * len(target) // 100
        metrics = {}
        for name, rank in order.items():
            selected = rank < count
            if not np.all(selected.sum(axis=-1) == count):
                raise ValueError("Unequal review budget")
            flags = np.where(selected, bank_call, original)
            disagreement = flags[1:] != flags[0]
            np.testing.assert_array_equal(disagreement, (original[1:] != first) & ~selected)
            record(rows, key, name, budget, flags, positive, selected, prob)
            metrics[name] = outcomes(flags, positive)
        for name in BASELINES:
            contrasts.append(metrics["forecast"] - metrics[name])
    export = DATA / "multiseed" / model / "exports" / f"{pair}-{seed}.npz"
    with np.load(export) as saved:
        ids = saved["graph_ids"][target]
    return ids, positive, np.column_stack(contrasts)


def intervals(fits, model, index):
    """Fit-by-original-target percentile intervals conditional on locked lists."""
    rng = np.random.default_rng([71056, index])
    n = len(fits)
    fit_mass = rng.multinomial(n, np.full(n, 1/n), size=BOOTSTRAPS)/n
    draws = np.zeros((BOOTSTRAPS, fits[0][2].shape[1]))
    for label in (False, True):
        ids = [g[y == label] for g, y, _ in fits]
        universe = np.unique(np.concatenate(ids))
        positions = [np.searchsorted(universe, group) for group in ids]
        probabilities = np.full(len(universe), 1/len(universe))
        # Same sampling as paired_auroc.weights, in memory-bounded blocks.
        for start in range(0, BOOTSTRAPS, 200):
            stop = min(start + 200, BOOTSTRAPS)
            counts = rng.multinomial(len(universe), probabilities, size=stop-start)
            for i, (_, y, values) in enumerate(fits):
                mass = counts[:, positions[i]]
                total = mass.sum(axis=1, keepdims=True)
                if np.any(total == 0):
                    raise ValueError("Missing target class in a resampled fit")
                effect = (mass / total) @ values[y == label]
                draws[start:stop] += 0.5 * fit_mass[start:stop, i, None] * effect
    mean = np.mean([x.mean(axis=0) for _, _, x in fits], axis=0)
    lo, hi = np.quantile(draws, [.025, .975], axis=0)
    column = 0
    for budget in BUDGETS:
        for name in BASELINES:
            for metric in METRICS:
                yield dict(detector=model, pair=NAMES[index], budget=budget,
                           policy="forecast", baseline=name, metric=metric,
                           delta_pp=100*mean[column], lower_pp=100*lo[column],
                           upper_pp=100*hi[column])
                column += 1


def main(output):
    with (DATA / "source-forecast/fits.csv").open() as source:
        ref = {(r["detector"], r["pair"], int(r["seed"])): r
               for r in csv.DictReader(source) if int(r["k"]) == B}
    rows, paired = [], []
    for model in MODELS:
        for index, pair in enumerate(NAMES):
            fits = [replay(model, index, seed, ref[model, pair, seed], rows)
                    for seed in ALL_SEEDS]
            paired.extend(intervals(fits, model, index))
            print(model, pair, "checked", len(fits), "fits", flush=True)
            del fits
    output.mkdir(parents=True, exist_ok=True)
    save_csv(output / "by-fit.csv", rows)
    save_csv(output / "policies.csv", list(summarize(rows)))
    save_csv(output / "paired-intervals.csv", paired)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "rerun/anchored-review")
    args = parser.parse_args()
    main(args.output)
