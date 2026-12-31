"""Fixed-count review of TU panel decisions with ID-only policy calibration."""

import argparse
import json
from pathlib import Path

import numpy as np

from full_ablation import read_scores
from multiseed import ALL_SEEDS, MODELS, NAMES, digest
from normalization_audit import new_panels, replace_overlap
from paired_auroc import B as BOOTSTRAPS, weights
from panel_response import roles_for
from ranking_banks import views
from run import REPEATS, ROOT, draw, graph_score, kernels, save_csv, threshold
from swap_fallback import B, GUARD, bounds, certified, coreset, panel_values


BUDGETS = (1, 5, 10, 20, 50)
ROUTERS = ("random", "margin", "relative")
METRICS = ("id_recall", "id_fpr", "ood_recall", "ood_fpr", "switch", "disjoint", "excess")


def pilot_threshold(vectors, static, mu, sd, pool, rng):
    """Use the ID companion pool as pilot targets. Exclude their own scores."""
    n = len(pool)
    peers = draw(rng, n, n - 1, B)
    peers += peers >= np.arange(n)[:, None]
    term = graph_score(*kernels(*vectors, pool, pool), peers)
    return threshold(static[pool] + (term - mu) / sd)


def score_panels(vectors, static, mu, sd, target, pool, panels, centers, masses):
    lookup = np.full(len(static), -1)
    lookup[pool] = np.arange(len(pool))
    indices = lookup[panels]
    if np.any(indices < 0):
        raise ValueError("Unexpected companion")
    kernel = kernels(*vectors, target, pool)
    values = panel_values(kernel, indices)
    offset = static[target] - (kernel[2] + mu) / sd
    live = offset + 0.5 * sum(np.log(x.sum(axis=-1)) for x in values) / sd
    interval = tuple(side[..., 0] for side in bounds(values, offset, sd))
    a, b, _ = kernels(*vectors, target, centers)
    reference = offset + 0.5 * (np.log(B * (a @ masses)) + np.log(B * (b @ masses))) / sd
    if not np.isfinite(live).all() or not np.isfinite(reference).all():
        raise ValueError("Non-finite score")
    return live, interval, reference


def ranks(live, interval, pilot, lottery):
    """Lower rank gets a review. Inputs exclude labels, peer IDs and second scores."""
    low, high = interval
    distance = np.abs(live - pilot)
    radius = np.where(live > pilot, live - low, high - live)
    if np.any(radius <= 0):
        raise ValueError("One-swap bound must contain the live score with slack")
    priority = {"random": lottery, "margin": distance, "relative": distance / radius}
    return {name: np.argsort(np.lexsort((lottery, value), axis=-1), axis=-1)
            for name, value in priority.items()}


def outcomes(flags, positive):
    """Keep repeated panels grouped by target for all comparisons."""
    id_call, ood_call, redraw = flags
    switch = (id_call != ood_call).mean(axis=0)
    same = (id_call != redraw).mean(axis=0)
    return np.column_stack((id_call.mean(axis=0) * positive * 2,
                            id_call.mean(axis=0) * (~positive) * 2,
                            ood_call.mean(axis=0) * positive * 2,
                            ood_call.mean(axis=0) * (~positive) * 2,
                            switch, same, switch - same))


def replay(root, model, index, seed, records):
    pair = NAMES[index]
    stem = f"{pair}-{seed}"
    folder = root / model
    split = root / "splits.csv"
    export = folder / "exports" / f"{stem}.npz"
    record = json.loads((folder / "runs" / f"{stem}.json").read_text())
    if record["reused"] or record["smoke"] or record["split_sha256"] != digest(split):
        raise ValueError(f"Bad fit or split: {stem}")
    if digest(export) != record["export_sha256"]:
        raise ValueError(f"Changed export: {stem}")
    with np.load(export) as data:
        ids, static, vectors = data["graph_ids"], data["static_score"], views(data)
        mu, sd = data["g_mean"].item(), data["g_std"].item()
        groups = roles_for(split, pair, seed, ids)
        train, cal, held, left, neg, right, pos = groups
        np.testing.assert_array_equal(ids[train], data["train_ids"])
    if sd <= 0 or len(neg) != len(pos):
        raise ValueError("Expected positive scale and balanced test targets")
    target = np.r_[neg, pos]
    positive = np.isin(target, pos)
    cp, sample = new_panels(index, seed, groups)
    rng = np.random.default_rng([39173, index, seed])
    separate = np.stack([replace_overlap(c, r, left, rng) for c, r in sample[:, :2]])
    if np.any(sample[:, 0, :, :, None] == separate[:, :, None, :]):
        raise ValueError("Same-source redraw retained a companion")
    panels = np.stack((sample[:, 0], sample[:, 3], separate))
    rng = np.random.default_rng([58174, index, seed])
    pilot = pilot_threshold(vectors, static, mu, sd, held, rng)
    centers, masses = coreset(vectors, train)
    cal_live, cal_bounds, cal_ref = score_panels(
        vectors, static, mu, sd, cal, held, cp, centers, masses)
    live, interval, ref = score_panels(
        vectors, static, mu, sd, target, np.r_[left, right], panels, centers, masses)
    saved = read_scores(folder / "replay" / f"{stem}-B16-scores.csv.gz",
                        ids[target].tolist(), positive.astype(int).tolist())
    for actual, name in zip(live[:2], ("id_full", "ood_full"), strict=True):
        np.testing.assert_allclose(actual, saved[name], rtol=0, atol=GUARD)
    cutoff = threshold(cal_live)
    np.testing.assert_allclose(cutoff, saved["threshold"], rtol=0, atol=GUARD)
    # Share each target's tie breaker across counterfactual companion sources.
    cal_rank = ranks(cal_live, cal_bounds, pilot, rng.random(cal_live.shape))
    lottery = np.broadcast_to(rng.random(live.shape[1:]), live.shape)
    test_rank = ranks(live, interval, pilot, lottery)

    def save(policy, flags, tau, budget="", route=None, cal_reviews=""):
        row = dict(detector=model, pair=pair, seed=seed, policy=policy, budget=budget,
                   pilot=pilot, cutoff=tau, cal_n=len(cal), cal_reviews=cal_reviews,
                   trials=flags[0].size, positives=flags[0, :, positive].size,
                   switch=int((flags[0] != flags[1]).sum()),
                   disjoint=int((flags[0] != flags[2]).sum()))
        for i, source in enumerate(("id", "ood")):
            row[f"{source}_tp"] = int(flags[i, :, positive].sum())
            row[f"{source}_fp"] = int(flags[i, :, ~positive].sum())
            row[f"{source}_reviews"] = 0 if route is None else int(route[i].sum())
        records.append(row)

    save("live", live > cutoff, cutoff)
    for name, score, calibration in (("s0", static[target], static[cal]),
                                      ("coreset", ref, cal_ref)):
        tau = threshold(calibration)
        save(name, np.broadcast_to(score > tau, live.shape), tau)
    fallback = ~certified(interval, cutoff)
    flags = np.where(fallback, ref > threshold(cal_ref), live > cutoff)
    save("uncapped_cert1", flags, "", route=fallback)
    contrasts = []
    for budget in BUDGETS:
        count = budget * len(target) // 100
        cal_count = budget * len(cal) // 100
        values = {}
        for name in ROUTERS:
            selected = cal_rank[name] < cal_count
            tau = threshold(np.where(selected, cal_ref, cal_live))
            route = test_rank[name] < count
            if selected.sum() != cal_count or not np.all(route.sum(axis=-1) == count):
                raise ValueError("Budget mismatch")
            flags = np.where(route, ref, live) > tau
            save(name, flags, tau, budget, route, cal_count)
            values[name] = outcomes(flags, positive)
        for baseline in ("random", "margin"):
            contrasts.append(values["relative"] - values[baseline])
    return ids[target], positive, np.column_stack(contrasts)


def summarize(records):
    groups = {}
    for row in records:
        key = (row["detector"], row["pair"], row["policy"], row["budget"])
        groups.setdefault(key, []).append(row)
    for (model, pair, policy, budget), fits in groups.items():
        row = dict(detector=model, pair=pair, policy=policy, budget=budget, fits=len(fits))
        for field in ("trials", "positives", "switch", "disjoint", "id_tp", "id_fp",
                      "id_reviews", "ood_tp", "ood_fp", "ood_reviews"):
            row[field] = sum(f[field] for f in fits)
        n = row["trials"]
        for panel in ("id", "ood"):
            row[panel + "_recall"] = row[panel + "_tp"] / row["positives"]
            row[panel + "_fpr"] = row[panel + "_fp"] / (n - row["positives"])
            row[panel + "_fraction"] = row[panel + "_reviews"] / n
        row["switch_rate"] = row["switch"] / n
        row["disjoint_rate"] = row["disjoint"] / n
        row["excess"] = (row["switch"] - row["disjoint"]) / n
        yield row


def intervals(fits, model, index):
    """Cross fitted splits and unique target IDs. Hold the realized queues fixed."""
    rng = np.random.default_rng([71056, index])
    n = len(fits)
    fit_mass = rng.multinomial(n, np.full(n, 1 / n), size=BOOTSTRAPS) / n
    draws = np.zeros((BOOTSTRAPS, fits[0][2].shape[1]))
    for label in (False, True):
        groups = [ids[y == label] for ids, y, _ in fits]
        for i, ((_, y, deltas), w) in enumerate(zip(fits, weights(rng, groups), strict=True)):
            draws += 0.5 * fit_mass[:, i, None] * (w @ deltas[y == label])
    means = np.array([d.mean(axis=0) for _, _, d in fits])
    low, high = np.quantile(draws, [.025, .975], axis=0)
    j = 0
    for budget in BUDGETS:
        for baseline in ("random", "margin"):
            for metric in METRICS:
                yield dict(detector=model, pair=NAMES[index], budget=budget, policy="relative",
                           baseline=baseline, metric=metric, delta_pp=100*means[:, j].mean(),
                           lower_pp=100*low[j], upper_pp=100*high[j])
                j += 1


def main(root, output):
    records, paired = [], []
    for model in MODELS:
        for index, pair in enumerate(NAMES):
            fits = [replay(root, model, index, seed, records) for seed in ALL_SEEDS]
            paired.extend(intervals(fits, model, index))
            print(model, pair, "checked", len(fits), "fits", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    save_csv(output / "by-fit.csv", records)
    save_csv(output / "policies.csv", list(summarize(records)))
    save_csv(output / "paired-intervals.csv", paired)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--multiseed", type=Path, default=ROOT / "results/multiseed")
    p.add_argument("--output", type=Path, default=ROOT / "rerun/budget-review-multiseed")
    args = p.parse_args()
    main(args.multiseed, args.output)
