"""Finite-pool AUROC and paired detector order under changes to shared panels.

Run from the repository root with python3 -B src/rank_certification.py.
The replay consumes the ten-fit TU exports and ranks/per_draw.csv.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from multiseed import ALL_SEEDS, MODELS, NAMES, digest
from normalization_audit import new_panels, replace_overlap
from panel_response import roles_for
from ranking_banks import views
from run import REPEATS, ROOT, graph_score, kernels, save_csv
from swap_fallback import B, GUARD, RADII, bounds, panel_values


def area(neg, pos):
    """Mann–Whitney statistic with half credit for tied scores."""
    ordered = np.sort(neg)
    below = np.searchsorted(ordered, pos, side="left")
    through = np.searchsorted(ordered, pos, side="right")
    return (below + through).sum() / (2 * len(neg) * len(pos))


def areas(scores):
    # Each detector sees identical negative and positive target lists.
    return np.array([area(*np.split(s, 2)) for s in scores])


def credit(pos, neg):
    return (pos > neg) + 0.5 * (pos == neg)


def target_budget(base, pair_lo, pair_hi):
    """Bound the gap when at most b targets per draw change panels.

    Each affected comparison touches an edited target. Sum nonnegative
    changes over incident pairs, then take the b largest target totals.
    Counting an affected pair at both ends only weakens this bound.
    """
    neg, pos = np.split(base, 2, axis=1)
    original = credit(pos[0, :, None], neg[0]) - credit(pos[1, :, None], neg[1])

    def largest_changes(change):
        if np.any(change < 0):
            raise ValueError("Original panel excluded by paired bound")
        incident = np.r_[change.sum(axis=0), change.sum(axis=1)]
        return np.minimum(change.sum(), np.r_[0, np.cumsum(np.sort(incident)[::-1])])

    low = original.sum() - largest_changes(original - pair_lo)
    high = original.sum() + largest_changes(pair_hi - original)
    # Unnormalized half-integers keep exact ties when averaging across draws.
    return np.stack([low, high])


def intervals(lower, upper, base, contrast=None):
    """AUC boxes and a coupled bound on the HGOOD minus GOOD-D gap.

    Only the one-swap branch uses contrast = HGOOD score minus GOOD-D
    score for the *same* target and intervention. If a positive target's
    largest contrast is below a negative's smallest contrast, that pair's
    HGOOD ordering credit cannot exceed GOOD-D's. Reverse for the lower end.
    """
    low = np.array([area(np.split(hi, 2)[0], np.split(lo, 2)[1])
                    for lo, hi in zip(lower, upper, strict=True)])
    high = np.array([area(np.split(lo, 2)[0], np.split(hi, 2)[1])
                     for lo, hi in zip(lower, upper, strict=True)])
    gap_lo, gap_hi = low[0] - high[1], high[0] - low[1]
    box = (gap_lo, gap_hi)
    budget = None
    if contrast is not None:
        lo_n, lo_p = np.split(lower, 2, axis=1)
        hi_n, hi_p = np.split(upper, 2, axis=1)
        cmin_n, cmin_p = np.split(contrast[0], 2)
        cmax_n, cmax_p = np.split(contrast[1], 2)
        pair_lo = credit(lo_p[0, :, None], hi_n[0]) - credit(hi_p[1, :, None], lo_n[1])
        pair_hi = credit(hi_p[0, :, None], lo_n[0]) - credit(lo_p[1, :, None], hi_n[1])
        np.testing.assert_allclose([pair_lo.mean(), pair_hi.mean()], box, atol=1e-14, rtol=0)
        pair_lo[(cmin_p[:, None] >= cmax_n) & (pair_lo < 0)] = 0
        pair_hi[(cmax_p[:, None] <= cmin_n) & (pair_hi > 0)] = 0
        if np.any(pair_lo > pair_hi):
            raise ValueError("Inconsistent order bounds")
        gap_lo, gap_hi = pair_lo.mean(), pair_hi.mean()
        budget = target_budget(base, pair_lo, pair_hi)
    return low, high, box, gap_lo, gap_hi, budget


def load_pair(root, index, seed):
    split = root / "splits.csv"
    stem = f"{NAMES[index]}-{seed}"
    scorers = []
    for model in MODELS:
        folder = root / model
        export = folder / "exports" / f"{stem}.npz"
        record = json.loads((folder / "runs" / f"{stem}.json").read_text())
        if record["smoke"] or record["reused"] or record["split_sha256"] != digest(split):
            raise ValueError(f"Unexpected fit or split for {export}")
        if digest(export) != record["export_sha256"]:
            raise ValueError(f"Changed export {export}")
        with np.load(export) as data:
            if not scorers:
                ids = data["graph_ids"]
                groups = roles_for(split, NAMES[index], seed, ids)
                train, _, _, id_pool, neg, ood_pool, pos = groups
                if len(pos) != len(neg) or len(ood_pool) != len(id_pool):
                    raise ValueError("Expected matched pool and target sizes")
                target = np.r_[neg, pos]
                pool = np.r_[id_pool, ood_pool]
                lookup = np.full(len(ids), -1)
                lookup[pool] = np.arange(len(pool))
                _, sample = new_panels(index, seed, groups)
                rng = np.random.default_rng([39173, index, seed])
                fresh = np.stack([replace_overlap(batch[0], batch[1], id_pool, rng)
                                  for batch in sample])
                draws = lookup[sample[:, 0]], lookup[fresh], lookup[sample[:, 3]]
            np.testing.assert_array_equal(ids, data["graph_ids"])
            np.testing.assert_array_equal(ids[train], data["train_ids"])
            kernel = kernels(*views(data), target, pool)
            scale = data["g_std"].item()
            if not np.isfinite(scale) or scale <= 0:
                raise ValueError("Invalid training scale")
            scorers.append((kernel, data["static_score"][target], data["g_mean"].item(), scale))
    return scorers, draws, len(id_pool)


def evaluate(scorers, panel):
    return np.stack([static + (graph_score(*kernel, panel) - mu) / sd
                     for kernel, static, mu, sd in scorers])


def enumerate_one(scorers, original, incoming, scores):
    """Exhaust all one-swap moves, tracking joint scores of extremizers.

    For each target keep six legal witnesses, minimizing and maximizing
    HGOOD, GOOD-D and their contrast. Initialize with the no-change option.
    """
    rows = np.arange(len(original))
    base = np.vstack([scores, scores[0] - scores[1]])
    extremes = np.stack([base, base])
    choices = np.broadcast_to(original, (*extremes.shape, B)).copy()
    prepared = []
    for kernel, static, mu, sd in scorers:
        live = panel_values(kernel, original)
        extra = panel_values(kernel, incoming)
        prepared.append((live, extra, static, kernel[2], mu, sd))
    for slot in range(B):
        candidates = []
        for live, extra, static, diag, mu, sd in prepared:
            terms = []
            for current, added in zip(live, extra, strict=True):
                kept = np.delete(current, slot, axis=1).sum(axis=1)
                terms.append(np.log(kept[:, None] + added))
            dynamic = 0.5 * (terms[0] + terms[1]) - diag[:, None]
            candidates.append(static[:, None] + (dynamic - mu) / sd)
        candidates.append(candidates[0] - candidates[1])
        for j, values in enumerate(candidates):
            for direction, select in enumerate((np.argmin, np.argmax)):
                column = select(values, axis=1)
                candidate = values[rows, column]
                current = extremes[direction, j]
                better = candidate > current if direction else candidate < current
                current[better] = candidate[better]
                selected = choices[direction, j]
                selected[better] = original[better]
                selected[better, slot] = incoming[rows[better], column[better]]

    # Recompute each witness from the original scoring routine for both
    # methods. The optimizer shares each target's choices across methods.
    witnesses = []
    for direction in range(2):
        for objective in range(3):
            first, second = choices[direction, objective], choices[1-direction, objective]
            selected = np.concatenate([np.split(first, 2)[0], np.split(second, 2)[1]])
            if np.any(np.sum(selected != original, axis=1) > 1):
                raise ValueError("Infeasible single-swap witness")
            values = evaluate(scorers, selected)
            score = values[objective] if objective < 2 else values[0]-values[1]
            expected = np.r_[np.split(extremes[direction, objective], 2)[0],
                             np.split(extremes[1-direction, objective], 2)[1]]
            np.testing.assert_allclose(score, expected, rtol=0, atol=GUARD)
            witnesses.append(areas(values))
    # As in the single-decision replay, expand floating-point endpoints.
    return extremes[0] - GUARD, extremes[1] + GUARD, np.asarray(witnesses)


def run_draw(scorers, panel, other, pool_size, arm, base):
    if (panel.min() < 0 or panel.max() >= pool_size or
            other.min() < 0 or other.max() >= 2*pool_size):
        raise ValueError("Panel outside test pool")
    complete = np.c_[panel, other]
    if np.any(np.diff(np.sort(complete, axis=1), axis=1) == 0):
        raise ValueError("Expected disjoint panels with unique companions")
    if arm == "ood":
        candidates = np.arange(pool_size, 2*pool_size)
        incoming = np.broadcast_to(candidates, (len(panel), pool_size))
    else:
        eligible = np.ones((len(panel), pool_size), dtype=bool)
        np.put_along_axis(eligible, panel, False, axis=1)
        incoming = np.nonzero(eligible)[1].reshape(len(panel), -1)
    if not np.all((other >= pool_size) == (arm == "ood")):
        raise ValueError("Replacements from incorrect source")
    boxes = []
    for kernel, static, mu, sd in scorers:
        live = panel_values(kernel, panel)
        extra = panel_values(kernel, incoming)
        offset = static - (kernel[2] + mu) / sd
        boxes.append(bounds(live, offset, sd, extra))
    boxes = np.array(boxes)
    exact_lo, exact_hi, optimized = enumerate_one(scorers, panel, incoming, base)
    if (np.any(exact_lo[:2] < boxes[:, 0, :, 0]-GUARD) or
            np.any(exact_hi[:2] > boxes[:, 1, :, 0]+GUARD)):
        raise ValueError("Enumerated one-swap extrema outside analytic bounds")
    original = areas(base)
    steps = [original]
    for k in range(1, B+1):
        fixed = np.c_[other[:, :k], panel[:, k:]]
        score = evaluate(scorers, fixed)
        steps.append(areas(score))
        lo, hi = boxes[:, 0, :, k-1], boxes[:, 1, :, k-1]
        if np.any(score < lo) or np.any(score > hi):
            raise ValueError("Feasible score outside interval")
        if k not in RADII:
            continue
        if k == 1:
            lo, hi = exact_lo[:2], exact_hi[:2]
            if np.any(score < lo) or np.any(score > hi):
                raise ValueError("One-swap score outside enumerated interval")
            contrast = exact_lo[2], exact_hi[2]
        else:
            contrast = None
        low, high, box, gap_lo, gap_hi, budget = intervals(lo, hi, base, contrast)
        feasible = np.vstack([steps, optimized])
        diffs = feasible[:, 0] - feasible[:, 1]
        if (np.any(feasible < low) or np.any(feasible > high) or
                diffs.min() < gap_lo - 1e-14 or diffs.max() > gap_hi + 1e-14):
            raise ValueError("Paired AUROC witness outside bounds")
        row = dict(k=k, hgood_lower=low[0], hgood_upper=high[0],
                   goodd_lower=low[1], goodd_upper=high[1],
                   box_gap_lower=box[0], box_gap_upper=box[1],
                   gap_lower=gap_lo, gap_upper=gap_hi,
                   witness_lower=diffs.min(), witness_upper=diffs.max(),
                   start_gap=original[0]-original[1], path_gap=diffs[k],
                   start_hgood=original[0], start_goodd=original[1],
                   path_hgood=steps[k][0], path_goodd=steps[k][1])
        yield row, budget


def budget_record(pair, seed, arm, curves):
    """Certify the sign of a fit's mean gap over all its matched draws."""
    n = curves[0].shape[1]-1
    lower, upper = np.sum(curves, axis=0)
    fixed = (lower > 0) | (upper < 0)
    if np.any(np.diff(fixed.astype(int)) > 0):
        raise ValueError("Budget bounds are not nested")
    certified = np.flatnonzero(fixed)
    row = dict(pair=pair, seed=seed, arm=arm, targets=n,
               max_certified_targets=int(certified[-1]) if certified.size else -1)
    for label, b in (("one", 1), ("pct1", n//100), ("pct5", n//20), ("all", n)):
        row[f"{label}_lower"] = lower[b] / (len(curves)*(n//2)**2)
        row[f"{label}_upper"] = upper[b] / (len(curves)*(n//2)**2)
        row[f"{label}_certified"] = int(fixed[b])
    return row


def aggregate(records, fields):
    groups = defaultdict(list)
    for row in records:
        groups[tuple(row[name] for name in fields)].append(row)
    for key, subset in groups.items():
        result = dict(zip(fields, key))
        for name in subset[0]:
            if name not in ("pair", "seed", "repeat", "arm", "k"):
                result[name] = np.mean([r[name] for r in subset])
        yield result


def main(root, output):
    with (root / "ranks/per_draw.csv").open() as source:
        archive = {(r["pair"], int(r["seed"]), r["panel"], int(r["repeat"])):
                   np.array([float(r[f"{model}_auroc"]) for model in MODELS])
                   for r in csv.DictReader(source)}
    records = []
    checks = []
    budgets = []
    for index, pair in enumerate(NAMES):
        for seed in ALL_SEEDS:
            scorers, draws, size = load_pair(root, index, seed)
            count = 0
            curves = defaultdict(list)
            for repeat, (original, fresh, ood) in enumerate(zip(*draws, strict=True)):
                base = evaluate(scorers, original)
                for name, scores in (("id", base), ("ood", evaluate(scorers, ood))):
                    np.testing.assert_allclose(areas(scores), archive[pair, seed, name, repeat],
                                               rtol=0, atol=1e-14)
                for arm, other in (("id", fresh), ("ood", ood)):
                    for row, budget in run_draw(scorers, original, other, size, arm, base):
                        records.append(dict(pair=pair, seed=seed, repeat=repeat, arm=arm, **row))
                        if budget is not None:
                            curves[arm].append(budget)
                count += len(original)
            for arm, values in curves.items():
                if len(values) != REPEATS:
                    raise ValueError("Missing one-swap budget curve")
                budgets.append(budget_record(pair, seed, arm, values))
            checks.append(dict(pair=pair, seed=seed, target_draws=count,
                               one_swap_moves=count*B*(2*size-B),
                               fixed_path_score_checks=count*B*2*len(MODELS)))
            print(pair, seed, "verified", count, "target draws", flush=True)
    by_fit = list(aggregate(records, ("pair", "seed", "arm", "k")))
    summary = list(aggregate(by_fit, ("pair", "arm", "k")))
    for row in summary:
        fits = [fit for fit in by_fit if all(fit[f] == row[f] for f in ("pair", "arm", "k"))]
        row["fits"] = len(fits)
        row["order_certified"] = sum(int(f["gap_lower"] > 0 or f["gap_upper"] < 0) for f in fits)
        row["order_reversible"] = sum(int(f["witness_lower"] < 0 < f["witness_upper"]) for f in fits)
        row["path_reversals"] = sum(int(f["start_gap"]*f["path_gap"] < 0) for f in fits)
    output.mkdir(parents=True, exist_ok=True)
    save_csv(output / "per_draw.csv", records)
    save_csv(output / "per_fit.csv", by_fit)
    save_csv(output / "summary.csv", summary)
    save_csv(output / "checks.csv", checks)
    save_csv(output / "target_budget.csv", budgets)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--multiseed", type=Path, default=ROOT / "results/multiseed")
    parser.add_argument("--output", type=Path, default=ROOT / "rerun/rank-certification")
    args = parser.parse_args()
    main(args.multiseed, args.output)
