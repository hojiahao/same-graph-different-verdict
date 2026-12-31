"""Replay HGOOD panels, ablations and k-replacement bounds on matched splits."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from full_ablation import read_scores
from paired_auroc import weights
from ranking_banks import H200, SPLIT, metrics, views
from run import PAIRS, REPEATS, ROOT, SEEDS, TEMPERATURE, graph_score, kernels, save_csv, threshold

DATA = H200 / "hgood"
FOLLOW = DATA / "followup/results"
B = 15
GUARD = 1e-10
RADII = (1, 2, 3, 7, 15)
ARMS = ("id", "id2", "ood")


def bounds(values, offset, sd, eligible=None):
    """Score bounds for every radius 1..15, including the unmodified panel.

    In each direction, the most negative j-swap change removes the j largest
    terms and adds the j smallest eligible terms. After combining directions,
    minimize over j <= k. The upper bound is symmetric. The two directions
    can be extremized separately, so these bounds need not be attainable.
    """
    lower, upper = [], []
    for i, live in enumerate(values):
        ordered = np.sort(live, axis=-1)
        if eligible is None:
            # Only unit norms and the live panel are needed at inference.
            low, high = np.exp([-1 / TEMPERATURE, 1 / TEMPERATURE])
        else:
            pool = np.sort(eligible[i], axis=-1)
            if pool.shape[-1] < B:
                raise ValueError("Not enough possible replacements")
            low, high = pool[..., :B], pool[..., :-B-1:-1]
        # Sum the survivors directly to avoid subtracting nearly equal totals.
        retained_low = np.cumsum(ordered, axis=-1)[..., -2::-1]
        retained_high = np.cumsum(ordered[..., ::-1], axis=-1)[..., -2::-1]
        zero = np.zeros_like(ordered[..., :1])
        lo = (np.concatenate((retained_low, zero), axis=-1)
              + np.cumsum(np.broadcast_to(low, ordered.shape), axis=-1))
        hi = (np.concatenate((retained_high, zero), axis=-1)
              + np.cumsum(np.broadcast_to(high, ordered.shape), axis=-1))
        if np.any(lo <= 0) or not np.isfinite(hi).all():
            raise ValueError("Invalid kernel bounds")
        lower.append(np.log(lo))
        upper.append(np.log(hi))
    base = offset + 0.5 * sum(np.log(x.sum(axis=-1)) for x in values) / sd
    lo = offset[..., None] + 0.5 * sum(lower) / sd
    hi = offset[..., None] + 0.5 * sum(upper) / sd
    return (np.minimum.accumulate(np.minimum(base[..., None], lo), axis=-1) - GUARD,
            np.maximum.accumulate(np.maximum(base[..., None], hi), axis=-1) + GUARD)


def certified(interval, cutoff):
    lo, hi = interval
    return (lo > cutoff) | (hi <= cutoff)


def panel_values(kernel, panel):
    target = np.arange(panel.shape[-2])[:, None]
    return [x[target, panel] for x in kernel[:2]]


def verify_two(values, alternatives, offset, sd, bounds_pair, cutoff):
    """Enumerate all two-replacements for the first target of each class, draw 0."""
    count = 0
    for t in (0, len(offset) // 2):
        n = alternatives[0].shape[-1]
        a, b = np.triu_indices(n, k=1)
        sums = []
        for incoming in alternatives:
            choices = incoming[0, t] if incoming.ndim == 3 else incoming[t]
            sums.append(choices[a] + choices[b])
        lo, hi = (bound[0, t, 1] for bound in bounds_pair)
        for i, j in zip(*np.triu_indices(B, k=1), strict=True):
            remaining = [np.delete(v[0, t], (i, j)).sum() for v in values]
            scores = offset[t] + 0.5 * (np.log(remaining[0] + sums[0])
                                         + np.log(remaining[1] + sums[1])) / sd
            assert lo <= scores.min() <= scores.max() <= hi
            if lo > cutoff or hi <= cutoff:
                assert np.all((scores > cutoff) == (lo > cutoff))
            count += len(scores)
    return count


def replacement_draws(tag, count, n):
    """Match the ordered, nested disjoint samples in full_replacements.trial."""
    pair, seed = tag.rsplit("-", 1)
    rng = np.random.default_rng([120929, int(seed), sum(pair.encode())])
    same, other = [], []
    for _ in range(REPEATS):
        same.append(np.argsort(rng.random((count, n)), axis=1)[:, :2*B])
        other.append(np.argsort(rng.random((count, n)), axis=1)[:, :B] + n)
    old, fresh = np.split(np.asarray(same), 2, axis=-1)
    return old, fresh, np.asarray(other)


def replacements(tag, ids, targets, pools, kernel, offset, sd, cutoff, checks, archive):
    """Use the independent ID-base replacement experiment, not the primary draws."""
    n = len(pools) // 2
    old, fresh, ood = replacement_draws(tag, len(targets), n)
    counts = (0, 1, 3, 7, 15)
    if archive:
        with np.load(FOLLOW / "replacements" / f"{tag}.npz") as f:
            np.testing.assert_array_equal(f["target_ids"], ids[targets])
            np.testing.assert_array_equal(f["pool_ids"], ids[pools])
            np.testing.assert_allclose(f["cutoff"], cutoff, rtol=0, atol=GUARD)
            np.testing.assert_array_equal(f["id_panels"], np.concatenate((old, fresh), axis=-1))
            np.testing.assert_array_equal(f["ood_panels"], ood)
            np.testing.assert_array_equal(f["counts"], counts)
            scores = f["scores"]
    both = np.concatenate((old, fresh), axis=-1)
    assert both.min() >= 0 and both.max() < n and ood.min() >= n and ood.max() < 2*n
    for sample in (both, ood):
        assert np.all(np.diff(np.sort(sample, axis=-1), axis=-1) > 0)
    mask = np.ones((*old.shape[:-1], n), dtype=bool)
    np.put_along_axis(mask, old, False, axis=-1)
    same = [np.broadcast_to(x[:, :n], mask.shape)[mask].reshape(*mask.shape[:-1], n - B)
            for x in kernel[:2]]
    other = [x[:, n:] for x in kernel[:2]]
    live = panel_values(kernel, old)
    blind = bounds(live, offset, sd)
    status = {"blind": certified(blind, cutoff)}
    original = offset + 0.5 * sum(np.log(v.sum(axis=-1)) for v in live) / sd
    for arm, (name, eligible, panel) in enumerate((("id", same, fresh), ("ood", other, ood))):
        finite = bounds(live, offset, sd, eligible)
        checked = verify_two(live, eligible, offset, sd, finite, cutoff)
        checks.append(dict(fit=tag, source=name, exhaustive_two_panels=2, two_swaps=checked,
                           sampled_per_radius=original.size, radii="1 3 7 15"))
        status[name] = certified(finite, cutoff)
        assert np.all(~status["blind"] | status[name])
        # Recompute each archived replacement by summing the new panel from scratch.
        for i, k in enumerate(counts):
            new = np.concatenate((panel[..., :k], old[..., k:]), axis=-1)
            score = np.stack([graph_score(*kernel, p) for p in new]) / sd
            score += offset + kernel[2] / sd
            if archive:
                np.testing.assert_allclose(score, scores[:, i, arm], rtol=0, atol=GUARD)
            if k:
                for lo, hi in (blind, finite):
                    assert np.all((lo[..., k-1] <= score) & (score <= hi[..., k-1]))
                assert not np.any(status[name][..., k-1] & ((score > cutoff) != (original > cutoff)))
    for s in status.values():
        assert not np.any(s[..., 1:] & ~s[..., :-1])
    if archive:
        with (FOLLOW / "one-swap/summary.csv").open() as f:
            row = next(r for r in csv.DictReader(f) if f"{r['pair']}-{r['seed']}" == tag)
        for name in ("id", "ood"):
            assert status[name][..., 0].sum() == int(row[f"{name}_finite_certified"])
            assert status["blind"][..., 0].sum() == int(row[f"{name}_blind_certified"])
    for k in RADII:
        yield dict(k=k, trials=original.size,
                   **{name: int(s[..., k-1].sum()) for name, s in status.items()})


def coreset(vectors, train):
    """Farthest-first traversal on concatenated unit views; charge each Voronoi cell."""
    points = np.concatenate([v[train] for v in vectors], axis=1)
    nearest = np.full(len(train), np.inf)
    owners = np.zeros(len(train), dtype=int)
    center = np.argmin(np.sum((points - points.mean(axis=0))**2, axis=1))
    chosen = []
    for j in range(B):
        chosen.append(center)
        distance = np.sum((points - points[center])**2, axis=1)
        owners[distance < nearest] = j
        nearest = np.minimum(nearest, distance)
        center = np.argmax(nearest)
    if len(set(chosen)) != B:
        raise ValueError("Fewer than 15 distinct training embeddings")
    return train[chosen], np.bincount(owners, minlength=B) / len(train)


def margin_selection(live, cutoff, routed, rng):
    """Match fallback counts per repeat, using a label-independent tiebreaker."""
    distance = np.abs(live - cutoff)
    order = np.lexsort((rng.random(live.shape), distance), axis=-1)
    return np.argsort(order, axis=-1) < routed.sum(axis=-1, keepdims=True)


def run_fit(pair, seed, intervals, outcomes, allocations, checks, multiseed=None):
    tag = f"{pair}-{seed}"
    split = multiseed / "splits.csv" if multiseed else SPLIT
    base = multiseed / "hgood" if multiseed else DATA / "full"
    path = base / "exports" / f"{tag}.npz"
    replay = base / "replay"
    meta = json.loads((replay / f"{tag}-B16-summary.json").read_text())
    assert hashlib.sha256(path.read_bytes()).hexdigest() == meta["export_sha256"]
    if multiseed:
        run = json.loads((base / "runs" / f"{tag}.json").read_text())
        if run["smoke"] or run["reused"]:
            raise ValueError(f"Expected fresh, full fits for {tag}")
        assert run["split_sha256"] == hashlib.sha256(split.read_bytes()).hexdigest()
        assert run["export_sha256"] == meta["export_sha256"]
    with np.load(path) as d:
        ids, static, vectors = d["graph_ids"], d["static_score"], views(d)
        mu, sd = d["g_mean"].item(), d["g_std"].item()
        trained = d["train_ids"]
    assert sd > 0 and all(np.isfinite(v).all() for v in vectors)
    index = {g: i for i, g in enumerate(ids)}
    roles = defaultdict(list)
    with split.open() as f:
        for row in csv.DictReader(f):
            if row["pair"] == pair and int(row["seed"]) == seed:
                roles[row["role"]].append(index[row["graph"]])
    train, held = np.array(roles["train"]), np.array(roles["cal_peers"])
    pools = np.array(roles["test_ID_peers"] + roles["test_OOD_peers"])
    assert len(roles["test_ID_peers"]) == len(roles["test_OOD_peers"])
    np.testing.assert_array_equal(trained, ids[train])
    if multiseed:
        from normalization_audit import ROLES, new_panels
        ix = ["-".join(p) for p in PAIRS].index(pair)
        groups = [np.array(roles[k]) for k in ROLES]
        cal_peers, sample = new_panels(ix, seed, groups)
        cal = np.array(roles["calibration"])
        target = np.array(roles["test_ID"] + roles["test_OOD"])
        labels = np.isin(target, roles["test_OOD"]).astype(int)
        panels = sample[:, [0, 1, 3]]
    else:
        with np.load(H200 / "external/audit" / f"{tag}.raw.npz") as a:
            np.testing.assert_array_equal(a["graph_ids"], ids)
            assert list(a["arm"]) == list(ARMS)
            cal, cal_peers = a["cal"], a["cal_peers"]
            target, panels, labels = a["target"], a["peers"], a["labels"]
    np.testing.assert_array_equal(cal, roles["calibration"])
    np.testing.assert_array_equal(target, roles["test_ID"] + roles["test_OOD"])
    np.testing.assert_array_equal(labels, np.isin(target, roles["test_OOD"]))
    assert np.isin(cal_peers, held).all() and np.isin(panels, pools).all()
    disjoint = np.r_[train, held, cal, pools, target]
    assert len(np.unique(disjoint)) == len(disjoint)
    cal_term = graph_score(*kernels(*vectors, cal, np.arange(len(ids))), cal_peers)
    cutoff = threshold(static[cal] + (cal_term - mu) / sd)
    tk = kernels(*vectors, target, pools)
    offset = static[target] - (tk[2] + mu) / sd
    for row in replacements(tag, ids, target, pools, tk, offset, sd, cutoff, checks, not multiseed):
        intervals.append(dict(pair=pair, seed=seed, **row))

    # Primary target-panel trials. The gate reads the live contributions only.
    peers = np.full(len(ids), -1, dtype=int)
    peers[pools] = np.arange(len(pools))
    values = panel_values(tk, peers[panels].transpose(1, 0, 2, 3))
    graph = 0.5 * sum(np.log(x.sum(axis=-1)) for x in values) - tk[2]
    live = static[target] + (graph - mu) / sd
    archived = read_scores(replay / f"{tag}-B16-scores.csv.gz", ids[target].tolist(), labels.tolist())
    np.testing.assert_allclose(cutoff, meta["dynamic_threshold"], rtol=0, atol=GUARD)
    for i, arm in enumerate(ARMS):
        np.testing.assert_allclose(graph[i], archived[f"{arm}_graph"], rtol=0, atol=GUARD)
        np.testing.assert_allclose(live[i], archived[f"{arm}_full"], rtol=0, atol=GUARD)
    review = ~certified(bounds(values, offset, sd), cutoff)
    truth = labels.astype(bool)
    controls = {}

    def record(name, score, tau, cost, route=None):
        # The hybrid makes hard decisions using each branch's own cutoff.
        # It doesn't define a single cross-branch ranking.
        flags = score if route is not None else np.broadcast_to(score > tau, live.shape)
        row = dict(pair=pair, seed=seed, policy=name, cutoff=tau, bank_size=cost,
                   trials=flags[0].size, positives=truth.sum()*REPEATS,
                   switch=int((flags[0] != flags[2]).sum()), redraw=int((flags[0] != flags[1]).sum()))
        for i, source in ((0, "id"), (2, "ood")):
            row[f"{source}_tp"] = int(flags[i, :, truth].sum())
            row[f"{source}_fp"] = int(flags[i, :, ~truth].sum())
            row[f"{source}_reviews"] = int(route[i].sum()) if route is not None else 0
            if route is None:
                scores = score[i] if score.ndim == 3 else [score]
                m = [metrics(s, tau, labels, 1-labels) for s in scores]
                for key in ("auroc", "ap"):
                    row[f"{source}_{key}"] = np.mean([r[key] for r in m])
            else:
                row[f"{source}_auroc"] = row[f"{source}_ap"] = ""
        outcomes.append(row)
        controls[name] = flags

    record("live", live, cutoff, B)
    record("graph", graph, threshold(cal_term), B)
    record("s0", static[target], threshold(static[cal]), 0)
    centers, masses = coreset(vectors, train)
    fixed = {"frozen": np.array(roles["frozen_B16"]), "held": held, "coreset": centers, "full": train}
    for name, bank in fixed.items():
        w = masses if name == "coreset" else np.full(len(bank), 1 / len(bank))
        a, b, diag = kernels(*vectors, np.r_[cal, target], bank)
        contrast = 0.5 * (np.log(B * (a @ w)) + np.log(B * (b @ w))) - diag
        scores = static[np.r_[cal, target]] + (contrast - mu) / sd
        tau = threshold(scores[:len(cal)])
        if name == "frozen":
            np.testing.assert_allclose(scores[len(cal):], archived["frozen_full"][0], rtol=0, atol=GUARD)
            np.testing.assert_allclose(tau, archived["frozen_threshold"], rtol=0, atol=GUARD)
        record(name, scores[len(cal):], tau, len(bank))
        if name == "coreset":
            for gid, weight in zip(ids[bank], w, strict=True):
                allocations.append(dict(pair=pair, seed=seed, graph=gid, weight=weight))
    rng = np.random.default_rng([seed, 6142])
    for k in (1, 3):
        gate = review[..., k-1]
        matched = margin_selection(live, cutoff, gate, rng)
        assert np.array_equal(gate.sum(axis=-1), matched.sum(axis=-1))
        for policy, mask in (("cert", gate), ("margin", matched)):
            for bank in ("coreset", "full"):
                flags = np.where(mask, controls[bank], controls["live"])
                record(f"{policy}{k}_{bank}", flags, "", len(fixed[bank]), mask)
    return ids[target], truth, controls


def pooled(rows, groups):
    by_key = defaultdict(list)
    for row in rows:
        by_key[tuple(row[k] for k in groups)].append(row)
    for key, fits in by_key.items():
        result = dict(zip(groups, key))
        for metric in fits[0]:
            if metric in ("seed", "cutoff") or metric in groups:
                continue
            values = [r[metric] for r in fits]
            if metric.endswith(("_auroc", "_ap")):
                result[metric] = np.mean(values) if values[0] != "" else ""
            elif metric == "bank_size":
                assert len(set(values)) == 1
                result[metric] = values[0]
            else:
                result[metric] = sum(values)
        yield result


def differences(pair, fits, crossed=False):
    """Paired differences in percentage points, clustered by target across seeds."""
    rng = np.random.default_rng([20271231, *pair.encode()])
    groups = [[ids[truth == label] for ids, truth, _ in fits] for label in (0, 1)]
    sampling = [list(weights(rng, subset)) for subset in groups]
    if crossed:
        n = len(fits)
        fit_mass = rng.multinomial(n, np.full(n, 1 / n), size=len(sampling[0][0])) / n
    for alternative, baseline in (("cert1_coreset", "live"), ("cert1_coreset", "margin1_coreset"),
                                  ("cert1_coreset", "coreset"), ("cert1_full", "full"),
                                  ("s0", "live")):
        for arm, source in ((0, "id"), (2, "ood")):
            for label, metric in ((0, "fpr"), (1, "recall")):
                values, bootstrap = [], []
                for (_, truth, controls), mass in zip(fits, sampling[label], strict=True):
                    a = controls[alternative][arm, :, truth == label]
                    b = controls[baseline][arm, :, truth == label]
                    delta = (a.astype(float) - b).mean(axis=-1)
                    values.append(delta.mean())
                    bootstrap.append(mass @ delta)
                draws = (np.sum(np.asarray(bootstrap).T * fit_mass, axis=1) if crossed
                         else np.mean(bootstrap, axis=0))
                lo, hi = np.quantile(draws, [0.025, 0.975])
                yield dict(pair=pair, policy=alternative, baseline=baseline, panel=source, metric=metric,
                           delta_pp=100*np.mean(values), lower_pp=100*lo, upper_pp=100*hi)


def main(output, multiseed=None):
    intervals, outcomes, allocations, contrasts, checks = [], [], [], [], []
    seeds = SEEDS
    if multiseed:
        with (multiseed / "splits.csv").open() as f:
            seeds = sorted({int(r["seed"]) for r in csv.DictReader(f)})
    for names in PAIRS:
        pair = "-".join(names)
        fits = [run_fit(pair, seed, intervals, outcomes, allocations, checks, multiseed)
                for seed in seeds]
        contrasts.extend(differences(pair, fits, crossed=multiseed is not None))
    output.mkdir(parents=True, exist_ok=True)
    save_csv(output / "certificates.csv", list(pooled(intervals, ("pair", "k"))))
    save_csv(output / "certificates-by-fit.csv", intervals)
    save_csv(output / "policies.csv", list(pooled(outcomes, ("pair", "policy"))))
    save_csv(output / "policies-by-fit.csv", outcomes)
    save_csv(output / "representatives.csv", allocations)
    save_csv(output / "paired-intervals.csv", contrasts)
    save_csv(output / "verification.csv", checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--multiseed", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "rerun/swap-fallback")
    args = parser.parse_args()
    main(args.output, args.multiseed)
