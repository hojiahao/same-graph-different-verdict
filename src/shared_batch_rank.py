"""Exact HGOOD versus GOOD-D AUROC range for one exchange of batch members."""
import argparse
import csv
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from multiseed import ALL_SEEDS, MODELS, NAMES, digest
from ranking_banks import metrics, views
from run import ROOT, graph_score, kernels, save_csv

SIZE = 16
SALT = 391407


def prepare(split, output):
    """Write a fixed permutation for each split before reading any predictions."""
    roles = defaultdict(lambda: defaultdict(list))
    with split.open() as source:
        for row in csv.DictReader(source):
            roles[row["pair"], int(row["seed"])][row["role"]].append(row["graph"])
    plans = []
    for index, pair in enumerate(NAMES):
        for seed in ALL_SEEDS:
            group = roles[pair, seed]
            neg, pos = group["test_ID"], group["test_OOD"]
            n = len(neg) + len(pos)
            if not neg or len(neg) != len(pos) or n % SIZE == 1:
                raise ValueError("Expected balanced targets with no singleton batch")
            rng = np.random.Generator(np.random.PCG64([SALT, index, seed]))
            order = rng.permutation(n)
            plans.append(dict(pair=pair, seed=seed, index=index, salt=SALT,
                              order=" ".join(map(str, order))))
    output.mkdir(parents=True, exist_ok=True)
    save_csv(output / "partitions.csv", plans)
    return roles


def load_models(root, pair, seed, group, split_hash):
    scorers = []
    stem = f"{pair}-{seed}"
    for model in MODELS:
        folder = root / model
        export = folder / "exports" / f"{stem}.npz"
        record = json.loads((folder / "runs" / f"{stem}.json").read_text())
        if record["reused"] or record["smoke"] or record["split_sha256"] != split_hash:
            raise ValueError(f"Unexpected fit or split for {export}")
        if record["export_sha256"] != digest(export):
            raise ValueError(f"Changed model export {export}")
        with np.load(export) as data:
            ids = {g: i for i, g in enumerate(data["graph_ids"])}
            np.testing.assert_array_equal(data["train_ids"], group["train"])
            target = np.array([ids[g] for g in group["test_ID"] + group["test_OOD"]])
            if np.unique(target).size != len(target) or set(group["train"]).intersection(
                    group["test_ID"] + group["test_OOD"]):
                raise ValueError("Targets must be unique and held out")
            matrix = kernels(*views(data), target, target)
            scale = data["g_std"].item()
            if not np.isfinite(scale) or scale <= 0:
                raise ValueError("Invalid contrast scale")
            scorers.append((matrix, data["static_score"][target], data["g_mean"].item(), scale))
    return scorers


def rescore(scorer, order):
    """Full reference evaluation, also used to verify both gap extremizers."""
    (forward, reverse, diag), static, mean, scale = scorer
    terms = np.empty(len(order))
    for start in range(0, len(order), SIZE):
        batch = order[start:start+SIZE]
        peers = np.stack([np.delete(batch, j) for j in range(len(batch))])
        terms[batch] = graph_score(forward[batch], reverse[batch], diag[batch], peers)
    return static + (terms - mean)/scale


def selectors():
    """For each exchange and original target, list its 15 new companion indices."""
    size = 2*SIZE
    left, right = np.indices((SIZE, SIZE)).reshape(2, -1)
    right += SIZE
    rows = np.arange(len(left))
    swapped = np.tile(np.arange(size), (len(left), 1))
    swapped[rows, left] = right
    swapped[rows, right] = left
    groups = np.arange(size) // SIZE
    peers = np.stack([np.flatnonzero((groups == groups[j]) & (np.arange(size) != j))
                      for j in range(size)])
    # An exchange is its own inverse. swapped[:,j] gives the new position
    # of target j, and swapped[:,peers] maps the positions back to targets.
    neighbors = swapped[rows[:, None, None], peers[swapped]]
    lookup = neighbors + size * np.arange(size)[None, :, None]
    return left, right-SIZE, lookup


def changed_scores(scorer, block, lookup):
    (forward, reverse, diag), static, mean, scale = scorer
    terms = []
    for matrix in (forward, reverse):
        flat = matrix[np.ix_(block, block)].ravel()
        terms.append(np.log(flat[lookup].sum(axis=-1)))
    contrast = 0.5 * (terms[0] + terms[1]) - diag[block]
    updated = static[block] + (contrast - mean)/scale
    if not np.isfinite(updated).all():
        raise ValueError("Nonfinite batch score")
    return updated


def twice_credit(positive, negative):
    """Number of strict wins times two plus ties, summed over positives."""
    ordered = np.sort(negative)
    left = np.searchsorted(ordered, positive, side="left")
    right = np.searchsorted(ordered, positive, side="right")
    return (left + right).sum(axis=-1)


def changed_areas(original, y, block, updated):
    # Decompose the numerator into four disjoint classes of target pairs.
    outside = np.ones(len(y), dtype=bool)
    outside[block] = False
    pos, neg = original[outside & y], original[outside & ~y]
    local_pos, local_neg = updated[:, y[block]], updated[:, ~y[block]]
    fixed = twice_credit(pos, neg)
    cross = twice_credit(local_pos, neg) + twice_credit(-local_neg, -pos)
    x, z = local_pos[:, :, None], local_neg[:, None, :]
    within = (x > z).sum(axis=(1, 2)) + (x >= z).sum(axis=(1, 2))
    return fixed + cross + within


def analyze(pair, seed, order, scorers, moves):
    n = len(order)
    np.testing.assert_array_equal(np.sort(order), np.arange(n))
    full = n // SIZE
    y = np.arange(n) >= n//2
    denominator = 2 * int(y.sum()) * int((~y).sum())
    base = [rescore(scorer, order) for scorer in scorers]
    initial = np.array([twice_credit(s[y], s[~y]) for s in base])
    gap = int(initial[0] - initial[1])
    left, right, lookup = moves
    low = high = gap
    low_move = high_move = (-1, -1)
    reversals = ties = tested = 0
    for i, j in combinations(range(full), 2):
        first, second = i*SIZE, j*SIZE
        block = np.r_[order[first:first+SIZE], order[second:second+SIZE]]
        results = []
        for scorer, score in zip(scorers, base, strict=True):
            new = changed_scores(scorer, block, lookup)
            results.append(changed_areas(score, y, block, new))
        gaps = results[0] - results[1]
        tested += len(gaps)
        reversals += int(np.count_nonzero(gaps * gap < 0))
        ties += int(np.count_nonzero(gaps == 0))
        a, b = int(gaps.argmin()), int(gaps.argmax())
        if gaps[a] < low:
            low, low_move = int(gaps[a]), (first+left[a], second+right[a])
        if gaps[b] > high:
            high, high_move = int(gaps[b]), (first+left[b], second+right[b])
    if tested != full*(full-1)//2 * SIZE**2:
        raise ValueError("Incomplete enumeration")

    for (a, b), expected in (((-1, -1), gap), (low_move, low), (high_move, high)):
        changed = order.copy()
        if a >= 0:
            if a//SIZE == b//SIZE or b//SIZE >= full:
                raise ValueError("Invalid extremizer")
            changed[a], changed[b] = order[b], order[a]
        values = [metrics(rescore(scorer, changed), 0, y, ~y)["auroc"] for scorer in scorers]
        np.testing.assert_allclose(values[0]-values[1], expected/denominator, atol=1e-14, rtol=0)
    return dict(pair=pair, seed=seed, targets=n, full_batches=full, partial=n % SIZE,
                exchanges=tested, reversals=reversals, ties=ties,
                hgood=initial[0]/denominator, goodd=initial[1]/denominator,
                gap=gap/denominator, minimum=low/denominator, maximum=high/denominator,
                min_first=low_move[0], min_second=low_move[1],
                max_first=high_move[0], max_second=high_move[1])


def main(root, output):
    split = root / "splits.csv"
    split_hash = digest(split)
    roles = prepare(split, output)
    moves = selectors()
    rows = []
    with (output / "partitions.csv").open() as source:
        for row in csv.DictReader(source):
            pair, seed = row["pair"], int(row["seed"])
            order = np.fromstring(row["order"], dtype=int, sep=" ")
            models = load_models(root, pair, seed, roles[pair, seed], split_hash)
            result = analyze(pair, seed, order, models, moves)
            del models
            rows.append(result)
            print(pair, seed, result["exchanges"], "exchanges,", result["reversals"],
                  "strict reversals", flush=True)
    summaries = []
    for pair in NAMES:
        fits = [r for r in rows if r["pair"] == pair]
        summaries.append(dict(pair=pair, fits=len(fits),
                              reversible_fits=sum(r["reversals"] > 0 for r in fits),
                              **{key: sum(r[key] for r in fits)
                                 for key in ("exchanges", "reversals", "ties")},
                              **{key: np.mean([r[key] for r in fits])
                                 for key in ("gap", "minimum", "maximum")}))
    save_csv(output / "per_fit.csv", rows)
    save_csv(output / "summary.csv", summaries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--multiseed", type=Path, default=ROOT / "results/multiseed")
    parser.add_argument("--output", type=Path, default=ROOT / "rerun/shared-batch-rank")
    args = parser.parse_args()
    main(args.multiseed, args.output)
