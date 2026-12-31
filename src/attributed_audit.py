"""Replay the fixed B16 source switches on the exported attributed HGOOD fits.

Run python -B src/attributed_audit.py after fitting both pairs. No GPU,
PyTorch or RDKit is required to replay the paired decisions. All rates
and AUROC/AP are fractions. Paired comparisons share targets and cutoffs.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from attributed import FILES, OUT, PAIRS
from multiseed import digest
from normalization_audit import new_panels, replace_overlap
from panel_response import roles_for
from ranking_banks import metrics, views
from run import REPEATS, SEEDS, graph_score, kernels, parts, save_csv, threshold


def read_catalog(folder, pair):
    data = json.loads((folder / "manifest.json").read_text())
    with (folder / "molecules.csv").open() as f:
        rows = list(csv.DictReader(f))
    ids = np.array([r["graph"] for r in rows])
    sizes = []
    for name in pair.split("-"):
        if tuple(data["files"][name]) != FILES[name]:
            raise ValueError(f"Source mismatch: {name}")
        counts = data["sources"][name]
        hits = [r["identity"] for r in rows if r["graph"].startswith(name + ":")]
        if sorted(hits) != hits or len(hits) != min(4096, counts["unique"] - counts["overlap"]):
            raise ValueError(f"Incorrect sample: {name}")
        sizes.append(len(hits))
    if len(set(ids)) != len(ids) or len({r["identity"] for r in rows}) != len(ids):
        raise ValueError(f"Duplicate graph or molecular identity: {pair}")
    return ids, sizes


def replay(folder, pair, seed, ids, sizes, index):
    with np.load(folder / f"vectors-{seed}.npz") as data:
        if data["checkpoint_sha256"].item() != digest(folder / f"fit-{seed}.pt"):
            raise ValueError("Checkpoint digest mismatch")
        names = data["graph_ids"]
        sample = roles_for(folder / "splits.csv", pair, seed, names)
        for group, positions in zip(sample, parts(*sizes, seed), strict=True):
            np.testing.assert_array_equal(names[group], ids[positions])
        train, calibration, _, id_pool, test_id, _, test_ood = sample
        np.testing.assert_array_equal(names[train], data["train_ids"])
        vectors, static = views(data), data["static_score"]
        mu, sd = data["g_mean"].item(), data["g_std"].item()
    with (folder / f"fit-{seed}.history.csv").open() as f:
        history = list(csv.DictReader(f))
    if [int(row["epoch"]) for row in history] != list(range(1, 41)) or not sd > 0:
        raise ValueError("Incomplete training or invalid scale")
    cp, panels = new_panels(index, seed, sample)
    rng = np.random.default_rng([39173, index, seed])
    disjoint = np.stack([replace_overlap(a, b, id_pool, rng) for a, b, *_ in panels])
    if (panels[:, 0, :, :, None] == disjoint[:, :, None, :]).any():
        raise ValueError("Disjoint control overlaps reference")
    if (np.diff(np.sort(disjoint, axis=-1), axis=-1) == 0).any():
        raise ValueError("Duplicate graph in disjoint panel")

    target = np.r_[test_id, test_ood]
    y = np.isin(target, test_ood).astype(int)
    all_rows = np.arange(len(names))
    cal = graph_score(*kernels(*vectors, calibration, all_rows), cp)
    cutoff = threshold(static[calibration] + (cal - mu) / sd)
    if not np.isfinite(cutoff):
        raise ValueError("Nonfinite calibration cutoff")
    kernel = kernels(*vectors, target, all_rows)
    raw = {}
    for arm, batches in (("id", panels[:, 0]), ("independent", panels[:, 1]),
                         ("disjoint", disjoint), ("ood", panels[:, 3])):
        term = np.stack([graph_score(*kernel, batch) for batch in batches])
        raw[arm] = static[target] + (term - mu) / sd
    np.savez_compressed(folder / f"scores-{seed}.npz", graphs=names[target], labels=y,
                        cutoff=cutoff, panel_seed_index=index, **raw)
    rows = []
    for rep in range(REPEATS):
        row = dict(pair=pair, seed=seed, repeat=rep, calibration=len(cal), cutoff=cutoff,
                   n_id=len(test_id), n_ood=len(test_ood))
        left = raw["id"][rep] > cutoff
        for arm, scores in raw.items():
            current = metrics(scores[rep], cutoff, y, 1 - y)
            row.update({f"{arm}_{key}": value for key, value in current.items()})
            if arm != "id":
                right = scores[rep] > cutoff
                row[f"{arm}_flip"] = np.mean(left != right)
        for arm in ("independent", "disjoint"):
            row[f"excess_{arm}"] = row["ood_flip"] - row[f"{arm}_flip"]
        for metric in ("auroc", "ap", "fpr", "recall"):
            row[f"delta_{metric}"] = row[f"ood_{metric}"] - row[f"id_{metric}"]
        rows.append(row)
    return rows


def main(output, pairs):
    totals = []
    for pair in pairs:
        folder = output / pair
        ids, sizes = read_catalog(folder, pair)
        all_rows = []
        # The three TU pairs use indices 0--2 and the social pair uses 3.
        for seed in SEEDS:
            all_rows.extend(replay(folder, pair, seed, ids, sizes, 4 + PAIRS.index(pair)))
        save_csv(folder / "repeats.csv", all_rows)
        for seed in [*SEEDS, "mean"]:
            runs = [r for r in all_rows if seed == "mean" or r["seed"] == seed]
            summary = {k: np.mean([r[k] for r in runs]) for k in runs[0]
                       if k not in ("pair", "seed", "repeat", "cutoff")}
            totals.append(dict(pair=pair, seed=seed, **summary))
            print(pair, seed, "source/independent/disjoint",
                  *(round(float(summary[k + "_flip"]), 6) for k in ("ood", "independent", "disjoint")))
    if tuple(pairs) == PAIRS:
        save_csv(output / "summary.csv", totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--pairs", choices=PAIRS, nargs="+", default=PAIRS)
    args = parser.parse_args()
    main(args.output, args.pairs)
