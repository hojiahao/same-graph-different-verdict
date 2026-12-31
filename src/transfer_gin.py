"""Replay frozen GIN transfers, optionally regenerating pooled vectors from raw archives."""
import argparse
import csv
import gzip
import json
import zipfile
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from external_shift import OUT as VIEWS, peer_sets, summarize
from external_shift_data import INDEX, ROLES, SEED, SIZES, social_split, zinc_split
from normalization_audit import new_panels
from one_class_gin import OUT as FITS, graph_arrays, score
from run import REPEATS, ROOT, SEEDS, auc, parts, save_csv, threshold

OUT = ROOT / "results/transfer-gin"
SOURCES = {"zinc": ("AIDS", "AIDS-DHFR", 0),
           "social": ("IMDB-BINARY", "IMDB-BINARY-REDDIT-BINARY", 3)}


def encode(sizes, edges, models):
    """Encode disconnected, undirected simple graphs with the archived degree GIN."""
    group = np.repeat(np.arange(len(sizes)), sizes)
    u, v = edges
    np.testing.assert_array_equal(group[u], group[v])
    keep = u != v
    adjacency = csr_matrix((np.ones(keep.sum(), np.float32), (u[keep], v[keep])),
                           shape=(len(group), len(group)))
    adjacency.data.fill(1)
    adjacency = adjacency.maximum(adjacency.T).tocsr()
    adjacency.sort_indices()
    degree = np.minimum(np.diff(adjacency.indptr), 15)
    pool = csr_matrix((np.ones(len(group), np.float32), (group, np.arange(len(group)))),
                      shape=(len(sizes), len(group)))
    results = {}
    for seed, fit in models.items():
        x = np.eye(16, dtype=np.float32)[degree]
        layers = []
        for i in range(2):
            x = x + adjacency @ x
            for j in (0, 2):
                x = x @ fit[f"{i}.{j}.weight"].T
                x[x < 0] *= .1
            layers.append(pool @ x)
        results[seed] = np.concatenate(layers, axis=1)
    return results


def read_external(folder, name):
    rng = np.random.default_rng([SEED, INDEX[name]])
    if name == "zinc":
        keys = ("train", "id_val", "id_test", "test")
        counts = (SIZES[0], sum(SIZES[1:3]), sum(SIZES[3:5]), sum(SIZES[5:]))
        with zipfile.ZipFile(folder / "GOODZINC.zip") as archive:
            for key, count in zip(keys, counts, strict=True):
                yield zinc_split(archive, key, count, rng)[:3]
    else:
        yield social_split(folder, "deezer_ego_nets", sum(SIZES[:5]), rng)
        yield social_split(folder, "twitch_egos", sum(SIZES[5:]), rng)


def project(folder, name, models, data):
    chunks = {seed: [] for seed in models}
    start = 0
    for ids, sizes, edges in read_external(folder, name):
        stop = start + len(ids)
        np.testing.assert_array_equal(ids, data["names"][start:stop])
        np.testing.assert_array_equal(sizes, data["n"][start:stop])
        for seed, pooled in encode(sizes, edges, models).items():
            chunks[seed].append(pooled)
        start = stop
    assert start == len(data["names"])
    return {seed: np.vstack(values) for seed, values in chunks.items()}


def state(pooled, fit):
    return pooled.astype(float), fit["head"].astype(float), fit["center"].astype(float)


def live(model, ids, panels):
    return np.stack([score(model, ids, np.column_stack((ids, p))) for p in panels])


def parity(source, pair, index, seed, pooled, fit):
    original = fit["embeddings"][:len(pooled)]
    diff = pooled.astype(float) - original
    rel = np.linalg.norm(diff) / np.linalg.norm(original)
    groups = parts(*fit["sizes"], seed)
    train, cal, _, _, ids, _, _ = groups
    np.testing.assert_array_equal(train, fit["train"])
    cp, panels = new_panels(index, seed, groups)
    with gzip.open(FITS / f"{pair}-{seed}-B16-scores.csv.gz", "rt") as stream:
        rows = [r for r in csv.DictReader(stream) if not int(r["ood_target"])]
    assert [r["graph"] for r in rows] == [f"{source}:{i+1}" for i in ids] * REPEATS
    result = dict(source=source, seed=seed, n_graphs=len(original),
                  pooled_relative_error=rel, pooled_max_abs=np.max(np.abs(diff)))
    if rel > 1e-4:
        raise ValueError("Pooled projection failed parity")
    for mode, field, cutkey in (("live", "id_full", "threshold"), ("fixed", "fixed", "fixed_threshold")):
        observed = np.array([float(r[field]) for r in rows])
        cut = float(rows[0][cutkey])
        for vectors in (original, pooled):
            model = state(vectors, fit)
            if mode == "live":
                pred = live(model, ids, panels[:, 0, :len(ids)]).ravel()
                cutoff = threshold(score(model, cal, np.column_stack((cal, cp))))
            else:
                pred = np.tile(score(model, ids, train), REPEATS)
                cutoff = threshold(score(model, cal, train))
            if vectors is original:
                np.testing.assert_allclose(pred, observed, rtol=1e-10, atol=1e-12)
                np.testing.assert_allclose(cutoff, cut, rtol=1e-10, atol=1e-12)
        changes = int(np.sum((pred > cutoff) != (observed > cut)))
        if changes > .001 * len(pred):
            raise ValueError("Reconstructed score decisions failed parity")
        result[mode + "_max_abs"] = np.max(np.abs(pred - observed))
        result[mode + "_threshold_abs"] = abs(cutoff - cut)
        result[mode + "_changes"] = changes
    result["id_trials_per_mode"] = len(rows)
    return result


def audit(name, seed, fit, pooled, groups, cp, arms, triples):
    _, cal, _, _, neg, _, pos = groups
    ids = np.r_[neg, pos]
    y = np.isin(ids, pos)
    training = fit["embeddings"][fit["train"]]
    model = state(np.vstack((pooled, training)), fit)
    fixed = np.arange(len(pooled), len(model[0]))
    cut = threshold(score(model, cal, np.column_stack((cal, cp))))
    fixed_cut = threshold(score(model, cal, fixed))
    values = {key: live(model, ids, panels) for key, panels in arms.items()}
    values["fixed"] = score(model, ids, fixed)[None, :]
    assert all(np.isfinite(v).all() for v in values.values())
    row = dict(collection=name, source=SOURCES[name][0], seed=seed, targets=len(y),
               trials=len(y)*REPEATS, matched_triples=triples, fixed_flips=0)
    row.update(summarize(values, y, cut, fixed_cut, INDEX[name]))
    disjoint = values["disjoint"]
    row["disjoint_auc"] = np.mean([auc(y, s) for s in disjoint])
    row["disjoint_recall"] = (disjoint[:, y] > cut).mean()
    row["disjoint_fpr"] = (disjoint[:, ~y] > cut).mean()
    paired = {}
    for prefix in ("", "size_", "null_"):
        base = values[prefix + "base"] > cut
        switch = (values[prefix + "switch"] > cut) != base
        redraw = (values[prefix + "disjoint"] > cut) != base
        row[prefix + "switch_risk"] = switch.mean()
        row[prefix + "disjoint_risk"] = redraw.mean()
        paired[prefix] = switch.mean(axis=0) - redraw.mean(axis=0)
    return row, paired


def aggregate(rows, effects):
    row = {key: rows[0][key] for key in ("collection", "source", "targets", "matched_triples")}
    row["fits"] = len(rows)
    for metric in rows[0]:
        if metric.endswith(("_risk", "_recall", "_fpr", "_auc", "_excess_pp", "excess_pp")):
            observations = [r[metric] for r in rows]
            row[metric] = np.mean(observations)
            row[metric + "_min"] = min(observations)
            row[metric + "_max"] = max(observations)
    for prefix in effects[0]:
        paired = np.mean([e[prefix] for e in effects], axis=0)
        np.testing.assert_allclose(100 * paired.mean(), row[prefix + "excess_pp"], atol=1e-10)
        rng = np.random.default_rng([824109, INDEX[row["collection"]]])
        boot = np.zeros(5000)
        for group in np.split(paired, 2):
            for block in np.split(boot, 50):
                indices = rng.integers(len(group), size=(len(block), len(group)))
                block += 50 * group[indices].mean(axis=1)
        row[prefix + "lo_pp"], row[prefix + "hi_pp"] = np.quantile(boot, [.025, .975])
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="Re-encode the original external graph archives")
    parser.add_argument("--tu", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "rerun/transfer-gin")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    rows, means, parity_rows = [], [], []
    for name, (source, pair, index) in SOURCES.items():
        with np.load(VIEWS / f"{name}-views.npz") as raw:
            data = {key: raw[key] for key in ("n", "names", *ROLES)}
        groups = [data[key] for key in ROLES]
        np.testing.assert_array_equal(np.concatenate(groups), np.arange(sum(SIZES)))
        assert tuple(map(len, groups)) == SIZES
        models = {}
        for seed in SEEDS:
            with np.load(FITS / f"{pair}-{seed}.npz") as fit:
                models[seed] = {k: fit[k] for k in fit.files}
        if args.data:
            checks = json.loads((FITS / "manifest.json").read_text())["archives"]
            group, u, v = graph_arrays(args.tu, source, checks[source])
            reference = encode(np.bincount(group), (u, v), models)
            for seed, fit in models.items():
                parity_rows.append(parity(source, pair, index, seed, reference[seed], fit))
            print(source, "checked", flush=True)
            pooled = project(args.data, name, models, data)
            np.savez_compressed(args.output / f"{name}-pooled.npz", names=data["names"],
                                **{f"seed_{k}": v for k, v in pooled.items()})
        else:
            with np.load(OUT / f"{name}-pooled.npz") as archive:
                np.testing.assert_array_equal(archive["names"], data["names"])
                pooled = {seed: archive[f"seed_{seed}"] for seed in SEEDS}
        _, cp, arms, triples = peer_sets(INDEX[name], data["n"], groups)
        effects = []
        for seed in SEEDS:
            row, paired = audit(name, seed, models[seed], pooled[seed], groups, cp, arms, triples)
            rows.append(row)
            effects.append(paired)
            print(name, seed, row["excess_pp"], flush=True)
        means.append(aggregate(rows[-len(SEEDS):], effects))
    save_csv(args.output / "effects.csv", rows)
    save_csv(args.output / "summary.csv", means)
    if args.data:
        save_csv(args.output / "source-parity.csv", parity_rows)


if __name__ == "__main__":
    main()
