"""Score the two frozen source contrasts. See results/external-shift/PROTOCOL.md."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

from external_shift_data import INDEX, ROLES, SEED, SIZES
from normalization_audit import new_panels, replace_overlap
from run import REPEATS, ROOT, auc, draw, fit_cca, graph_score, kernels, save_csv, threshold

sys.path.insert(0, str(ROOT / "experiments/structural-lof"))
from replay import lof_target

M = 15
OUT = ROOT / "results/external-shift"
PROTOCOL = "ff6848e418ca850f764ecf70471704184a0a67541974778576bf1288cd4facaf"


def matched_triples(sizes, left, right, rng):
    triples = []
    for n in np.intersect1d(sizes[left], sizes[right]):
        a = rng.permutation(left[sizes[left] == n])
        b = rng.permutation(right[sizes[right] == n])
        count = min(len(a) // 2, len(b))
        if count:
            triples.extend(zip(a[:count], a[count:2 * count], b[:count], strict=True))
    if len(triples) < M:
        raise ValueError("Fewer than 15 supported size triples")
    a, b, c = np.array(triples).T
    assert len(np.unique(triples)) == 3 * len(a)
    assert np.array_equal(sizes[a], sizes[b]) and np.array_equal(sizes[a], sizes[c])
    return a, b, c


def peer_sets(index, sizes, groups):
    train, _, _, left, neg, right, pos = groups
    count = len(neg) + len(pos)
    fixed = np.random.default_rng([SEED, index, M + 1]).choice(train, M, replace=False)
    calibration, panels = new_panels(index, SEED, groups)
    rng = np.random.default_rng([39173, index, SEED])
    separate = np.stack([replace_overlap(first, other, left, rng) for first, other in panels[:, :2]])
    arms = {"base": panels[:, 0], "independent": panels[:, 1], "switch": panels[:, 3],
            "disjoint": separate}
    control = np.random.default_rng([45671, index, SEED])
    match = np.random.default_rng([8912, index, SEED])
    a, b, c = matched_triples(sizes, left, right, match)
    for key in ("null", "size"):
        draws = []
        for _ in range(REPEATS):
            if key == "null":
                source, pseudo = np.split(control.permutation(left), 2)
                idx = control.permuted(draw(control, count, len(source), 2 * M), axis=1)
                f, d = np.split(source[idx], 2, axis=1)
                s = pseudo[draw(control, count, len(pseudo), M)]
            else:
                idx = draw(match, count, len(a), M)
                flip = match.random(idx.shape) < 0.5
                f, d = np.where(flip, a[idx], b[idx]), np.where(flip, b[idx], a[idx])
                s = c[idx]
            draws.append([f, d, s])
        draws = np.array(draws)
        for j, arm in enumerate(("base", "disjoint", "switch")):
            arms[key + "_" + arm] = draws[:, j]
    for prefix in ("", "null_", "size_"):
        test = np.concatenate([arms[prefix + arm] for arm in ("base", "disjoint", "switch")], axis=-1)
        if (np.diff(np.sort(test, axis=-1), axis=-1) == 0).any():
            raise ValueError("Overlapping peer identities")
    return fixed, calibration, arms, len(a)


def score_panels(detector, data, groups, fixed, cp, arms):
    train, cal, cal_pool, left, neg, right, pos = groups
    target = np.r_[neg, pos]
    if detector == "cca":
        za, zb, _ = fit_cca(data["a"], data["b"], train)
    else:
        x = data["a"]
        sd = x[train].std(axis=0)
        x = (x - x[train].mean(axis=0)) / np.where(sd > 1e-9, sd, 1.0)

    def scorer(ids, pool):
        # A compact lookup avoids materializing the distance matrix of all roles.
        local = np.full(len(data["n"]), -1)
        local[pool] = np.arange(len(pool))
        if detector == "cca":
            k = kernels(za, zb, ids, pool)
            return lambda peers: graph_score(*k, local[peers])
        relevant = np.r_[pool, ids]
        local[ids] = np.arange(len(pool), len(relevant))
        dist = cdist(x[relevant], x[relevant])
        return lambda peers: lof_target(dist, local[ids], local[peers])

    calibrate = scorer(cal, np.r_[cal_pool, fixed])
    live_cut = threshold(calibrate(cp))
    fixed_cut = threshold(calibrate(np.broadcast_to(fixed, cp.shape)))
    score = scorer(target, np.r_[left, right, fixed])
    bank = np.broadcast_to(fixed, (len(target), M))
    frozen = score(bank)
    flipped = np.count_nonzero((score(bank[:, ::-1]) > fixed_cut) != (frozen > fixed_cut))
    assert flipped == 0
    values = {name: np.stack([score(panel) for panel in panels]) for name, panels in arms.items()}
    values["fixed"] = frozen[None, :]
    assert all(np.isfinite(v).all() for v in values.values())
    return values, live_cut, fixed_cut, flipped


def summarize(values, labels, cutoff, bank_cut, index):
    row = dict(live_cutoff=cutoff, fixed_cutoff=bank_cut)
    for arm in ("base", "switch", "fixed"):
        scores = values[arm]
        decision = scores > (bank_cut if arm == "fixed" else cutoff)
        row[arm + "_auc"] = np.mean([auc(labels, s) for s in scores])
        row[arm + "_recall"] = decision[:, labels].mean()
        row[arm + "_fpr"] = decision[:, ~labels].mean()
    row["fixed_auc_diff"] = row["fixed_auc"] - (row["base_auc"] + row["switch_auc"]) / 2
    row["independent_flips"] = int(np.count_nonzero((values["base"] > cutoff)
                                                   != (values["independent"] > cutoff)))
    for prefix in ("", "size_", "null_"):
        d = values[prefix + "base"] > cutoff
        sw = d != (values[prefix + "switch"] > cutoff)
        dis = d != (values[prefix + "disjoint"] > cutoff)
        excess = sw.mean(axis=0) - dis.mean(axis=0)
        row[prefix + "switch_flips"] = int(sw.sum())
        row[prefix + "disjoint_flips"] = int(dis.sum())
        row[prefix + "excess_pp"] = 100 * excess.mean()
        rng = np.random.default_rng([824109, index])
        boot = np.zeros(5000)
        for group in (~labels, labels):
            subset = excess[group]
            for block in np.split(boot, 50):
                sample = rng.integers(len(subset), size=(len(block), len(subset)))
                block += 50 * subset[sample].mean(axis=1)
        row[prefix + "lo_pp"], row[prefix + "hi_pp"] = np.quantile(boot, [.025, .975])
    return row


def run(folder, out):
    if hashlib.sha256((OUT / "PROTOCOL.md").read_bytes()).hexdigest() != PROTOCOL:
        raise ValueError("Protocol mismatch")
    out.mkdir(exist_ok=True, parents=True)
    rows, predictions = [], []
    for name, index in INDEX.items():
        with np.load(folder / (name + "-views.npz")) as source:
            data = {key: source[key] for key in source.files}
        groups = [data[key] for key in ROLES]
        assert tuple(map(len, groups)) == SIZES
        assert len(np.unique(np.concatenate(groups))) == sum(SIZES)
        fixed, cp, arms, triples = peer_sets(index, data["n"], groups)
        target = np.r_[groups[4], groups[6]]
        labels = np.isin(target, groups[6])
        for detector in ("cca", "lof"):
            values, live_cut, fixed_cut, changes = score_panels(detector, data, groups, fixed, cp, arms)
            row = dict(collection=name, detector=detector, targets=len(labels), trials=len(labels) * REPEATS,
                       matched_triples=triples, fixed_order_changes=changes)
            row.update(summarize(values, labels, live_cut, fixed_cut, index))
            rows.append(row)
            np.savez_compressed(out / f"{name}-{detector}-scores.npz", target=target, positive=labels,
                                fixed_bank=fixed, live_cutoff=live_cut, fixed_cutoff=fixed_cut, **values)
            delta = row["fixed_auc_diff"]
            size = abs(row["excess_pp"])
            if name == "zinc":
                checks = {"abs_excess_below_5pp": size < 5, "abs_bank_auc_change_below_0.05": abs(delta) < .05}
            else:
                zinc = next(r for r in rows if r["collection"] == "zinc" and r["detector"] == detector)
                checks = {"abs_excess_at_least_5pp": size >= 5,
                          "abs_excess_larger_than_zinc": size > abs(zinc["excess_pp"])}
                if detector == "cca":
                    checks["bank_auc_lower"] = delta < 0
                else:
                    checks["bank_auc_higher"] = delta > 0
            for forecast, correct in checks.items():
                predictions.append(dict(collection=name, detector=detector, forecast=forecast, correct=int(correct)))
            print(name, detector, row["excess_pp"], flush=True)
    save_csv(out / "effects.csv", rows)
    save_csv(out / "forecast-checks.csv", predictions)
    paths = [Path(__file__), Path(__file__).with_name("external_shift_data.py"),
             ROOT / "src/run.py", ROOT / "src/normalization_audit.py",
             ROOT / "experiments/structural-lof/replay.py", OUT / "PROTOCOL.md",
             *(folder / f"{name}-views.npz" for name in INDEX)]
    manifest = dict(seed=SEED, index=INDEX, numpy=np.__version__,
                    sha256={path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--views", type=Path, default=OUT)
    parser.add_argument("--output", type=Path, default=ROOT / "rerun/external-shift")
    args = parser.parse_args()
    run(args.views, args.output)
