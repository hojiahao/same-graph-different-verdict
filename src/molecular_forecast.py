"""Freeze and test full-switch forecasts on new TU molecular graph sources."""
import argparse
import csv
from pathlib import Path

import numpy as np

from external_shift import peer_sets
from molecular_holdout import PAIRS, SEED, SIZES, SOURCE
from multiseed import digest
from normalization_audit import new_panels, replace_overlap
from ranking_banks import views
from run import ROOT, SEEDS, auc, fit_cca, graph_score, kernels, save_csv, threshold
from source_forecast import B, evaluate

GROUPS = np.split(np.arange(sum(SIZES)), np.cumsum(SIZES)[:-1])


def load_fit(folder, structure, index, model, seed):
    ids = structure[str(index)]
    if model == "cca":
        x, y, _ = fit_cca(structure["a"][ids], structure["b"][ids], GROUPS[0])
        return (x, y), np.zeros(len(ids)), 0., 1., GROUPS, digest(folder / "structural.npz")
    path = folder / f"{model}-{seed}.npz"
    with np.load(path) as data:
        np.testing.assert_array_equal(data["graph_ids"], structure["names"])
        vectors = views({key: data[key][ids] for key in ("g_f", "g_s")})
        offset = data["static_score"][ids]
        mean, scale = data["g_mean"].item(), data["g_std"].item()
    if not all(np.isfinite(x).all() for x in (*vectors, offset, mean, scale)) or scale <= 0:
        raise ValueError(f"Invalid transfer vectors for {path}")
    return vectors, offset, mean, scale, GROUPS, digest(path)


def prediction(fit, model, index, seed):
    # The panel randomization is shared by the network initializations.
    pair = "-".join(PAIRS[index])
    row = list(evaluate(model, pair, index, SEED, fit, False))[-1]
    assert row["k"] == B
    return dict(index=index, fit=seed, **row)


def intervention(index, sizes):
    if index != 25:
        try:
            _, cp, arms, count = peer_sets(index, sizes, GROUPS)
            return cp, {k: v for k, v in arms.items() if k not in
                        ("independent", "null_base", "null_switch", "null_disjoint")}, count
        except ValueError as e:
            if "Fewer than 15 supported" not in str(e):
                raise
    cp, panels = new_panels(index, SEED, GROUPS)
    rng = np.random.default_rng([39173, index, SEED])
    left = GROUPS[3]
    disjoint = np.stack([replace_overlap(base, other, left, rng) for base, other in panels[:, :2]])
    return cp, dict(base=panels[:, 0], disjoint=disjoint, switch=panels[:, 3]), 0


def outcomes(fit, cp, arms):
    vectors, offset, mean, scale, groups, _ = fit
    _, cal, _, _, neg, _, pos = groups
    targets = np.r_[neg, pos]
    labels = np.isin(targets, pos)
    all_ids = np.arange(len(offset))
    cal_term = graph_score(*kernels(*vectors, cal, all_ids), cp)
    cutoff = threshold(offset[cal] + (cal_term - mean) / scale)
    kernel = kernels(*vectors, targets, all_ids)
    flags, metrics = {}, {}
    for name, panels in arms.items():
        term = np.stack([graph_score(*kernel, p) for p in panels])
        scores = offset[targets] + (term - mean) / scale
        assert np.isfinite(scores).all()
        flags[name] = scores > cutoff
        if name in ("base", "switch"):
            metrics[name + "_auc"] = np.mean([auc(labels, s) for s in scores])
            metrics[name + "_recall"] = flags[name][:, labels].mean()
            metrics[name + "_fpr"] = flags[name][:, ~labels].mean()
    effects = {}
    for prefix in (["", "size_"] if "size_base" in arms else [""]):
        original = flags[prefix + "base"]
        switched = (original != flags[prefix + "switch"]).mean(axis=0)
        redraw = (original != flags[prefix + "disjoint"]).mean(axis=0)
        metrics[prefix + "switch_rate"] = switched.mean()
        metrics[prefix + "redraw_rate"] = redraw.mean()
        effects[prefix] = switched - redraw
    return metrics, effects


def interval(effect, index):
    rng = np.random.default_rng([824109, index])
    bootstrap = np.zeros(5000)
    for group in np.split(effect, 2):
        for block in np.split(bootstrap, 50):
            draw = rng.integers(len(group), size=(len(block), len(group)))
            block += 50 * group[draw].mean(axis=1)
    return np.quantile(bootstrap, [.025, .975])


def verify(saved, calculated):
    for old, new in zip(saved, calculated, strict=True):
        if set(old) != set(new):
            raise ValueError("Mismatched forecast columns")
        for field, value in new.items():
            if isinstance(value, str):
                if old[field] != value:
                    raise ValueError(f"Changed forecast input: {field}")
            else:
                np.testing.assert_allclose(float(old[field]), value, atol=1e-12, rtol=0)


def score(structure, model, predictions, fits):
    for index, (source, other) in PAIRS.items():
        selected = [r for r in predictions if r["index"] == index]
        cp, arms, count = intervention(index, structure["n"][structure[str(index)]])
        outputs = [outcomes(fit, cp, arms) for fit in fits[index]]
        row = dict(index=index, detector=model, source=source, other=other, fits=len(outputs),
                   targets=len(GROUPS[4])+len(GROUPS[6]), matched_triples=count)
        for field in ("predicted", "hard"):
            row[field + "_pp"] = 100 * np.mean([r[field] for r in selected])
        for field in outputs[0][0]:
            row[field] = np.mean([metrics[field] for metrics, _ in outputs])
        for prefix in outputs[0][1]:
            effect = np.mean([effects[prefix] for _, effects in outputs], axis=0)
            row[prefix+"excess_pp"] = 100 * effect.mean()
            row[prefix+"lo_pp"], row[prefix+"hi_pp"] = interval(effect, index)
        observed = row["excess_pp"]
        row["absolute_error_pp"] = abs(row["predicted_pp"] - observed)
        row["hard_error_pp"] = abs(row["hard_pp"] - observed)
        row["zero_error_pp"] = abs(observed)
        row["predicted_large"] = int(row["predicted_pp"] >= 5)
        row["observed_large"] = int(observed >= 5)
        yield row


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=["forecast", "evaluate"])
    cli.add_argument("--model", required=True, choices=["cca", "hgood", "goodd"])
    cli.add_argument("--inputs", type=Path, default=SOURCE)
    cli.add_argument("--output", type=Path, default=ROOT / "rerun/molecular-forecast")
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    forecast = args.output / f"{args.model}-predicted.csv"
    scored = args.output / f"{args.model}-observed.csv"
    if args.stage == "forecast" and (forecast.exists() or scored.exists()):
        cli.error("Use a fresh folder to preserve earlier forecasts")
    if args.stage == "evaluate" and not forecast.is_file():
        cli.error("Save the numerical forecast first")
    with np.load(args.inputs / "structural.npz") as data:
        structure = dict(data)
    fits, predictions = {}, []
    for index in PAIRS:
        fits[index] = []
        for seed in ([SEED] if args.model == "cca" else SEEDS):
            fit = load_fit(args.inputs, structure, index, args.model, seed)
            predictions.append(prediction(fit, args.model, index, seed))
            fits[index].append(fit)
    if args.stage == "forecast":
        save_csv(forecast, predictions)
        print(forecast, digest(forecast))
        return
    with forecast.open() as stream:
        verify(csv.DictReader(stream), predictions)
    rows = list(score(structure, args.model, predictions, fits))
    for row in rows:
        for field in rows[0]:
            row.setdefault(field, "")
    save_csv(scored, rows)
    print(scored, digest(scored))


if __name__ == "__main__":
    main()
