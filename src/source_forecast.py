"""Predict matched source effects before scoring the replacement panels."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.special import ndtr

from multiseed import ALL_SEEDS, MODELS, NAMES, digest
from normalization_audit import new_panels, replace_overlap
from panel_response import roles_for
from ranking_banks import views
from run import ROOT, SEEDS, fit_cca, graph_score, kernels, save_csv, threshold
from swap_fallback import B, GUARD, RADII, bounds, certified, panel_values

DATA = ROOT / "results"
EXTERNAL = {"zinc": 11, "social": 12, "bgl": 13}
ATTRIBUTED = ("BACE-BBBP", "Tox21-HIV")
TEST_SEED = 17027


def external_fit(name):
    directory = "source-forecast" if name == "bgl" else "external-shift"
    path = DATA / directory / f"{name}-views.npz"
    with np.load(path) as z:
        groups = [z[k] for k in ("train", "cal", "cal_pool", "id_pool", "test_id",
                                  "ood_pool", "test_ood")]
        indices = np.concatenate(groups)
        if min(indices) < 0 or max(indices) >= len(z["a"]) or len(np.unique(indices)) != len(indices):
            raise ValueError("Invalid graph roles")
        # The log archive includes unused windows. Build kernels only on assigned rows.
        kept = np.unique(indices)
        groups = [np.searchsorted(kept, g) for g in groups]
        a, b, _ = fit_cca(z["a"][kept], z["b"][kept], groups[0])
    return (a, b), np.zeros(len(a)), 0., 1., groups, digest(path)


def archived_fit(model, name, seed):
    if name in ATTRIBUTED:
        base = DATA / "attributed" / name
        path = base / f"vectors-{seed}.npz"
    else:
        base = DATA / "multiseed"
        path = base / model / "exports" / f"{name}-{seed}.npz"
    with np.load(path) as z:
        groups = roles_for(base / "splits.csv", name, seed, z["graph_ids"])
        np.testing.assert_array_equal(z["train_ids"], z["graph_ids"][groups[0]])
        return (views(z), z["static_score"], z["g_mean"].item(),
                z["g_std"].item(), groups, digest(path))


def pool_stats(pair):
    """Two kernel contributions for one target come from the same companion."""
    f, s = pair
    n = f.shape[1]
    if n < B:
        raise ValueError("Not enough replacements")
    a, b = f.mean(axis=1), s.mean(axis=1)
    df, ds = f - a[:, None], s - b[:, None]
    cov = [(u*v).sum(axis=1)/(n-1) for u, v in ((df, df), (ds, ds), (df, ds))]
    return n, a, b, *cov


def alert_chance(stats, retained, k, offset, scale, cutoff):
    """Second-order location and first-order variance of the log score."""
    n, f, s, vf, vs, cov = stats
    x, y = retained[0] + k*f, retained[1] + k*s
    correction = k * (1 - k / n)
    raw = offset + .5 * (np.log(x) + np.log(y)) / scale
    trace = vf/x**2 + vs/y**2
    mean = raw - correction * trace / (4*scale)
    var = correction * np.maximum(0, trace + 2*cov/(x*y)) / (4*scale**2)
    prob = (mean > cutoff).astype(float)
    varied = var > 1e-24
    prob[varied] = ndtr((mean[varied]-cutoff) / np.sqrt(var[varied]))
    return prob, (raw > cutoff).astype(float)


def evaluate(model, name, index, seed, fit, reveal):
    vec, static, mu, scale, groups, sha = fit
    train, cal, _, left, neg, right, pos = groups
    cp, sample = new_panels(index, seed, groups)
    target = np.r_[neg, pos]
    n = len(target)
    assert len(neg) == len(pos) and scale > 0
    original = sample[:, 0]
    all_ids = np.arange(len(static))
    cal_term = graph_score(*kernels(*vec, cal, all_ids), cp)
    cutoff = threshold(static[cal] + (cal_term-mu)/scale)
    kernel = kernels(*vec, target, all_ids)
    offset = static[target] - (kernel[2] + mu)/scale
    order = np.random.default_rng([53083, index, seed])
    first = order.permuted(original, axis=-1)
    if reveal:
        rng = np.random.default_rng([39173, index, seed])
        disjoint = np.stack([replace_overlap(c, r, left, rng) for c, r in sample[:, :2]])
        changed = [order.permuted(arr, axis=-1) for arr in (disjoint, sample[:, 3])]
        bank = np.random.default_rng([seed, index, B]).choice(train, B, replace=False)
        def fixed(ids):
            return static[ids] + (graph_score(*kernels(*vec, ids, bank),
                                             np.broadcast_to(np.arange(B), (len(ids), B))) - mu)/scale
        fixed_call = fixed(target) > threshold(fixed(cal))
    right_values = [a[:, right] for a in kernel[:2]]
    right_stats = pool_stats(right_values)
    # On a redraw only identities outside the entire original panel are eligible.
    lookup = np.full(len(all_ids), -1)
    lookup[left] = np.arange(len(left))
    rows = {k: [] for k in RADII}
    for rep, c in enumerate(first):
        mask = np.ones((n, len(left)), bool)
        mask[np.arange(n)[:, None], lookup[c]] = False
        avail = [a[:, left][mask].reshape(n, -1) for a in kernel[:2]]
        stats = (pool_stats(avail), right_stats)
        values = panel_values(kernel, c)
        live = static[target] + (graph_score(*kernel, original[rep])-mu)/scale
        decision = live > cutoff
        sign = 1. - 2.*decision
        if reveal:
            intervals = [bounds(values, offset, scale, pool) for pool in (avail, right_values)]
            if np.any(np.isin(changed[0][rep], left, invert=True)):
                raise ValueError("Unexpected companion pool")
            if (changed[0][rep, :, :, None] == c[:, None, :]).any():
                raise ValueError("Redraw not disjoint")
        for k in RADII:
            retained = [a[:, k:].sum(axis=1) for a in values]
            same, other = [alert_chance(d, retained, k, offset, scale, cutoff) for d in stats]
            row = dict(predicted=np.mean(sign*(other[0]-same[0])),
                       hard=np.mean(sign*(other[1]-same[1])),
                       predicted_switch=np.mean(decision + sign*other[0]),
                       predicted_redraw=np.mean(decision + sign*same[0]))
            if reveal:
                incoming = [p[rep, :, :k] for p in changed]
                scores = [static[target] + (graph_score(*kernel, np.c_[c[:, k:], p])-mu)/scale
                          for p in incoming]
                flags = [score > cutoff for score in scores]
                redraw, switch = [f != decision for f in flags]
                excess = switch.astype(int) - redraw.astype(int)
                both = np.ones(n, bool)
                for interval, score in zip(intervals, scores, strict=True):
                    lo, hi = (v[:, k-1] for v in interval)
                    if np.any((score < lo) | (score > hi)):
                        raise ValueError("Score outside certificate")
                    both &= certified((lo, hi), cutoff)
                assert not (both & (redraw | switch)).any()
                # Conditional on retained slots, sharpen the signed contrast bounds.
                ranges = []
                for pool, flag in zip((avail, right_values), flags, strict=True):
                    low, high = [], []
                    for const, candidates in zip(retained, pool, strict=True):
                        low.append(np.log(const + np.partition(candidates, k-1)[:, :k].sum(1)))
                        high.append(np.log(const + np.partition(candidates, -k)[:, -k:].sum(1)))
                    must = offset + .5 * sum(low)/scale - GUARD > cutoff
                    can = offset + .5 * sum(high)/scale + GUARD > cutoff
                    assert np.all((~must | flag) & (~flag | can))
                    ranges.append((np.where(decision, ~can, must).astype(int),
                                   np.where(decision, ~must, can).astype(int)))
                lower, upper = ranges[1][0]-ranges[0][1], ranges[1][1]-ranges[0][0]
                assert np.all((lower <= excess) & (excess <= upper))
                agree = (lower == 0) & (upper == 0)
                forced = (ranges[0][0] == 1) & (ranges[1][0] == 1)
                assert np.all(~forced | (redraw & switch & agree))
                row.update(switch=switch.mean(), redraw=redraw.mean(), excess=excess.mean(),
                           uncertified=(~both).mean(), lower=lower.mean(), upper=upper.mean(),
                           final_agreement_certified=agree.mean(),
                           extra_agreement_certified=(agree & ~both).mean(),
                           both_forced_flip=forced.mean(),
                           plus=np.mean(excess == 1), minus=np.mean(excess == -1),
                           margin_q10=np.quantile(np.abs(live-cutoff), .1),
                           margin_q50=np.median(np.abs(live-cutoff)),
                           margin_q90=np.quantile(np.abs(live-cutoff), .9),
                           abs_switch_shift=np.mean(np.abs(scores[1]-live)),
                           abs_redraw_shift=np.mean(np.abs(scores[0]-live)),
                           id_recall=decision[len(neg):].mean(), id_fpr=decision[:len(neg)].mean(),
                           switched_recall=flags[1][len(neg):].mean(), switched_fpr=flags[1][:len(neg)].mean(),
                           fixed_recall=fixed_call[len(neg):].mean(), fixed_fpr=fixed_call[:len(neg)].mean())
            rows[k].append(row)
    for k, draws in rows.items():
        row = dict(detector=model, pair=name, seed=seed, k=k, n=n*len(draws), source_sha256=sha)
        row.update({key: np.mean([d[key] for d in draws]) for key in draws[0]})
        if reveal:
            row["conditional"] = row["excess"]/row["uncertified"] if row["uncertified"] else 0.
            assert abs(row["excess"]) <= row["uncertified"] + 1e-12
        yield row


def summarize(rows):
    out = []
    for model, name, k in dict.fromkeys((r["detector"], r["pair"], r["k"]) for r in rows):
        fits = [r for r in rows if (r["detector"], r["pair"], r["k"]) == (model, name, k)]
        result = dict(detector=model, pair=name, k=k, fits=len(fits), n=sum(r["n"] for r in fits))
        for key in fits[0]:
            if key not in result and key not in ("seed", "source_sha256", "conditional"):
                result[key] = np.mean([r[key] for r in fits])
        u = result["uncertified"]
        result["conditional"] = result["excess"]/u if u else 0.
        result["fit_mae"] = np.mean([abs(r["predicted"]-r["excess"]) for r in fits])
        out.append(result)
    for row in out:
        others = [r["excess"] for r in out if r["detector"] == row["detector"]
                  and r["pair"] != row["pair"] and r["k"] == row["k"]]
        if others:
            row["other_pairs"] = np.mean(others)
    return out


def retrospective():
    with (DATA / "multiseed/panel-response/trials.csv").open() as stream:
        ref = {(r["detector"], r["pair"], int(r["seed"])): r for r in csv.DictReader(stream)}
    for model in MODELS:
        for ix, name in enumerate(NAMES + (ATTRIBUTED if model == "hgood" else ())):
            index = ix if name in NAMES else ix + 1
            for seed in ALL_SEEDS if name in NAMES else SEEDS:
                fit = archived_fit(model, name, seed)
                rows = list(evaluate(model, name, index, seed, fit, True))
                end = rows[-1]
                if name in NAMES:
                    truth = ref[model, name, seed]
                    for arm in ("switch", "disjoint"):
                        field = "switch" if arm == "switch" else "redraw"
                        assert round(end[field]*end["n"]) == int(truth[arm])
                else:
                    with np.load(DATA / "attributed" / name / f"scores-{seed}.npz") as scores:
                        for arm in ("ood", "disjoint"):
                            expected = np.mean((scores[arm] > scores["cutoff"]) != (scores["id"] > scores["cutoff"]))
                            np.testing.assert_allclose(end["switch" if arm == "ood" else "redraw"], expected)
                yield from rows
            print(model, name, "validated", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=["archive", "forecast", "evaluate"])
    cli.add_argument("--cohort", choices=list(EXTERNAL))
    cli.add_argument("--output", type=Path, default=ROOT / "rerun/source-forecast")
    args = cli.parse_args()
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    if args.stage == "archive":
        rows = list(retrospective())
        save_csv(out / "fits.csv", rows)
        save_csv(out / "summary.csv", summarize(rows))
        return
    name = args.cohort
    if not name:
        cli.error("--cohort required for an external test")
    reveal = args.stage == "evaluate"
    path = out / f"{name}-forecast.csv"
    if reveal and not path.exists():
        cli.error("Record a forecast before evaluation")
    if not reveal and path.exists():
        cli.error("Forecast exists. Use a fresh output directory for a new run.")
    rows = list(evaluate("cca", name, EXTERNAL[name], TEST_SEED, external_fit(name), reveal))
    if reveal:
        with path.open() as stream:
            for predicted, actual in zip(csv.DictReader(stream), rows, strict=True):
                for key, value in predicted.items():
                    if key in ("detector", "pair", "source_sha256"):
                        assert actual[key] == value
                    else:
                        np.testing.assert_allclose(actual[key], float(value), rtol=0, atol=1e-12)
        path = out / f"{name}-outcomes.csv"
    save_csv(path, rows)
    print(path.name, digest(path), rows[-1], flush=True)


if __name__ == "__main__":
    main()
