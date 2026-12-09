"""Run the B=16 complete-HGOOD policy comparison in PROTOCOL.md (NumPy and stdlib)."""
import argparse
import csv
import gzip
import hashlib
import json
import math
import platform
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
sys.path.insert(0, str(ROOT / "src"))
from full_ablation import BATCH, SOURCES, read_scores
from matched_recall import false_alarm_at_recall
from run import ALPHA, PAIRS, REPEATS, SEEDS, draw, graph_score, kernels, save_csv, threshold

METHODS = ("live", "fixed", "clip", "blend")
PRIMARY = ("id", "ood")
BOOTSTRAPS = 5000


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def policy_scores(live, fixed, cap):
    deviation = live - fixed
    return {"live": live, "fixed": fixed, "clip": fixed + np.clip(deviation, -cap, cap),
            "blend": fixed + .5 * deviation}


def calibration(export, roles, pair, seed):
    index = {g: i for i, g in enumerate(export["graph_ids"].tolist())}
    assert len(index) == len(export["graph_ids"])
    ordered = {r: np.array([index[g] for g in ids]) for r, ids in roles.items()}
    original = np.concatenate([ids for role, ids in ordered.items() if not role.startswith("frozen_B")])
    assert len(original) == len(np.unique(original))
    assert roles["train"] == export["train_ids"].tolist()
    cal = ordered["calibration"]
    peer_pool = ordered["cal_peers"]
    bank_size = BATCH - 1
    pair_index = ["-".join(p) for p in PAIRS].index(pair)
    rng = np.random.default_rng([seed, pair_index, BATCH])
    bank = rng.choice(ordered["train"], bank_size, replace=False)
    np.testing.assert_array_equal(bank, ordered[f"frozen_B{BATCH}"])
    peers = draw(rng, len(cal), len(peer_pool), bank_size)
    normalized = []
    for key in ("g_f", "g_s"):
        vectors = export[key].astype(float)
        normalized.append(vectors / np.linalg.norm(vectors, axis=1, keepdims=True))
    static = export["static_score"][cal]
    mu, sd = float(export["g_mean"].item()), float(export["g_std"].item())
    live = static + (graph_score(*kernels(*normalized, cal, peer_pool), peers) - mu) / sd
    bank_rows = np.broadcast_to(np.arange(bank_size), (len(cal), bank_size))
    fixed = static + (graph_score(*kernels(*normalized, cal, bank), bank_rows) - mu) / sd
    pilot_n = len(cal) // 3
    cap = float(np.quantile(abs(live - fixed)[:pilot_n], .9, method="linear"))
    scores = policy_scores(live, fixed, cap)
    cutoffs = {m: float(threshold(s[pilot_n:])) for m, s in scores.items()}
    n = len(cal) - pilot_n
    common = dict(pair=pair, seed=seed, pilot_n=pilot_n, cutoff_n=n,
                  cutoff_rank=min(n, math.ceil((n + 1) * (1 - ALPHA))), cap=cap, **cutoffs)
    rows = [dict(pair=pair, seed=seed, graph=g, part="pilot" if i < pilot_n else "cutoff",
                 ID_peers="|".join(np.array(roles["cal_peers"])[peers[i]]),
                 **{m: s[i] for m, s in scores.items()}) for i, g in enumerate(roles["calibration"])]
    return common, rows, [threshold(live), threshold(fixed)]


def graph_counts(decisions, live, labels):
    correct_before = decisions["id"] == labels
    correct_after = decisions["ood"] == labels
    introduced = correct_before & ~correct_after
    corrected = ~correct_before & correct_after
    live_before = live["id"] == labels
    live_after = live["ood"] == labels
    repeats = np.ones_like(correct_before)
    cols = dict(trials=repeats, ID_trials=repeats & ~labels, OOD_trials=repeats & labels,
                flips=introduced | corrected, introduced=introduced, corrected=corrected,
                retained_introduced=introduced & live_before & ~live_after,
                retained_corrected=corrected & ~live_before & live_after,
                ID_redraw=decisions["id"] != decisions["id2"],
                OOD_redraw=decisions["ood"] != decisions["ood2"])
    for source in PRIMARY:
        proposed = decisions[source]
        live_correct = live[source] == labels
        cols[f"{source}_fp"] = proposed & ~labels
        cols[f"{source}_tp"] = proposed & labels
        cols[f"{source}_worsened_vs_live"] = live_correct & (proposed != labels)
        cols[f"{source}_improved_vs_live"] = ~live_correct & (proposed == labels)
    return tuple(cols), np.column_stack([v.sum(axis=0) for v in cols.values()])


def analyze(full, manifest, pair, seed, dest):
    export_path = full / "exports" / f"{pair}-{seed}.npz"
    prefix = f"{pair}-{seed}-B{BATCH}"
    score_path = full / "replay" / (prefix + "-scores.csv.gz")
    meta = json.loads((full / "replay" / (prefix + "-summary.json")).read_text())
    parity = json.loads((full / "score-parity" / f"{pair}-{seed}.json").read_text())
    assert sha(export_path) == parity["export_sha256"] == meta["export_sha256"]
    assert parity["score_mismatches"] == parity["decision_mismatches"] == parity["margin_audit"]["decision_mismatches"] == 0
    roles = defaultdict(list)
    for row in manifest:
        if (row["pair"], int(row["seed"])) == (pair, seed):
            roles[row["role"]].append(row["graph"])
    targets = roles["test_ID"] + roles["test_OOD"]
    labels = np.array([False] * len(roles["test_ID"]) + [True] * len(roles["test_OOD"]))
    with np.load(export_path, allow_pickle=False) as export:
        fitted, calibration_rows, old_cutoffs = calibration(export, roles, pair, seed)
    archived = read_scores(score_path, targets, labels.tolist())
    np.testing.assert_allclose(archived["threshold"], old_cutoffs[0], atol=1e-11, rtol=0)
    np.testing.assert_allclose(archived["frozen_threshold"], old_cutoffs[1], atol=1e-11, rtol=0)
    fixed = archived["frozen_full"]
    assert np.all(fixed == fixed[:1])
    by_source = {s: policy_scores(archived[s + "_full"], fixed, fitted["cap"]) for s in SOURCES}
    assert all(np.isfinite(v).all() for scores in by_source.values() for v in scores.values())
    decisions = {m: {s: scores[m] > fitted[m] for s, scores in by_source.items()} for m in METHODS}
    per_graph, roc = {}, []
    for method in METHODS:
        names, values = graph_counts(decisions[method], decisions["live"], labels)
        per_graph[method] = {(int(y), g): c for y, g, c in zip(labels, targets, values)}
        for source in PRIMARY:
            for rep in range(REPEATS):
                fpr = false_alarm_at_recall(by_source[source][method][rep], labels.tolist(), .8)
                roc.append(dict(pair=pair, seed=seed, repeat=rep, method=method, source=source,
                                recall=.8, FPR=fpr))
    with gzip.open(dest / "scores" / (prefix + ".csv.gz"), "wt", newline="") as f:
        writer = csv.writer(f)
        keys = [(m, s) for m in METHODS for s in SOURCES]
        writer.writerow(["repeat", "graph", "ood_target", *[m + "_" + s for m, s in keys]])
        for rep in range(REPEATS):
            for i, gid in enumerate(targets):
                writer.writerow([rep, gid, int(labels[i]), *[by_source[s][m][rep, i] for m, s in keys]])
    fitted.update(export_sha256=sha(export_path), archived_scores_sha256=sha(score_path))
    return fitted, calibration_rows, per_graph, names, roc


def percent(count, total):
    return 100 * count / total if total else ""


def summary(pair, seed, counts, names, roc):
    rows = []
    totals = {m: dict(zip(names, map(int, np.stack(list(v.values())).sum(axis=0)))) for m, v in counts.items()}
    live = totals["live"]
    for method, c in totals.items():
        assert c["flips"] == c["introduced"] + c["corrected"]
        row = dict(pair=pair, seed=seed, method=method, unique_targets=len(counts[method]), **c)
        for k in ("flips", "introduced", "corrected", "ID_redraw", "OOD_redraw"):
            row[k + "_pct"] = percent(c[k], c["trials"])
        for k in ("introduced", "corrected"):
            row[k + "_overlap_pct_of_live"] = percent(c["retained_" + k], live[k])
        row["delta_introduced_pp"] = percent(c["introduced"] - live["introduced"], c["trials"])
        for s in PRIMARY:
            row[s + "_FPR_pct"] = percent(c[s + "_fp"], c["ID_trials"])
            row[s + "_recall_pct"] = percent(c[s + "_tp"], c["OOD_trials"])
            row[s + "_delta_recall_pp"] = percent(c[s + "_tp"] - live[s + "_tp"], c["OOD_trials"])
            for event in ("worsened", "improved"):
                key = s + "_" + event + "_vs_live"
                row[key + "_pct"] = percent(c[key], c["trials"])
            values = [r["FPR"] for r in roc if (r["method"], r["source"]) == (method, s)]
            row[s + "_FPR80_pct"] = 100 * float(np.mean(values))
        row["meets_finite_screen"] = (row["delta_introduced_pp"] < 0 and
                                      min(row[s + "_delta_recall_pp"] for s in PRIMARY) >= -2) if method != "live" else ""
        rows.append(row)
    return rows


def bootstrap(pair, counts, names, pooled_rows):
    """Select complete target histories with all methods and seed appearances jointly."""
    rng = np.random.default_rng(824109)
    resampled = np.zeros((BOOTSTRAPS, len(METHODS), 5), dtype=np.int64)
    columns = [names.index(c) for c in ("trials", "OOD_trials", "introduced", "id_tp", "ood_tp")]
    for label in (0, 1):
        graphs = [key for key in sorted(counts["live"]) if key[0] == label]
        group = np.asarray([[counts[m][g][columns] for m in METHODS] for g in graphs])
        for start in range(0, BOOTSTRAPS, 100):
            index = rng.integers(0, len(graphs), size=(100, len(graphs)))
            resampled[start:start + 100] += group[index].sum(axis=1)
    trials, positives, introduced, id_tp, ood_tp = np.moveaxis(resampled, -1, 0)
    rates = [introduced / trials, id_tp / positives, ood_tp / positives]
    metrics = ("delta_introduced_pp", "id_delta_recall_pp", "ood_delta_recall_pp")
    rows = []
    for r, m in enumerate(METHODS):
        for key, rate in zip(metrics, rates):
            delta = 100 * (rate[:, r] - rate[:, 0])
            lo, hi = np.quantile(delta, [.025, .975])
            rows.append(dict(pair=pair, method=m, metric=key, estimate=pooled_rows[r][key],
                             lo95=lo, hi95=hi, resamples=BOOTSTRAPS))
    return rows


def run(full, splits, dest):
    (dest / "scores").mkdir(parents=True, exist_ok=True)
    with splits.open(newline="") as f:
        manifest = list(csv.DictReader(f))
    fitted, calib, raw_roc, all_rows, intervals = [], [], [], [], []
    for pair in ("AIDS-DHFR", "BZR-COX2"):
        pooled = {m: {} for m in METHODS}
        site_roc = []
        for seed in SEEDS:
            fit, rows, counts, names, roc = analyze(full, manifest, pair, seed, dest)
            fitted.append(fit)
            calib.extend(rows)
            raw_roc.extend(roc)
            site_roc.extend(roc)
            all_rows.extend(summary(pair, seed, counts, names, roc))
            for m in METHODS:
                for gid, v in counts[m].items():
                    pooled[m][gid] = pooled[m].get(gid, 0) + v
        rows = summary(pair, "pooled", pooled, names, site_roc)
        all_rows.extend(rows)
        intervals.extend(bootstrap(pair, pooled, names, rows))
    for name, rows in (("parameters", fitted), ("calibration", calib), ("matched-recall", raw_roc),
                       ("summary", all_rows), ("intervals", intervals)):
        save_csv(dest / (name + ".csv"), rows)
    metadata = dict(python=platform.python_version(), numpy=np.__version__, split_sha256=sha(splits),
                    protocol_sha256=sha(OUT / "PROTOCOL.md"), code_sha256=sha(Path(__file__)),
                    imported_modules_sha256={k: sha(ROOT / "src" / (k + ".py")) for k in
                                             ("run", "replay_full", "full_ablation", "matched_recall")})
    (dest / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", type=Path, default=ROOT / "results/full")
    parser.add_argument("--splits", type=Path, default=ROOT / "results/splits.csv")
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    run(args.full, args.splits, args.output)
