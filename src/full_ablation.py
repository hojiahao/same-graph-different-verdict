"""Compare learned HGOOD graph-only and complete decisions at B=16 on identical draws."""
import argparse
import csv
import gzip
import hashlib
import json
import math
import tempfile
from pathlib import Path

import numpy as np

from matched_recall import false_alarm_at_recall
from replay_full import replay
from run import ALPHA, PAIRS, REPEATS, ROOT, draw, graph_score, kernels, save_csv


BATCH = 16
SOURCES = ("id", "id2", "mixed", "ood", "ood2")


def audit_cutoffs(export, roles, pair, seed):
    """Independently select raw and complete cutoff order statistics on ID calibration."""
    by_id = {g: i for i, g in enumerate(export["graph_ids"])}
    cal, peers, train = ([by_id[g] for g in roles[r]] for r in ("calibration", "cal_peers", "train"))
    vectors = [np.asarray(export[k], dtype=float) for k in ("g_f", "g_s")]
    vectors = [x / np.linalg.norm(x, axis=1, keepdims=True) for x in vectors]
    rng = np.random.default_rng([seed, ["-".join(p) for p in PAIRS].index(pair), BATCH])
    ref = rng.choice(train, BATCH - 1, replace=False)
    if ref.tolist() != [by_id[g] for g in roles[f"frozen_B{BATCH}"]]:
        raise ValueError("Calibration RNG does not reproduce the published reference IDs")
    live = graph_score(*kernels(*vectors, cal, peers), draw(rng, len(cal), len(peers), BATCH - 1))
    frozen = graph_score(*kernels(*vectors, cal, ref), np.tile(np.arange(BATCH - 1), (len(cal), 1)))
    rank = min(math.ceil((len(cal) + 1) * (1 - ALPHA)), len(cal))
    raw = [np.sort(s)[rank - 1] for s in (live, frozen)]
    full = [np.sort(export["static_score"][cal] + (s - export["g_mean"]) / export["g_std"])[rank - 1]
            for s in (live, frozen)]
    return rank, raw, full


def read_scores(path, targets, labels):
    with gzip.open(path, "rt", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != REPEATS * len(targets):
        raise ValueError(f"Unexpected number of test rows in {path}")
    for rep in range(REPEATS):
        block = rows[rep * len(targets):(rep + 1) * len(targets)]
        if ([r["graph"] for r in block] != targets or
            [int(r["ood_target"]) for r in block] != labels or
            any(int(r["repeat"]) != rep for r in block)):
            raise ValueError(f"Graph ID, label or repeat order mismatch in {path}")
    fields = [k for k in rows[0] if k not in ("repeat", "graph", "ood_target")]
    return {k: np.array([float(r[k]) for r in rows]).reshape(REPEATS, -1) for k in fields}


def analyze(export_path, full_dir, splits, out):
    pair, seed = export_path.stem.rsplit("-", 1)
    seed = int(seed)
    prefix = f"{pair}-{seed}-B{BATCH}"
    replay_dir = full_dir / "replay"
    meta = json.loads((replay_dir / (prefix + "-summary.json")).read_text())
    if hashlib.sha256(export_path.read_bytes()).hexdigest() != meta["export_sha256"]:
        raise ValueError(f"Export SHA-256 differs from full replay for {prefix}")
    with splits.open(newline="") as f:
        roles = {}
        for row in csv.DictReader(f):
            if row["pair"] == pair and int(row["seed"]) == seed:
                roles.setdefault(row["role"], []).append(row["graph"])
    targets = roles["test_ID"] + roles["test_OOD"]
    labels = [0] * len(roles["test_ID"]) + [1] * len(roles["test_OOD"])
    with np.load(export_path, allow_pickle=False) as export, tempfile.TemporaryDirectory(dir=out) as tmp:
        # Graph-only decisions use the raw graph term and its separately calibrated cutoff.
        # A positive affine rescaling by its stored training mean/std gives the same decisions.
        rank, raw_cutoffs, full_cutoffs = audit_cutoffs(export, roles, pair, seed)
        ablated = Path(tmp) / "graph-only.npz"
        np.savez(ablated, **{k: export[k] for k in ("train_ids", "graph_ids", "g_f", "g_s")},
                 static_score=np.zeros_like(export["static_score"]), g_mean=0., g_std=1.)
        raw_meta = replay(ablated, splits, pair, seed, BATCH, Path(tmp))
        graph = read_scores(Path(tmp) / (prefix + "-scores.csv.gz"), targets, labels)
        full = read_scores(replay_dir / (prefix + "-scores.csv.gz"), targets, labels)
    for scores, cutoff, fixed in ((graph, *raw_cutoffs), (full, *full_cutoffs)):
        np.testing.assert_allclose(scores["threshold"], cutoff, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(scores["frozen_threshold"], fixed, rtol=1e-12, atol=1e-12)
    for source in SOURCES:
        np.testing.assert_allclose(graph[source + "_full"], full[source + "_graph"], rtol=1e-12, atol=1e-12)

    row = dict(pair=pair, seed=seed, batch=BATCH, repeats=REPEATS, targets=len(targets),
               paired_trials=REPEATS * len(targets), calibration_ID=len(roles["calibration"]),
               cutoff_rank=rank, graph_threshold=raw_cutoffs[0], full_threshold=full["threshold"][0, 0],
               graph_frozen_threshold=raw_cutoffs[1], full_frozen_threshold=full["frozen_threshold"][0, 0])
    changes = {}
    for model, scores, metadata in (("graph_only", graph, raw_meta), ("complete", full, meta)):
        decisions = {s: scores[s + "_full"] > scores["threshold"] for s in SOURCES}
        changes[model] = decisions["id"] != decisions["ood"]
        row[model + "_source_flips"] = int(changes[model].sum())
        redraw = decisions["id"] != decisions["id2"]
        row[model + "_ID_redraw_flips"] = int(redraw.sum())
        row[model + "_OOD_redraw_flips"] = int((decisions["ood"] != decisions["ood2"]).sum())
        np.testing.assert_allclose([changes[model].mean(), redraw.mean()], [metadata["flip"], metadata["id_same"]])
        for key in ("id_auc", "ood_auc", "frozen_auc"):
            row[model + "_" + key] = metadata[key]
    a, b = changes["graph_only"], changes["complete"]
    row.update(both_flip=int((a & b).sum()), graph_only_flips_alone=int((a & ~b).sum()),
               complete_flips_alone=int((~a & b).sum()), neither_flips=int((~a & ~b).sum()))
    roc_rows = []
    for rep in range(REPEATS):
        for source in (*SOURCES, "frozen"):
            fpr = false_alarm_at_recall(full[source + "_full"][rep], labels, 0.8)
            roc_rows.append(dict(pair=pair, seed=seed, batch=BATCH, repeat=rep, peer_source=source,
                                 target_recall=0.8, id_count=labels.count(0), ood_count=labels.count(1),
                                 complete_fpr=fpr))
    for source in (*SOURCES, "frozen"):
        row["complete_fpr80_" + source] = np.mean([r["complete_fpr"] for r in roc_rows if r["peer_source"] == source])
    return row, roc_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-dir", type=Path, default=ROOT / "results/full")
    parser.add_argument("--splits", type=Path, default=ROOT / "results/splits.csv")
    args = parser.parse_args()
    out = args.full_dir / "ablation"
    out.mkdir(parents=True, exist_ok=True)
    summaries, matched = [], []
    for published in sorted((args.full_dir / "replay").glob(f"*-B{BATCH}-summary.json")):
        prefix = published.name.removesuffix(f"-B{BATCH}-summary.json")
        row, roc = analyze(args.full_dir / "exports" / (prefix + ".npz"), args.full_dir, args.splits, out)
        summaries.append(row)
        matched.extend(roc)
    if not summaries:
        raise ValueError("No published B=16 score replays")
    save_csv(out / "summary.csv", summaries)
    save_csv(out / "matched-recall.csv", matched)


if __name__ == "__main__":
    main()
