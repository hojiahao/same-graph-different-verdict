"""Matched HDFS refits using more early normal blocks, then frozen event-time replays.

    python -B src/stream_refit.py check
    python -B src/stream_refit.py fit --workers 2
    python -B src/stream_refit.py replay
    python -B src/stream_refit.py fit --workers 2 --scores results/hdfs-300s --output results/stream-refit-300
    python -B src/stream_refit.py replay --scores results/hdfs-300s --output results/stream-refit-300

Each observation window uses the original temporal split and threshold rule.
Training keeps the original 1,024 normal blocks and samples another 7,168
without replacement from the same early split. Both models use 40 epochs
and batches of 128. Only event templates, counts and edges enter the models.
The frozen CPU export maps each distinct event-graph signature to its views.
Replay uses batches of 16 and gives the same threshold to all permutations
within a fit. With precomputed vectors the replay step requires NumPy alone.
"""

import argparse
import gzip
import json
import multiprocessing
import sys
from pathlib import Path

import numpy as np

from multiseed import ROOT, EXTERNAL, digest

HDFS = ROOT / "experiments/hdfs-event-time"
sys.path.insert(0, str(HDFS / "src"))
sys.path.insert(0, str(EXTERNAL))
TAG = "HDFS-v1"
SETTINGS = {TAG: (40, 2, .2)}


def inputs(root):
    with np.load(root / "block-index.npz") as data:
        index = dict(data)
    role = index["role"]
    if (np.diff(index["ready"]) < 0).any() or (np.diff(role.astype(int)) < 0).any():
        raise ValueError("Nonchronological HDFS split")
    normal = np.flatnonzero((role == 0) & (index["label"] == 0))
    original = index["train_sample"]
    expected = np.sort(np.random.default_rng(41).choice(normal, 1024, replace=False))
    np.testing.assert_array_equal(original, expected)
    remaining = np.setdiff1d(normal, original)
    extra = np.random.default_rng(41).choice(remaining, 8192 - len(original), replace=False)
    rows = np.sort(np.r_[original, extra])
    if len(np.unique(index["block"][rows])) != len(rows):
        raise ValueError("Duplicate training blocks")
    return index, rows


def train_graphs(scores, index, rows):
    from fit_detectors import encode_graph
    sample = index["pattern"][rows]
    needed = set(sample)
    with gzip.open(scores / "pattern-index.jsonl.gz", "rt") as f:
        templates = {i: encode_graph(json.loads(s), int(index["vocab"]))
                     for i, s in enumerate(f) if i in needed}
    ids = ["blk_" + str(i) for i in index["block"][rows]]
    graphs = {}
    for i, (gid, pattern) in enumerate(zip(ids, sample)):
        graphs[gid] = templates[pattern].clone()
        graphs[gid].idx = i
    return {"train": ids}, graphs


def verify_training(ck, index, rows, seed):
    config = ck.get("config", ck)
    np.testing.assert_array_equal(ck["train_ids"], ["blk_" + str(i) for i in index["block"][rows]])
    expected = (TAG, seed, SETTINGS[TAG][0], int(index["vocab"]) + 1)
    actual = tuple(config[key] for key in ("pair", "seed", "epochs", "feat_dim"))
    if actual != expected:
        raise ValueError(f"Checkpoint settings {actual} do not match {expected}")


def fit_one(job):
    args, model, seed = job
    from multiseed_train import check_environment
    check_environment(args.device)
    import torch
    import goodd_train
    from full_train import train

    index, rows = inputs(args.scores)
    out = args.output / model
    out.mkdir(exist_ok=True, parents=True)
    checkpoint = out / f"{TAG}-{seed}.pt"
    epochs, clusters, alpha = SETTINGS[TAG]
    print(model, seed, "training blocks", len(rows), flush=True)
    if not checkpoint.is_file():
        split = train_graphs(args.scores, index, rows)
        if model == "hgood":
            config = dict(pair=TAG, seed=seed, epochs=epochs, threads=1, clusters=clusters,
                          alpha=alpha, layers=5, hidden_dim=16, lr=1e-4, batch_size=128,
                          rw_dim=16, dg_dim=16)
            train(config, torch.device(args.device), checkpoint, prepared_split=split)
        else:
            goodd_train.main([TAG, str(seed), "--out", str(out), "--device", args.device],
                             prepared_split=split, settings=SETTINGS)
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    verify_training(ck, index, rows, seed)
    print("finished", model, seed, digest(checkpoint), flush=True)


def export(path, model, scores, index, rows):
    """Materialize one pair of graph views per observed signature after fitting."""
    from multiseed_train import check_environment
    from fit_detectors import encode_graph
    from replay import Scorer

    check_environment("cpu")
    import goodd_train
    import torch
    from full_train import load_checkpoint
    from full_export import components

    with gzip.open(scores / "pattern-index.jsonl.gz", "rt") as f:
        graphs = [encode_graph(json.loads(line), int(index["vocab"])) for line in f]
    if model == "hgood":
        net, ck = load_checkpoint(path)
        norms = ck["stats"]

        def views(ids, direct=False):
            return components(net, ck, [graphs[i] for i in ids], "cpu", direct)
    else:
        ck = torch.load(path, map_location="cpu", weights_only=True)
        net = goodd_train.HCL(16, 5, ck["feat_dim"], 32).eval()
        net.load_state_dict(ck["model"])
        dataset = goodd_train.PackedGraphs(graphs, "cpu")
        norms = {k: dict(mean=m, std=s) for k, m, s in zip(("b", "g", "n"), ck["avg"], ck["std"])}

        def views(ids, direct=False):
            x = dataset.collate(ids)
            b, gf, gs, nf, ns = net(*x)
            proto = net.scoring_b(b, ck["cluster"])
            node = net.calc_loss_n(nf, ns, x[3]) if direct else goodd_train.node_loss(nf, ns, x[3])
            output = dict(b=proto, n=node, g_f=gf, g_s=gs)
            if direct:
                parts = (proto, net.calc_loss_g(gf, gs), node)
                output["full"] = sum((v - m) / s for v, m, s in zip(parts, ck["avg"], ck["std"]))
            return {k: v.numpy() for k, v in output.items()}

    verify_training(ck, index, rows, int(path.stem.rsplit("-", 1)[1]))
    with torch.inference_mode():
        groups = [views(np.arange(start, min(start + 64, len(graphs))))
                  for start in range(0, len(graphs), 64)]
        vals = {k: np.concatenate([g[k] for g in groups]) for k in groups[0]}
        static = sum((vals[k].astype(float) - scale["mean"]) / scale["std"]
                     for k, scale in norms.items() if k != "g")
        mu, sd = norms["g"]["mean"], norms["g"]["std"]
        scorer = Scorer(vals["g_f"], vals["g_s"], static, mu, sd)
        sample = index["pattern"][rows[:64]]
        direct = np.concatenate([views(ids, True)["full"] for ids in sample.reshape(-1, 16)])
        accelerated = scorer.score(sample, np.arange(len(sample)))
        np.testing.assert_allclose(direct, accelerated, rtol=5e-5, atol=5e-4)
        discrepancy = float(np.max(np.abs(direct - accelerated)))
    temp = path.with_suffix(".partial.npz")
    np.savez_compressed(temp, static=static, g_mean=mu, g_std=sd, fit_rows=rows,
                        max_direct_error=discrepancy, checkpoint_sha256=digest(path),
                        index_sha256=digest(scores / "block-index.npz"),
                        patterns_sha256=digest(scores / "pattern-index.jsonl.gz"), **vals)
    temp.replace(path.with_suffix(".npz"))
    print(model, path.stem, "direct max abs difference", discrepancy, flush=True)


def load_vectors(path, scores, rows):
    from replay import Scorer
    with np.load(path.with_suffix(".npz")) as d:
        np.testing.assert_array_equal(d["fit_rows"], rows)
        for key, original in (("index", scores / "block-index.npz"),
                              ("patterns", scores / "pattern-index.jsonl.gz"),
                              ("checkpoint", path)):
            if d[key + "_sha256"].item() != digest(original):
                raise ValueError(f"Stale {key} for {path}")
        return Scorer(d["g_f"], d["g_s"], d["static"], d["g_mean"], d["g_std"])


def replay_one(index, scorer, repeats):
    """Use the original event-time split and one frozen ID threshold per fit."""
    from ranking_banks import metrics
    from replay import BATCH, natural_order, random_order

    cal = np.flatnonzero((index["role"] == 1) & (index["label"] == 0))
    test = np.flatnonzero(index["role"] == 2)
    cal = cal[:len(cal) // BATCH * BATCH]
    test = test[:len(test) // BATCH * BATCH]
    cal_order = natural_order(index["ready"][cal], 41)
    cal_scores = scorer.score(index["pattern"][cal], cal_order)
    tau = float(np.quantile(cal_scores, .95, method="higher"))
    times, patterns = index["ready"][test], index["pattern"][test]
    y = index["label"][test].astype(int)
    natural = natural_order(times, 41)
    event_scores = scorer.score(patterns, natural)
    event_alarm = event_scores > tau
    meta = dict(cal=len(cal), cal_fp=int((cal_scores > tau).sum()), threshold=tau,
                n_test=len(test), positives=int(y.sum()), negatives=int(len(test)-y.sum()))

    def measure(score):
        alarm = score > tau
        return dict(tp=int(y[alarm].sum()), fp=int((1 - y[alarm]).sum()),
                    event_flips=int((alarm != event_alarm).sum()),
                    **metrics(score, tau, y, 1 - y))

    observed = measure(event_scores)
    summary = [dict(**meta, policy="event", runs=1, **observed,
                    redraw_flips=None, excess_per_1000=None)]
    records = [dict(policy="event", repeat=0, **observed)]
    for mode, name in [(1, "global"), (2, "within_hour")]:
        counts = np.zeros(len(test), dtype=np.int32)
        runs = []
        for rep in range(repeats):
            order = random_order(mode, rep, natural, times)
            score = scorer.score(patterns, order)
            counts += score > tau
            runs.append(measure(score))
            records.append(dict(policy=name, repeat=rep, **runs[-1]))
        # Counts identify the number of discordant unordered repeat pairs per target.
        redraw = float(np.sum(counts * (repeats - counts)) / (repeats * (repeats-1) / 2))
        averages = {k: float(np.mean([r[k] for r in runs])) for k in observed}
        excess = 1000 * (averages["event_flips"] - redraw) / len(test)
        summary.append(dict(**meta, policy=name, runs=repeats, **averages,
                            redraw_flips=redraw, excess_per_1000=excess))
    return summary, records


def replay(args, index, rows, jobs):
    from replay import N_PERMUTATIONS
    from run import save_csv
    summary, records = [], []
    for _, model, seed in jobs:
        path = args.output / model / f"{TAG}-{seed}.pt"
        if not path.with_suffix(".npz").is_file() or args.command == "export":
            export(path, model, args.scores, index, rows)
        if args.command == "export":
            continue
        scorer = load_vectors(path, args.scores, rows)
        table, runs = replay_one(index, scorer, N_PERMUTATIONS)
        summary.extend(dict(model=model, seed=seed, **r) for r in table)
        records.extend(dict(model=model, seed=seed, **r) for r in runs)
        print(model, seed, table, flush=True)
    if args.command == "replay":
        for name, table in (("summary", summary), ("replays", records)):
            temp = args.output / f"{name}.partial.csv"
            save_csv(temp, table)
            temp.replace(args.output / f"{name}.csv")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["check", "fit", "export", "replay"])
    p.add_argument("--scores", type=Path, default=HDFS / "scores")
    p.add_argument("--output", type=Path, default=ROOT / "results/stream-refit")
    p.add_argument("--models", nargs="+", choices=["hgood", "goodd"], default=["hgood", "goodd"])
    p.add_argument("--seeds", nargs="+", type=int, default=[17, 41, 73])
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    if args.workers < 1:
        p.error("--workers must be positive")
    index, rows = inputs(args.scores)
    print("Training blocks", len(rows), "distinct signatures",
          len(np.unique(index["pattern"][rows])), flush=True)
    jobs = [(args, model, seed) for model in dict.fromkeys(args.models)
            for seed in dict.fromkeys(args.seeds)]
    if args.command == "fit":
        if args.workers == 1:
            for job in jobs:
                fit_one(job)
        else:
            with multiprocessing.get_context("spawn").Pool(min(args.workers, len(jobs))) as pool:
                pool.map(fit_one, jobs, chunksize=1)
    elif args.command in ("export", "replay"):
        replay(args, index, rows, jobs)


if __name__ == "__main__":
    main()
