"""Stratify HDFS replays by whether the sampled training blocks contain the graph signature.

Run python3 src/signature_strata.py from the experiment directory. A signature
encodes the first-window event counts and directed transition multiplicities.
Training signatures use exactly the sampled normal blocks shared by all fits.
"""
import csv
import gzip
import json
import sys
from pathlib import Path

import numpy as np


SCORES = Path(__file__).resolve().parents[1] / "scores"


def summarize_fit(seed, test, labels, seen, patterns, blocks, times):
    directory = SCORES / ("hgood" if seed == 41 else f"hgood-seed-{seed}")
    meta = json.loads((directory / "metadata.json").read_text())
    with np.load(directory / "raw-alarms.npz") as raw:
        np.testing.assert_array_equal(raw["test_row_indices"], test)
        natural = raw["natural_scores"] > meta["cutoff"]
        n_replays = raw["global"].shape[0]
        votes = np.unpackbits(raw["global"], axis=1, count=len(test)).sum(axis=0)

    # Cross-check both archive joins, including the block identifier on each row.
    with gzip.open(directory / "per-graph.csv.gz", "rt", newline="") as stream:
        for i, row in zip(range(len(test)), csv.DictReader(stream), strict=True):
            expected = (f"blk_{blocks[i]}", times[i], labels[i], natural[i], votes[i])
            observed = (row["block_id"], int(row["ready_ts"]), int(row["label"]),
                        int(row["natural_alarm"]), int(row["global_alarm_count_100"]))
            if expected != observed:
                raise ValueError(f"Per-block mismatch at row {i} for fit {seed}")
    with (directory / "summary.csv").open(newline="") as stream:
        published = {r["metric"]: r for r in csv.DictReader(stream) if r["mode"] == "global"}
    rows = []
    for label, metric in ((0, "false_positives"), (1, "false_negatives")):
        natural_error = natural if label == 0 else ~natural
        error_votes = votes if label == 0 else n_replays - votes
        group = labels == label
        record = published[metric]
        assert int(record["denominator"]) == group.sum()
        assert int(record["natural_count"]) == natural_error[group].sum()
        np.testing.assert_allclose(float(record["shuffled_mean_count"]), error_votes[group].sum() / n_replays)
        for name, partition in (("seen", seen), ("unseen", ~seen)):
            choose = group & partition
            n = int(choose.sum())
            events = natural_error[choose]
            shuffled = error_votes[choose]
            a = int(events.sum())
            b = int(shuffled.sum()) / n_replays
            only_event = int((n_replays - shuffled[events]).sum()) / n_replays
            only_shuffle = int(shuffled[~events].sum()) / n_replays
            rows.append(dict(seed=seed, metric=metric, training_signature=name, blocks=n,
                             distinct_signatures=len(np.unique(patterns[choose])), global_replays=n_replays,
                             natural_errors=a, mean_global_errors=b, mean_natural_only_errors=only_event,
                             mean_global_only_errors=only_shuffle, mean_changed_alerts=only_event+only_shuffle,
                             natural_per_1000=1000*a/n, global_per_1000=1000*b/n,
                             natural_minus_global_per_1000=1000*(a-b)/n))
        for key, source_key in (("mean_natural_only_errors", "mean_natural_only_error_count"),
                                ("mean_global_only_errors", "mean_shuffle_only_error_count")):
            np.testing.assert_allclose(sum(r[key] for r in rows[-2:]), float(record[source_key]))
    return rows


def main():
    with np.load(SCORES / "block-index.npz") as index:
        training = index["train_sample"]
        assert len(training) == len(np.unique(training)) == 1024
        assert np.all(index["role"][training] == 0) and np.all(index["label"][training] == 0)
        signatures = np.unique(index["pattern"][training])
        test = np.flatnonzero(index["role"] == 2)
        test = test[:len(test)//16*16]
        labels, patterns, blocks, times = [index[k][test] for k in ("label", "pattern", "block", "ready")]
    assert len(np.unique(blocks)) == len(test)
    seen = np.isin(patterns, signatures)
    rows = []
    for seed in (41, 17, 73):
        rows.extend(summarize_fit(seed, test, labels, seen, patterns, blocks, times))
    print(f"{len(signatures)} training signatures, {len(np.unique(patterns))} test signatures, "
          f"{int(seen.sum())}/{len(test)} test blocks seen", file=sys.stderr)
    with (SCORES / "signature-strata.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
