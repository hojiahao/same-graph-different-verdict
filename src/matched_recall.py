"""Retrospective ROC comparison at the same recall on a fixed peer environment."""
import argparse
import csv
import gzip
from collections import defaultdict
from itertools import groupby
from pathlib import Path


def false_alarm_at_recall(scores, labels, recall):
    positives = sum(labels)
    negatives = len(labels) - positives
    if not positives or not negatives or not 0 < recall <= 1:
        raise ValueError("Need both classes and a recall in (0, 1]")
    target = recall * positives
    seen_id = seen_ood = 0
    for _, tied in groupby(sorted(zip(scores, labels), reverse=True), key=lambda x: x[0]):
        group = [label for _, label in tied]
        n_ood = sum(group)
        n_id = len(group) - n_ood
        if seen_ood + n_ood >= target:
            fraction = (target - seen_ood) / n_ood
            return (seen_id + fraction * n_id) / negatives
        seen_id += n_id
        seen_ood += n_ood
    raise ValueError("Could not reach requested recall")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    results = Path(__file__).resolve().parents[1] / "results"
    parser.add_argument("--scores", type=Path, default=results / "scores.csv.gz")
    parser.add_argument("--output", type=Path, default=results / "matched-recall.csv")
    parser.add_argument("--recall", type=float, default=0.80)
    args = parser.parse_args()
    panels = defaultdict(list)
    with gzip.open(args.scores, "rt", newline="") as source:
        for row in csv.DictReader(source):
            if int(row["batch"]) == 16:
                panels[row["pair"], int(row["seed"]), int(row["repeat"])].append(row)
    with args.output.open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["pair", "seed", "repeat", "peer_source", "target_recall",
                         "id_count", "ood_count", "live_fpr", "capped_fpr", "fixed_fpr"])
        for (pair, seed, repeat), rows in sorted(panels.items()):
            labels = [int(r["ood"]) for r in rows]
            fixed = [float(r["frozen"]) for r in rows]
            for peers, field in (("ID", "id"), ("OOD", "ood_score")):
                live = [float(r[field]) for r in rows]
                capped = [f + max(-0.5, min(0.5, s - f)) for s, f in zip(live, fixed)]
                fprs = [false_alarm_at_recall(s, labels, args.recall) for s in (live, capped, fixed)]
                writer.writerow([pair, seed, repeat, peers, args.recall, labels.count(0),
                                 labels.count(1), *fprs])


if __name__ == "__main__":
    main()
