"""Count paired changes in frozen decisions, separately for ID and OOD targets."""
import argparse
import csv
import gzip
from collections import Counter, defaultdict
from pathlib import Path


def summarize(score_file, output_file, batch):
    totals = defaultdict(Counter)
    with gzip.open(score_file, "rt", newline="") as source:
        for row in csv.DictReader(source):
            if int(row["batch"]) != batch:
                continue
            target = int(row["ood"])
            threshold = float(row["dynamic_threshold"])
            initial = float(row["id"]) > threshold
            for change, field in (("change_source", "ood_score"), ("redraw_ID", "id2")):
                final = float(row[field]) > threshold
                group = totals[row["pair"], int(row["seed"]), target, change]
                group[int(initial), int(final)] += 1
    if not totals:
        raise ValueError(f"No measurements for batch size {batch}")
    with output_file.open("w", newline="") as destination:
        writer = csv.writer(destination)
        writer.writerow(["pair", "seed", "batch", "target_source", "peer_change", "paired_trials",
                         "both_in", "in_to_out", "out_to_in", "both_out", "corrected", "new_errors"])
        for (pair, seed, target, change), group in sorted(totals.items()):
            writer.writerow([pair, seed, batch, "OOD" if target else "ID", change, group.total(),
                             group[0, 0], group[0, 1], group[1, 0], group[1, 1],
                             group[1 - target, target], group[target, 1 - target]])


if __name__ == "__main__":
    results = Path(__file__).resolve().parents[1] / "results"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, default=results / "scores.csv.gz")
    parser.add_argument("--output", type=Path, default=results / "decision-changes.csv")
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    summarize(args.scores, args.output, args.batch)
