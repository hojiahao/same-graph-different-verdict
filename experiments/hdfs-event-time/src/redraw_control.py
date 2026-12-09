"""Compare event-time versus shuffled and shuffled versus shuffled verdicts."""
import csv
import gzip
from math import comb
from pathlib import Path

SCORES = Path(__file__).resolve().parents[1] / "scores"
MODES = {"global": "global_alarm_count_100", "within_hour": "within_hour_alarm_count_100"}
REPLAYS = 100


def compare(fit):
    groups = {(mode, label): [0, 0, 0] for mode in MODES for label in ("0", "1", "all")}
    with gzip.open(SCORES / fit / "per-graph.csv.gz", "rt", newline="") as source:
        for row in csv.DictReader(source):
            for mode, column in MODES.items():
                alerts = int(row[column])
                natural_switches = REPLAYS - alerts if int(row["natural_alarm"]) else alerts
                random_pairs_disagreeing = alerts * (REPLAYS - alerts)
                for label in (row["label"], "all"):
                    group = groups[mode, label]
                    group[0] += 1
                    group[1] += natural_switches
                    group[2] += random_pairs_disagreeing
    for (mode, label), (count, switches, differing_pairs) in groups.items():
        observed = switches / REPLAYS
        redraw = differing_pairs / comb(REPLAYS, 2)
        yield fit, mode, label, count, observed, redraw, observed - redraw


if __name__ == "__main__":
    with (SCORES / "redraw-control.csv").open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(("fit", "shuffle", "label", "blocks", "event_shuffle_mean_flips",
                         "shuffle_shuffle_mean_flips", "difference_mean_flips"))
        for name in ("hgood", "hgood-seed-17", "hgood-seed-73", "structural"):
            writer.writerows(compare(name))
