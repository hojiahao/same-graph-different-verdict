"""Regenerate the HDFS figure coordinates from the archived dispatch study."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean


HERE = Path("exports")
SEEDS = (41, 17, 73)


def read(path):
    with path.open(newline="") as source:
        return list(csv.DictReader(source))


def save(name, rows):
    with (HERE / name).open("w", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def aggregate(data, group, measure, size):
    # Within-fit variation reflects repeated draws from the same log.
    groups = defaultdict(dict)
    for row in data:
        if int(row["n"]) != size:
            raise ValueError("Unexpected cohort size")
        key = group(row)
        trial = int(row["seed"]), int(row["rep"])
        if trial in groups[key]:
            raise ValueError("Duplicate draw")
        groups[key][trial] = measure(row)
    points = []
    for x, draws in sorted(groups.items()):
        if set(draws) != {(s, i) for s in SEEDS for i in range(12)}:
            raise ValueError("Expected twelve draws in each of the three fits")
        point = {"x": x}
        for seed in SEEDS:
            values = [draws[seed, i] for i in range(12)]
            center = mean(values)
            point[f"s{seed}"] = center
            point[f"lo{seed}"] = center - min(values)
            point[f"hi{seed}"] = max(values) - center
        points.append(point)
    return points


def main(path):
    dose = aggregate(read(path / "companions.csv"),
                     lambda r: int(r["anomalous_peers"]),
                     lambda r: 100 * (int(r["flipped"]) - int(r["normal_redraw"])) / int(r["n"]),
                     8192)
    precision = aggregate(read(path / "prevalence.csv"),
                          lambda r: 100 * float(r["prevalence"]),
                          lambda r: 100 * float(r["precision"]), 64000)
    windows = [r for r in read(path / "windows.csv") if r["seed"] == "41"]
    first = min(int(r["period"]) for r in windows)
    records = [{"hours": (int(r["period"]) - first) / 4, "n": int(r["n"]),
                "prevalence": 100 * float(r["prevalence"])} for r in windows]
    if len(windows) != 35 or sum(p["n"] for p in records) != 288992:
        raise ValueError("Unexpected event-time window partition")
    # For batches with three anomalies only the three anomalous targets have
    # two anomalous companions. The other thirteen targets have three.
    mix = read(path / "batch-mix.csv")
    low = sum(16 * sum(int(r[f"b{k}"]) for k in range(3)) + 3 * int(r["b3"]) for r in mix)
    if low != 285627:
        raise ValueError("Update the annotation for blocks with at most two anomalous peers")
    save("hdfs-companions.csv", dose)
    save("hdfs-precision.csv", precision)
    save("hdfs-windows.csv", records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="online-dispatch/results directory")
    HERE.mkdir(exist_ok=True)
    main(parser.parse_args().results)
