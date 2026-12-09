"""Compare both within-source redraws with all four cross-source pairings.

Run python3 redraw.py > summary.csv from this directory. The inputs are H200
HGOOD batch-16 score files in ../full/replay. Each target-repeat contributes
one ID redraw, one OOD redraw and four cross-source comparisons. The four
comparisons reuse the same four decisions.

For one fixed target, model, cutoff and pair of companion pools, let p and q
be the alert probabilities under independent panel draws from the two pools.
The expected cross-source disagreement is p+q-2*p*q. The mean within-source
disagreement is p*(1-p)+q*(1-q). Their difference is (p-q)**2. Pooled rows
average over the observed target-repeat-fit records using their trial counts.
"""
import csv
import gzip
import json
import math
import sys
from collections import Counter
from pathlib import Path


REPLAY = Path(__file__).resolve().parent.parent / "full" / "replay"
PAIRS = ("AIDS-DHFR", "BZR-COX2", "ENZYMES-PROTEINS")
SEEDS = (17, 41, 73)


def count_flips(pair, seed):
    prefix = f"{pair}-{seed}-B16"
    archive = json.loads((REPLAY / f"{prefix}-summary.json").read_text())
    counts = Counter()
    observed = set()
    with gzip.open(REPLAY / f"{prefix}-scores.csv.gz", "rt", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (row["graph"], int(row["repeat"]))
            if key in observed:
                raise ValueError(f"Duplicate target-repeat in {prefix}: {key}")
            observed.add(key)
            cutoff = float(row["threshold"])
            scores = [float(row[k + "_full"]) for k in ("id", "id2", "ood", "ood2")]
            if cutoff != archive["dynamic_threshold"] or not all(map(math.isfinite, scores)):
                raise ValueError(f"Invalid score or cutoff in {prefix}: {key}")
            a, b, c, d = (score > cutoff for score in scores)
            counts["trials"] += 1
            counts["id_flips"] += a != b
            counts["ood_flips"] += c != d
            counts["primary_switch_flips"] += a != c
            counts["all_cross_flips"] += sum((a != c, a != d, b != c, b != d))
    n = counts["trials"]
    if (n != archive["paired_trials"]
            or not math.isclose(counts["primary_switch_flips"] / n, archive["flip"])
            or not math.isclose(counts["id_flips"] / n, archive["id_same"])):
        raise ValueError(f"Primary counts disagree with the archived replay for {prefix}")
    return counts


def summarize(pair, seed, counts):
    unit = 100 / counts["trials"]
    id_rate = unit * counts["id_flips"]
    ood_rate = unit * counts["ood_flips"]
    cross = unit * counts["all_cross_flips"] / 4
    return dict(pair=pair, seed=seed, **counts, id_redraw_pct=id_rate,
                ood_redraw_pct=ood_rate, mean_cross_pct=cross,
                primary_excess_pp=unit * counts["primary_switch_flips"] - id_rate,
                symmetric_excess_pp=cross - (id_rate + ood_rate) / 2)


if __name__ == "__main__":
    rows = []
    for pair in PAIRS:
        pooled = Counter()
        for seed in SEEDS:
            counts = count_flips(pair, seed)
            rows.append(summarize(pair, seed, counts))
            pooled.update(counts)
        rows.append(summarize(pair, "pooled", pooled))
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
