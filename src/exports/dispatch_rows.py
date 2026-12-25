"""Summarize the three wall-clock repetitions without pooling model fits."""
import argparse
import csv
from pathlib import Path
from statistics import median


def table(path):
    with path.open(newline="") as source:
        rows = list(csv.DictReader(source))
    delays = (0, 5, 1)
    seeds = (41, 17, 73)
    expected = {(delay, seed, rep) for delay in delays for seed in seeds for rep in range(3)}
    keyed = {(int(r["timeout_ms"]), int(r["seed"]), int(r["rep"])): r for r in rows}
    if set(keyed) != expected or len(rows) != len(expected):
        raise ValueError("Need three complete, distinct runs per policy and fit")
    for (delay, seed, rep), row in keyed.items():
        if (int(row["n"]), int(row["anomalous"])) != (288992, 6728):
            raise ValueError("Unexpected held-out HDFS cohort")
        if int(row["gained"]) + int(row["lost"]) != int(row["flipped"]):
            raise ValueError("Flip counts do not partition by direction")
        if int(row["cpu_gpu_flips"]) or (delay == 0 and int(row["flipped"])):
            raise ValueError("Compare GPU verdicts against their reference before reporting")
        for field in ("partial", "batches", "wait_p99_ms", "response_p99_ms"):
            if row[field] != keyed[delay, 41, rep][field]:
                raise ValueError("The three fits must share their dispatcher")

    yield r"""\setlength{\tabcolsep}{9pt}
\begin{tabular}{lrrrrrr}
\toprule
 & & \multicolumn{2}{c}{p99 (ms)} & \multicolumn{3}{c}{Flips by training seed}\\
\cmidrule(lr){3-4}\cmidrule(l){5-7}
Dispatch & Partial & Wait$\downarrow$ & Response [range]$\downarrow$ & 41 & 17 & 73\\
\midrule"""
    minima = {k: min(median(float(keyed[d, 41, r][k]) for r in range(3)) for d in delays)
              for k in ("wait_p99_ms", "response_p99_ms")}

    def timing(metric, value):
        label = f"{value:.3f}"
        return rf"\best{{{label}}}" if value == minima[metric] else label

    for delay in delays:
        runs = [keyed[delay, 41, r] for r in range(3)]
        tails = [float(r["response_p99_ms"]) for r in runs]
        wait = median(float(r["wait_p99_ms"]) for r in runs)
        partial = median(int(r["partial"]) for r in runs)
        fields = [
            f"{delay} ms" if delay else "Fill 16",
            f"{partial:,}",
            timing("wait_p99_ms", wait),
            timing("response_p99_ms", median(tails)) + f" [{min(tails):.3f}, {max(tails):.3f}]",
        ]
        for seed in seeds:
            flips = median(int(keyed[delay, seed, rep]["flipped"]) for rep in range(3))
            fields.append(f"{flips:,}")
        tint = {0: "ResultGreen", 5: "ResultIce", 1: "ResultLilac"}[delay]
        yield rf"\rowcolor{{{tint}}} " + " & ".join(fields) + r" \\"
    yield r"""\bottomrule
\end{tabular}"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dispatch", type=Path, help="online-dispatch/results/dispatch.csv")
    rows = list(table(parser.parse_args().dispatch))
    output = Path("exports")
    output.mkdir(exist_ok=True)
    (output / "dispatch-rows.tex").write_text("\n".join(rows) + "\n")
