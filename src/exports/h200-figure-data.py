"""Export paired changes in alarm rates and H200 risk estimates."""
import argparse
import csv
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("results", type=Path, help="experiments/h200-nvl directory")
base = parser.parse_args().results
output = Path("exports")
output.mkdir(exist_ok=True)
pairs = ["BZR-COX2", "AIDS-DHFR", "ENZYMES-PROTEINS"]
def rows(path):
    with path.open(newline="") as infile:
        return list(csv.DictReader(infile))

# One row per collection pair keeps the plotted estimates and error bars together.
# The CPU audit reuses the H200 companion manifests and lives alongside that directory.
figure_order = ["AIDS-DHFR", "BZR-COX2", "ENZYMES-PROTEINS"]
points = {pair: {"pair": pair, "y": 2 - i} for i, pair in enumerate(figure_order)}
inputs = {
    "hgood": base / "hgood/decision-summary.csv",
    "goodd": base / "external/decision-summary.csv",
}
lof_summary = base.parent / "structural-lof/results/decision-summary.csv"
if lof_summary.is_file():
    inputs["lof"] = lof_summary
for model, path in inputs.items():
    data = rows(path)
    for pair in figure_order:
        row, = [r for r in data if r["pair"] == pair and r["seed"] == "pooled"
                and r["batch"] == "16" and r.get("method", model) == model]
        excess = float(row["excess_pp"])
        points[pair][model] = excess
        points[pair][model + "_minus"] = excess - float(row["excess_lo"])
        points[pair][model + "_plus"] = float(row["excess_hi"]) - excess
with (output / "h200-paired-excess.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=points[figure_order[0]])
    writer.writeheader()
    writer.writerows(points.values())
data = rows(base/"hgood/followup/false-alarms-and-recall.csv")
with (output / "h200-risk-rows.tex").open("w") as out:
    out.write('\\begin{tabular}{@{}llrrrr@{}}\\toprule\n & & \\multicolumn{2}{c}{False alarms} & \\multicolumn{2}{c}{Recall} \\\\\n\\cmidrule(lr){3-4}\\cmidrule(l){5-6}\nID set & Peers & Live & Clip & Live & Clip \\\\ \\midrule\n')
    for pair in pairs:
        for source in ("id","ood"):
            vals = {r["metric"]: r for r in data if r["pair"] == pair and r["companions"] == source}
            label = pair.split("-")[0] if source=="id" else ""
            a,b = vals["FPR"],vals["recall"]
            fields = [label,source.upper()] + [f"{float(r[col]):.2f}" for r in (a,b) for col in ("live_pct","clip_pct")]
            print(" & ".join(fields) + r" \\",file=out)
        if pair != pairs[-1]:
            print(r"\addlinespace[1pt]",file=out)
    print(r"\bottomrule\end{tabular}",file=out)
