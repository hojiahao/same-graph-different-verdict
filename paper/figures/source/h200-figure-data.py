"""Prepare figure coordinates and paired policy-table rows from H200 experiments."""
import argparse
import csv
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("results", type=Path, help="experiments/h200-nvl directory")
base = parser.parse_args().results
here = Path(__file__).resolve().parent
pairs = ["BZR-COX2", "AIDS-DHFR", "ENZYMES-PROTEINS"]
def rows(path):
    with path.open(newline="") as infile:
        return list(csv.DictReader(infile))

points = []
for model, path, offset in (("HGOOD", "hgood/decision-summary.csv", .14),
                             ("GOOD-D", "external/decision-summary.csv", -.14)):
    data = rows(base/path)
    for i, pair in enumerate(pairs):
        row, = [r for r in data if r["pair"] == pair and r["seed"] == "pooled"
                and r["batch"] == "16" and r.get("method","goodd") == "goodd"]
        x = float(row["excess_pp"])
        points.append(dict(model=model,pair=pair,y=2-i+offset,x=x,
                           minus=x-float(row["excess_lo"]),plus=float(row["excess_hi"])-x))
with (here/"h200-paired-excess.csv").open("w",newline="") as f:
    writer = csv.DictWriter(f, fieldnames=points[0]); writer.writeheader(); writer.writerows(points)
data = rows(base/"hgood/followup/false-alarms-and-recall.csv")
with (here.parent.parent/"tables/h200-risk-rows.tex").open("w") as out:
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
