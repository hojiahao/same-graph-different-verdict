"""Export the paired flip rates and target-cluster intervals at batch size 16."""
import argparse
import csv
from pathlib import Path

project = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("intervals", type=Path, nargs="?", default=project / "results/intervals.csv")
args = parser.parse_args()
with args.intervals.open() as stream:
    rows = list(csv.DictReader(stream))
output = Path("exports/pilot-table.tex")
output.parent.mkdir(exist_ok=True)
with output.open("w") as table:
    table.write(r"""\begin{table}[t]
\caption{Decision flips at batch size 16 after switching the source (ID/OOD) or drawing ID companions again (ID/ID). Excess is the paired difference in percentage points, with a 95\% target-cluster bootstrap interval. Pairs match Figure~\ref{fig:seeds}.}
\label{tab:flips}
\centering\small\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{@{}lrrr@{}}\toprule
ID source & ID/OOD & ID/ID & Excess [interval] \\
 & (\%) & (\%) & (points) \\ \midrule
""")
    for pair in dict.fromkeys(r["pair"] for r in rows):
        group = {r["quantity"]: r for r in rows if r["pair"] == pair}
        change = group["flip_minus_id_same"]
        values = [group["flip"]["estimate"], group["id_same"]["estimate"],
                  change["estimate"], change["lower"], change["upper"]]
        cross, same, delta, low, high = [100 * float(v) for v in values]
        table.write(f"{pair.split('-')[0]} & {cross:.2f} & {same:.2f} & "
                    + rf"{delta:.2f} [${low:.2f}$, {high:.2f}]" + r" \\" + "\n")
    table.write(r"\bottomrule\end{tabular}\end{table}" + "\n")
