"""Export the paired flip rates and target-cluster intervals at batch size 16."""
from pathlib import Path
import csv

project = Path(__file__).resolve().parents[1]
with (project / "results/intervals.csv").open() as stream:
    rows = list(csv.DictReader(stream))
with (project / "paper/sections/pilot-table.tex").open("w") as table:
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
