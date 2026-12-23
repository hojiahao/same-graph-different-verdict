"""Regenerate the pooled rows of the two follow-up tables from their CSV summaries."""
import argparse
import csv
from pathlib import Path


PAIRS = ("BZR-COX2", "AIDS-DHFR")
TABLES = Path("exports")


def read_pooled(path):
    with path.open(newline="") as stream:
        return [row for row in csv.DictReader(stream) if row["seed"] == "pooled"]


def write_table(name, header, groups):
    lines = header.splitlines()
    for i, group in enumerate(groups):
        if i:
            lines.append(r"\addlinespace")
        for row in group:
            lines.append(" & ".join(row) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (TABLES / name).write_text("\n".join(lines) + "\n")


def make_policy_table(summary):
    lookup = {(r["pair"], r["method"]): r for r in read_pooled(summary)}
    groups = []
    methods = [("live", "Live"), ("clip", "Clip"), ("blend", "Average"), ("fixed", "Fixed")]
    for pair in PAIRS:
        group = []
        for method, label in methods:
            row = lookup[pair, method]
            group.append([pair.split("-")[0] if not group else "", label,
                          f"{int(row['introduced']):,}", f"{int(row['corrected']):,}",
                          f"{float(row['id_recall_pct']):.2f}", f"{float(row['ood_recall_pct']):.2f}"])
        groups.append(group)
    header = r"""\begin{tabular}{@{}llrrrr@{}}
\toprule
 & & \multicolumn{2}{c}{Errors} & \multicolumn{2}{c}{Recall by source}\\
\cmidrule(lr){3-4}\cmidrule(l){5-6}
ID & Score & New & Corrected & ID & OOD\\
\midrule"""
    write_table("policy-rows.tex", header, groups)


def make_size_table(summary):
    rows = [r for r in read_pooled(summary) if r["batch"] == "8"]
    lookup = {(r["pair"], r["condition"]): r for r in rows}
    groups = []
    conditions = [("full_pool", "Full pool"), ("independent_templates", "Re-paired"),
                  ("matched", "Matched")]
    for pair in PAIRS:
        group = []
        for condition, label in conditions:
            row = lookup[pair, condition]
            interval = f"[{float(row['excess_lo']):.2f}, {float(row['excess_hi']):.2f}]"
            group.append([pair.split("-")[0] if not group else "", label,
                          f"{float(row['flip_pct']):.2f}", f"{float(row['redraw_pct']):.2f}",
                          f"{float(row['excess_pp']):.2f} {interval}"])
        groups.append(group)
    header = r"""\begin{tabular}{@{}llrrr@{}}\toprule
ID & Sampling & Switch & Redraw & Excess [interval]\\
\midrule"""
    write_table("size-rows.tex", header, groups)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("followup", type=Path, help="experiment results/followup directory")
    args = parser.parse_args()
    TABLES.mkdir(exist_ok=True)
    make_policy_table(args.followup / "policy/summary.csv")
    make_size_table(args.followup / "size-match/summary.csv")
