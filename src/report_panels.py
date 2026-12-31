"""Generate the two paired-audit tables and source-mixture plot from a replay."""
import argparse
import csv
import math
import statistics
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path


def by_fit(folder, stem):
    groups = defaultdict(list)
    with (folder / (stem + ".csv")).open() as f:
        for row in csv.DictReader(f):
            groups[row["detector"], row["pair"]].append(row)
    return groups


def matched(rows, **conditions):
    return [r for r in rows if all(r[k] == v for k, v in conditions.items())]


def percent(x):
    return f"{100*x:.2f}"


def interval(row):
    return "[" + ", ".join(percent(float(row[k])) for k in ("lower", "upper")) + "]"


def report(folder, output):
    trials = by_fit(folder, "trials")
    contrasts = by_fit(folder, "crossed")
    nulls = by_fit(folder, "null")
    shifts = by_fit(folder, "shifts")
    kernels = by_fit(folder, "kernels")
    rows, details = [], []
    last = None
    for key, fits in trials.items():
        detector, pair = key
        if last is not None and detector != last:
            rows.append(r"\midrule")
            details.append(r"\midrule")
        last = detector
        prefix = ["HGOOD" if detector == "hgood" else "GOOD-D", pair.split("-")[0]]
        values = [statistics.mean(int(r[field])/int(r["n"]) for r in fits)
                  for field in ("switch", "independent", "disjoint")]
        line = prefix + [percent(v) for v in values]
        null_columns = []
        for index, control in enumerate(("independent", "disjoint"), 1):
            contrast, = matched(contrasts[key], control=control)
            point = float(contrast["mean"])
            assert abs(values[0] - values[index] - point) < 1e-10
            if index == 2:
                line += [percent(point), interval(contrast)]
            splits = matched(nulls[key], control=control)
            assert len(splits) == len(fits)
            estimate = statistics.mean(float(r["mean"]) for r in splits)
            se = math.sqrt(sum(float(r["mcse"])**2 for r in splits))/len(fits)
            null_columns.append(percent(estimate) + r"$\pm$" + percent(se))
        line.extend(null_columns)
        rows.append(" & ".join(line) + r"\\")
        for target in ("ID", "OOD"):
            line = prefix + [target]
            for source in ("ID", "OOD"):
                batch = matched(kernels[key], target=target, source=source)
                assert len(batch) == len(fits)
                line.extend(f"{statistics.mean(float(r[f]) for r in batch):.2f}"
                            for f in ("forward", "reverse"))
            shift = matched(shifts[key], target=target)
            line += [f"{statistics.mean(float(r['mean']) for r in shift):.3f}",
                     percent(statistics.mean(float(r["fraction_positive"]) for r in shift))]
            details.append(" & ".join(line) + r"\\")
    for path, lines in (("source-rows", rows), ("kernel-rows", details)):
        (output / f"{path}.tex").write_text("\n".join(lines) + "\n")


def response(folder, output):
    curves = by_fit(folder, "curve")
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        panels = []
        primary = [(pair, rows) for (model, pair), rows in curves.items() if model == "hgood"]
        for i, (pair, obs) in enumerate(primary):
            data = defaultdict(list)
            for row in obs:
                data[float(row["rho"])].append(row)
            assert sorted(data) == [j/100 for j in range(101)]
            name = f"panel{i}.dat"
            with (work / name).open("w") as f:
                f.write("rho auroc recall fpr\n")
                for rho, fits in sorted(data.items()):
                    metrics = [statistics.mean(float(r[k]) for r in fits)
                               for k in ("auroc", "recall", "fpr")]
                    print(rho, *metrics, file=f)
            panels.append(r"\nextgroupplot[title={" + pair.replace("-", "/") + "}]")
            for metric, style in (("auroc", "bluecurve"), ("recall", "redcurve"), ("fpr", "graycurve")):
                panels.append(r"\addplot[" + style + "] table[x=rho,y=" + metric + "] {" + name + "};")
            if not i:
                panels.append(r"\legend{AUROC,Recall,False-alarm rate}")
        tex = r"""\documentclass[border=2pt]{standalone}
\usepackage{pgfplots}
\usepgfplotslibrary{groupplots}
\pgfplotsset{compat=1.17}
\definecolor{navy}{RGB}{0,95,153}
\definecolor{verm}{RGB}{195,74,8}
\begin{document}
\begin{tikzpicture}
\begin{groupplot}[group style={group size=3 by 1,horizontal sep=13pt,y descriptions at=edge left},
  scale only axis,width=135pt,height=88pt,xmin=0,xmax=1,ymin=0,ymax=1,
  xtick={0,.25,.5,.75,1},ytick={0,.25,.5,.75,1},ymajorgrids,grid style={gray!25},
  axis lines*=left,tick align=outside,tick label style={font=\small},
  title style={font=\small},legend style={at={(1.6,-.40)},anchor=north,draw=none,
    font=\small,legend columns=3,/tikz/every even column/.append style={column sep=9pt}},
  bluecurve/.style={navy,thick},redcurve/.style={verm,thick,dashed},
  graycurve/.style={black,thick,densely dotted}]
""" + "\n".join(panels) + r"""
\end{groupplot}
\node[font=\small,anchor=north] at ([yshift=-15pt]group c2r1.south)
 {Probability $\rho$ of an OOD companion};
\end{tikzpicture}
\end{document}
"""
        (work / "source-mixture.tex").write_text(tex)
        subprocess.run(["pdflatex", "-halt-on-error", "-interaction=batchmode", "source-mixture.tex"],
                       check=True, cwd=work)
        (output / "source-mixture.pdf").write_bytes((work / "source-mixture.pdf").read_bytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    report(args.folder, args.output)
    response(args.folder, args.output)
