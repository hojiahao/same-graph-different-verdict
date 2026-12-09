"""Extract the A100 peer-switch rates and the archived paired example for Figure 1."""
import argparse
import csv
import json
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("decision_summary", type=Path)
args = parser.parse_args()
with args.decision_summary.open(newline="") as stream:
    rows = {(r["pair"], r["seed"]): r for r in csv.DictReader(stream) if r["batch"] == "16"}
dest = Path(__file__).resolve().with_name("batch-flips.csv")
with dest.open("w", newline="") as output:
    writer = csv.writer(output)
    writer.writerow(["row", "switch", "redraw"])
    order = [(p, s) for p in ("BZR-COX2", "AIDS-DHFR") for s in ("17", "41", "73")]
    for i, key in enumerate(order):
        r = rows[key]
        writer.writerow([i, r["flip_pct"], r["redraw_pct"]])

case = json.loads(args.decision_summary.with_name("paired-example.json").read_text())
if (case["target"], case["seed"], case["batch"], case["repeat"]) != ("BZR:99", 41, 16, 0):
    raise ValueError("The paired-example record does not match the case in the caption.")
settings = case["settings"]
cutoff = settings["id"]["cutoff"]
if cutoff != settings["ood"]["cutoff"]:
    raise ValueError("The paired example must use the same cutoff for both draws.")
lines = [rf"\newcommand{{\caseCutoff}}{{{cutoff:.8f}}}"]
for source, name in (("id", "Bzr"), ("ood", "Cox")):
    setting = settings[source]
    score = setting["direct"]["full"]
    if (score > cutoff) != setting["predicted_ood"]:
        raise ValueError("The direct score does not give the archived verdict.")
    verdict = "OOD" if setting["predicted_ood"] else "ID"
    lines.extend([rf"\newcommand{{\case{name}Score}}{{{score:.8f}}}",
                  rf"\newcommand{{\case{name}Verdict}}{{{verdict}}}"])
dest.with_name("paired-case-values.tex").write_text("\n".join(lines) + "\n")
