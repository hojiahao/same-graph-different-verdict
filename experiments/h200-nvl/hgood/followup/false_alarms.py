"""Paired risk differences for clipping versus live scoring at locked cutoffs."""
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
INFILE = ROOT / "results/policy/by-target.csv"
OUTFILE = ROOT / "false-alarms-and-recall.csv"

def run():
    cells = defaultdict(lambda: defaultdict(lambda: np.zeros(2, dtype=np.int64)))
    with INFILE.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["method"] not in {"live", "clip"}:
                continue
            is_ood = int(row["label"])
            for source in ("id", "ood"):
                count = int(row[source + ("_tp" if is_ood else "_fp")])
                denom = int(row["OOD_trials" if is_ood else "ID_trials"])
                key = row["pair"], source, ("recall" if is_ood else "FPR"), row["method"]
                cells[key][row["graph"]] += (count, denom)
    result = []
    for pair, source, metric in sorted({key[:3] for key in cells}):
        a, b = (cells[pair, source, metric, m] for m in ("live", "clip"))
        assert set(a) == set(b)
        keys = sorted(a)
        live, clip = (np.array([v[k] for k in keys]) for v in (a, b))
        assert np.array_equal(live[:, 1], clip[:, 1])
        n = live[:, 1].sum()
        delta = clip[:, 0] - live[:, 0]
        rng = np.random.default_rng(75804)
        draws = []
        for _ in range(50):
            pick = rng.integers(len(keys),size=(100,len(keys)))
            draws.extend(100 * delta[pick].sum(1) / live[:, 1][pick].sum(1))
        lo, hi = np.quantile(draws,[.025,.975])
        result.append(dict(pair=pair, companions=source, metric=metric, graphs=len(keys),
                           trials=n, live_events=live[:,0].sum(), clip_events=clip[:,0].sum(),
                           live_pct=100*live[:,0].sum()/n, clip_pct=100*clip[:,0].sum()/n,
                           delta_pp=100*delta.sum()/n, lo95=lo, hi95=hi))
    with OUTFILE.open("w", newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=result[0]); writer.writeheader(); writer.writerows(result)

if __name__ == "__main__":
    run()
