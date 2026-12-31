"""Recompute the common first-draw comparison without PyTorch or a GPU."""
import csv
import json
import sys

import numpy as np

from run import PAIRS, ROOT, SEEDS, auc, threshold


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def column(rows, key):
    values = np.array([float(r[key]) for r in rows])
    if not np.isfinite(values).all():
        raise ValueError(f"Nonfinite {key}")
    return values


def evaluate(folder, method, pair, seed):
    metadata = json.loads((folder / "run.json").read_text())
    expected = (method, pair, seed, 150 if method == "GLocalKD" else 500)
    if tuple(metadata[k] for k in ("method", "pair", "seed", "epochs")) != expected:
        raise ValueError(f"Wrong fit {folder.name}")
    expected_device = "cuda" if method == "GLocalKD" or folder.parent.name == "cuda-check" else "cpu"
    expected_repeats = 12 if (expected_device, pair, seed) == ("cuda", "BZR-COX2", 17) else 1
    if (metadata["device"], metadata["repeats"]) != (expected_device, expected_repeats):
        raise ValueError(f"Unexpected device or draw count in {folder.name}")
    history = read(folder / "train.csv")
    np.testing.assert_array_equal(column(history, "epoch"), np.arange(1, metadata["epochs"] + 1))
    column(history, "loss")
    calibration = read(folder / "calibration.csv")
    cutoff = threshold(column(calibration, "native"))
    panel_cutoff = threshold(column(calibration, "panel"))
    memberships = ROOT / "experiments/structural-lof/results/raw" / f"{pair}-{seed}-B16-memberships.npz"
    with np.load(memberships, allow_pickle=False) as f:
        names = f["names"][f["target"]]
        np.testing.assert_array_equal([r["graph"] for r in calibration], f["names"][f["calibration"]])
    all_rows, summary = read(folder / "scores.csv"), read(folder / "summary.csv")
    if len(all_rows) != len(names) * metadata["repeats"] or len(summary) != metadata["repeats"]:
        raise ValueError(f"Incomplete evaluation {folder.name}")
    for rep, line in enumerate(summary):
        rows = [r for r in all_rows if int(r["repeat"]) == rep]
        np.testing.assert_array_equal([r["graph"] for r in rows], names)
        y = column(rows, "ood")
        np.testing.assert_array_equal(y, [name.startswith(pair.split("-")[1] + ":") for name in names])
        native, reverse, left, right = [column(rows, k) for k in ("native", "reversed", "id", "ood_peers")]
        flips = (left > panel_cutoff) != (right > panel_cutoff)
        checks = dict(repeat=rep, n=len(y), native_cutoff=cutoff, panel_cutoff=panel_cutoff,
                      native_auc=auc(y, native), native_order_max_abs=np.max(np.abs(native - reverse)),
                      native_order_flips=np.sum((native > cutoff) != (reverse > cutoff)),
                      id_auc=auc(y, left), ood_auc=auc(y, right), panel_max_abs=np.max(np.abs(left - right)),
                      panel_flips=flips.sum())
        for k, value in checks.items():
            np.testing.assert_allclose(value, float(line[k]), rtol=1e-6, atol=1e-12, err_msg=f"{folder.name} {k}")
        if rep == 0:
            first = dict(method=method, pair=pair, seed=seed, device=metadata["device"],
                         n=len(y), native_auc=checks["native_auc"], order_flips=checks["native_order_flips"],
                         id_auc=checks["id_auc"], ood_auc=checks["ood_auc"], panel_flips=checks["panel_flips"],
                         corrected=int(np.sum(flips & ((right > panel_cutoff) == y))),
                         introduced=int(np.sum(flips & ((right > panel_cutoff) != y))),
                         panel_max_abs=checks["panel_max_abs"])
    return first


def main():
    base = ROOT / "results/inductive"
    evaluate(base / "cuda-check/OCGTL-BZR-COX2-17", "OCGTL", "BZR-COX2", 17)
    rows = []
    for method in ("OCGTL", "GLocalKD"):
        for a, b in PAIRS:
            for seed in SEEDS:
                pair = f"{a}-{b}"
                rows.append(evaluate(base / f"{method}-{pair}-{seed}", method, pair, seed))
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
