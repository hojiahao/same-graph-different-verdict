"""Read the archived HDFS fits and reproduce their common test cohort."""
from pathlib import Path
import json
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "hdfs-event-time/src"))
from replay import BATCH, OUT, Scorer, natural_order, writecsv

RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)
SEEDS = (41, 17, 73)


class Stream:
    def __init__(self):
        with np.load(OUT / "block-index.npz") as data:
            held = np.flatnonzero(data["role"] == 2)
            held = held[:len(held) // BATCH * BATCH]
            self.rows = held[natural_order(data["ready"][held], 41)]
            self.time = data["ready"][self.rows]
            self.pattern = data["pattern"][self.rows]
            self.label = data["label"][self.rows].astype(bool)
            train = np.random.default_rng(41).choice(data["train_sample"], 15, replace=False)
            assert not data["label"][train].any() and (data["role"][train] == 0).all()
            self.bank = data["pattern"][train]
        self.models = []
        self.cutoffs = []
        self.natural = []
        for seed in SEEDS:
            folder = "hgood" if seed == 41 else f"hgood-seed-{seed}"
            cutoff = json.loads((OUT / folder / "metadata.json").read_text())["cutoff"]
            with np.load(OUT / f"{folder}-vectors.npz") as z:
                model = Scorer(z["g_f"], z["g_s"], z["static"], z["g_mean"], z["g_std"])
            with np.load(OUT / folder / "raw-alarms.npz") as z:
                order = z["natural_order"]
                assert np.array_equal(z["test_row_indices"][order], self.rows)
                reference = z["natural_scores"][order]
            scores = model.score(self.pattern, np.arange(len(self.rows)))
            np.testing.assert_allclose(scores, reference, atol=1e-10, rtol=0)
            np.testing.assert_array_equal(scores > cutoff, reference > cutoff)
            self.models.append(model)
            self.cutoffs.append(cutoff)
            self.natural.append(reference > cutoff)
        self.cutoffs = np.array(self.cutoffs)
        self.natural = np.stack(self.natural)


def outcomes(labels, alarms, reference):
    true = np.count_nonzero(labels & alarms)
    false = np.count_nonzero(~labels & alarms)
    anomalous = int(labels.sum())
    normal = len(labels) - anomalous
    return dict(n=len(labels), anomalous=anomalous, fp=false, tp=true,
                fpr=false / normal if normal else None,
                recall=true / anomalous if anomalous else None,
                precision=true / (true + false) if true + false else None,
                gained=int(np.sum(alarms & ~reference)), lost=int(np.sum(reference & ~alarms)),
                flipped=int(np.sum(reference != alarms)))
