"""Summarize GOOD-D and the descriptor control with paired target-cluster intervals."""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
from full_summary import summarize, FIELDS
from run import PAIRS, SEEDS


def report():
    rows, validation = [], []
    for pair_tuple in PAIRS:
        pair = "-".join(pair_tuple)
        pooled = {m:defaultdict(lambda: np.zeros(len(FIELDS), dtype=int))
                  for m in ("goodd","control")}
        for seed in SEEDS:
            prefix = HERE/"audit"/f"{pair}-{seed}"
            result = json.loads(prefix.with_suffix(".summary.json").read_text())
            assert result["pair"] == pair and result["seed"] == seed
            validation.append(result)
            with np.load(prefix.with_suffix(".raw.npz"),allow_pickle=False) as a:
                ids, y = a["graph_ids"][a["target"]], a["labels"]
                peers = a["peers"]
                assert list(a["arm"]) == ["id","id2","ood"]
                assert np.all(peers != a["target"][None,None,:,None])
                assert np.all(np.diff(np.sort(peers,axis=-1),axis=-1)>0)
                for method in ("goodd","control"):
                    cutoff = float(a["cutoff" if method=="goodd" else "control_cutoff"])
                    decision = a[f"{method}_scores"] > cutoff
                    before,redraw,after = np.moveaxis(decision,1,0)
                    truth = np.broadcast_to(y.astype(bool),before.shape)
                    outcome = [np.ones_like(before),before!=after,before!=redraw,
                               (before!=truth)&(after==truth),(before==truth)&(after!=truth),
                               ~truth,(~truth)&before,(~truth)&after,truth,truth&before,truth&after]
                    by_target = { (int(y[i]),str(g)):np.array([v[:,i].sum() for v in outcome]) for i,g in enumerate(ids)}
                    row = summarize(pair,16,seed,by_target)
                    assert row["flips"] == result[method]["source_flips"]
                    rows.append(dict(method=method,**row))
                    for g,counts in by_target.items():
                        pooled[method][g] += counts
        for method,counts in pooled.items():
            rows.append(dict(method=method,**summarize(pair,16,"pooled",counts)))
    with (HERE/"decision-summary.csv").open("w",newline="") as out:
        writer=csv.DictWriter(out,rows[0]);writer.writeheader();writer.writerows(rows)
    info = dict(fits=len(validation),literal_forward_checks=sum(r["literal_checks"] for r in validation),
                literal_decision_disagreements=sum(r["literal_disagreements"] for r in validation),
                max_literal_abs_score_discrepancy=max(r["literal_max_abs_error"] for r in validation),
                paired_target_trials_per_detector=sum(r["goodd"]["pairs"] for r in validation),
                control_direct_test_target_forwards=3*sum(r["control"]["pairs"] for r in validation),
                control_source_flips=sum(r["control"]["source_flips"] for r in validation),
                control_redraw_flips=sum(r["control"]["redraw_flips"] for r in validation),
                control_max_abs_delta=max(max(r["control"]["max_redraw_abs_diff"],r["control"]["max_source_abs_diff"]) for r in validation),
                sum_training_seconds=sum(r["training_seconds"] for r in validation),
                sum_audit_seconds=sum(r["audit_seconds"] for r in validation),
                gpu=sorted({r["gpu"] for r in validation}))
    (HERE/"validation.json").write_text(json.dumps(info,indent=2)+"\n")
    print(json.dumps(info,indent=2))


if __name__ == "__main__":
    report()
