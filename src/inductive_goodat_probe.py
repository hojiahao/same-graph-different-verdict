"""Locate nonfinite GOODAT loss terms on CPU without altering model arithmetic.

Use the original Python 3.9 / PyTorch 1.11 stack without --legacy-kl.
Use --legacy-kl only for the separate compatibility run on PyTorch 2.10.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Batch
from torch_geometric.loader import DataLoader

from inductive_goodat import experiment, original_examples, upstream
from run import PAIRS


def diagnose(args, batch, model, adapt):
    """Observe actual return values and inspect the pinned jointp local variables."""
    nonfinite = Counter()
    joint_steps = []
    invalid_root = 0
    overflow = 0
    step = 0

    def inspect(frame, event, value):
        nonlocal step, invalid_root, overflow
        if event != "return" or frame.f_code.co_filename != "model.py":
            return
        name = frame.f_code.co_name
        if name not in ("subgraphloss", "csubgraphloss", "jointp", "IBLoss"):
            return
        if name == "IBLoss":
            step += 1
        if torch.isfinite(value).all():
            return
        nonfinite[name] += 1
        if name == "jointp":
            joint_steps.append(step + 1)
            # Match the original matrix power in model.py, including its dtype.
            rho = frame.f_locals["rho"]
            invalid_root += int(np.any(1 - rho**2 < 0))
            with np.errstate(over="ignore", invalid="ignore"):
                overflow += int(np.isposinf(np.exp(frame.f_locals["expp"])).any())

    previous = sys.getprofile()
    sys.setprofile(inspect)
    try:
        info, scores = experiment(args, batch, model, adapt)
    finally:
        sys.setprofile(previous)
    assert step == info["steps"]
    assert nonfinite["IBLoss"] == step - info["finite_losses"]
    info.update(nonfinite=dict(nonfinite), first_joint_failures=joint_steps[:5],
                last_joint_failures=joint_steps[-5:], sqrt_invalid_steps=invalid_root,
                exp_overflow_steps=overflow)
    return info, scores


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--vendor", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--legacy-kl", action="store_true")
    p.set_defaults(device="cpu", steps=None)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    results = []
    raw = {}
    for left, right in PAIRS:
        args.pair = f"{left}-{right}"
        model, adapt = upstream(args.vendor / "GOODAT", "cpu", left)
        examples = original_examples(args.pair)
        half = len(examples) // 2
        shared = examples[:half - 15] + examples[half:-15]
        torch.manual_seed(1)
        original = next(iter(DataLoader(examples, batch_size=9999, shuffle=True)))
        cohorts = {"original": original,
                   "ID": Batch.from_data_list(shared + examples[half - 15:half]),
                   "OOD": Batch.from_data_list(shared + examples[-15:])}
        for label, batch in cohorts.items():
            if label != "original":
                torch.manual_seed(1)
            info, values = diagnose(args, batch, model, adapt)
            results.append(dict(**info, label=label))
            raw[f"{left}_{label}"] = values
            print(args.pair, label, info["nonfinite"], flush=True)
    (args.output / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    np.savez_compressed(args.output / "scores.npz", **raw)


if __name__ == "__main__":
    main()
