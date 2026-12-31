"""Generate and run the ten matched TU splits without changing the original study.

    python3 -B src/multiseed.py prepare
    python3 -B src/multiseed.py check
    python3 -B src/multiseed.py fit --refit-original --workers 3
    python3 -B src/multiseed.py verify --refit-original

Run from the repository root after fetching the six TU archives and both
pinned implementations as in README.md. For a fresh run, pass a new
--output directory to each command. The ten-seed experiment refits all 60
models. Omitting --refit-original reuses the first three H200 exports.
"""

import argparse
import csv
import hashlib
import multiprocessing
import os
import zipfile
from pathlib import Path

import numpy as np

from run import BATCHES, PAIRS, ROOT, SEEDS, parts, save_csv

EXTRA = (101, 131, 157, 181, 211, 239, 269)
ALL_SEEDS = (*SEEDS, *EXTRA)
NAMES = tuple("-".join(pair) for pair in PAIRS)
H200 = ROOT / "experiments/h200-nvl"
EXTERNAL = H200 / "external"
MODELS = ("hgood", "goodd")
ROLES = ("train", "calibration", "cal_peers", "test_ID_peers",
         "test_ID", "test_OOD_peers", "test_OOD")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tu_sizes():
    data = ROOT / "data"
    checksums = {name: h for h, name in
                 (line.split() for line in (data / "SHA256SUMS").read_text().splitlines())}
    sizes = {}
    for pair in PAIRS:
        for name in pair:
            path = data / f"{name}.zip"
            if digest(path) != checksums[path.name]:
                raise ValueError(f"Unexpected TU archive: {path}")
            with zipfile.ZipFile(path) as archive:
                sizes[name] = len(archive.read(f"{name}/{name}_graph_labels.txt").splitlines())
    return sizes


def make_splits():
    sizes = tu_sizes()
    rows = []
    for ix, (left, right) in enumerate(PAIRS):
        n = sizes[left]
        for seed in ALL_SEEDS:
            groups = parts(n, sizes[right], seed)
            used = np.concatenate(groups)
            if len(np.unique(used)) != len(used):
                raise ValueError("A graph has multiple split roles")
            roles = dict(zip(ROLES, groups, strict=True))
            for batch in BATCHES:
                rng = np.random.default_rng([seed, ix, batch])
                roles[f"frozen_B{batch}"] = rng.choice(roles["train"], batch-1, replace=False)
            for role, indices in roles.items():
                for i in indices:
                    gid = f"{left}:{i+1}" if i < n else f"{right}:{i-n+1}"
                    rows.append(dict(pair=f"{left}-{right}", seed=str(seed), role=role, graph=gid))
    with (ROOT / "results/splits.csv").open() as f:
        original = list(csv.DictReader(f))
    if [r for r in rows if int(r["seed"]) in SEEDS] != original:
        raise ValueError("Rebuilt original splits differ from the H200 study")
    return rows


def require_splits(path, prepare):
    rows = make_splits()
    if path.exists():
        with path.open() as f:
            if list(csv.DictReader(f)) != rows:
                raise ValueError(f"Existing {path} has different split assignments")
    elif prepare:
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".partial")
        save_csv(partial, rows)
        partial.replace(path)
    else:
        raise FileNotFoundError(f"Run prepare first for {path}")
    print(f"Verified {len(rows)} split rows, including all three original seeds. "
          f"SHA-256 {digest(path)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "check", "smoke", "fit", "verify"])
    parser.add_argument("--output", type=Path, default=ROOT / "results/multiseed")
    parser.add_argument("--models", choices=MODELS, nargs="+", default=MODELS)
    parser.add_argument("--pairs", choices=NAMES, nargs="+", default=NAMES)
    parser.add_argument("--seeds", type=int, choices=ALL_SEEDS, nargs="+", default=ALL_SEEDS)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--refit-original", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    args.output = args.output.resolve()
    require_splits(args.output / "splits.csv", args.command == "prepare")
    if args.command == "prepare":
        return

    for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[var] = "1"
    os.environ["OUTDATED_IGNORE"] = "1"
    from multiseed_train import check_environment, run_job

    if args.command == "check":
        check_environment(args.device)
        return
    jobs = [(args, model, pair, seed) for seed in args.seeds for pair in args.pairs
            for model in args.models]
    if len(set(job[1:] for job in jobs)) != len(jobs):
        parser.error("Repeated model, pair or seed")
    if args.command == "smoke":
        # One epoch per detector in a separate tree. Never a production checkpoint.
        jobs = [(args, model, args.pairs[0], args.seeds[0]) for model in args.models]
    if args.workers == 1 or args.command == "verify":
        for job in jobs:
            print(run_job(job), flush=True)
    else:
        with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
            for result in pool.imap_unordered(run_job, jobs):
                print(result, flush=True)
    print(f"Completed {len(jobs)} {args.command} tasks.", flush=True)


if __name__ == "__main__":
    main()
