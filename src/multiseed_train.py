"""Checkpoint and export workers for multiseed.py."""

import contextlib
import csv
import fcntl
import json
import os
import platform
import shutil
import sys
from pathlib import Path

import numpy as np

from multiseed import EXTERNAL, H200, ROOT, SEEDS, digest
from replay_full import replay

PINNED = {
    ROOT / "vendor/HGOOD/model.py": "fb9b3b184447a2c093e72f6edc74fbdac72e914b8821a8f50e041159b1b03332",
    ROOT / "vendor/HGOOD/data_loader.py": "3ab7a1f7b7c6523acbec1103cd752f45365e544263345c33acc57040cdf9daf3",
    EXTERNAL / "upstream/model.py": "685c239ca229c703cadbe662d17b845453e5dfac07d3a201fce1630459e25129",
}


def check_environment(device):
    for path, expected in PINNED.items():
        if digest(path) != expected:
            raise ValueError(f"Upstream file does not match pinned revision: {path}")
    if str(EXTERNAL) not in sys.path:
        sys.path.insert(0, str(EXTERNAL))
    import faiss
    import torch
    import torch_geometric
    import goodd_train
    import full_export
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    torch.set_num_threads(1)
    info = dict(torch=str(torch.__version__), pyg=torch_geometric.__version__, faiss=faiss.__version__,
                numpy=np.__version__, python=platform.python_version(), cuda=torch.version.cuda,
                device=torch.cuda.get_device_name(0) if device == "cuda" else "cpu")
    print(json.dumps(info), flush=True)
    return info


def verify_export(path, split, pair, seed, checkpoint):
    with split.open() as f:
        rows = [r for r in csv.DictReader(f) if r["pair"] == pair and int(r["seed"]) == seed]
    graphs = list(dict.fromkeys(r["graph"] for r in rows))
    training = [r["graph"] for r in rows if r["role"] == "train"]
    with np.load(path) as data:
        np.testing.assert_array_equal(data["graph_ids"], graphs)
        np.testing.assert_array_equal(data["train_ids"], training)
        if data["checkpoint_sha256"].item() != digest(checkpoint):
            raise ValueError(f"Checkpoint mismatch for {path}")
        for field in ("g_f", "g_s", "static_score", "g_mean", "g_std"):
            if not np.isfinite(data[field]).all():
                raise ValueError(f"Nonfinite {field} in {path}")
        if data["g_std"].item() <= 0 or data["static_score"].shape != (len(graphs),):
            raise ValueError(f"Invalid scores in {path}")
        for field in ("g_f", "g_s"):
            x = data[field]
            if len(x) != len(graphs) or np.any(np.linalg.norm(x, axis=1) == 0):
                raise ValueError(f"Invalid {field} embeddings in {path}")


def train_and_export(model, pair, seed, dest, split, device, smoke, checkpoint):
    import torch
    import full_train
    import full_export
    import goodd_train
    import bank_vectors
    tag = checkpoint.stem
    epochs = 400 if model == "hgood" else goodd_train.SETTINGS[pair][0]
    if smoke:
        epochs = 1
    if not checkpoint.exists():
        options = ["--splits", str(split), "--device", device, "--epochs", str(epochs)]
        if model == "hgood":
            full_train.main(["--pair", pair, "--seed", str(seed), "--out", str(checkpoint), *options])
        else:
            goodd_train.main([pair, str(seed), "--out", str(checkpoint.parent), *options])
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = state["config"] if model == "hgood" else state
    if (cfg["pair"], cfg["seed"], cfg["epochs"]) != (pair, seed, epochs):
        raise ValueError(f"Wrong training configuration in {checkpoint}")
    if model == "hgood":
        full_export.run(checkpoint, dest, torch.device(device), [16], splits_path=split)
    else:
        bank_vectors.export(checkpoint, dest / "exports", splits_path=split)
        replay(dest / f"exports/{tag}.npz", split, pair, seed, 16, dest / "replay")


def run_job(job):
    args, model, pair, seed = job
    smoke = args.command == "smoke"
    base = args.output / "smoke" if smoke else args.output
    dest = base / model
    tag = f"{pair}-{seed}"
    split = args.output / "splits.csv"
    export = dest / f"exports/{tag}.npz"
    record = dest / f"runs/{tag}.json"
    checkpoint = dest / f"checkpoints/{tag}.pt"
    reuse = seed in SEEDS and not (smoke or args.refit_original)
    if reuse:
        checkpoint = (H200 / "hgood/full/checkpoints" if model == "hgood"
                      else EXTERNAL / "runs") / f"{tag}.pt"
    config = dict(model=model, pair=pair, seed=seed, reused=reuse, smoke=smoke,
                  split_sha256=digest(split))
    if record.exists():
        prior = json.loads(record.read_text())
        if not config.items() <= prior.items() or digest(export) != prior["export_sha256"]:
            raise ValueError(f"Conflicting or changed result: {record}")
        verify_export(export, split, pair, seed, checkpoint)
        return f"Verified {model}/{tag}"
    if args.command == "verify":
        raise FileNotFoundError(record)
    for folder in ("checkpoints", "exports", "runs", "replay", "logs"):
        (dest / folder).mkdir(parents=True, exist_ok=True)
    print(f"Starting {model}/{tag}", flush=True)
    with (dest / f"logs/{tag}.log").open("a", buffering=1) as log:
        fcntl.flock(log, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            if reuse:
                directory = H200 / "hgood/full/exports" if model == "hgood" else EXTERNAL / "bank-exports"
                source = directory / export.name
                verify_export(source, split, pair, seed, checkpoint)
                if export.exists() and digest(export) != digest(source):
                    raise ValueError(f"Refusing to overwrite a different export: {export}")
                if not export.exists():
                    try:
                        os.link(source, export)
                    except OSError:
                        shutil.copyfile(source, export)
            else:
                if export.exists() and export.stat().st_nlink > 1:
                    raise ValueError("Choose a fresh output directory for refits")
                config["environment"] = check_environment(args.device)
                train_and_export(model, pair, seed, dest, split, args.device, smoke, checkpoint)
            verify_export(export, split, pair, seed, checkpoint)
            config.update(export_sha256=digest(export), checkpoint_sha256=digest(checkpoint))
            temp = record.with_suffix(".partial")
            temp.write_text(json.dumps(config, indent=2) + "\n")
            temp.replace(record)
    return f"Completed {model}/{tag}"
