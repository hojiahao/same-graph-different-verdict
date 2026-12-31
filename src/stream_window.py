"""Build a longer HDFS event window on the original time split and paired test blocks."""
import argparse
import csv
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile

import numpy as np


HDFS = Path(__file__).resolve().parents[1] / "experiments/hdfs-event-time"
ARCHIVE_MD5 = "76a24b4d9a6164d543fb275f89773260"
BASE_WINDOW = 60
BATCH = 16


def intake(path):
    with path.open(newline="") as stream:
        return {row["key"]: int(row["value"]) for row in csv.DictReader(stream)}


def parse(archive_path, dest, window):
    with archive_path.open("rb") as raw:
        digest = hashlib.md5()
        for chunk in iter(lambda: raw.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != ARCHIVE_MD5:
        raise ValueError("Unexpected HDFS_v1.zip checksum")
    parser = dest / "parse"
    labels = dest / "labels.csv"
    subprocess.run(["g++", "-O2", "-std=c++17", "-Wall", "-Wextra", "-pedantic",
                    str(HDFS / "scripts/parse.cpp"), "-o", str(parser)], check=True)
    with zipfile.ZipFile(archive_path) as archive:
        with archive.open("preprocessed/anomaly_label.csv") as src, labels.open("wb") as out:
            shutil.copyfileobj(src, out)
        # Keep the full log in the archive. Only the per-block sequences reach disk.
        with archive.open("HDFS.log") as log, (dest / "rows.csv").open("wb") as rows:
            with subprocess.Popen([str(parser), str(labels), str(dest), str(window)],
                                  stdin=subprocess.PIPE, stdout=rows) as proc:
                with proc.stdin:
                    shutil.copyfileobj(log, proc.stdin, 1024 * 1024)
                if proc.wait():
                    raise RuntimeError("HDFS parser failed")
    current = intake(dest / "intake.csv")
    original = intake(HDFS / "derived/intake.csv")
    for key in ("first_ts", "cal_start", "test_start", "end_exclusive", "rows", "raw_labelled_blocks"):
        if current[key] != original[key]:
            raise ValueError(f"Source population or time split changed: {key}")
    return current


def intersection(dest, window, original):
    """A longer window can only remove a chronological suffix within each split."""
    cut = np.flatnonzero(original["role"] == 2)
    paired = cut[:len(cut) // BATCH * BATCH]
    roles = {"train": 0, "cal": 1, "test": 2}
    members = {split: np.flatnonzero(original["role"] == code) for split, code in roles.items()}
    counts = dict.fromkeys(roles, 0)
    derived = dest / "derived"
    derived.mkdir()
    with (dest / "rows.csv").open(newline="") as rows, gzip.open(
            derived / "blocks.csv.gz", "wt", newline="", compresslevel=1) as data:
        reader = csv.DictReader(rows)
        writer = csv.DictWriter(data, fieldnames=reader.fieldnames)
        writer.writeheader()
        for row in reader:
            split = row["split"]
            index = counts[split]
            ref = members[split][index]
            if (int(row["block_id"].removeprefix("blk_")) != original["block"][ref]
                    or int(row["label"]) != original["label"][ref]
                    or int(row["ready_ts"]) != original["ready"][ref] + window - BASE_WINDOW):
                raise ValueError(f"Unpaired block, label or origin time in {split} at {index}")
            counts[split] += 1
            if split != "test" or index < len(paired):
                writer.writerow(row)
    # Indexing/replay uses the same deterministic truncation before any tie permutation.
    common = min(len(paired), counts["test"]) // BATCH * BATCH
    if common < BATCH:
        raise ValueError("No aligned test batch")
    return counts, paired[:common]


def index(dest, out):
    spec = importlib.util.spec_from_file_location("prepare_scores", HDFS / "src/prepare_scores.py")
    prepare = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prepare)
    prepare.ROOT = dest
    prepare.OUT = out
    prepare.main()


def build(archive, output, window):
    if window < BASE_WINDOW:
        raise ValueError("This paired analysis requires a window of at least 60 seconds")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"Use a new or empty directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        dest = Path(tmp)
        out = dest / "result"
        metadata = parse(archive, dest, window)
        with np.load(HDFS / "scores/block-index.npz") as data:
            original = {k: data[k] for k in ("role", "label", "ready", "block")}
        counts, paired = intersection(dest, window, original)
        index(dest, out)
        with np.load(out / "block-index.npz") as data:
            test = np.flatnonzero(data["role"] == 2)[:len(paired)]
            if not np.array_equal(data["block"][test], original["block"][paired]):
                raise ValueError("Mismatched test population after graph indexing")
            if int(data["vocab"]) != metadata["training_vocabulary_size"] + 1:
                raise ValueError("Training vocabulary mismatch")
            stats = dict(window_seconds=window, baseline_seconds=BASE_WINDOW, archive_md5=ARCHIVE_MD5,
                         eligible_blocks=counts, baseline_test_blocks=int((original["role"] == 2).sum()),
                         paired_test_blocks=len(test), paired_anomalies=int(data["label"][test].sum()),
                         unique_graphs=int(data["pattern"].max()) + 1, batch_size=BATCH)
        for name in ("intake.csv", "vocabulary.csv", "window-order-ties.csv"):
            (dest / name).replace(out / name)
        (out / "window.json").write_text(json.dumps(stats, indent=2) + "\n")
        out.replace(output)
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("--archive", type=Path, default=HDFS / "raw/HDFS_v1.zip")
    cmd.add_argument("--window", type=int, default=300)
    cmd.add_argument("--output", type=Path, required=True)
    args = cmd.parse_args()
    build(args.archive, args.output, args.window)
