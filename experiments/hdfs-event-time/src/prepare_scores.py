"""Index each distinct early-window directed multigraph once, preserving every block."""
import array
import csv
import gzip
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "scores"
ROLES = {"train": 0, "cal": 1, "test": 2}


@lru_cache(maxsize=8192)
def signature(events):
    tokens = list(map(int, events.split()))
    if not tokens:
        raise ValueError("Block without an observed event")
    nodes = tuple(sorted(Counter(tokens).items()))
    edges = tuple(sorted((a, b, count) for (a, b), count in Counter(zip(tokens, tokens[1:])).items()))
    return nodes, edges


def main():
    columns = {k: array.array(t) for k, t in dict(block="q", ready="q", role="B", label="B", pattern="i").items()}
    keys = {}
    vocabulary_size = 1
    with gzip.open(ROOT / "derived/blocks.csv.gz", "rt", newline="") as data:
        for row in csv.DictReader(data):
            graph = signature(row['events'])
            role = ROLES[row["split"]]
            y = int(row["label"])
            if role == 0 and y == 0:
                vocabulary_size = max(vocabulary_size, graph[0][-1][0] + 1)
            pid = keys.setdefault(graph, len(keys))
            for name, value in (("pattern", pid), ("role", role), ("label", y), ("ready", int(row['ready_ts'])),
                                ("block", int(row['block_id'].removeprefix('blk_')))):
                columns[name].append(value)
    cols = {k: np.asarray(v) for k, v in columns.items()}
    if len(np.unique(cols['block'])) != len(cols['block']) or (np.diff(cols['ready']) < 0).any():
        raise ValueError("Inputs must be unique and chronologically ordered")
    training = np.flatnonzero((cols["role"] == 0) & (cols["label"] == 0))
    idx = np.sort(np.random.default_rng(41).choice(training, min(1024, len(training)), replace=False))
    if len(idx) % 64 == 1:
        idx = idx[:-1]
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT / 'block-index.npz', train_sample=idx, vocab=vocabulary_size, **cols)
    with gzip.open(OUT / 'pattern-index.jsonl.gz','wt') as stream:
        for nodes,edges in keys:
            stream.write(json.dumps([nodes, edges], separators=(',', ':')) + '\n')
    print(f"{len(cols['block'])} blocks, {len(keys)} distinct graphs, {vocabulary_size} template IDs, {len(idx)} sampled training blocks")


if __name__ == "__main__":
    main()
