"""Prepare disjoint structural transfer tests from the four pinned TU archives."""
import argparse
import hashlib
from pathlib import Path

import numpy as np

from one_class_gin import graph_arrays
from run import ROOT, adjacency_views, save_csv

SOURCE = ROOT / "results/molecular-forecast"
SEED = 17027
CHECKSUM = {
    "AIDS": "ef65a8095846588ffd6e17f95c1968a247d8ada7295a61209c401bda23d19ab9",
    "NCI1": "10e1458f3bd9224f14e6d7627e74dcfd13e48d376d73935e7bd2900590ef1d82",
    "Mutagenicity": "6230f94ba246b76834fb51ffa138370477b7bf8a784ade92c5e0586780d2ae0e",
    "FRANKENSTEIN": "fe84af293c404d97e3f643c310560f0517f0e3fae33709070437465d164ce5e6",
}
PAIRS = {
    21: ("NCI1", "Mutagenicity"),
    22: ("Mutagenicity", "NCI1"),
    23: ("NCI1", "FRANKENSTEIN"),
    24: ("FRANKENSTEIN", "NCI1"),
    25: ("NCI1", "NCI1"),
}
ROLES = ("train", "cal", "cal_pool", "id_pool", "test_id", "ood_pool", "test_ood")
SIZES = (512, 256, 256, 256, 256, 256, 256)


def graph_key(adj):
    """An isomorphism-invariant exclusion key. Collisions lead to extra exclusions."""
    labels = [len(row).to_bytes(4, "little") for row in adj]
    for _ in range(4):
        labels = [hashlib.sha256(labels[i] + b"".join(sorted(labels[j] for j in row))).digest()
                  for i, row in enumerate(adj)]
    return hashlib.sha256(b"".join(sorted(labels))).hexdigest()


def graphs(folder, source):
    group, u, v = graph_arrays(folder, source, CHECKSUM[source])
    sizes = np.bincount(group)
    starts = np.cumsum(sizes) - sizes
    np.testing.assert_array_equal(group, np.repeat(np.arange(len(sizes)), sizes))
    adj = [[set() for _ in range(n)] for n in sizes]
    for left, right in zip(u, v, strict=True):
        if left != right:
            i = group[left]
            a, b = int(left - starts[i]), int(right - starts[i])
            adj[i][a].add(b)
            adj[i][b].add(a)
    for i, rows in enumerate(adj, 1):
        # Retain every original AIDS graph for checkpoint parity and exclusion.
        if source == "AIDS" or (len(rows) >= 2 and all(rows)):
            yield f"{source}:{i}", rows


def split(index, catalog):
    a, b = PAIRS[index]
    rng = np.random.default_rng([SEED, index])
    if a == b:
        source = list(catalog[a].values())
        if len(source) < sum(SIZES):
            raise ValueError("Size test has insufficient unique graphs")
        order = sorted(rng.permutation(len(source)), key=lambda i: source[i][1])
        left = [source[i] for i in order[:1536]]
        right = [source[i] for i in order[-512:]]
    else:
        left = [item for key, item in catalog[a].items() if key not in catalog[b]]
        right = [item for key, item in catalog[b].items() if key not in catalog[a]]
    if len(left) < 1536 or len(right) < 512:
        raise ValueError(f"Insufficient graph support for {index}: {len(left)} / {len(right)}")
    selected = [group[i][0] for group, count in [(left, 1536), (right, 512)]
                for i in rng.permutation(len(group))[:count]]
    return selected, len(left), len(right)


def prepare(folder, output):
    excluded = {graph_key(adj) for _, adj in graphs(folder, "AIDS")}
    catalog, keys = {}, {}
    for name in ("NCI1", "Mutagenicity", "FRANKENSTEIN"):
        catalog[name] = {}
        for gid, adj in graphs(folder, name):
            key = graph_key(adj)
            if key not in excluded and key not in catalog[name]:
                catalog[name][key] = gid, len(adj)
                keys[gid] = key
    selections, lines = {}, []
    for index in PAIRS:
        ids, left, right = split(index, catalog)
        assert len({keys[g] for g in ids}) == sum(SIZES)
        selections[str(index)] = ids
        print(index, "eligible:", left, right, flush=True)
        roles = np.repeat(ROLES, SIZES)
        lines.extend(dict(index=index, role=role, graph=gid, key=keys[gid])
                     for gid, role in zip(ids, roles, strict=True))
    unique = sorted(set(gid for ids in selections.values() for gid in ids))
    positions = {g: i for i, g in enumerate(unique)}
    matrices = {key: np.array([positions[g] for g in ids]) for key, ids in selections.items()}
    adjacency = {g: rows for name in catalog for g, rows in graphs(folder, name) if g in positions}
    a, b, sizes = adjacency_views(adjacency[g] for g in unique)
    output.mkdir(exist_ok=True, parents=True)
    save_csv(output / "roles.csv", lines)
    np.savez_compressed(output / "structural.npz", names=unique, a=a, b=b, n=sizes, **matrices)


def graph_records(folder, ids):
    """Return the exact simple graphs in the order of the structural export."""
    wanted = set(ids)
    records = {}
    for name in CHECKSUM:
        if not any(g.startswith(name + ":") for g in ids):
            continue
        for gid, adj in graphs(folder, name):
            if gid in wanted:
                edges = [(i, j) for i, row in enumerate(adj) for j in sorted(row)]
                records[gid] = (gid, len(adj), np.array(edges, dtype=np.int64).T.copy())
    return [records[g] for g in ids]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "rerun/molecular-forecast")
    options = parser.parse_args()
    prepare(options.data, options.output)
