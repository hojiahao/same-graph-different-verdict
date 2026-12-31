"""Build two held-out structural views from the original archives, without PyG.

Use --data containing GOODZINC.zip (citrinegui/GOOD revision
29cf40c24604cefaf95f9bd8eb055608ad09da86), deezer_ego_nets.zip and
twitch_egos.zip (TU). Only four scaffold members are read from GOODZINC.zip.
The published views support offline replay without these source archives.
"""
import argparse
import hashlib
import zipfile
from pathlib import Path

import numpy as np

from run import ROOT, adjacency_views

SEED = 17027
INDEX = {"zinc": 11, "social": 12}
ROLES = ("train", "cal", "cal_pool", "id_pool", "test_id", "ood_pool", "test_ood")
SIZES = (1024, 512, 512, 1024, 768, 1024, 768)
TAGS = {
    "train": "f12a794bedb137f4d03c3a02623710c20deeda5f70dbea0dfe27b540ecde15b6",
    "id_val": "0f2d45bbfe3b0c4ac9f658428bae6d4cd635dc5b19ece4def0b0120719a1be4f",
    "id_test": "383b72f7758c481b958d3d0ebc2f5d92626bf95a693e4319cbc2119416f23ddd",
    "test": "da8acf9e46fd209f5e67247d9234bf5054febb0b3d66f14642e5cb406d942220",
    "deezer_ego_nets": "4897fe80ad8fe6623b1765dcb38bcb761b12021e40ee1cb91ca65b80509d8ee9",
    "twitch_egos": "b691bae434805f69c730c632e39ecde515c53fadfe1a9486741438bae9aa3160",
}


def check_file(stream, key):
    digest = hashlib.sha256()
    for piece in iter(lambda: stream.read(1 << 20), b""):
        digest.update(piece)
    if digest.hexdigest() != TAGS[key]:
        raise ValueError(f"Unexpected source file for {key}")


def zinc_split(archive, key, count, rng):
    member = f"GOODZINC/scaffold/processed/covariate_{key}.pt"
    with archive.open(member) as stream:
        check_file(stream, key)
    # The checked PyG InMemoryDataset contains local edge indices, original
    # record IDs, scaffold IDs and slice offsets. No pickle execution needed.
    with archive.open(member) as stream, zipfile.ZipFile(stream) as tensors:
        def tensor(i):
            return np.frombuffer(tensors.read(f"archive/data/{i}"), dtype="<i8")

        edges = tensor(1).reshape(2, -1)
        ids, scaffold = tensor(4), tensor(5)
        first_slice = 6 if key == "test" else 7  # OOD test omits env_id.
        nodes, offsets = tensor(first_slice), tensor(first_slice + 1)
        assert len(nodes) == len(offsets) == len(ids) + 1 and offsets[-1] == edges.shape[1]
        chosen = rng.permutation(len(ids))[:count]
        sizes = np.diff(nodes)[chosen]
        selected = []
        start = 0
        for i, n in zip(chosen, sizes, strict=True):
            sub = edges[:, offsets[i]:offsets[i + 1]]
            assert sub.min() >= 0 and sub.max() < n
            selected.append(sub + start)
            start += n
        names = [f"ZINC:{idx}" for idx in ids[chosen]]
        return names, sizes, np.column_stack(selected), scaffold[chosen]


def social_split(folder, key, count, rng):
    path = folder / (key + ".zip")
    with path.open("rb") as stream:
        check_file(stream, key)
    with zipfile.ZipFile(path) as archive:
        prefix = f"{key}/{key}_"
        group = np.fromstring(archive.read(prefix + "graph_indicator.txt"), sep=" ", dtype=int) - 1
        assert np.all(group[1:] >= group[:-1])
        sizes = np.bincount(group)
        chosen = rng.permutation(len(sizes))[:count]
        selected_sizes = sizes[chosen]
        starts = np.cumsum(sizes) - sizes
        delta = np.zeros(len(sizes), dtype=int)
        delta[chosen] = np.cumsum(selected_sizes) - selected_sizes - starts[chosen]
        keep = np.zeros(len(sizes), dtype=bool)
        keep[chosen] = True
        blocks = []
        with archive.open(prefix + "A.txt") as stream:
            while piece := stream.read(1 << 20):
                if not piece.endswith(b"\n"):
                    piece += stream.readline()
                edges = np.fromstring(piece.replace(b",", b" "), sep=" ", dtype=int).reshape(-1, 2) - 1
                assert np.array_equal(group[edges[:, 0]], group[edges[:, 1]])
                sub = edges[keep[group[edges[:, 0]]]]
                blocks.append(sub + delta[group[sub[:, :1]]])
        names = [f"{key}:{idx+1}" for idx in chosen]
        return names, selected_sizes, np.vstack(blocks).T


def selected_views(sets):
    """Compute the same simple-graph features as run.graph_views."""
    names = [name for ids, _, _ in sets for name in ids]
    assert len(names) == len(set(names)) == sum(SIZES)

    def graphs():
        for _, sizes, edges in sets:
            group = np.repeat(np.arange(len(sizes)), sizes)
            starts = np.cumsum(sizes) - sizes
            assert np.array_equal(group[edges[0]], group[edges[1]])
            neighbors = [[set() for _ in range(n)] for n in sizes]
            for u, v in edges.T:
                if u == v:
                    continue
                i = group[u]
                left, right = u - starts[i], v - starts[i]
                neighbors[i][left].add(right)
                neighbors[i][right].add(left)
            yield from neighbors

    a, b, n = adjacency_views(graphs())
    return dict(names=np.asarray(names), a=a, b=b, n=n)


def prepare(folder, dataset):
    rng = np.random.default_rng([SEED, INDEX[dataset]])
    cuts = np.cumsum(SIZES)[:-1]
    roles = dict(zip(ROLES, np.split(np.arange(sum(SIZES)), cuts), strict=True))
    if dataset == "zinc":
        with zipfile.ZipFile(folder / "GOODZINC.zip") as archive:
            names = ("train", "id_val", "id_test", "test")
            counts = (SIZES[0], sum(SIZES[1:3]), sum(SIZES[3:5]), sum(SIZES[5:]))
            parts = [zinc_split(archive, key, count, rng) for key, count in zip(names, counts, strict=True)]
        scaffolds = np.concatenate([part[3] for part in parts])
        assert not np.intersect1d(scaffolds[:cuts[4]], scaffolds[cuts[4]:]).size
        return roles | selected_views([part[:3] for part in parts]) | dict(scaffold=scaffolds)
    return roles | selected_views([
        social_split(folder, "deezer_ego_nets", sum(SIZES[:5]), rng),
        social_split(folder, "twitch_egos", sum(SIZES[5:]), rng),
    ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "rerun/external-shift")
    parser.add_argument("--dataset", choices=INDEX)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    for dataset in ([args.dataset] if args.dataset else INDEX):
        views = prepare(args.data, dataset)
        np.savez_compressed(args.output / f"{dataset}-views.npz", **views)
        print(dataset, "ready", len(views["names"]), flush=True)
