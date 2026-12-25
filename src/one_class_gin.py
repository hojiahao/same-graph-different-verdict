"""Train a one-class GIN on ID graphs and intervene on graph-level normalization.

Use --train to fit on CUDA. The default replays the stored pooled vectors and
readout on CPU. Training never sees a companion panel or a held-out graph.
"""
import argparse
import csv
import json
import zipfile
from pathlib import Path

import numpy as np

from normalization_audit import (CHECKSUMS, EPSILON, SOCIAL, ROLES, compare,
                                 digest, summarize_split)
from run import PAIRS, ROOT, SEEDS, parts, save_csv

OUT = ROOT / "results/one-class-gin"
EPOCHS = 100


def graph_arrays(folder, name, checksum):
    archive = folder / (name + ".zip")
    if digest(archive) != checksum:
        raise ValueError(f"Unexpected data for {name}")
    with zipfile.ZipFile(archive) as z:
        indicator = next(n for n in z.namelist() if n.endswith("_graph_indicator.txt"))
        group = np.fromstring(z.read(indicator), sep=" ", dtype=np.int64) - 1
        edges = z.read(indicator.removesuffix("graph_indicator.txt") + "A.txt")
        u, v = np.fromstring(edges.replace(b",", b" "), sep=" ", dtype=np.int64).reshape(-1, 2).T - 1
    assert np.array_equal(group[u], group[v])
    return group, u, v


def batch(graphs, selected, device):
    import torch

    group, u, v = graphs
    membership = np.full(group.max()+1, -1)
    membership[selected] = np.arange(len(selected))
    nodes = membership[group] >= 0
    include = nodes[u] & (u != v)
    local = np.cumsum(nodes) - 1
    left, right = local[u[include]], local[v[include]]
    n = int(nodes.sum())
    links = np.unique(np.r_[left*n + right, right*n + left])
    src, dst = np.divmod(links, n)
    degrees = np.minimum(np.bincount(src, minlength=n), 15)
    features = torch.as_tensor(np.eye(16, dtype=np.float32)[degrees], device=device)

    def sparse(rows, cols, size):
        indices = torch.as_tensor(np.stack((rows, cols)), device=device)
        return torch.sparse_coo_tensor(indices, torch.ones(len(cols), device=device), size).coalesce()

    adjacency = sparse(src, dst, (n, n))
    pool = sparse(membership[group[nodes]], np.arange(n), (len(selected), n))
    return features, adjacency, pool


def learn(graphs, seed, train, path):
    import torch
    from torch import nn

    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda")
    train_batch = batch(graphs[0], train, device)
    layers = nn.ModuleList([
        nn.Sequential(nn.Linear(16, 16, bias=False), nn.LeakyReLU(0.1),
                      nn.Linear(16, 16, bias=False), nn.LeakyReLU(0.1))
        for _ in range(2)
    ]).to(device)
    head = nn.Linear(32, 8, bias=False).to(device)

    def encode(data):
        x, adjacency, pool = data
        outputs = []
        for layer in layers:
            x = layer(x + torch.sparse.mm(adjacency, x))
            outputs.append(torch.sparse.mm(pool, x))
        return torch.cat(outputs, dim=1)

    def represent():
        pooled = encode(train_batch)
        var, mean = torch.var_mean(pooled, dim=0, correction=0)
        normalized = (pooled - mean) / torch.sqrt(var + EPSILON)
        return head(torch.relu(normalized))

    optimizer = torch.optim.Adam([*layers.parameters(), *head.parameters()], lr=1e-3, weight_decay=1e-5)
    with torch.no_grad():
        center = represent().mean(0)
        center = torch.where(center < 0, center.clamp(max=-.1), center.clamp(min=.1))
    history = []
    for _ in range(EPOCHS):
        optimizer.zero_grad()
        loss = (represent() - center).square().sum(1).mean()
        loss.backward()
        optimizer.step()
        history.append(loss.detach())
    with torch.no_grad():
        vectors = [encode(batch(g, np.arange(g[0].max()+1), device)).cpu().numpy() for g in graphs]
        np.savez_compressed(path, train=train, sizes=[len(x) for x in vectors],
                            embeddings=np.vstack(vectors), head=head.weight.cpu().numpy(),
                            center=center.cpu().numpy(), losses=torch.stack(history).cpu().numpy(),
                            **{name: w.cpu().numpy() for name, w in layers.state_dict().items()})


def score(state, target, reference):
    vectors, weights, center = state
    panel = vectors[reference]
    z = (vectors[target] - panel.mean(axis=-2)) / np.sqrt(panel.var(axis=-2) + EPSILON)
    return np.square(np.maximum(0, z) @ weights.T - center).sum(axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT/"data")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    checks = json.loads((ROOT/"results/manifest.json").read_text())["archives_sha256"] | CHECKSUMS
    rows = []
    for index, pair in enumerate([*PAIRS, SOCIAL]):
        label = "-".join(pair)
        if args.train:
            graphs = [graph_arrays(args.data, name, checks[name]) for name in pair]
        pooled, disjoint, rankings = {}, {}, []
        for seed in SEEDS:
            directory = args.output if args.train else OUT
            path = directory / f"{label}-{seed}.npz"
            if args.train:
                train = parts(*(g[0].max()+1 for g in graphs), seed)[0]
                learn(graphs, seed, train, path)
            with np.load(path) as fit:
                groups = parts(*fit["sizes"], seed)
                np.testing.assert_array_equal(fit["train"], groups[0])
                names = [f"{dataset}:{i+1}" for dataset, n in zip(pair, fit["sizes"]) for i in range(n)]
                assert len(fit["losses"]) == EPOCHS and np.isfinite(fit["losses"]).all()
                state = tuple(fit[k].astype(float) for k in ("embeddings", "head", "center"))
            split_file = "independent/social-splits.csv" if pair == SOCIAL else "splits.csv"
            with (ROOT / "results" / split_file).open() as stream:
                split = [r for r in csv.DictReader(stream) if r["pair"] == label and int(r["seed"]) == seed]
            for role, ids in zip(ROLES, groups):
                assert [names[i] for i in ids] == [r["graph"] for r in split if r["role"] == role]
            counts, alt, scores = compare(index, label, names, state, groups, seed, args.output, score=score)
            for book, results in ((pooled, counts), (disjoint, alt)):
                for key, vals in results.items():
                    book[key] = book.get(key, 0) + vals
            rankings.append(scores)
            rows.append(summarize_split(label, seed, counts, alt, scores))
            print(label, seed, rows[-1]["excess_pp"], flush=True)
        averages = {k: np.mean([s[k] for s in rankings]) for k in rankings[0]}
        rows.append(summarize_split(label, "pooled", pooled, disjoint, averages))
        save_csv(args.output / "summary.csv", rows)
    if args.train:
        import torch
        metadata = dict(device=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
                        numpy=np.__version__, seeds=SEEDS, epochs=EPOCHS, archives=checks,
                        script_sha256=digest(Path(__file__)), audit_sha256=digest(Path(__file__).with_name("normalization_audit.py")))
        (args.output / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
