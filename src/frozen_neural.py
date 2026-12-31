"""CPU inference with original AIDS-trained HGOOD and GOOD-D scores.

Reproduce the pinned GIN sum aggregation, HGOOD hypergraph propagation,
and the graph-independent terms of full_export / bank_vectors using torch
tensors. No PyG, FAISS, cluster refit or target-derived training statistics.
"""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn.functional as F

from molecular_holdout import graph_records
from normalization_audit import new_panels
from ranking_banks import views
from run import ROOT, SEEDS, graph_score, kernels, parts, save_csv, threshold

BASE = ROOT / "results/multiseed"
DIGESTS = {"hgood": "fb9b3b184447a2c093e72f6edc74fbdac72e914b8821a8f50e041159b1b03332",
           "goodd": "685c239ca229c703cadbe662d17b845453e5dfac07d3a201fce1630459e25129"}


def prep(records):
    sizes = np.array([n for _, n, _ in records], dtype=int)
    offsets = np.cumsum(sizes) - sizes
    edges = np.hstack([np.asarray(e, dtype=np.int64) + start
                       for (_, _, e), start in zip(records, offsets, strict=True)])
    count = int(sizes.sum())
    graph = np.repeat(np.arange(len(records)), sizes)
    u, v = edges
    if (u == v).any() or not np.array_equal(graph[u], graph[v]):
        raise ValueError("Self edge or cross-graph edge")
    adjacency = sp.coo_matrix((np.ones(len(u), np.float32), (u, v)), shape=(count, count))
    csr = adjacency.tocsr()
    if csr.nnz != len(u) or (csr != csr.T).nnz:
        raise ValueError("Input must use simple undirected graphs")
    deg = np.bincount(u, minlength=count)
    inv = torch.from_numpy(deg).float().clamp_min(1).reciprocal().numpy()
    rw = adjacency @ sp.diags(inv)
    power = rw
    structural = np.zeros((count, 32), np.float32)
    for i in range(16):
        if i:
            power = power @ rw
        structural[:, i] = power.diagonal()
    structural[np.arange(count), 16 + np.minimum(deg, 15)] = 1.
    group = torch.from_numpy(graph)
    loc = torch.from_numpy(np.arange(count) - offsets[graph])
    return group, loc, torch.from_numpy(edges), torch.from_numpy(structural), int(max(sizes))


def forward(batch, ck, model):
    group, loc, (src, dst), structural, max_nodes = batch
    count = int(group[-1]) + 1
    weights = ck["model"]

    def pad(x):
        result = x.new_zeros((count, max_nodes, x.shape[-1]))
        result[group, loc] = x
        return result

    def linear(x, key):
        return F.linear(x, weights[key + ".weight"], weights[key + ".bias"])

    def mlp(x, key):
        return linear(F.relu(linear(x, key + ".0")), key + ".2")

    def pool(x):
        return x.new_zeros((count, x.shape[1])).index_add_(0, group, x)

    def encode(x, branch):
        layers = []
        for i in range(5):
            key = f"encoder_{branch}.convs.{i}"
            agg = torch.zeros_like(x).index_add_(0, dst, x[src])
            x = F.relu(mlp(agg + (1 + weights[key + ".eps"]) * x, key + ".nn"))
            layers.append(x)
        h = torch.cat(layers, 1)
        return pool(h), mlp(h, f"proj_head_{branch}_n")

    def hyper(x, branch):
        key = f"encoder_hyper_{branch}"
        projected = linear(x, key + ".dim_adjust")
        incidence = pad((projected @ weights[key + ".hyperedge_embeddings"].T).softmax(-1))
        nodes = pad(x)
        pooled = []
        for i in range(5):
            propagated = incidence.bmm(incidence.transpose(1, 2).bmm(nodes))
            nodes = F.relu(mlp(propagated, f"{key}.hyper_convs.{i}.nn_module"))
            pooled.append(pool(nodes[group, loc]))
        return torch.cat(pooled, 1)

    ones = torch.ones((len(group), 1))
    gf, nf = encode(ones, "feat")
    gs, ns = encode(structural, "str")
    b = mlp(torch.cat((gf, gs), 1), "proj_head_b")
    gf, gs = mlp(gf, "proj_head_feat_g"), mlp(gs, "proj_head_str_g")
    cluster = ck["graph_cluster"] if model == "hgood" else ck["cluster"]
    proto = cluster["centroids"]
    sim = (b @ proto.T) / torch.outer(b.norm(dim=1), proto.norm(dim=1))
    proto_score = (sim / (.2 * cluster["density"])).exp().amin(1)
    a, c = pad(nf), pad(ns)
    valid = torch.zeros((count, max_nodes), dtype=torch.bool)
    valid[group, loc] = True
    den = a.norm(dim=-1).masked_fill(~valid, 1).unsqueeze(2) * c.norm(dim=-1).masked_fill(~valid, 1).unsqueeze(1)
    kernel = ((a.bmm(c.transpose(1, 2)) / den) / .2).exp() * (valid.unsqueeze(1) & valid.unsqueeze(2))
    pos = kernel.diagonal(dim1=1, dim2=2)[valid]
    node = -.5 * sum((pos / (kernel.sum(dim=i)[valid] - pos + 1e-12)).log() for i in (1, 2))
    node = pool(node[:, None]).flatten() / valid.sum(1)
    if model == "hgood":
        def cross(x, y):
            return ((F.normalize(x) @ F.normalize(y).T) / .2).exp().amin(1)
        hb = mlp(torch.cat((hyper(ones, "feat"), hyper(structural, "str")), 1), "proj_head_hyper_b")
        both = cross(b, ck["hyper_cluster"]["centroids"]) + cross(hb, proto)
        stats = ck["stats"]
        static = sum((v.double() - stats[k]["mean"]) / stats[k]["std"]
                     for k, v in (("b", proto_score), ("n", node), ("cross", both)))
    else:
        static = sum((v.double() - ck["avg"][i]) / ck["std"][i] for i, v in ((0, proto_score), (2, node)))
    return gf.numpy(), gs.numpy(), static.numpy()


def prepare(records):
    if not len(records) or len(set(g for g, _, _ in records)) != len(records):
        raise ValueError("Expected distinct graph IDs")
    return [prep(records[start:start+32]) for start in range(0, len(records), 32)]


@torch.inference_mode()
def infer(records, model, seed, prepared=None):
    path = BASE / model / f"checkpoints/AIDS-DHFR-{seed}.pt"
    ck = torch.load(path, map_location="cpu", weights_only=True)
    assert ck.get("upstream_model_sha256", ck.get("model_sha256")) == DIGESTS[model]
    config = ck.get("config", ck)
    assert (config["seed"], config["pair"], config["feat_dim"]) == (seed, "AIDS-DHFR", 1)
    if model == "hgood":
        mu, sd = ck["stats"]["g"]["mean"], ck["stats"]["g"]["std"]
    else:
        mu, sd = ck["avg"][1], ck["std"][1]
    batches = prepare(records) if prepared is None else prepared
    rows = [forward(batch, ck, model) for batch in batches]
    gf, gs, static = (np.concatenate(v) for v in zip(*rows, strict=True))
    assert len(static) == len(records) and sd > 0
    if not all(np.isfinite(v).all() for v in (gf, gs, static)):
        raise ValueError("Nonfinite output")
    return dict(graph_ids=np.array([r[0] for r in records]), g_f=gf, g_s=gs, static_score=static,
                g_mean=np.array(mu), g_std=np.array(sd), checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def validate(output, model, seed):
    """Recompute source-ID calls for twelve original panels before transfer."""
    with np.load(BASE / model / f"exports/AIDS-DHFR-{seed}.npz") as arc:
        lookup = {s: i for i, s in enumerate(arc["graph_ids"])}
        order = [lookup[s] for s in output["graph_ids"]]
        truth = {key: arc[key][order] for key in ("g_f", "g_s", "static_score")}
        for key in ("g_mean", "g_std", "checkpoint_sha256"):
            np.testing.assert_equal(output[key], arc[key])
    groups = parts(2000, 756, seed)
    _, cal, _, _, ids, _, _ = groups
    cp, sample = new_panels(0, seed, groups)
    original = sample[:, 0, :len(ids)]

    def measure(values):
        vectors = views(values)
        all_ids = np.arange(len(order))
        def score(target, peers):
            term = graph_score(*kernels(*vectors, target, all_ids), peers)
            return values["static_score"][target] + (term-output["g_mean"]) / output["g_std"]
        return threshold(score(cal, cp)), np.stack([score(ids, panel) for panel in original])

    cut, scores = measure(output)
    ref_cut, ref_scores = measure(truth)
    changes = int(np.sum((scores > cut) != (ref_scores > ref_cut)))
    if changes:
        raise ValueError(f"Source mismatch in {model}/{seed}: {changes}")
    return dict(model=model, seed=seed, trials=scores.size, changes=changes,
                cutoff_diff=abs(ref_cut-cut), score_max=np.max(np.abs(scores-ref_scores)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "rerun/molecular-forecast")
    args = parser.parse_args()
    torch.set_num_threads(1)
    with np.load(args.output / "structural.npz") as data:
        names = data["names"].tolist()
    source = graph_records(args.data, [f"AIDS:{i+1}" for i in range(2000)])
    inputs = prepare(source)
    parity = [validate(infer(source, model, seed, inputs), model, seed)
              for model in DIGESTS for seed in SEEDS]
    save_csv(args.output / "parity.csv", parity)
    print("Original ID calls matched", sum(r["trials"] for r in parity), flush=True)
    records = graph_records(args.data, names)
    batches = prepare(records)
    for model in DIGESTS:
        for seed in SEEDS:
            values = infer(records, model, seed, batches)
            path = args.output / f"{model}-{seed}.npz"
            np.savez_compressed(path, **values)
            print(path, len(records), flush=True)


if __name__ == "__main__":
    main()
