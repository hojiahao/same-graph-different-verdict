"""Test graph-level detectors using the archived TU splits and companion draws.

Model code comes from the authors' local checkouts. See results/inductive/README.md.
The GLocalKD 16-graph invocation is a separate deployment intervention.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from one_class_gin import graph_arrays
from run import PAIRS, REPEATS, ROOT, SEEDS, auc, parts, save_csv, threshold


HASHES = {
    "GLocalKD/GCN_embedding.py": "62c018399422ff3c313f007d436ba3f0d634c75b133748d3618d5b2137bf28a1",
    "GraphLevel-AnomalyDetection/models/GraphNets.py": "30d93be0662f6d9e6bc9419dcd002181500b837a14d7f55be3c62eb9a0b460a8",
    "GraphLevel-AnomalyDetection/models/Models.py": "d21332f72a75c812f0013c16a593470aa904e2b491b8c7037a3b0bb7e2e0ff42",
    "GraphLevel-AnomalyDetection/models/Losses.py": "4d60df1e995971988b12fed410ed455c3135103d4adf7efe0d96fd158d0c58e8",
}


def source(folder, relative):
    content = (folder / relative).read_bytes()
    if hashlib.sha256(content).hexdigest() != HASHES[relative]:
        raise ValueError(f"Source revision mismatch for {relative}")
    return content.decode()


def load_graphs(name):
    checks = (ROOT / "data/SHA256SUMS").read_text().splitlines()
    expected = {file: sha for sha, file in map(str.split, checks)}
    group, u, v = graph_arrays(ROOT / "data", name, expected[name + ".zip"])
    sizes = np.bincount(group)
    np.testing.assert_array_equal(group, np.repeat(np.arange(len(sizes)), sizes))
    # The same undirected simple graphs and degree encoding as one_class_gin.
    valid = u != v
    u, v = u[valid], v[valid]
    edges = np.unique(np.r_[u * len(group) + v, v * len(group) + u])
    src, dst = np.divmod(edges, len(group))
    offsets = np.r_[0, np.cumsum(sizes)]
    boundaries = np.searchsorted(src, offsets)
    graphs = []
    for i, size in enumerate(sizes):
        sl = slice(boundaries[i], boundaries[i + 1])
        links = np.stack((src[sl], dst[sl])) - offsets[i]
        degree = np.bincount(links[0], minlength=size)
        x = np.eye(16, dtype=np.float32)[degree.clip(max=15)]
        graphs.append((torch.from_numpy(x), torch.from_numpy(links)))
    return graphs


def glocalkd(graphs, vendor, device):
    filename = "GLocalKD/GCN_embedding.py"
    code = source(vendor, filename).replace(".cuda()", ".to(device)")
    scope = {"device": device}
    exec(compile(code, filename, "exec"), scope)
    teacher = scope["GcnEncoderGraph_teacher"](16, 512, 256, 2, 3).to(device)
    teacher.requires_grad_(False).eval()
    student = scope["GcnEncoderGraph_student"](16, 512, 256, 2, 3).to(device)
    # The encoder pools over padding. Its width must stay fixed across panels.
    width = max(len(x) for x, _ in graphs)

    def inputs(ids):
        features = torch.zeros(len(ids), width, 16)
        adj = torch.zeros(len(ids), width, width)
        for j, idx in enumerate(ids):
            x, (u, v) = graphs[idx]
            features[j, :len(x)] = x
            adj[j, u, v] = 1
        return features.to(device), adj.to(device)

    # Stage the fixed tensors once on CUDA, in chunks to cap host memory use.
    if device == "cuda":
        all_x = torch.empty(len(graphs), width, 16, device=device)
        all_adj = torch.empty(len(graphs), width, width, device=device)
        for start in range(0, len(graphs), 64):
            sl = slice(start, min(start + 64, len(graphs)))
            all_x[sl], all_adj[sl] = inputs(range(sl.start, sl.stop))

    def scores(ids):
        if device == "cuda":
            idx = torch.as_tensor(np.ascontiguousarray(ids), device=device)
            batch = all_x.index_select(0, idx), all_adj.index_select(0, idx)
        else:
            batch = inputs(ids)
        node, graph = student(*batch)
        node_ref, graph_ref = teacher(*batch)
        return (node - node_ref).square().mean(2).mean(1) + (graph - graph_ref).square().mean(1)

    return student, scores


def ocgtl(graphs, vendor, device):
    from torch_geometric.data import Batch, Data

    folder = "GraphLevel-AnomalyDetection/models/"
    code = source(vendor, folder + "GraphNets.py")
    code = code.replace("from torch_scatter import scatter", "from torch_geometric.utils import scatter")
    code = code.replace("graph.__num_graphs__", "graph.num_graphs")
    scope = {}
    exec(compile(code, folder + "GraphNets.py", "exec"), scope)
    for filename, cls in (("Models.py", "OCGTL"), ("Losses.py", "OCGTL_loss")):
        # Avoid dependencies of unrelated methods in the upstream model registry.
        tree = ast.parse(source(vendor, folder + filename))
        tree.body = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls]
        exec(compile(tree, folder + filename, "exec"), scope)
    config = dict(device=device, hidden_dim=32, num_layers=4, num_trans=6,
                  norm_layer="gn", bias=False, aggregation="add")
    model = scope["OCGTL"](16, config).to(device)
    criterion = scope["OCGTL_loss"]()
    data = [Data(x=x, edge_index=edges) for x, edges in graphs]

    def scores(ids):
        batch = Batch.from_data_list([data[i] for i in ids])
        return criterion(model(batch), eval=not model.training)

    return model, scores


def train(model, scores, ids, method, epochs):
    kd = method == "GLocalKD"
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4 if kd else 1e-3)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 50 if kd else 100, gamma=0.5)
    history = []
    model.train()
    for epoch in range(epochs):
        total = 0.
        for indices in torch.randperm(len(ids)).split(300 if kd else 128):
            optimizer.zero_grad()
            loss = scores(ids[indices.numpy()]).mean()
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            if kd:
                # Keep the original loss-dependent backward multiplier and
                # per-minibatch learning rate schedule.
                loss.backward(loss.detach())
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
            else:
                loss.backward()
            optimizer.step()
            if kd:
                scheduler.step()
            total += float(loss.detach()) * len(indices)
        if not kd:
            scheduler.step()
        history.append(dict(epoch=epoch + 1, loss=total / len(ids)))
    model.eval()
    return history


def memberships(pair, sizes, seed):
    path = ROOT / "experiments/structural-lof/results/raw" / f"{pair}-{seed}-B16-memberships.npz"
    train_ids, cal, cp, ip, test_id, op, test_ood = parts(*sizes, seed)
    targets = np.r_[test_id, test_ood]
    with np.load(path, allow_pickle=False) as f:
        for key, expected in (("train", train_ids), ("calibration", cal), ("target", targets),
                              ("conditions", ["id", "id2", "mixed", "ood", "ood2"])):
            np.testing.assert_array_equal(f[key], expected)
        cal_peers, peers, names = f["calibration_peers"], f["peers"], f["names"]
    if not (np.isin(cal_peers, cp).all() and np.isin(peers[:, 0], ip).all()
            and np.isin(peers[:, 3], op).all()):
        raise ValueError("Invalid archived companions")
    return train_ids, cal, cal_peers, targets, peers, names


@torch.inference_mode()
def evaluate(scores, method, sizes, groups, repeats, out):
    _, cal, cal_peers, targets, peers, names = groups
    y = (targets >= sizes[0]).astype(int)

    def panel(ids, companions):
        panels = np.column_stack((ids, companions))
        # GraphNorm and transformation contrasts in OCGTL operate within each
        # graph. Keep live GLocalKD batch statistics confined to one panel.
        chunk = 16 if method == "OCGTL" else 1
        width = panels.shape[1]
        values = torch.cat([scores(panels[j:j + chunk].ravel())[::width]
                            for j in range(0, len(ids), chunk)])
        if not torch.isfinite(values).all():
            raise ValueError("Nonfinite test scores")
        return values.cpu().numpy()

    # Native singleton execution for GLocalKD and graph-wise pooled evaluation for OCGTL.
    def native(ids):
        if method == "GLocalKD":
            return panel(ids, np.empty((len(ids), 0), dtype=int))
        return scores(ids).cpu().numpy()

    cal_native = native(cal)
    native_threshold = threshold(cal_native)
    original = native(targets)
    reordered = native(targets[::-1])[::-1]
    if not all(np.isfinite(x).all() for x in (cal_native, original, reordered)):
        raise ValueError("Nonfinite native scores")
    cal_panel = panel(cal, cal_peers)
    cutoff = threshold(cal_panel)
    save_csv(out / "calibration.csv", [
        dict(graph=names[i], native=float(x), panel=float(z))
        for i, x, z in zip(cal, cal_native, cal_panel, strict=True)])
    rows, summaries = [], []
    for rep in range(repeats):
        left, right = (panel(targets, peers[rep, j]) for j in (0, 3))
        for k, i in enumerate(targets):
            rows.append(dict(repeat=rep, graph=names[i], ood=y[k], native=float(original[k]),
                             reversed=float(reordered[k]), id=float(left[k]), ood_peers=float(right[k])))
        summaries.append(dict(repeat=rep, n=len(y), native_cutoff=float(native_threshold),
                              panel_cutoff=float(cutoff), native_auc=auc(y, original),
                              native_order_max_abs=float(np.abs(original - reordered).max()),
                              native_order_flips=int(((original > native_threshold) != (reordered > native_threshold)).sum()),
                              id_auc=auc(y, left), ood_auc=auc(y, right),
                              panel_max_abs=float(np.abs(left - right).max()),
                              panel_flips=int(((left > cutoff) != (right > cutoff)).sum())))
    save_csv(out / "scores.csv", rows)
    save_csv(out / "summary.csv", summaries)
    print(out.name, summaries[0], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vendor", type=Path, required=True)
    parser.add_argument("--method", choices=["OCGTL", "GLocalKD"], required=True)
    parser.add_argument("--pair", choices=["-".join(p) for p in PAIRS], required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--repeats", type=int, choices=range(1, REPEATS + 1), default=REPEATS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    kd = args.method == "GLocalKD"
    epochs = args.epochs if args.epochs is not None else (150 if kd else 500)
    if epochs < 1:
        parser.error("epochs must be positive")
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    a, b = map(load_graphs, args.pair.split("-"))
    sizes = len(a), len(b)
    groups = memberships(args.pair, sizes, args.seed)
    model, scores = (glocalkd if kd else ocgtl)(a + b, args.vendor, args.device)
    out = args.output / f"{args.method}-{args.pair}-{args.seed}"
    out.mkdir(parents=True, exist_ok=False)
    history = train(model, scores, groups[0], args.method, epochs)
    save_csv(out / "train.csv", history)
    evaluate(scores, args.method, sizes, groups, args.repeats, out)
    info = dict(method=args.method, pair=args.pair, seed=args.seed, epochs=epochs,
                device=args.device, repeats=args.repeats, torch=torch.__version__, numpy=np.__version__)
    if not kd:
        import torch_geometric
        info["pyg"] = torch_geometric.__version__
    (out / "run.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
