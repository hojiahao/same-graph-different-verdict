"""Check released GOODAT checkpoints under two KL implementations.

This checks execution on the authors' split, separately from matched TU fits.
No serialized model objects or Python code from the checkpoint are executed.
"""
import argparse
import ast
import hashlib
import json
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import torch_geometric
import torch_sparse
from torch_geometric.data import Batch, Data
from torch_geometric.loader import DataLoader

from inductive_controls import load_graphs
from run import PAIRS, save_csv


FILES = {
    "model.py": "834c9f93ff95dd552b23fb977393e575d2b054e096ea48c56d8b1e5a815c4200",
    "ood/BZR.py": "7e54a4b9db7cb21271fc16062b6f14c6d05864917439ab4f75e9ab7883ab7668",
    "ood/BZR.pt": "f07a6e81651bc466d1f578f733177dc1ae74a72f1e01de5c59124a83a006cf7e",
    "ood/AIDS.py": "ab55e137ea12d697ace939efbe78508e00bdc2000c41f72e0ac3fd6aca14c69f",
    "ood/AIDS.pt": "638ed68afcab5e35452446b684047528b56962ae95607724ffcefac11e4cd692",
    "ood/ENZYMES.py": "41c7ab9e4b99bb144a22197425aded3d238261c2ce4acac1695d9c386d958a8a",
    "ood/ENZYMES.pt": "57558abf81f60f2a7e81bc2685535dd2ba088e080b6daf1c20ca2280d4002406",
}


def checkpoint(model, path):
    # In this pinned archive the 72 contiguous storage IDs follow the
    # checkpoint's named parameters and buffers in state_dict order.
    state = model.state_dict()
    schema = json.dumps([(name, list(t.shape)) for name, t in state.items()])
    if hashlib.sha256(schema.encode()).hexdigest() != "33f6d6c54f7ffc523bee3933aa909d675ffac2b34574c7ffbaf9937fc50abde2":
        raise ValueError("Checkpoint layout does not match this model")
    with zipfile.ZipFile(path) as z:
        for i, (name, ref) in enumerate(state.items()):
            raw = z.read(f"archive/data/{i}")
            values = torch.from_numpy(np.frombuffer(raw, dtype="<f4").copy())
            state[name] = values.reshape_as(ref)
    model.load_state_dict(state, strict=True)
    model.eval().requires_grad_(False)


def original_examples(pair):
    torch.manual_seed(0)
    ds, other = pair.split("-")
    a, b = load_graphs(ds), load_graphs(other)
    idx = torch.randperm(len(a))[int(0.9 * len(a)):].sort().values.tolist()
    keys = [f"{ds}:{i+1}" for i in idx] + [f"{other}:{i+1}" for i in range(len(idx))]
    rows = [a[i] for i in idx] + b[:len(idx)]
    if len(rows) != len(keys):
        raise ValueError("Insufficient OOD graphs for the matched cohort")
    return [Data(x=torch.ones(len(x), 1), edge_index=e, name=key)
            for key, (x, e) in zip(keys, rows)]


def upstream(folder, device, dataset):
    script = f"ood/{dataset}.py"
    weights = f"ood/{dataset}.pt"
    for filename in ("model.py", script, weights):
        if hashlib.sha256((folder / filename).read_bytes()).hexdigest() != FILES[filename]:
            raise ValueError(f"Unrecognized file {filename}")
    scope = dict(device=device, SparseTensor=torch_sparse.SparseTensor,
                 Parameter=torch.nn.Parameter)
    exec(compile((folder / "model.py").read_text(), "model.py", "exec"), scope)
    program = ast.parse((folder / script).read_text())
    program.body = [n for n in program.body if isinstance(n, ast.FunctionDef) and n.name == "learn_graph"]
    exec(compile(program, script, "exec"), scope)
    model = scope["HCL"](16, 5, 1, 32)
    checkpoint(model, folder / weights)
    return model.to(device), scope["learn_graph"]


def experiment(args, batch, model, adapt):
    batch = batch.to(args.device)
    steps, lr, alpha, beta = {
        "BZR-COX2": (450, .05, .5, .01),
        "AIDS-DHFR": (200, .05, .0002, .00009),
        "ENZYMES-PROTEINS": (450, .005, .5, .00001),
    }[args.pair]
    hp = SimpleNamespace(lr_feat=lr, lr_adj=lr, num_epoch=args.steps or steps, alpha=alpha, beta=beta)
    settings = dict(torch=torch.__version__, pyg=torch_geometric.__version__,
                    torch_sparse=torch_sparse.__version__, numpy=np.__version__,
                    pair=args.pair, graphs=batch.num_graphs, steps=hp.num_epoch, device=args.device,
                    kl="1.11-compatible" if args.legacy_kl else "installed")
    with torch.no_grad():
        features, _, logits = model(batch.x, batch.edge_index, batch.batch, batch.num_graphs)
        settings["finite_embeddings"] = int(torch.isfinite(features).all(dim=1).sum())
        settings["finite_logits"] = int(torch.isfinite(logits).all(dim=1).sum())
    # Observe, without changing, each scalar loss returned to the optimizer.
    losses = []
    loss_fn = model.IBLoss

    def observe(*inputs):
        value = loss_fn(*inputs)
        losses.append(bool(torch.isfinite(value)))
        return value

    negative_rows = []
    kl_div = torch.nn.functional.kl_div

    def inspect_kl(log_input, target, *params, **kwargs):
        negative_rows.append(int((target < 0).any(dim=1).sum()))
        if args.legacy_kl:
            # torch 1.11 forward and backward masked targets <= 0. The
            # original target is a non-reparameterized torch.normal draw.
            target = target.detach().clamp_min(0)
        return kl_div(log_input, target, *params, **kwargs)

    with patch.object(model, "IBLoss", observe), patch.object(torch.nn.functional, "kl_div", inspect_kl):
        scores = adapt(batch, model, hp)
    settings["negative_target_rows_first_kl"] = negative_rows[0]
    settings["negative_target_rows_score_kl"] = negative_rows[-1]
    settings["finite_losses"] = sum(losses)
    settings["finite_scores"] = int(torch.isfinite(scores).sum())
    return settings, scores.detach().cpu().numpy()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--vendor", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--pair", choices=["-".join(p) for p in PAIRS], default="BZR-COX2")
    p.add_argument("--steps", type=int)
    p.add_argument("--legacy-kl", action="store_true")
    args = p.parse_args()
    if args.steps is not None and args.steps < 1:
        p.error("steps must be positive")
    model, adapt = upstream(args.vendor / "GOODAT", args.device, args.pair.split("-")[0])
    examples = original_examples(args.pair)
    torch.manual_seed(1)
    batch = next(iter(DataLoader(examples, batch_size=9999, shuffle=True)))
    settings, original = experiment(args, batch, model, adapt)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.legacy_kl:
        # Retain all but 15 per source and switch only the 15 remaining peers.
        # Match target positions, batch lengths and all per-graph random draws.
        mid = len(examples) // 2
        left, right = examples[:mid], examples[mid:]
        targets = left[:-15] + right[:-15]
        scores = []
        for label, peers in (("ID", left[-15:]), ("OOD", right[-15:])):
            torch.manual_seed(1)
            panel = Batch.from_data_list(targets + peers)
            meta, values = experiment(args, panel, model, adapt)
            settings[label] = meta
            scores.append(values[:len(targets)])
        if not all(np.isfinite(x).all() for x in [original, *scores]):
            raise ValueError("Nonfinite scores under legacy KL")
        settings["matched_targets"] = len(targets)
        settings["max_abs"] = float(np.abs(scores[0] - scores[1]).max())
        save_csv(args.output.with_suffix(".csv"), [
            dict(graph=g.name, id_peers=float(x), ood_peers=float(y))
            for g, x, y in zip(targets, *scores, strict=True)])
        save_csv(args.output.with_name(args.output.stem + "-original.csv"), [
            dict(graph=g, score=float(z)) for g, z in zip(batch.name, original, strict=True)])
    result = json.dumps(settings, indent=2) + "\n"
    print(result)
    args.output.write_text(result)


if __name__ == "__main__":
    main()
