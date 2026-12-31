"""Fit the released GOOD-D HCL network on the study's pre-existing ID splits."""
import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import faiss
import numpy as np
import torch
import torch_geometric

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE / "upstream"))
from full_data import load_split
from full_train import kmeans, node_loss
from model import HCL

SETTINGS = {"BZR-COX2": (400, 2, 0.), "AIDS-DHFR": (400, 10, .2),
            "ENZYMES-PROTEINS": (150, 15, .2)}
COMMIT = "89d00d0784014571ec8ef40e2e5ae64293037984"


class PackedGraphs:
    """Collate arbitrary (possibly repeated) graphs from raw edge and node arrays."""
    def __init__(self, graphs, device):
        self.device = device
        self.nn = np.array([g.num_nodes for g in graphs], dtype=np.int64)
        self.ne = np.array([g.edge_index.shape[1] for g in graphs], dtype=np.int64)
        self.node_start = np.r_[0, np.cumsum(self.nn)]
        self.edge_start = np.r_[0, np.cumsum(self.ne)]
        self.edges = torch.cat([g.edge_index for g in graphs], dim=1).to(device)
        self.x = torch.cat([g.x for g in graphs]).to(device)
        self.xs = torch.cat([g.x_s for g in graphs]).to(device)

    def collate(self, ids, need_features=True):
        ids = np.asarray(ids, dtype=np.int64)
        nn, ne = self.nn[ids], self.ne[ids]
        nlocal, elocal = np.r_[0, nn.cumsum()[:-1]], np.r_[0, ne.cumsum()[:-1]]
        nid = np.arange(int(nn.sum())) + np.repeat(self.node_start[ids] - nlocal, nn)
        eid = np.arange(int(ne.sum())) + np.repeat(self.edge_start[ids] - elocal, ne)
        def tensor(values):
            return torch.as_tensor(values, device=self.device)
        batch = tensor(np.repeat(np.arange(len(ids)), nn))
        edges = self.edges[:, tensor(eid)] + tensor(np.repeat(nlocal, ne))
        if not need_features:
            return batch, edges
        nidx = tensor(nid)
        return self.x[nidx], self.xs[nidx], edges, batch, len(ids)


def setup(seed):
    torch_geometric.seed_everything(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(1)
    faiss.omp_set_num_threads(1)


@torch.no_grad()
def cluster_model(net, dataset, clusters):
    net.eval()
    chunks = []
    for i in range(0, len(dataset.nn), 128):
        ids = np.arange(i, min(i + 128, len(dataset.nn)))
        chunks.append(net.get_b(*dataset.collate(ids)))
    return kmeans(torch.cat(chunks), clusters)


def main(argv=None, *, prepared_split=None, settings=SETTINGS):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("pair", choices=settings)
    p.add_argument("seed", type=int)
    p.add_argument("--device", default="cuda")
    p.add_argument("--epochs", type=int)
    p.add_argument("--out", type=Path, default=HERE / "runs")
    p.add_argument("--splits", type=Path, default=ROOT / "results/splits.csv")
    args = p.parse_args(argv)
    setup(args.seed)
    epochs, clusters, alpha = settings[args.pair]
    epochs = args.epochs or epochs
    args.out.mkdir(exist_ok=True, parents=True)
    tag = f"{args.pair}-{args.seed}"
    if prepared_split is None:
        roles, graphs = load_split(args.pair, args.seed, train_only=True, splits_path=args.splits)
    else:
        roles, graphs = prepared_split
    train_ids = roles["train"]
    ds = PackedGraphs([graphs[g] for g in train_ids], args.device)
    net = HCL(16, 5, ds.x.shape[1], 32).to(args.device)
    adam = torch.optim.Adam(net.parameters(), lr=1e-4)
    std = np.ones(3)
    start = time.monotonic()
    with (args.out / f"{tag}.history.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["epoch","seconds","weighted_loss","mean_b","mean_g","mean_n",
                         "std_b","std_g","std_n","weight_b","weight_g","weight_n"])
        for epoch in range(1, epochs + 1):
            weights = std ** alpha
            weights /= weights.mean()
            protos = cluster_model(net, ds, clusters)
            net.train()
            stats = []
            order = torch.randperm(len(train_ids)).numpy()
            for i in range(0, len(order), 128):
                ids = order[i:i + 128]
                features = ds.collate(ids)
                adam.zero_grad()
                b,gf,gs,nf,ns = net(*features)
                terms = torch.stack([net.calc_loss_b(b, torch.as_tensor(ids,device=args.device), protos),
                                     net.calc_loss_g(gf,gs), node_loss(nf,ns,features[3])])
                loss = (terms.mean(dim=1) * terms.new_tensor(weights)).sum()
                loss.backward()
                adam.step()
                stats.append(terms.detach().cpu().numpy())
            values = np.concatenate(stats, axis=1).astype(np.float64)
            avg, std = values.mean(axis=1), values.std(axis=1)
            if not np.isfinite(values).all() or (std == 0).any():
                raise FloatingPointError(f"Invalid score statistics at epoch {epoch}: {avg} {std}")
            elapsed = time.monotonic() - start
            writer.writerow([epoch,elapsed,weights@avg,*avg,*std,*weights])
            if epoch == 1 or epoch % 25 == 0 or epoch == epochs:
                out.flush()
                print(tag,epoch,elapsed,weights@avg,flush=True)
    protos = cluster_model(net, ds, clusters)
    checkpoint = dict(model={k:v.detach().cpu() for k,v in net.state_dict().items()},
                      cluster={k:v.detach().cpu() for k,v in protos.items()},train_ids=train_ids,
                      avg=avg.tolist(),std=std.tolist(),epochs=epochs,alpha=alpha,clusters=clusters,
                      seed=args.seed,pair=args.pair,feat_dim=ds.x.shape[1],elapsed=time.monotonic()-start,
                      commit=COMMIT,model_sha256=hashlib.sha256((HERE/"upstream/model.py").read_bytes()).hexdigest(),
                      torch=str(torch.__version__),pyg=str(torch_geometric.__version__),
                      gpu=torch.cuda.get_device_name() if args.device.startswith("cuda") else "cpu")
    temp = args.out / f"{tag}.partial.pt"
    torch.save(checkpoint, temp)
    temp.replace(args.out / f"{tag}.pt")


if __name__ == "__main__":
    main()
