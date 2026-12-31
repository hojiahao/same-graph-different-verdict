"""Export dense views from the nine original GOOD-D fits for additional peer policies."""
import hashlib
import numpy as np
import torch
from goodd_train import HERE, HCL, PackedGraphs, load_split, node_loss, setup


@torch.no_grad()
def export(path, dest, splits_path=HERE.parents[2] / "results/splits.csv"):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    setup(ck['seed'])
    roles, graphs = load_split(ck['pair'], ck['seed'], splits_path=splits_path)
    assert roles['train'] == ck['train_ids']
    ds = PackedGraphs(list(graphs.values()), 'cpu')
    net = HCL(16, 5, ck['feat_dim'], 32).eval()
    net.load_state_dict(ck['model'])
    first, second, prototypes, nodes = [], [], [], []
    for start in range(0, len(graphs), 24):
        inputs = ds.collate(np.arange(start, min(len(graphs), start + 24)))
        b, gf, gs, nf, ns = net(*inputs)
        first.append(gf.numpy())
        second.append(gs.numpy())
        prototypes.append(net.scoring_b(b, ck['cluster']).numpy())
        nodes.append(node_loss(nf, ns, inputs[3]).numpy())
    mu, sd = np.array(ck["avg"]), np.array(ck["std"])
    static = ((np.concatenate(prototypes).astype(float) - mu[0]) / sd[0] +
              (np.concatenate(nodes).astype(float) - mu[2]) / sd[2])
    np.savez_compressed(dest / (path.stem + '.npz'), graph_ids=list(graphs),
                        train_ids=ck['train_ids'], g_f=np.concatenate(first),
                        g_s=np.concatenate(second), static_score=static, g_mean=mu[1],
                        g_std=sd[1], checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == '__main__':
    out = HERE / 'bank-exports'
    out.mkdir(exist_ok=True)
    for checkpoint in sorted((HERE/'runs').glob('*.pt')):
        export(checkpoint, out)
        print(checkpoint.name, flush=True)
