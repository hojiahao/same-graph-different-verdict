"""Train pinned HGOOD on the archived ID split and save its fixed-epoch scoring state."""
import argparse
import csv
import hashlib
import importlib.util
import json
import platform
import time
import types
from pathlib import Path

import faiss
import numpy as np
import torch
import torch_geometric
from torch import nn
from torch.nn import functional as F
from torch_geometric.loader import DataLoader
from torch_geometric.nn import global_add_pool, global_mean_pool
from torch_geometric.utils import to_dense_batch


ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / 'vendor' / 'HGOOD' / 'model.py'
COMMIT = '609ec1f5ca12a42f8e81e12b8400e9db19f2cfbc'
SPEC = importlib.util.spec_from_file_location('pinned_hgood_model', UPSTREAM)
upstream = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(upstream)
# calc_bidirectional_cross_modal_loss uses the release's obsolete class name.
upstream.HCL = upstream.HGOOD

PAIR_SETTINGS = {'BZR-COX2': (2, 0.0), 'AIDS-DHFR': (10, 0.2),
                 'ENZYMES-PROTEINS': (10, 0.2)}
COMPONENTS = ('b', 'g', 'n', 'cross')


def hyper_forward(self, x, batch, num_graphs):
    """Compute each graph's A(A^T X) with batched matrix multiplication."""
    nodes, valid = to_dense_batch(x, batch, batch_size=num_graphs)
    projected = self.dim_adjust(nodes) if hasattr(self, 'dim_adjust') else nodes
    incidence = torch.softmax(projected @ self.hyperedge_embeddings.T, dim=-1)
    incidence = incidence * valid.unsqueeze(-1)
    features = []
    for conv in self.hyper_convs:
        edges = incidence.transpose(1, 2).bmm(nodes)
        nodes = F.relu(conv.nn_module(incidence.bmm(edges)))
        features.append(nodes[valid])
    return (torch.cat([global_add_pool(h, batch, size=num_graphs) for h in features], 1),
            torch.cat(features, 1))


def node_loss(x, other, batch, temperature=0.2):
    """The pinned node contrast formula, restricted to its nonzero graph blocks."""
    nodes, valid = to_dense_batch(x, batch)
    other_nodes, _ = to_dense_batch(other, batch, batch_size=len(nodes),
                                    max_num_nodes=nodes.size(1))
    norms = nodes.norm(dim=-1).masked_fill(~valid, 1)
    other_norms = other_nodes.norm(dim=-1).masked_fill(~valid, 1)
    similarity = nodes.bmm(other_nodes.transpose(1, 2)) / (
        norms.unsqueeze(2) * other_norms.unsqueeze(1))
    scores = (similarity / temperature).exp() * (valid.unsqueeze(1) & valid.unsqueeze(2))
    positive = scores.diagonal(dim1=1, dim2=2)[valid]
    incoming = scores.sum(dim=1)[valid] - positive + 1e-12
    outgoing = scores.sum(dim=2)[valid] - positive + 1e-12
    losses = -0.5 * ((positive / incoming).log() + (positive / outgoing).log())
    return global_mean_pool(losses, batch)


def build_model(config, device, optimized=True):
    model = upstream.HGOOD(config['hidden_dim'], config['layers'], config['layers'],
                           config['feat_dim'], config['rw_dim'] + config['dg_dim']).to(device)
    for encoder, width in ((model.encoder_hyper_feat, config['feat_dim']),
                           (model.encoder_hyper_str, config['rw_dim'] + config['dg_dim'])):
        # Materialize the release's lazy Linear with its original default initialization
        # before passing model.parameters() to Adam.
        if width != encoder.dim:
            encoder.dim_adjust = nn.Linear(width, encoder.dim).to(device)
        if optimized:
            encoder.forward = types.MethodType(hyper_forward, encoder)
    if optimized:
        model.calc_loss_n = node_loss
    return model


def load_checkpoint(path, device='cpu', optimized=True):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint['upstream_commit'] != COMMIT:
        raise ValueError('Checkpoint was produced by a different HGOOD revision')
    model = build_model(checkpoint['config'], device, optimized)
    model.load_state_dict(checkpoint['model'], strict=True)
    for group in ('graph_cluster', 'hyper_cluster'):
        checkpoint[group] = {k: v.to(device) for k, v in checkpoint[group].items()}
    return model.eval(), checkpoint


def kmeans(embedding, num_clusters):
    """CPU-FAISS implementation of the release's K-means and density formula."""
    values = np.ascontiguousarray(embedding.detach().cpu().numpy(), dtype=np.float32)
    n_clusters = min(len(values), num_clusters)
    if not np.isfinite(values).all() or n_clusters < 2:
        raise ValueError('Contrast requires finite embeddings and at least two prototypes')
    d = values.shape[1]
    cluster = faiss.Clustering(d, n_clusters)
    cluster.niter, cluster.nredo, cluster.seed = 20, 5, 0
    cluster.max_points_per_centroid, cluster.min_points_per_centroid = 1000, 3
    index = faiss.IndexFlatL2(d)
    cluster.train(values, index)
    distances, assignment = index.search(values, 1)
    assignment = assignment[:, 0]
    centers = faiss.vector_to_array(cluster.centroids).reshape(n_clusters, d)
    density = np.zeros(n_clusters)
    counts = np.bincount(assignment, minlength=n_clusters)
    for i in np.flatnonzero(counts > 1):
        density[i] = np.sqrt(distances[assignment == i, 0]).mean() / np.log(counts[i] + 10)
    density[counts <= 1] = density.max()
    density = np.clip(density, *np.percentile(density, [30, 70]))
    if density.mean() > 1e-10:
        density = density / density.mean()
    device = embedding.device
    return {'centroids': F.normalize(torch.as_tensor(centers, device=device), dim=1),
            'im2cluster': torch.as_tensor(assignment, dtype=torch.long, device=device),
            'density': torch.as_tensor(density + 0.5, dtype=torch.float32, device=device)}


@torch.no_grad()
def cluster_training_set(model, dataloader, config, device):
    model.eval()
    # Both embeddings are functions of their own graph alone. One pass fills both banks.
    graph_bank = torch.empty(len(dataloader.dataset), model.embedding_dim, device=device)
    hyper_bank = torch.empty_like(graph_bank)
    for data in dataloader:
        data = data.to(device)
        graph, hyper, *_ = model(data.x, data.x_s, data.edge_index, data.batch, data.num_graphs)
        graph_bank[data.idx], hyper_bank[data.idx] = graph, hyper
    return kmeans(graph_bank, config['clusters']), kmeans(hyper_bank, config['clusters'])


def train(config, device, output, optimized=True, prepared_split=None, splits_path=ROOT / 'results/splits.csv'):

    seed = config['seed']
    torch_geometric.seed_everything(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # FP32 avoids device-dependent reduced precision in large dense contractions.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(config['threads'])
    faiss.omp_set_num_threads(config['threads'])
    if prepared_split is None:
        from full_data import load_split
        roles, graphs = load_split(config['pair'], seed, rw_dim=config['rw_dim'],
                                   dg_dim=config['dg_dim'], train_only=True, splits_path=splits_path)
    else:
        roles, graphs = prepared_split
    train_ids = roles['train']
    examples = [graphs[i] for i in train_ids]
    if len(set(train_ids)) != len(train_ids) or [int(g.idx) for g in examples] != list(range(len(train_ids))):
        raise ValueError('Training IDs and prototype assignments must match')
    config = {**config, 'feat_dim': examples[0].x.shape[1]}
    batches = DataLoader(examples, batch_size=config['batch_size'], shuffle=True)
    prototype_batches = DataLoader(examples, batch_size=config['batch_size'], shuffle=False)
    model = build_model(config, device, optimized)
    optimizer = torch.optim.Adam(model.parameters(), lr=config['lr'])
    history = []
    stats = {}
    t0 = time.monotonic()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    print(json.dumps({'config': config, 'train_graphs': len(examples), 'device': str(device)}), flush=True)
    for epoch in range(1, config['epochs'] + 1):
        weights = np.ones(4)
        if epoch > 1:
            # Pinned main.py uses alpha itself for the fourth weight.
            alpha = config['alpha']
            weights = np.array([stats[k]['std'] ** alpha for k in COMPONENTS[:3]] + [alpha])
            weights /= weights.mean()
        graph_cluster, _ = cluster_training_set(model, prototype_batches, config, device)
        model.train()
        epoch_losses = []
        for data in batches:
            data = data.to(device)
            optimizer.zero_grad()
            b, hyper, gf, gs, nf, ns, *_ = model(data.x, data.x_s, data.edge_index, data.batch,
                                                  data.num_graphs)
            losses = torch.stack([
                model.calc_loss_b(b, data.idx, graph_cluster),
                model.calc_loss_g(gf, gs),
                model.calc_loss_n(nf, ns, data.batch),
                model.calc_bidirectional_cross_modal_loss(
                    b, hyper, kmeans(b, config['clusters']), kmeans(hyper, config['clusters']))])
            combined = (losses.mean(dim=1) * losses.new_tensor(weights)).sum()
            if not torch.isfinite(combined).item():
                raise FloatingPointError(f'Non-finite training loss in epoch {epoch}')
            combined.backward()
            optimizer.step()
            epoch_losses.append(losses.detach().cpu().numpy())
        all_losses = np.concatenate(epoch_losses, axis=1).astype(np.float64)
        means, raw_stds = all_losses.mean(axis=1), all_losses.std(axis=1)
        stds = np.where(raw_stds > 1e-6, raw_stds, 1.0)
        stats = {k: {'mean': float(m), 'std': float(s)} for k, m, s in zip(COMPONENTS, means, stds)}
        record = {'epoch': epoch, 'loss': float(weights @ means)}
        for i, k in enumerate(COMPONENTS):
            record.update({f'{k}_weight': weights[i], f'{k}_mean': means[i], f'{k}_std': stds[i],
                           f'{k}_raw_std': raw_stds[i]})
        history.append(record)
        if epoch == 1 or epoch % 10 == 0 or epoch == config['epochs']:
            print(json.dumps({'epoch': epoch, 'loss': record['loss'], 'seconds': time.monotonic()-t0}),
                  flush=True)
    graph_cluster, hyper_cluster = cluster_training_set(model, prototype_batches, config, device)
    def cpu_dict(mapping):
        return {key: value.detach().cpu() for key, value in mapping.items()}

    checkpoint = {
        'upstream_commit': COMMIT,
        'upstream_model_sha256': hashlib.sha256(UPSTREAM.read_bytes()).hexdigest(),
        'config': config, 'optimized': optimized,
        'adaptive_rule': 'Epoch 1: four equal weights. Epoch 2 onward: normalized ' +
                         '(std_b**alpha,std_g**alpha,std_n**alpha,alpha). ' +
                         'At alpha=0 the fourth weight is zero from epoch 2.',
        'train_ids': list(train_ids), 'stats': stats, 'model': cpu_dict(model.state_dict()),
        'graph_cluster': cpu_dict(graph_cluster), 'hyper_cluster': cpu_dict(hyper_cluster),
        'environment': {'torch': str(torch.__version__), 'torch_geometric': str(torch_geometric.__version__),
                        'faiss': str(faiss.__version__), 'numpy': str(np.__version__),
                        'python': platform.python_version(), 'cuda': torch.version.cuda or '',
                        'device': str(device),
                        'processor': torch.cuda.get_device_name(device) if str(device).startswith('cuda')
                                     else platform.machine()},
        'elapsed_seconds': float(time.monotonic() - t0)}
    temp = output.with_suffix('.partial.pt')
    torch.save(checkpoint, temp)
    histfile = output.with_suffix('.history.csv')
    with histfile.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=history[0])
        writer.writeheader()
        writer.writerows(history)
    temp.replace(output)
    return checkpoint


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pair', choices=list(PAIR_SETTINGS), required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--splits', type=Path, default=ROOT / 'results/splits.csv')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--out', type=Path, help='Destination checkpoint filename')
    parser.add_argument('--epochs', type=int, default=400)
    parser.add_argument('--clusters', type=int)
    parser.add_argument('--alpha', type=float)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--literal', action='store_true', help='Use release per-graph reference loops')
    args = parser.parse_args(argv)
    clusters, alpha = PAIR_SETTINGS[args.pair]
    config = dict(pair=args.pair, seed=args.seed, epochs=args.epochs, threads=args.threads,
                  clusters=clusters if args.clusters is None else args.clusters,
                  alpha=alpha if args.alpha is None else args.alpha, layers=5, hidden_dim=16,
                  lr=1e-4, batch_size=128, rw_dim=16, dg_dim=16)
    if config['epochs'] < 1 or config['clusters'] < 2:
        parser.error('At least one epoch and two clusters are required')
    path = args.out or ROOT / 'results' / 'full' / 'checkpoints' / f'{args.pair}-{args.seed}.pt'
    train(config, torch.device(args.device), path, optimized=not args.literal, splits_path=args.splits)


if __name__ == '__main__':
    main()
