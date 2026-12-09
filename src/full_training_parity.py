"""Compare vectorized HGOOD outputs and training gradients with the pinned literal code."""
import argparse
import json
from pathlib import Path

import faiss
import torch
import torch_geometric
from torch_geometric.data import Batch

from full_data import load_split
from full_train import COMPONENTS, PAIR_SETTINGS, build_model, kmeans


def compare_tensors(actual, expected):
    delta = (actual - expected).detach().double()
    reference = expected.detach().double()
    return {'max_absolute': delta.abs().max().item(),
            'relative_l2': (delta.norm() / reference.norm().clamp_min(1e-12)).item()}


def evaluate(pair, seed, device):
    torch.set_num_threads(1)
    faiss.omp_set_num_threads(1)
    torch_geometric.seed_everything(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    roles, graphs = load_split(pair, seed, train_only=True)
    # One mixed-size training minibatch with enough examples for the largest K.
    ids = roles['train'][:32]
    data = Batch.from_data_list([graphs[g] for g in ids]).to(device)
    config = dict(feat_dim=data.x.shape[1], layers=5, hidden_dim=16, rw_dim=16, dg_dim=16)
    literal = build_model(config, device, optimized=False)
    packed = build_model(config, device, optimized=True)
    packed.load_state_dict(literal.state_dict())
    outputs = [m(data.x, data.x_s, data.edge_index, data.batch, data.num_graphs)
               for m in (literal, packed)]
    clusters, _ = PAIR_SETTINGS[pair]
    proto_b, proto_h = (kmeans(v, clusters) for v in outputs[0][:2])
    losses = []
    for model, values in zip((literal, packed), outputs):
        b, h, gf, gs, nf, ns, *_ = values
        l = torch.stack((model.calc_loss_b(b, torch.arange(len(ids), device=device), proto_b),
                         model.calc_loss_g(gf, gs), model.calc_loss_n(nf, ns, data.batch),
                         model.calc_bidirectional_cross_modal_loss(b, h, proto_b, proto_h)))
        l.mean(dim=1).sum().backward()
        losses.append(l)
    grad_ref, grad_new, max_layer = [], [], 0.
    for (name, p), (name2, q) in zip(literal.named_parameters(), packed.named_parameters()):
        if name != name2 or (p.grad is None) != (q.grad is None):
            raise ValueError(f'Gradient support mismatch on {name}')
        if p.grad is not None:
            grad_ref.append(p.grad.flatten())
            grad_new.append(q.grad.flatten())
            max_layer = max(max_layer, compare_tensors(q.grad, p.grad)['relative_l2'])
    output_errors = {name: compare_tensors(new, ref) for name, new, ref in zip(
        ('b','hyper_b','gf','gs','nf','ns','ghf','ghs','nhf','nhs'), outputs[1], outputs[0])}
    loss_errors = {name: compare_tensors(new, ref) for name, new, ref in zip(
        COMPONENTS, losses[1], losses[0])}
    grad_error = compare_tensors(torch.cat(grad_new), torch.cat(grad_ref))
    result = {'pair': pair, 'seed': seed, 'device': str(device), 'graphs': ids,
              'fixed_reference_prototypes': True, 'output_errors': output_errors,
              'loss_errors': loss_errors, 'gradient_error': grad_error,
              'max_layer_gradient_relative_l2': max_layer, 'gradient_tensors': len(grad_ref)}
    # Absolute only for graphwise objective values. Other tensors span different physical scales.
    passed = all(v['relative_l2'] < 2e-5 for v in output_errors.values())
    passed &= all(v['max_absolute'] < 2e-4 for v in loss_errors.values())
    passed &= grad_error['relative_l2'] < 1e-4
    result['passed'] = bool(passed)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--pair', choices=list(PAIR_SETTINGS), required=True)
    parser.add_argument('--seed', type=int, default=41)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(args.pair, args.seed, torch.device(args.device))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k:report[k] for k in ('pair','seed','gradient_error','passed')}))
    raise SystemExit(0 if report['passed'] else 1)
