"""HGOOD on two disjoint, atom-attributed MoleculeNet source pairs.

Run once per pair with python -Bu src/attributed.py --data DIR --pair BACE-BBBP
or --pair Tox21-HIV. DIR contains the four DeepChem CSV archives. Only the
SMILES column enters the protocol. Dataset identity defines the shift.
"""
import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from multiseed import ROLES, digest
from run import ROOT, SEEDS, parts, save_csv

FILES = {
    "BACE": ("bace.csv", "mol", "f3fb9ce90bada3e2bd6148b0df13f8f8145a357bf87df0dd5b391ede974fc737"),
    "BBBP": ("BBBP.csv", "smiles", "d07a38487aeac5cee5508413e468043ef3097451d2a112701c2d60be9ec6b662"),
    "Tox21": ("tox21.csv.gz", "smiles", "45d09792492ce049039dd24aa27b07fc79ce20c573187d4d90bcd178c0c0d360"),
    "HIV": ("HIV.csv", "smiles", "9ffa7fe57dc86c342627ee1d5255e937e2ab812393c73c4d16c697022f6e1d22"),
}
PAIRS = ("BACE-BBBP", "Tox21-HIV")
ELEMENTS = (5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53)
OUT = ROOT / "results/attributed"


def catalog(data, name):
    from rdkit import Chem, rdBase

    filename, field, expected = FILES[name]
    path = data / filename
    if digest(path) != expected:
        raise ValueError(f"Source checksum mismatch for {filename}")
    counts, unique = Counter(), {}
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="") as stream, rdBase.BlockLogs():
        for i, record in enumerate(csv.DictReader(stream), 1):
            counts["rows"] += 1
            molecule = Chem.MolFromSmiles(record[field])
            if molecule is None:
                counts["invalid"] += 1
            elif not 2 <= molecule.GetNumAtoms() <= 128:
                counts["size"] += 1
            elif len(Chem.GetMolFrags(molecule)) > 1:
                counts["fragments"] += 1
            else:
                for atom in molecule.GetAtoms():
                    atom.SetAtomMapNum(0)
                # The input features omit stereo and isotope labels. Deduplicate
                # by the coarser identity before drawing any split.
                key = Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=False)
                if key in unique:
                    counts["duplicate"] += 1
                else:
                    unique[key] = f"{name}:{i}"
    counts["unique"] = len(unique)
    return unique, counts


def prepare(data, pair, dest):
    from rdkit import rdBase

    sources = {name: catalog(data, name) for name in pair.split("-")}
    overlap = set.intersection(*(set(items) for items, _ in sources.values()))
    records, subset, sizes = [], {}, []
    for name, (items, counts) in sources.items():
        remaining = sorted(items.keys() - overlap, key=lambda s: hashlib.sha256(s.encode()).digest())
        selected = remaining[:4096]
        counts["overlap"] = len(overlap)
        counts["selected"] = len(selected)
        subset[name] = counts
        sizes.append(len(selected))
        for s in selected:
            records.append(dict(graph=items[s], identity=hashlib.sha256(s.encode()).hexdigest()))
    if len({row["identity"] for row in records}) != len(records):
        raise ValueError("Molecular identity overlap")
    meta = dict(sources=subset, rdkit=rdBase.rdkitVersion, files={name: FILES[name] for name in sources},
                sampling="ascending SHA-256 of non-isomeric canonical SMILES after mutual exclusion",
                atom_features=dict(one_hot_atomic_numbers=[*ELEMENTS, "other"],
                                   numeric=["degree/4", "formal_charge", "total_H/4", "aromatic"]))
    dest.mkdir(parents=True, exist_ok=True)
    manifest = dest / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != json.loads(json.dumps(meta)):
        raise ValueError("Prior run used different data or software")
    manifest.write_text(json.dumps(meta, indent=2) + "\n")
    save_csv(dest / "molecules.csv", records)
    print(pair, subset, flush=True)
    molecules = {gid: s for items, _ in sources.values() for s, gid in items.items()}
    ids = np.array([row["graph"] for row in records])
    splits, lines = {}, []
    for seed in SEEDS:
        groups = parts(*sizes, seed)
        if len(np.unique(np.concatenate(groups))) != sum(map(len, groups)):
            raise ValueError("Overlapping roles")
        splits[seed] = {r: ids[g].tolist() for r, g in zip(ROLES, groups, strict=True)}
        for role, names in splits[seed].items():
            lines.extend(dict(pair=pair, seed=seed, role=role, graph=g) for g in names)
    save_csv(dest / "splits.csv", lines)
    return splits, molecules


def encode(smiles):
    import torch
    from rdkit import Chem
    from torch_geometric.data import Data

    mol = Chem.MolFromSmiles(smiles)
    x = np.zeros((mol.GetNumAtoms(), len(ELEMENTS) + 5), dtype=np.float32)
    for i, atom in enumerate(mol.GetAtoms()):
        z = atom.GetAtomicNum()
        x[i, ELEMENTS.index(z) if z in ELEMENTS else len(ELEMENTS)] = 1
        x[i, -4:] = atom.GetDegree() / 4, atom.GetFormalCharge(), atom.GetTotalNumHs() / 4, atom.GetIsAromatic()
    edges = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]
    edges += [(j, i) for i, j in edges]
    return Data(x=torch.from_numpy(x), edge_index=torch.tensor(edges, dtype=torch.long).T.contiguous())


def fit(args):
    import torch
    from full_data import init_structural_encoding
    from full_export import export
    from full_train import load_checkpoint, train

    device = torch.device(args.device)
    torch.set_num_threads(1)
    dest = args.output / args.pair
    splits, molecules = prepare(args.data, args.pair, dest)
    graphs = {}
    for seed, roles in splits.items():
        ids = [gid for group in roles.values() for gid in group]
        fresh = {gid: encode(molecules[gid]) for gid in ids if gid not in graphs}
        init_structural_encoding(list(fresh.values()), rw_dim=16, dg_dim=16)
        graphs.update(fresh)
        training = {gid: graphs[gid] for gid in roles["train"]}
        for i, graph in enumerate(training.values()):
            graph.idx = i
        config = dict(pair=args.pair, seed=seed, epochs=40, threads=1, clusters=10, alpha=0.2,
                      layers=5, hidden_dim=16, lr=1e-4, batch_size=128, rw_dim=16, dg_dim=16)
        ckpt = dest / f"fit-{seed}.pt"
        if not ckpt.exists():
            train(config, device, ckpt, prepared_split=({"train": roles["train"]}, training))
        model, state = load_checkpoint(ckpt, device)
        if state["train_ids"] != roles["train"] or not config.items() <= state["config"].items():
            raise ValueError("Checkpoint differs from requested fit")
        current = {gid: graphs[gid] for gid in ids}
        for graph in current.values():
            graph.idx = -1
        path = dest / f"vectors-{seed}.npz"
        partial = path.with_suffix(".partial.npz")
        with torch.no_grad():
            export(model, state, current, device, partial, digest(ckpt))
        partial.replace(path)
        print(args.pair, seed, "exported", path.name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--pair", choices=PAIRS, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, default=OUT)
    fit(parser.parse_args())
