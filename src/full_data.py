"""Adapt the released HGOOD TU pair preprocessing to archived graph-ID splits."""
import csv
import sys
import tempfile
import zipfile
from collections import Counter
from pathlib import Path

from torch_geometric.datasets import TUDataset
from torch_geometric.transforms import Constant

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vendor.HGOOD.data_loader import init_structural_encoding


def _read_archive(name, data_dir, tmp):
    """Use the same PyG reader as HGOOD, with the checked-in raw TU files."""
    dest = tmp / name / "raw"
    dest.mkdir(parents=True)
    prefix = f"{name}/{name}_"
    with zipfile.ZipFile(data_dir / f"{name}.zip") as archive:
        for member in archive.namelist():
            if member.startswith(prefix) and member.endswith(".txt"):
                (dest / Path(member).name).write_bytes(archive.read(member))
    indicators = (dest / f"{name}_graph_indicator.txt").read_text().split()
    counts = Counter(map(int, indicators))
    dataset = TUDataset(str(tmp), name=name, transform=Constant(1, cat=False))
    if set(counts) != set(range(1, len(dataset) + 1)):
        raise ValueError(f"{name} PyG length disagrees with archive graph IDs")
    return dataset, counts


def load_split(pair, seed, rw_dim=16, dg_dim=16, *, train_only=False,
               data_dir=ROOT / "data", splits_path=ROOT / "results/splits.csv"):
    """Return role -> graph IDs and graph ID -> PyG Data in manifest order.

    The optional train-only view loads only the ID dataset and encodes only
    training graphs. Training idx values match positions in roles['train'].
    """
    id_name, ood_name = pair.split("-")
    roles = {}
    with Path(splits_path).open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["pair"] == pair and int(row["seed"]) == seed:
                if not train_only or row["role"] == "train":
                    roles.setdefault(row["role"], []).append(row["graph"])
    if not roles.get("train"):
        raise ValueError(f"Missing training split for {pair}, seed {seed}")
    train_idx = {gid: i for i, gid in enumerate(roles["train"])}
    if len(train_idx) != len(roles["train"]):
        raise ValueError("Training split contains duplicate graph IDs")
    if any(gid.split(":")[0] != id_name for gid in train_idx):
        raise ValueError("Training split contains an out-of-domain graph")
    ordered_ids = dict.fromkeys(gid for role in roles.values() for gid in role)
    graphs = {}
    with tempfile.TemporaryDirectory(prefix="hgood-tu-") as directory:
        tmp = Path(directory)
        datasets = {name: _read_archive(name, Path(data_dir), tmp)
                    for name in ((id_name,) if train_only else (id_name, ood_name))}
        for gid in ordered_ids:
            name, number = gid.split(":")
            number = int(number)
            dataset, counts = datasets[name]
            if number not in counts:
                raise ValueError(f"{gid} missing from archive")
            data = dataset[number - 1]
            if data.num_nodes != counts[number]:
                raise ValueError(f"{gid} node count disagrees with TU indicator")
            data.y = int(name == ood_name)
            data.idx = train_idx.get(gid, -1)
            # All HGOOD pair encoders consume x, x_s, edge_index, and batch.
            # Standardize unused edge attributes for cross-domain collation.
            data.edge_attr = None
            graphs[gid] = data
    init_structural_encoding(list(graphs.values()), rw_dim=rw_dim, dg_dim=dg_dim)
    return roles, graphs
