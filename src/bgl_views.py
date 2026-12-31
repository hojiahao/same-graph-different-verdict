"""Prepare the BGL file-order split in results/source-forecast/PROTOCOL.md.

Download https://zenodo.org/records/8196385/files/BGL.zip?download=1 into
data/BGL.zip. Run python3 -B src/bgl_views.py --output rerun/bgl-views.npz.
The ZIP is streamed directly. Each full 128-line window forms one graph,
named BGL:<zero-based window index>. Anomaly flags determine split roles
only. All feature columns come from the topology of undirected transitions.
"""

import argparse
import hashlib
import re
import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np

from run import ROOT, adjacency_views


WINDOW = 128
SIZE = 57489019
MD5 = "4452953c470f2d95fcb32d5f6e733f7a"
NUMBER = re.compile(rb"0x[0-9a-f]+|\b[0-9a-f]{8,}\b|\d+")


@lru_cache(maxsize=4096)
def message_type(message):
    """Fold case and whitespace and replace addresses and digit runs."""
    return NUMBER.sub(b"<n>", b" ".join(message.lower().split()))


def graph_windows(stream, flags):
    """One vertex per distinct (component, level, normalized message) tuple."""
    vertices, adj = {}, []
    previous = None
    anomalous = False
    for line_number, line in enumerate(stream, 1):
        fields = line.split(None, 9)
        if len(fields) < 9:
            raise ValueError(f"Incomplete BGL header at line {line_number}")
        anomalous |= fields[0] != b"-"
        content = fields[9] if len(fields) == 10 else b""
        event = (fields[7], fields[8], message_type(content))
        current = vertices.setdefault(event, len(vertices))
        if current == len(adj):
            adj.append(set())
        if previous is not None and previous != current:
            adj[previous].add(current)
            adj[current].add(previous)
        previous = current
        if line_number % WINDOW == 0:
            flags.append(anomalous)
            yield adj
            vertices, adj = {}, []
            previous = None
            anomalous = False
    print(f"{line_number} lines, {line_number % WINDOW} trailing lines excluded")


def split_roles(flags):
    """Balanced late roles in time order, separated from early ID-only roles."""
    index = np.arange(len(flags))
    early_id = index[(index < len(flags) // 2) & ~flags]
    late = index >= (len(flags) + 1) // 2
    late_id = index[late & ~flags]
    late_ood = index[late & flags]
    available = min(len(late_id), len(late_ood))
    peers = min(512, available // 2)
    targets = min(768, available - peers)
    if len(early_id) < 2048 or peers < 30:
        raise ValueError("Insufficient BGL windows for ID calibration or disjoint redraws")
    roles = dict(train=early_id[:1024], cal=early_id[1024:1536], cal_pool=early_id[1536:2048],
                 id_pool=late_id[:peers], ood_pool=late_ood[:peers],
                 test_id=late_id[peers:peers+targets], test_ood=late_ood[peers:peers+targets])
    used = np.concatenate(list(roles.values()))
    if len(np.unique(used)) != len(used):
        raise ValueError("A BGL window has multiple roles")
    return roles


def main(archive, output):
    with archive.open("rb") as f:
        if archive.stat().st_size != SIZE or hashlib.file_digest(f, "md5").hexdigest() != MD5:
            raise ValueError("Unexpected Loghub BGL archive")
    flags = []
    with zipfile.ZipFile(archive) as z, z.open("BGL.log") as stream:
        a, b, n = adjacency_views(graph_windows(stream, flags))
    if a.shape != (len(flags), 11) or b.shape != (len(flags), 21):
        raise ValueError("BGL feature shape mismatch")
    if not np.isfinite(a).all() or not np.isfinite(b).all() or n.min() < 1 or n.max() > WINDOW:
        raise ValueError("Invalid BGL features")
    roles = split_roles(np.asarray(flags, dtype=bool))
    names = np.array([f"BGL:{i}" for i in range(len(flags))])
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".partial.npz")
    np.savez_compressed(temporary, a=a, b=b, n=n, names=names, **roles)
    temporary.replace(output)
    print(f"{len(flags)} full windows, {np.count_nonzero(n == 1)} singletons")
    print({role: len(indices) for role, indices in roles.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / "data/BGL.zip")
    parser.add_argument("--output", type=Path, default=ROOT / "rerun/bgl-views.npz")
    args = parser.parse_args()
    main(args.archive, args.output)
