"""Topology and target-size sensitivity of the HGOOD audit.

Run python -B src/topology_audit.py with NumPy, scikit-learn and NetworkX >=3.5.
Use --multiseed results/multiseed for the expanded HGOOD exports.
Within each fit, exclude training overlaps and target topologies with opposite
labels. Retain the first remaining target per topology in the randomized split
order. Pair as many ID and OOD targets of each exact size >=20 as possible,
also in split order. The original scores, cutoffs and companion panels never
enter selection. All rates pool target-repeat-fit observations; test graphs can
appear in multiple fits. These are descriptive conditional comparisons.
"""
import argparse
import csv
import json
import platform
import tempfile
from collections import Counter, defaultdict
from contextlib import nullcontext
from pathlib import Path

import networkx as nx
import numpy as np

from full_ablation import read_scores
from one_class_gin import graph_arrays
from ranking_banks import H200, SPLIT
from replay_full import replay
from run import PAIRS, REPEATS, ROOT, SEEDS, save_csv

REPLAY = H200 / "hgood/full/replay"
MIN_NODES = 20
LABELS = ("ID", "OOD")


def graphs(name, manifest):
    # Preserve the TU 1-based graph IDs and isolated nodes. These archives
    # contain paired directed edges, no loops and no parallel edges.
    group, u, v = graph_arrays(ROOT / "data", name, manifest["archives_sha256"][name])
    sizes = np.bincount(group)
    assert len(sizes) == manifest["dataset_graph_counts"][name]
    assert np.all(sizes > 0) and np.all(np.diff(group) >= 0)
    assert np.all(u != v)
    directed = set(zip(u, v))
    assert len(directed) == len(u) and directed == set(zip(v, u))
    starts = np.cumsum(sizes) - sizes
    records = [nx.empty_graph(int(n)) for n in sizes]
    for a, b in zip(u[u < v], v[u < v]):
        i = group[a]
        records[i].add_edge(int(a - starts[i]), int(b - starts[i]))
    for i, graph in enumerate(records, 1):
        yield f"{name}:{i}", graph


def topology_classes(pair, manifest):
    """WL and degree sequence only reject candidates. Confirm with VF2++."""
    buckets = defaultdict(list)
    rows = {}
    for name in pair:
        for gid, graph in graphs(name, manifest):
            degrees = tuple(sorted(d for _, d in graph.degree()))
            nx.set_node_attributes(graph, dict(graph.degree()), "degree")
            wl = nx.weisfeiler_lehman_graph_hash(graph, node_attr="degree", iterations=3)
            bucket = buckets[degrees, wl]
            for rep, other in bucket:
                if nx.vf2pp_is_isomorphic(graph, other):
                    break
            else:
                rep = gid
                bucket.append((gid, graph))
            rows[gid] = dict(graph=gid, nodes=len(graph), edges=graph.number_of_edges(),
                             wl=wl, topology=rep)
    return rows


def select(pair, seed, roles, catalog):
    def topologies(role):
        return {catalog[g]["topology"] for g in roles[role]}

    training = topologies("train")
    ambiguous = topologies("test_ID") & topologies("test_OOD")
    seen = set()
    rows, strata = [], defaultdict(lambda: [[], []])
    for label, name in enumerate(LABELS):
        for gid in roles[f"test_{name}"]:
            info = catalog[gid]
            topo, n = info["topology"], info["nodes"]
            if topo in training:
                status = "in_train"
            elif topo in ambiguous:
                status = "opposite_label"
            elif topo in seen:
                status = "duplicate"
            elif n < MIN_NODES:
                status = "below_min"
            else:
                status = "unmatched"
            row = dict(pair=pair, seed=seed, graph=gid, label=label, nodes=n,
                       topology=topo, status=status, partner="")
            if status == "unmatched":
                strata[n][label].append(row)
            seen.add(topo)
            rows.append(row)
    for id_rows, ood_rows in strata.values():
        for a, b in zip(id_rows, ood_rows):
            a["status"] = b["status"] = "matched"
            a["partner"], b["partner"] = b["graph"], a["graph"]
    return rows


def score(rows, multiseed):
    """Attach the paired counts only after freezing the selection."""
    pair, seed = rows[0]["pair"], rows[0]["seed"]
    prefix = f"{pair}-{seed}-B16"
    # Reused archive fits only ship embeddings. Replay every expanded fit
    # through the same code, including those without stored score files.
    with (tempfile.TemporaryDirectory() if multiseed else nullcontext(REPLAY)) as folder:
        path = Path(folder)
        if multiseed:
            export = multiseed / f"hgood/exports/{pair}-{seed}.npz"
            meta = replay(export, multiseed / "splits.csv", pair, seed, 16, path)
        else:
            meta = json.loads((path / f"{prefix}-summary.json").read_text())
        raw = read_scores(path / f"{prefix}-scores.csv.gz",
                          [r["graph"] for r in rows], [r["label"] for r in rows])
    cutoff = meta["dynamic_threshold"]
    assert np.all(raw["threshold"] == cutoff)
    for arm in ("id_full", "id2_full", "ood_full"):
        assert np.isfinite(raw[arm]).all()
    a, b, c = [raw[arm] > cutoff for arm in ("id_full", "id2_full", "ood_full")]
    assert a.size == meta["paired_trials"]
    np.testing.assert_allclose([(a != c).mean(), (a != b).mean()],
                               [meta["flip"], meta["id_same"]], atol=1e-12, rtol=0)
    for i, row in enumerate(rows):
        row.update(trials=REPEATS, switched=int((a[:, i] != c[:, i]).sum()),
                   redrawn=int((a[:, i] != b[:, i]).sum()),
                   id_alerts=int(a[:, i].sum()), ood_alerts=int(c[:, i].sum()))


def summarize(pair, seed, subset, rows):
    trials = len(rows) * REPEATS
    switched = sum(r["switched"] for r in rows)
    redrawn = sum(r["redrawn"] for r in rows)
    stats = dict(pair=pair, seed=seed, subset=subset, targets=len(rows),
                 distinct_ids=len({r["graph"] for r in rows}),
                 distinct_topologies=len({r["topology"] for r in rows}),
                 trials=trials, switch_flips=switched, redraw_flips=redrawn,
                 switch_pct=100 * switched / trials, redraw_pct=100 * redrawn / trials,
                 excess_pp=100 * (switched - redrawn) / trials)
    for label, metric in enumerate(("fpr", "tpr")):
        group = [r for r in rows if r["label"] == label]
        n = len(group) * REPEATS
        a = sum(r["id_alerts"] for r in group)
        c = sum(r["ood_alerts"] for r in group)
        stats[f"{LABELS[label]}_targets"] = len(group)
        stats[f"{metric}_id_pct"] = 100 * a / n
        stats[f"{metric}_ood_pct"] = 100 * c / n
        stats[f"{metric}_change_pp"] = 100 * (c - a) / n
    return stats


def main(output, multiseed=None):
    manifest = json.loads((ROOT / "results/manifest.json").read_text())
    splits = defaultdict(lambda: defaultdict(list))
    split = multiseed / "splits.csv" if multiseed else SPLIT
    with split.open() as stream:
        for row in csv.DictReader(stream):
            splits[row["pair"], int(row["seed"])][row["role"]].append(row["graph"])
    seeds = tuple(dict.fromkeys(seed for _, seed in splits)) if multiseed else SEEDS
    catalog, targets, flow, summary = [], [], [], []
    for names in PAIRS:
        pair = "-".join(names)
        classes = topology_classes(names, manifest)
        catalog.extend(classes.values())
        pooled = []
        for seed in seeds:
            roles = splits[pair, seed]
            rows = select(pair, seed, roles, classes)
            score(rows, multiseed)
            pooled.extend(rows)
        targets.extend(pooled)
        for seed in (*seeds, "pooled"):
            all_rows = [r for r in pooled if seed == "pooled" or r["seed"] == seed]
            for label, name in enumerate(LABELS):
                counts = Counter(r["status"] for r in all_rows if r["label"] == label)
                flow.append(dict(pair=pair, seed=seed, label=name, initial=counts.total(),
                                 in_train=counts["in_train"], opposite_label=counts["opposite_label"],
                                 duplicate=counts["duplicate"], below_min=counts["below_min"],
                                 unmatched=counts["unmatched"], matched=counts["matched"]))
            unique = [r for r in all_rows if r["status"] in ("below_min", "unmatched", "matched")]
            matched = [r for r in unique if r["status"] == "matched"]
            hist = [Counter(r["nodes"] for r in matched if r["label"] == i) for i in (0, 1)]
            assert hist[0] == hist[1] and min(hist[0]) >= MIN_NODES
            for subset, rows in (("all", all_rows), ("novel_unique", unique), ("matched", matched)):
                summary.append(summarize(pair, seed, subset, rows))
    output.mkdir(parents=True, exist_ok=True)
    save_csv(output / "topologies.csv", catalog)
    save_csv(output / "targets.csv", targets)
    save_csv(output / "flow.csv", flow)
    save_csv(output / "summary.csv", summary)
    settings = dict(python=platform.python_version(), numpy=np.__version__, networkx=nx.__version__,
                    min_nodes=MIN_NODES, repeats=REPEATS, seeds=seeds, batch=16,
                    topology="unlabeled undirected simple, degree-seeded 3-round WL then exact VF2++",
                    ordering="first in randomized split order per fit, with training overlap removed first",
                    pairing="by exact target node count within fit, original companion panels and cutoff",
                    denominator="pooled target-repeat-fit trials, rates in percent, changes in percentage points",
                    archives_sha256=manifest["archives_sha256"])
    (output / "manifest.json").write_text(json.dumps(settings, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--multiseed", type=Path, help="Directory with splits.csv and hgood/exports")
    parser.add_argument("--output", type=Path, default=ROOT / "rerun/topology-audit")
    args = parser.parse_args()
    main(args.output, args.multiseed)
