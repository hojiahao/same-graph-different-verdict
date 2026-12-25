"""Replay a capped alert review policy on the pre-existing B=16 HGOOD trials."""
from __future__ import annotations

import csv
import gzip
import hashlib
import io
from collections import defaultdict
from contextlib import ExitStack
from itertools import groupby
from pathlib import Path
from random import Random

HERE = Path(__file__).resolve().parent
POLICY = HERE.parent / "h200-nvl/hgood/followup/results/policy"
REGIMES = [(20, 10), (100, 50)]  # inverse queue fraction and inverse inclusion cap
POLICIES = ("no_review", "uniform", "margin", "guarded_margin")


def select_for_review(scores, threshold, budget_divisor, cap_divisor, rng):
    """Select using initial scores alone; return inclusion probabilities and draws."""
    alerts = [i for i, score in enumerate(scores) if score > threshold]
    k = len(alerts) // budget_divisor
    rng.shuffle(alerts)
    by_margin = sorted(alerts, key=scores.__getitem__)
    pools = [[], alerts, by_margin[:k], by_margin[:k * cap_divisor]]
    selections = {}
    for name, pool in zip(POLICIES, pools):
        probability = k / len(pool) if pool else 0.
        selected = set(rng.sample(pool, k)) if pool and k else set()
        selections[name] = ({i: probability for i in pool}, selected)
        assert len(selected) == (0 if name == "no_review" else k)
    assert max(selections["guarded_margin"][0].values(), default=0.) <= 1 / cap_divisor
    return selections


def tally_key():
    return dict(id_trials=0, ood_trials=0, live_fp=0, live_tp=0, reviews=0,
                expected_fp_cleared=0., expected_tp_lost=0.,
                drawn_fp_cleared=0, drawn_tp_lost=0)


def run():
    dest = HERE / "results"
    dest.mkdir(exist_ok=True)
    counts = defaultdict(tally_key)
    with (POLICY / "parameters.csv").open() as f:
        settings = list(csv.DictReader(f))
    with ExitStack() as stack:
        gz = stack.enter_context(gzip.GzipFile(str(dest / "decisions.csv.gz"), "wb", mtime=0))
        writer = csv.writer(stack.enter_context(io.TextIOWrapper(gz, newline="")))
        writer.writerow(["pair", "seed", "repeat", "peers", "budget_divisor", "graph",
                         "ood_target", "live", "fixed", "live_alert", "fixed_alert",
                         *[name + suffix for name in POLICIES for suffix in ("_p", "_draw")]])
        for param in settings:
            pair, seed = param["pair"], param["seed"]
            path = POLICY / "scores" / f"{pair}-{seed}-B16.csv.gz"
            first_cut, second_cut = float(param["live"]), float(param["fixed"])
            with gzip.open(path, "rt") as f:
                for repeat, rows in groupby(csv.DictReader(f), key=lambda r: r["repeat"]):
                    queue = list(rows)
                    assert len({r["graph"] for r in queue}) == len(queue)
                    for peers in ("id", "ood"):
                        scores = [float(row["live_" + peers]) for row in queue]
                        for divisor, cap in REGIMES:
                            rng = Random(f"review-v1/{pair}/{seed}/{repeat}/{peers}/{divisor}")
                            policies = select_for_review(scores, first_cut, divisor, cap, rng)
                            for i, row in enumerate(queue):
                                y = int(row["ood_target"])
                                fixed = float(row["fixed_" + peers])
                                live_alert, fixed_alert = scores[i] > first_cut, fixed > second_cut
                                output = [pair, seed, repeat, peers, divisor, row["graph"], y,
                                          scores[i], fixed, int(live_alert), int(fixed_alert)]
                                for name, (probabilities, draw) in policies.items():
                                    probability, selected = probabilities.get(i, 0.), i in draw
                                    output.extend([probability, int(selected)])
                                    for seed_group in (seed, "pooled"):
                                        c = counts[pair, seed_group, peers, divisor, name]
                                        c["ood_trials" if y else "id_trials"] += 1
                                        c["live_tp" if y else "live_fp"] += live_alert
                                        c["reviews"] += int(selected)
                                        if live_alert and not fixed_alert:
                                            suffix = "tp_lost" if y else "fp_cleared"
                                            c["expected_" + suffix] += probability
                                            c["drawn_" + suffix] += selected
                                writer.writerow(output)
    with (dest / "summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["pair", "seed", "peers", "budget_divisor", "policy", *tally_key(),
                         "expected_fpr", "expected_recall", "drawn_fpr", "drawn_recall"])
        for key, c in sorted(counts.items()):
            rates = []
            for mode in ("expected", "drawn"):
                rates.extend([(c["live_fp"] - c[mode + "_fp_cleared"]) / c["id_trials"],
                              (c["live_tp"] - c[mode + "_tp_lost"]) / c["ood_trials"]])
            writer.writerow([*key, *c.values(), *rates])
    inputs = [HERE / "PROTOCOL.md", Path(__file__).resolve(), POLICY / "parameters.csv",
              *sorted((POLICY / "scores").glob("*-B16.csv.gz")), dest / "decisions.csv.gz",
              dest / "summary.csv"]
    (HERE / "SHA256SUMS").write_text("".join(
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(HERE.parents[1])}\n"
        for p in inputs))


if __name__ == "__main__":
    run()
