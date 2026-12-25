"""Attribute flips to padded batches or downstream changes in FIFO boundaries."""
import csv

import numpy as np

from frozen import BATCH, RESULTS, SEEDS, writecsv


def main():
    with (RESULTS / "dispatch.csv").open() as stream:
        records = list(csv.DictReader(stream))
    rows = []
    for r in records:
        rep, timeout, seed = (int(r[k]) for k in ("rep", "timeout_ms", "seed"))
        if not timeout:
            continue
        fit = SEEDS.index(seed)
        with np.load(RESULTS / f"trace-{rep}-0.npz") as trace:
            reference = np.unpackbits(trace["alarms"][fit])
        with np.load(RESULTS / f"trace-{rep}-{timeout}.npz") as trace:
            size = trace["sizes"]
            changed = np.unpackbits(trace["alarms"][fit]) != reference
        assert changed.sum() == int(r["flipped"])
        start = np.cumsum(size) - size
        partial = np.repeat(size < BATCH, size)
        shifted = np.repeat((size == BATCH) & (start % BATCH != 0), size)
        assert not (changed & ~(partial | shifted)).any()
        rows.append(dict(rep=rep, timeout_ms=timeout, seed=seed, padded_targets=partial.sum(),
                         shifted_full_targets=shifted.sum(), aligned_full_targets=(~(partial | shifted)).sum(),
                         flips_padded=(changed & partial).sum(), flips_shifted_full=(changed & shifted).sum(),
                         flips_total=changed.sum()))
    writecsv(RESULTS / "phase.csv", rows)


if __name__ == "__main__":
    main()
