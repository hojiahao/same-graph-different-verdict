"""Separate recorded drift, cohort prevalence and manipulated companions."""
import numpy as np

from frozen import BATCH, RESULTS, SEEDS, Stream, outcomes, writecsv

BASE = 20261216
DRAWS = 12


def calendar(data):
    # Preserve batches that cross a window boundary.
    summaries = []
    batches = data.label.reshape(-1, BATCH)
    starts = data.time[::BATCH]
    hist = []
    for period in np.unique(data.time // 900):
        in_window = data.time // 900 == period
        labels = data.label[in_window]
        group = starts // 900 == period
        counts = np.bincount(batches[group].sum(axis=1), minlength=BATCH + 1)
        hist.append(dict(period=int(period), **{f"b{k}": int(x) for k, x in enumerate(counts)}))
        for j, seed in enumerate(SEEDS):
            alerts = data.natural[j, in_window]
            summaries.append(dict(seed=seed, period=int(period), n=len(labels),
                                  anomalous=int(labels.sum()), prevalence=labels.mean(),
                                  alerts=int(alerts.sum()), tp=int(sum(alerts & labels)),
                                  fp=int(sum(alerts & ~labels))))
    writecsv(RESULTS / "windows.csv", summaries)
    writecsv(RESULTS / "batch-mix.csv", hist)


def prevalence(data):
    # A common class-specific ordering makes the four thinnings nested.
    reports, selections, decisions = [], [], []
    classes = [np.flatnonzero(data.label == i) for i in (0, 1)]
    size = 64000
    rates = [640, round(size * data.label.mean()), 3200, 6400]
    for rep in range(DRAWS):
        rng = np.random.default_rng([BASE, 1, rep])
        normal, anomalous = [rng.permutation(c) for c in classes]
        shuf = rng.permutation(size)
        for count in rates:
            chosen = np.sort(np.r_[normal[:size-count], anomalous[:count]])
            labels = data.label[chosen]
            assert len(chosen) == size and labels.sum() == count
            selections.append(chosen)
            patterns = data.pattern[chosen]
            for j, seed in enumerate(SEEDS):
                model = data.models[j]
                cutoff = data.cutoffs[j]
                live = model.score(patterns, np.arange(size)) > cutoff
                random = model.score(patterns, shuf) > cutoff
                twin = outcomes(labels, live, random)
                base = outcomes(labels, random, live)
                reports.append(dict(seed=seed, rep=rep, prevalence=count / size, **twin,
                                    permuted_fp=base["fp"], permuted_tp=base["tp"],
                                    permuted_precision=base["precision"]))
                decisions.append(np.packbits([live, random], axis=1))
    writecsv(RESULTS / "prevalence.csv", reports)
    np.savez_compressed(RESULTS / "thinned.npz", positions=np.asarray(selections, dtype=np.int32),
                        live_permuted=decisions)


def sample_peers(rng, pool, ids):
    # No repeated block or self-pair within a target's companion set.
    candidates = np.empty((len(ids), BATCH-1), dtype=np.int32)
    for k in range(BATCH-1):
        todo = np.arange(len(ids))
        while len(todo):
            draw = rng.choice(pool, len(todo))
            valid = (draw != ids[todo]) & (candidates[todo, :k] != draw[:, None]).all(1)
            candidates[todo[valid], k] = draw[valid]
            todo = todo[~valid]
    return candidates


def focal_scores(model, pattern):
    # The first position alone is judged, allowing all 15 companion labels to vary.
    kernel = model.lut
    pos = pattern[:, 0]
    first = kernel[pos[:, None], pattern]
    second = kernel[pattern, pos[:, None]]
    center = first[:, 0]
    term = 0.5 * (np.log(first.sum(1)-center) + np.log(second.sum(1)-center)) - np.log(center)
    return model.static[pos] + (term - model.mean) / model.std


def companions(data):
    doses = (0, 1, 2, 4, 8, 15)
    classes = [np.flatnonzero(data.label == i) for i in (0, 1)]
    rng = np.random.default_rng([BASE, 2])
    ids = np.concatenate([rng.choice(pool, 4096, replace=False) for pool in classes])
    labels = data.label[ids]
    rows, samples, decisions = [], [], []
    for rep in range(DRAWS):
        rng = np.random.default_rng([BASE, 3, rep])
        normal, anomalous = [sample_peers(rng, pool, ids) for pool in classes]
        independent = sample_peers(rng, classes[0], ids)
        samples.append([normal, anomalous, independent])
        for j, seed in enumerate(SEEDS):
            model = data.models[j]
            cutoff = data.cutoffs[j]

            def score(peers):
                pattern = data.pattern[np.column_stack([ids, peers])]
                scores = focal_scores(model, pattern)
                if rep == 0:
                    direct = model.score(pattern.ravel(), np.arange(pattern.size))[::BATCH]
                    np.testing.assert_allclose(scores, direct, atol=1e-10, rtol=0)
                    np.testing.assert_array_equal(scores > cutoff, direct > cutoff)
                return scores > cutoff

            reference = score(independent)
            baseline = score(normal)
            redraw = int(np.count_nonzero(reference != baseline))
            bits = [reference]
            for k in doses:
                alarms = score(np.column_stack([anomalous[:, :k], normal[:, k:]]))
                result = outcomes(labels, alarms, reference)
                bits.append(alarms)
                paired = int(np.count_nonzero(alarms != baseline))
                rows.append(dict(seed=seed, rep=rep, anomalous_peers=k, **result,
                                 normal_redraw=redraw, nested_flips=paired,
                                 excess_pp=100*(result["flipped"]-redraw)/len(ids)))
            decisions.append(np.packbits(bits, axis=1))
    writecsv(RESULTS / "companions.csv", rows)
    np.savez_compressed(RESULTS / "companions.npz", targets=ids, peers=samples,
                        reference_and_doses=decisions)


if __name__ == "__main__":
    stream = Stream()
    calendar(stream)
    prevalence(stream)
    companions(stream)
