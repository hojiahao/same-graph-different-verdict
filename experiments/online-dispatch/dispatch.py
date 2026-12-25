"""Wall-clock FIFO dispatcher for the frozen graph contrast stage."""
from bisect import bisect_right
import json
import platform
import time

import numpy as np
import torch

from frozen import BATCH, RESULTS, SEEDS, Stream, outcomes, writecsv

SPEED = 2000
CLOCK = time.perf_counter_ns


class Device:
    """One CUDA graph computes fresh HGOOD scores for all three frozen fits."""
    def __init__(self, stream):
        def packed(attr):
            return torch.as_tensor(np.stack([getattr(x, attr) for x in stream.models]),
                                   dtype=torch.float64, device="cuda")
        f, s, static = packed("f"), packed("s"), packed("static")
        mean, std = packed("mean")[:, None], packed("std")[:, None]
        self.input = torch.zeros(BATCH, device="cuda", dtype=torch.long)
        self.host = torch.zeros(BATCH, dtype=torch.long, pin_memory=True)
        self.indices = self.host.numpy()
        self.scores = torch.empty((len(SEEDS), BATCH), dtype=torch.float64, pin_memory=True)
        self.values = self.scores.numpy()

        def evaluate():
            item = self.input
            sim = torch.exp(5.0 * torch.bmm(f[:, item], s[:, item].transpose(1, 2)))
            pos = sim.diagonal(dim1=1, dim2=2)
            contrast = 0.5 * (torch.log(sim.sum(1) - pos) + torch.log(sim.sum(2) - pos)) - torch.log(pos)
            return static[:, item] + (contrast - mean) / std

        warmup = torch.cuda.Stream()
        warmup.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warmup):
            for _ in range(10):
                evaluate()
        torch.cuda.current_stream().wait_stream(warmup)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.output = evaluate()
        for _ in range(32):
            self.score()

    def score(self):
        self.input.copy_(self.host, non_blocking=True)
        self.graph.replay()
        self.scores.copy_(self.output)
        return self.values


def replay(device, stream, limit_ms, rep):
    # Every arrival sharing the same HDFS timestamp is released together.
    arrivals = (stream.time - stream.time[0]) * (1_000_000_000 // SPEED)
    release = arrivals.tolist()
    n = len(release)
    starts = np.empty(n, dtype=np.int64)
    ends = np.empty_like(starts)
    sizes = np.empty(n, dtype=np.int16)
    scores = np.empty((len(SEEDS), n))
    limit = int(limit_ms * 1_000_000)
    processed = batches = 0
    zero = CLOCK()
    while processed < n:
        now = CLOCK() - zero
        available = bisect_right(release, now, processed)
        waiting = available - processed
        deadline = release[processed] + limit
        if waiting < BATCH and available < n and (waiting == 0 or not limit or now < deadline):
            wake = release[available] if not limit or waiting == 0 else min(deadline, release[available])
            if wake > now:
                time.sleep((wake - now) * 1e-9)
            continue
        end = min(available, processed + BATCH)
        size = end - processed
        assert size > 0
        starts[batches] = now
        sizes[batches] = size
        device.indices[:size] = stream.pattern[processed:end]
        device.indices[size:] = stream.bank[:BATCH - size]
        scores[:, processed:end] = device.score()[:, :size]
        ends[batches] = CLOCK() - zero
        batches += 1
        processed = end
    starts, ends, sizes = starts[:batches], ends[:batches], sizes[:batches]
    begin = np.repeat(starts, sizes)
    finish = np.repeat(ends, sizes)
    assert sizes.sum() == n and np.all(begin >= arrivals)
    assert not np.any(starts[1:] < ends[:-1])
    assert np.isfinite(scores).all()
    # Independent replay of every actual batch. Preserve measured GPU verdicts.
    heads = np.cumsum(sizes, dtype=np.int64) - sizes
    slots = np.arange(BATCH)
    is_live = slots[None, :] < sizes[:, None]
    patterns = np.empty((batches, BATCH), dtype=int)
    patterns[is_live] = stream.pattern
    pads = (slots[None, :] - sizes[:, None])[~is_live]
    patterns[~is_live] = stream.bank[pads]
    recorded = scores > stream.cutoffs[:, None]
    stats = dict(rep=rep, timeout_ms=limit_ms, batches=batches, partial=int(sum(sizes < BATCH)),
                 padded=int(BATCH*batches - n), mean_fill=n / batches,
                 wait_p50_ms=np.median(begin-arrivals) / 1e6,
                 wait_p99_ms=np.percentile(begin-arrivals, 99) / 1e6,
                 response_p50_ms=np.median(finish-arrivals) / 1e6,
                 response_p99_ms=np.percentile(finish-arrivals, 99) / 1e6,
                 batch_p99_ms=np.percentile(ends-starts, 99) / 1e6,
                 elapsed_s=ends[-1] / 1e9)
    reports = []
    for j, (seed, model) in enumerate(zip(SEEDS, stream.models)):
        ref = model.score(patterns.ravel(), np.arange(patterns.size)).reshape(patterns.shape)[is_live]
        error = float(np.max(abs(ref - scores[j])))
        assert error < 1e-9
        delta = np.count_nonzero((ref > stream.cutoffs[j]) != recorded[j])
        if not limit:
            np.testing.assert_array_equal(ref > stream.cutoffs[j], stream.natural[j])
            assert batches * BATCH == n
        reports.append(dict(seed=seed, **stats, max_error=error, cpu_gpu_flips=int(delta),
                            **outcomes(stream.label, recorded[j], stream.natural[j])))
    np.savez_compressed(RESULTS / f"trace-{rep}-{limit_ms}.npz", starts=starts, ends=ends,
                        sizes=sizes, alarms=np.packbits(recorded, axis=1))
    print(reports[0], flush=True)
    return reports


if __name__ == "__main__":
    data = Stream()
    device = Device(data)
    config = dict(python=platform.python_version(), numpy=np.__version__, torch=torch.__version__,
                  cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(), speed=SPEED,
                  clock=time.get_clock_info("perf_counter").implementation, seeds=SEEDS,
                  source_seconds=int(data.time[-1] - data.time[0]), cutoffs=data.cutoffs.tolist())
    (RESULTS / "hardware.json").write_text(json.dumps(config, indent=2) + "\n")
    print(config, flush=True)
    rows = []
    for rep, order in enumerate(((0, 1, 5), (1, 5, 0), (5, 0, 1))):
        for limit_ms in order:
            rows += replay(device, data, limit_ms, rep)
            writecsv(RESULTS / "dispatch.csv", rows)
