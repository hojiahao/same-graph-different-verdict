# Same Graph, Different Verdict?

Measure how a graph out-of-distribution (OOD) detector responds when the other
graphs in a batch change. Each paired test holds the target graph, model weights
and decision threshold fixed. A same-source redraw measures how often the
decision changes through sampling alone.

This repository includes HGOOD and GOOD-D training adapters, frozen graph
splits, scores and replay scripts. A separate HDFS replay compares event-time
batches with shuffled batches of the same data blocks. [中文说明](README.zh.md)

## Quick start

Run the following commands from the repository root with Python 3.11 or later
and Git. The two checks use the Python standard library and archived scores on
a CPU.

```sh
audit=experiments/h200-nvl/hgood/source-redraw-audit
python3 "$audit/redraw.py" | diff -u "$audit/summary.csv" -
```

A successful check produces no diff. The script verifies nine HGOOD fits at
batch size 16. Each target has 15 companions. Independent draws from the same
pool can share companions. In the pooled AIDS–DHFR row, switching sources flips
10,129 of 21,600 decisions, compared with 2,530 for a same-source redraw.
The difference is 35.18 percentage points (`primary_excess_pp`).

The HDFS check regenerates the tracked summary of event-time and shuffled
decisions. Start with a clean copy of that CSV.

```sh
python3 experiments/hdfs-event-time/src/redraw_control.py
git diff --exit-code -- experiments/hdfs-event-time/scores/redraw-control.csv
```

## Check the archived detector comparisons

The [ranking and bank results](results/ranking-banks/) cover the three H200
HGOOD pairs, GOOD-D, the A100 validation experiment and HDFS. The
[A100 horizon study](results/horizon/) varies the fitting protocol. It cannot
isolate a hardware effect. The [one-class GIN study](results/one-class-gin/)
holds weights fixed and changes the graph normalization statistics on three
TU pairs and IMDB-BINARY / REDDIT-BINARY. Each pair has three fits.

Use NumPy and scikit-learn to recover the four comparisons from the 12 saved
GIN fits on CPU. The command writes to a separate output directory.

```sh
sha256sum --quiet -c EXPERIMENT-SHA256SUMS
OPENBLAS_NUM_THREADS=1 python3 -B src/one_class_gin.py --output rerun/gin
```

Compare `rerun/gin/summary.csv` against [the recorded rows](results/one-class-gin/summary.csv).
The pooled social-network row has 10,800 trials, with AUROC 0.948 using
training statistics and 0.907, 0.615 and 0.446 using batch statistics with
0, 7 and 15 OOD companions. The [manifest](results/one-class-gin/manifest.json)
records versions and input hashes. To retrain, download all eight archives
as below and use `python3 -B src/one_class_gin.py --train --output rerun/gin-trained`
with CUDA PyTorch.

## Reproduce the CPU experiments

Download the eight TU graph archives and verify them against the recorded
checksums. The commands use curl and GNU sha256sum. [TU datasets](https://chrsmrrs.github.io/datasets/) · [Checksums](data/SHA256SUMS)

```sh
(
  cd data || exit 1
  while read -r digest name
  do
    curl -fL --retry 3 "https://www.chrsmrrs.com/graphkerneldatasets/$name" -o "$name" || exit 1
  done < SHA256SUMS
  sha256sum -c SHA256SUMS
)
```

The CPU baseline fits a two-view canonical correlation analysis encoder and
uses HGOOD's graph-level score. The recorded run used Python 3.12 and NumPy
2.2.6. Use a separate output directory to keep the archived results intact.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install numpy==2.2.6
export OPENBLAS_NUM_THREADS=1
python src/run.py --output rerun
python src/sensitivity.py --output rerun
```

Inspect `rerun/metrics.csv` for flip rates and `rerun/intervals.csv` for
bootstrap intervals. To export the batch-16 interval table to `exports/`, run
`python src/paper_table.py rerun/intervals.csv`.

## Train the full detectors

The GPU adapters use the original model definitions at the revisions below.
Use the TU archives above and a CUDA environment with PyTorch, PyTorch
Geometric and FAISS. See the [recorded environment](experiments/h200-nvl/environment/python.txt)
and the detector-specific guides for the remaining dependencies and run commands.

```sh
git clone https://github.com/Catfromuibe/HGOOD.git vendor/HGOOD
git -C vendor/HGOOD checkout --detach 609ec1f5ca12a42f8e81e12b8400e9db19f2cfbc
git clone https://github.com/yixinliu233/G-OOD-D.git experiments/h200-nvl/external/upstream
git -C experiments/h200-nvl/external/upstream checkout --detach 89d00d0784014571ec8ef40e2e5ae64293037984
```

| Task | Entry point |
| --- | --- |
| Train HGOOD and verify replay against direct scoring | [Training and export guide](HGOOD-replay.md) |
| Reproduce GOOD-D and its graph-wise control | [Adaptation and training](experiments/h200-nvl/external/README.md) |
| Compare threshold and companion policies | [Threshold sensitivity](experiments/h200-nvl/hgood/threshold-sensitivity) · [Policy analysis](experiments/h200-nvl/hgood/followup) |
| Inspect the effect of recent batch history | [History replay](experiments/h200-nvl/hgood/history) |
| Export paired estimates and plot data | [Export scripts](src/exports) |

## Replay HDFS logs

To rebuild the inputs from the original Loghub archive, run
`python3 experiments/hdfs-event-time/scripts/download.py` with curl installed.
The downloader checks the archive before publishing it locally.
Follow the replay guide for graph construction and scoring.
[Loghub data](https://zenodo.org/records/8196385) · [Replay guide](experiments/hdfs-event-time/README.zh.md) · [Scoring environment](experiments/hdfs-event-time/scores/requirements.txt)
