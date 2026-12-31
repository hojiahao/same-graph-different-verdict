# Same Graph, Different Verdict? Separating Source and Replacement Effects in Graph OOD Detection

[中文说明](README.zh.md)

Some graph out-of-distribution (OOD) detectors score a target against the other graphs in its test batch. A change of source also replaces every companion. How much more often does the verdict change when the new companions come from a different source than when they all come from the original one?

For each target we freeze the trained detector and its calibration cutoff. We compare the first 15 in-distribution (ID) companions with 15 OOD companions (**switch**), an independent ID redraw that can reuse graphs, and a **disjoint ID redraw** that replaces all 15. The main contrast subtracts the disjoint redraw rate from the switch rate. Under a random partition of a single population, that contrast has expectation zero over partitions and draws.

## Main results

We refit both detectors on the same ten splits of each TU pair on A100, for 60 fits. Each target gets 12 paired draws. Counts below include repeated targets within and across splits. The 95% pointwise intervals use 5,000 crossed resamples of fits and original target IDs stratified by class, keeping the realized panels fixed. Differences use unrounded rates. [Paired counts](results/multiseed/panel-response/trials.csv) · [Intervals](results/multiseed/panel-response/crossed.csv)

| Detector | ID / OOD | Trials | Switch (%) | Independent (%) | Disjoint (%) | Excess in pp [95% interval] |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| HGOOD | AIDS / DHFR | 72,000 | 48.08 | 13.65 | 14.36 | 33.73 [27.35, 39.92] |
| HGOOD | BZR / COX2 | 15,120 | 12.26 | 5.22 | 6.54 | 5.71 [2.15, 10.33] |
| HGOOD | ENZYMES / PROTEINS | 21,600 | 3.27 | 2.72 | 3.04 | 0.23 [−0.34, 0.89] |
| GOOD-D | AIDS / DHFR | 72,000 | 47.30 | 15.39 | 16.06 | 31.24 [25.05, 37.93] |
| GOOD-D | BZR / COX2 | 15,120 | 13.73 | 5.42 | 7.08 | 6.65 [2.21, 12.10] |
| GOOD-D | ENZYMES / PROTEINS | 21,600 | 3.32 | 2.48 | 2.90 | 0.43 [−0.27, 1.21] |

On AIDS/DHFR, HGOOD's mean AUROC was 0.700 with ID companions and 0.988 with OOD companions. Removing the graph contrast gave 0.905. GOOD-D had the higher mean AUROC in both conditions, although the two detectors switched order in three of ten fits. On ENZYMES/PROTEINS the intervals for the excess reversal rate include zero for both detectors. [Rankings](results/multiseed/ranks/) · [HGOOD ablations](results/swap-fallback-multiseed/policies.csv)

## How much rebatching can change a comparison?

* The [score bounds](results/rank-certification/) certify the AUROC order in 54 of 60 fit–pool cases when at most 1% of target panels each change one companion per draw. Counting affected pairs alone certifies 38. If every panel can change, both bounds leave every order unresolved.
* In a [shared partition](results/shared-batch-rank/), exchanging two graphs changes the companions of 32 targets. Among 1,899,520 exchanges from one partition per fit, a reversal was possible in 0/10 AIDS, 2/10 BZR and 2/10 ENZYMES fits. The exchanges reuse targets.
* [Fixed-list review](results/anchored-review/) uses the prospective replacement pool. Against ordinary margin review it reduced flips and lowered recall after the switch in all 30 comparisons. Against directed margin with the same information, all intervals for the flip difference included zero. [Queue review](results/budget-review-multiseed/) reselects targets without that pool and recalibrates each policy.
* [Conditional forecasts](results/source-forecast/PROTOCOL.md) use a frozen score, the initial decision and the candidate pools. We recorded structural CCA forecasts before scoring replacement outcomes on GOOD-ZINC, Deezer/Twitch and BGL. The observed excesses were all below one percentage point, including the social pair where the [initial qualitative prediction](results/external-shift/forecast-checks.csv) anticipated at least five. BGL uses controlled substitutions on log graphs. [Frozen GIN transfer](results/transfer-gin/) followed inspection of the structural results.
* [New molecular sources](results/molecular-forecast/) test four directed switches across three detectors. The probability forecast had a mean absolute error of 0.154 percentage points versus 0.789 for thresholding the mean kernel sums. Both identified three large effects, all on the NCI1/Mutagenicity pair. The within-NCI1 size test is separate.

Run the CPU replay from the repository root with the dependencies below. Use a fresh output folder for forecasts. The script refuses to overwrite an existing forecast. Results go to `rerun/`; the input snapshots and comparison tables live under `results/`.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B src/source_forecast.py archive
for cohort in zinc social bgl
do
  python3 -B src/source_forecast.py forecast --cohort "$cohort" || exit 1
  python3 -B src/source_forecast.py evaluate --cohort "$cohort" || exit 1
done
python3 -B src/rank_certification.py
python3 -B src/shared_batch_rank.py
python3 -B src/anchored_review.py
python3 -B src/budget_review.py
python3 -B src/external_shift.py
python3 -B src/transfer_gin.py
~~~

To rebuild structural views from upstream data, use `python3 -B src/external_shift_data.py --data data --output rerun/external-views` and `python3 -B src/bgl_views.py --archive data/BGL.zip --output rerun/bgl-views.npz`. The [source protocol](results/external-shift/PROTOCOL.md) specifies the original archives. The replay above uses the saved views.

## Verify the archive

Run the shell commands from the repository root on Linux. The root manifest covers the current files under `data/`, `experiments/` and `results/`. The second manifest covers the training exports under `results/multiseed/`. Nested H200 and HDFS manifests preserve the original runs, including external dependencies and earlier drivers. Use the two manifests below to check this distribution.

```sh
sha256sum --quiet -c EXPERIMENT-SHA256SUMS
(
  cd results/multiseed || exit 1
  sha256sum --quiet -c export-checksums.sha256
)
```

This Python standard-library check prints the first six columns above and the excess in percentage points.

```sh
python3 - <<'PY'
import csv
from collections import defaultdict
from statistics import mean

groups = defaultdict(list)
with open("results/multiseed/panel-response/trials.csv") as source:
    for row in csv.DictReader(source):
        groups[row["detector"], row["pair"]].append(row)
assert len(groups) == 6
for key, fits in groups.items():
    assert len(fits) == len({f["seed"] for f in fits}) == 10
    rates = [mean(int(f[arm]) / int(f["n"]) for f in fits)
             for arm in ("switch", "independent", "disjoint")]
    print(*key, sum(int(f["n"]) for f in fits),
          *(f"{100*x:.2f}" for x in [*rates, rates[0] - rates[2]]))
PY
```

## Replay the paper on CPU

Use Python 3.12 with NumPy, SciPy, scikit-learn and NetworkX. The topology replay uses VF2++ and was run with NetworkX 3.7. Start with an empty `rerun/` directory. Keep the exported inputs in place. The commands below use the saved fits and require no GPU or download.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B src/panel_response.py --multiseed results/multiseed --output rerun/panel-response
diff -u results/multiseed/panel-response/trials.csv rerun/panel-response/trials.csv
python3 -B src/multiseed_ranks.py --multiseed results/multiseed --output rerun/ranks
python3 -B src/swap_fallback.py --multiseed results/multiseed --output rerun/swap-fallback-multiseed
```

* [Panel response](results/multiseed/panel-response/) includes the two directional kernel means, score shifts, 256 random ID splits per fit and a 101-point mixture curve. On BZR/COX2 we reserve 20 ID targets for the null pools. The remaining targets stay fixed across partitions.
* [Paired rankings](results/multiseed/ranks/) compare AUROC and average precision on shared targets and panels. A gap is HGOOD minus GOOD-D. The change in gap is the OOD-panel gap minus the ID-panel gap.
* [Replacement certificates and review](results/swap-fallback-multiseed/) cover up to 1, 2, 3, 7 or 15 replacements. A certificate bounds the stability of the current decision. We separately test accuracy after routing uncertified cases to a fixed reference and compare with the same number of low-margin reviews. The diagnostic replacement draws and the live review draws differ. [Bounds and scoring rules](results/swap-fallback/README.md)

With pdfLaTeX, `standalone` and PGFPlots, generate `source-rows.tex`, `kernel-rows.tex` and `source-mixture.pdf` from the first replay.

```sh
python3 -B src/report_panels.py rerun/panel-response rerun/paper
```

### Other detectors and attributed graphs

The last replay writes per-draw scores alongside its input files, so run it on the copies below.

```sh
python3 -B src/inductive_summary.py | diff -u results/inductive/first-draw.csv -
python3 -B src/one_class_gin.py --output rerun/gin
mkdir -p rerun/attributed
cp -R results/attributed/BACE-BBBP results/attributed/Tox21-HIV rerun/attributed/
python3 -B src/attributed_audit.py --output rerun/attributed
```

* [Inductive controls](results/inductive/) include 2,718 fit–target pairs per model. Reversing native test order preserved every decision. In a separate 16-graph invocation, switching all companions changed 378 GLocalKD decisions and zero OCGTL decisions. GLocalKD's original test loader uses one graph at a time. The guide includes exact revisions, training commands and the [GOODAT numerical checks](results/inductive/goodat-probe/). Only the BZR/COX2 checkpoint produced finite objectives throughout GOODAT adaptation in the two compatibility runs.
* [One-class GIN](results/one-class-gin/summary.csv) covers the three TU pairs and IMDB-BINARY/REDDIT-BINARY. On the social graphs the mean AUROC was 0.948 with training statistics and 0.907, 0.615 and 0.446 with live statistics and 0, 7 and 15 OOD companions.
* [Atom features](results/attributed/summary.csv) use three HGOOD fits per pair. The switch and disjoint rates were 3.15% and 3.06% on BACE/BBBP, and 8.32% and 3.47% on Tox21/HIV. Dataset membership defines the source label.

### HDFS event-time replay

We train on 8,192 early normal blocks and score the same 288,992 held-out blocks, including 6,728 anomalies. For each detector, window and fit we subtract the mean disagreement between random orders from the mean disagreement between event order and a random order. We repeat this with 100 global and 100 within-hour permutations. The global excess per 1,000 blocks averages 1.50 and 11.59 for HGOOD, 2.78 and 7.24 for GOOD-D, at 60 and 300 seconds respectively. Only within-fit comparisons hold the graph inputs and model fixed. [60 s](results/stream-refit/) · [300 s](results/stream-refit-300/) · [Window construction](results/hdfs-300s/window.json)

```sh
mkdir -p rerun/stream60 rerun/stream300
cp -R results/stream-refit/hgood results/stream-refit/goodd rerun/stream60/
cp -R results/stream-refit-300/hgood results/stream-refit-300/goodd rerun/stream300/
python3 -B src/stream_refit.py replay --output rerun/stream60
python3 -B src/stream_refit.py replay --scores results/hdfs-300s --output rerun/stream300
```

Each replay checks the checkpoint and graph-index hashes, then writes `summary.csv` and `replays.csv`. The earlier timeout experiment uses 1,024 training blocks. [Original trace protocol and dispatch experiments](experiments/hdfs-event-time/README.zh.md)

## Reproduce the CPU experiments

The topology and size controls need the six TU archives for the main pairs. The GIN training run also needs the two social graph archives. Download all eight with curl and verify their contents. [TU datasets](https://chrsmrrs.github.io/datasets/) · [Archive checksums](data/SHA256SUMS)

```sh
(
  cd data || exit 1
  while read -r digest name
  do
    curl -fL --retry 3 "https://www.chrsmrrs.com/graphkerneldatasets/$name" -o "$name" || exit 1
  done < SHA256SUMS
  sha256sum -c SHA256SUMS
)
python3 -B src/multiseed.py verify --refit-original --output results/multiseed
python3 -B src/topology_audit.py --multiseed results/multiseed --output rerun/topology-audit
python3 -B src/multiseed_size_match.py --multiseed results/multiseed --output rerun/multiseed-size-match
python3 -B experiments/structural-lof/replay.py --output rerun/lof
diff -u experiments/structural-lof/results/decision-summary.csv rerun/lof/decision-summary.csv
```

* [Target topology](results/multiseed/topology-audit/) removes overlaps and duplicates, then matches HGOOD targets with at least 20 nodes by exact node count. This check uses the independent redraw.
* [Companion size](results/multiseed-size-match/) matches seven companions by node count across all four arms. There were enough distinct graphs in 6/10, 1/10 and 9/10 splits, respectively. Ineligible splits remain unscored.
* [Structural LOF](experiments/structural-lof/) uses the original three splits. Its stored companion IDs also define the paired interventions for GLocalKD and OCGTL.

The [audit of eight evaluation paths](results/upstream-batching/) reads pinned source files and derives the implied AIDS/DHFR batch sizes. Its counts describe source code. Historical benchmark runs can have different launch parameters. The command downloads upstream source archives. Use `--checkouts DIR` for local copies at the listed revisions.

```sh
python3 -B src/upstream_batching.py | diff -u results/upstream-batching/summary.csv -
```

## Train new models

Use a separate CUDA environment. The recorded A100 runs used Python 3.12.13, PyTorch 2.10.0+cu128, PyG 2.7.0, FAISS 1.13.2 and NumPy 1.26.4. Install SciPy, scikit-learn and OGB for the adapters. Fetch the TU archives above and use these upstream revisions. [Run record](results/multiseed/hgood/runs/AIDS-DHFR-17.json) · [Adaptations](HGOOD-replay.md) · [GOOD-D adapter](experiments/h200-nvl/external/README.md)

```sh
git clone https://github.com/Catfromuibe/HGOOD.git vendor/HGOOD
git -C vendor/HGOOD checkout --detach 609ec1f5ca12a42f8e81e12b8400e9db19f2cfbc
git clone https://github.com/yixinliu233/G-OOD-D.git experiments/h200-nvl/external/upstream
git -C experiments/h200-nvl/external/upstream checkout --detach 89d00d0784014571ec8ef40e2e5ae64293037984
export OUTDATED_IGNORE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -B src/multiseed.py prepare --output rerun/new-tu
python3 -B src/multiseed.py check --output rerun/new-tu
python3 -B src/multiseed.py fit --refit-original --workers 3 --output rerun/new-tu
python3 -B src/multiseed.py verify --refit-original --output rerun/new-tu
python3 -B src/one_class_gin.py --train --output rerun/gin-trained
```

Keep `--refit-original` on both commands. Without it, the runner reuses H200 exports for seeds 17, 41 and 73. For the new fits, pass `--multiseed rerun/new-tu` to the CPU analyses and choose fresh output directories. CUDA training can change lower-order digits across runs.

### Attributed pairs

Use RDKit 2025.09.6 and the HGOOD environment. The adapter checks the DeepChem files, selects connected molecules with 2–128 atoms and removes repeated and shared non-isomeric canonical SMILES. Each source contributes at most 4,096 graphs. [Selection code and checksums](src/attributed.py)

```sh
mkdir -p rerun/moleculenet
for file in bace.csv BBBP.csv tox21.csv.gz HIV.csv
do
  curl -fL --retry 3 "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/$file" -o "rerun/moleculenet/$file" || exit 1
done
for pair in BACE-BBBP Tox21-HIV
do
  python3 -B src/attributed.py --data rerun/moleculenet --pair "$pair" --device cuda --output rerun/new-attributed || exit 1
done
python3 -B src/attributed_audit.py --output rerun/new-attributed
```

### HDFS refits

The 60-second graph index is in the repository. Its [construction guide](experiments/hdfs-event-time/DATA.zh.md) describes the original split. The next commands fetch Loghub, build the paired 300-second index with a C++17 compiler, and fit both detectors in each window. To reuse the stored 300-second index, skip the first two commands and substitute `results/hdfs-300s` for `rerun/hdfs-300s` in the last two. [Loghub source](https://zenodo.org/records/8196385)

```sh
python3 -B experiments/hdfs-event-time/scripts/download.py
python3 -B src/stream_window.py --window 300 --output rerun/hdfs-300s
python3 -B src/stream_refit.py fit --output rerun/new60 --workers 2
python3 -B src/stream_refit.py replay --output rerun/new60
python3 -B src/stream_refit.py fit --scores rerun/hdfs-300s --output rerun/new300 --workers 2
python3 -B src/stream_refit.py replay --scores rerun/hdfs-300s --output rerun/new300
```

## Earlier experiments

The three-split H200 replication has its own paired AUROC intervals, conditional on the fitted models. The first check uses only Python's standard library. The topology check needs the TU files. [Replication](experiments/h200-nvl/README.zh.md) · [Paired AUROCs](results/ranking-banks/paired-auroc.csv) · [Training horizon](results/horizon/) · [History replay](experiments/h200-nvl/hgood/history/) · [Policy checks](experiments/h200-nvl/hgood/followup/) · [Exports](src/exports/)

```sh
audit=experiments/h200-nvl/hgood/source-redraw-audit
python3 -B "$audit/redraw.py" | diff -u "$audit/summary.csv" -
python3 -B src/paired_auroc.py
python3 -B src/panel_response.py --output rerun/h200-panels
python3 -B src/swap_fallback.py --output rerun/h200-swap
python3 -B src/topology_audit.py --output rerun/h200-topology
```

The original CPU pilot fitted a two-view canonical correlation encoder and used the graph-level contrast alone. It used NumPy 2.2.6. The last command exports `exports/pilot-table.tex`. [Pilot results](results/metrics.csv) · [Intervals](results/intervals.csv)

```sh
python3 -B src/run.py --output rerun/cca
python3 -B src/sensitivity.py --output rerun/cca
python3 -B src/paper_table.py rerun/cca/intervals.csv
```
