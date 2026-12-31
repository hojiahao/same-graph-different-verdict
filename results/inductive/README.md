# Does changing the test batch change an inductive score?

The unit of comparison is one fitted model and one test graph. The two
training adapters use the archived TU role assignments, training IDs, 95%
ID calibration order statistic, targets and first 15-peer draws from
`experiments/structural-lof/results/raw/*-B16-memberships.npz`. There are
600, 126 and 180 targets per fit on AIDS/DHFR, BZR/COX2 and ENZYMES/PROTEINS.
Each pair uses seeds 17, 41 and 73. The 2,718 fit–target pairs include
repeated graphs across fits. The comparisons describe these paired
interventions. They do not estimate effects on a published leaderboard.

Both models use the one-class GIN input representation in this repository.
Each node has a one-hot degree feature capped at 15 on a simple undirected
graph. We hold this representation fixed across datasets, fit only the ID
training partition and use the last epoch. We therefore test the upstream
detectors under a common protocol, with different splits and features from
the authors' benchmark evaluations. No test label enters model selection.

* [OCGTL](https://github.com/boschresearch/GraphLevel-AnomalyDetection/tree/7b2295d477f2ef48cd270c137710bae0445b5481).
  We run the released six-view model and transformation loss with four GIN
  layers of width 32 and graph normalization. Training uses batches of 128,
  Adam at 0.001 and a factor of 0.5 every 100 epochs for 500 epochs. The
  public config also supplies validation-based early stopping. We use a
  fixed epoch count to keep calibration separate. The adapter updates PyG
  graph-count access and uses PyG's scatter mean on the same graph IDs.
  At test time each graph normalizes its own nodes and compares its own
  transformations. We concatenate 16 disjoint panels per forward pass.
* [GLocalKD](https://github.com/RongrongMa/GLocalKD/tree/1c8c15f4996dd710e8db477b9a8e7ac36f1681a0).
  The teacher stays frozen. We train the student for 150 epochs with the
  released dimensions (512 hidden, 256 output), batch size 300, Adam at
  0.0001, gradient clipping at 0.1 and the original per-batch learning-rate
  decay and loss scaling. We pad to a fixed maximum graph size for each
  dataset pair. The adapter redirects explicit CUDA allocations to the
  selected device. The upstream loader evaluates **one graph at a time**.
  In a separate intervention we pass 16 graphs at once to those same
  weights. Both student and teacher instantiate a fresh BatchNorm1d
  inside the forward pass. With shape (graphs, padded nodes, features),
  the normalization pools graphs and features per padded node position
  even in evaluation mode. The companion effect under this intervention
  applies to the batched deployment.

`native` and `reversed` compare the original test order with its reverse.
OCGTL receives the held-out cohort in a single call, GLocalKD receives a
sequence of singletons. The other columns compare 15 ID with 15 OOD peers.
We calibrate the native and panel executions separately on the same held-out
ID targets and hold each cutoff fixed within a comparison. The two panels
share one cutoff from ID calibration peers. The strict decision is score
greater than cutoff. We check all recorded repetitions and use draw 0 once
per fit in the balanced summary. BZR/COX2 seed 17 also has 11 further
GLocalKD draws. The extra CUDA run of OCGTL on this split is in
`cuda-check/`, separate from the nine CPU runs. The one-epoch tests under
`smoke/` check the adapters only.

| Model | Pair | Mean native AUROC | Order flips | Panel flips | Corrected | Introduced |
|---|---|---:|---:|---:|---:|---:|
| OCGTL | AIDS/DHFR | .9763 | 0/1,800 | 0/1,800 | 0 | 0 |
| OCGTL | BZR/COX2 | .7547 | 0/378 | 0/378 | 0 | 0 |
| OCGTL | ENZYMES/PROTEINS | .6543 | 0/540 | 0/540 | 0 | 0 |
| GLocalKD | AIDS/DHFR | .8986 | 0/1,800 | 332/1,800 | 108 | 224 |
| GLocalKD | BZR/COX2 | .2399 | 0/378 | 9/378 | 5 | 4 |
| GLocalKD | ENZYMES/PROTEINS | .5050 | 0/540 | 37/540 | 12 | 25 |

The largest GLocalKD deployment effect occurs on AIDS/DHFR, where
each of the three native AUROCs exceeds .87.
The numerator counts all changes in the paired target decisions. A
correction moves from an incorrect ID-panel decision to a correct
OOD-panel decision, and an introduction moves in the other direction.

## Reproduction

Run commands from the repository root. To check the summary offline use
NumPy and Python 3.10 or later.

```sh
python3 -B src/inductive_summary.py | diff -u results/inductive/first-draw.csv -
```

For training, provide the source trees at the pinned revisions in the links
above as `$VENDOR/GLocalKD` and `$VENDOR/GraphLevel-AnomalyDetection`.
Keep upstream line endings. The scripts check each imported source file's
SHA-256 before use. The two GLocalKD classes, OCGTL, loss, and graph encoder
come from those checkouts. The repository does not bundle their code.
Use the six TU archives named in `data/SHA256SUMS`, the dependencies for
`one_class_gin.py`, PyTorch 2.10.0+cu128, PyG 2.7.0 and NumPy 1.26.4.
Set OMP, MKL and OpenBLAS thread counts to one. GLocalKD used one A100
and OCGTL used CPU. Choose an empty output directory for each new sweep.
For each dataset pair and seed substitute the corresponding arguments.

```sh
python3 -B src/inductive_controls.py --vendor "$VENDOR" --method OCGTL --pair AIDS-DHFR --seed 41 --device cpu --repeats 1 --output out
python3 -B src/inductive_controls.py --vendor "$VENDOR" --method GLocalKD --pair AIDS-DHFR --seed 41 --device cuda --repeats 1 --output out
```

Use `--repeats 12` for the two extended BZR/COX2 seed 17 CUDA runs.
Each fit stores epoch losses, calibration scores, per-target scores,
summary rows and a run manifest. GPU reductions can change low-order
bits. The separate OCGTL GPU check records their scale.

## GOODAT checkpoint diagnostics

[GOODAT](https://github.com/Ee1s/GOODAT/tree/a10dd974e105af11e49be21fd57fc05d36304276)
has its own test-time adaptation protocol. Its published checkpoints lack a
training-ID manifest matching our splits. We use its 90% ID split rule
with split seed 0, the equally sized first OOD subset, constant node features,
and a fixed adaptation random stream (seed 1). We replay each pair's
released `learn_graph` with its default learning rates and step count.
We load the 72 checked tensor storages directly into the released model.
We retain the original cohort and two interventions per pair. In each
intervention, the last 15 graphs of each source form the potential peer
sets. We keep all other graphs in the same positions and append either
the 15 ID graphs or the 15 OOD graphs. Random draws are paired. These
larger cohorts answer a different question from a 16-graph invocation.

PyTorch 2.10's KL implementation returns nonfinite scores for the 82 BZR
test graphs in this run. The released code passes Gaussian samples to KL,
including negative entries. The authors specify PyTorch 1.11, which
zeroed contributions and input gradients for nonpositive targets.
`--legacy-kl` restores that rule for these non-reparameterized samples.
See the [1.11 implementation](https://github.com/pytorch/pytorch/blob/v1.11.0/aten/src/ATen/native/Loss.cpp#L142-L166)
and [2.10 implementation](https://github.com/pytorch/pytorch/blob/v2.10.0/aten/src/ATen/native/Loss.cpp#L225-L237).
The remaining software stack is modern. This is a compatibility check.

With that rule, BZR/COX2 yielded 82 finite scores and finite objectives
at every step in all three runs. The 52 shared targets had identical
scores. The AIDS/DHFR and ENZYMES/PROTEINS runs produced finite final
scores but only 199/200 and 221/450 finite losses on the original cohorts.
Their JSON records also give counts under intervention. We retain these
as numerical diagnostics and exclude them from performance comparisons.
The released joint term detaches its inputs before computing a covariance
in NumPy. A finite final score alone cannot confirm a finite objective.

For this check put the pinned source and weights under `$VENDOR/GOODAT`.
We used CPU PyTorch 2.10.0, PyG 2.8.1, torch-sparse 0.6.18, torch-scatter
2.1.2 and NumPy 2.5.5. Repeat the first command for each pair.

```sh
python3 -B src/inductive_goodat.py --vendor "$VENDOR" --pair BZR-COX2 --legacy-kl --output out/GOODAT-BZR-COX2.json
python3 -B src/inductive_goodat.py --vendor "$VENDOR" --pair BZR-COX2 --output out/GOODAT-BZR-COX2-installed.json
```

### Which term becomes nonfinite?

We repeated all three original cohorts and both companion interventions
on CPU using the authors' core versions. The first environment used
Python 3.9.25, PyTorch 1.11.0+cpu with its native KL implementation,
PyG 2.0.4, NumPy 1.21.2, torch-sparse 0.6.14, torch-scatter 2.0.9,
SciPy 1.8.1, scikit-learn 1.0.2 and NetworkX 2.7.1. On glibc 2.43
the 1.11 CPU wheel needed its executable-stack flag cleared on
`libtorch_cpu.so` for loading. The second environment used the
2.10 stack and positive-target mask described above. The probe observes
function returns in the pinned code. It reads the local variables of
[`jointp`](https://github.com/Ee1s/GOODAT/blob/a10dd974e105af11e49be21fd57fc05d36304276/model.py#L137-L181)
on failing steps without changing any optimizer input.

| Original cohort | Finite objectives per version | Steps with negative square-root input | Of those, exponential overflow |
|---|---:|---:|---:|
| AIDS/DHFR | 199/200 | 1 | 1 |
| BZR/COX2 | 450/450 | 0 | 0 |
| ENZYMES/PROTEINS | 221/450 | 229 | 7 |

In both environments the two subgraph losses were finite at every step.
Every nonfinite objective coincided with a nonfinite joint term. Its
`rho` is a NumPy matrix, so the code's `pow(rho, 2)` denotes matrix
multiplication. Some entries of `1 - pow(rho, 2)` were negative.
The code detaches the tensors before this calculation. The final scores
can therefore be finite even when the scalar loss is nonfinite.

For the intervened cohorts both versions gave 199/200, 450/450 and
220/450 finite objectives, respectively, under each companion source.
The BZR scores coincide for all 52 shared targets within either version.
Absolute scores can differ between versions. We exclude AIDS and
ENZYMES from performance comparisons.

Run each line in its indicated environment. Each directory contains
`summary.json` with component counts and `scores.npz` with arrays keyed
by ID dataset and cohort. The first 370, 52 and 90 entries of the paired
ID/OOD arrays are the shared targets in the order above.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -B src/inductive_goodat_probe.py --vendor "$VENDOR" --output out/torch111
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -B src/inductive_goodat_probe.py --vendor "$VENDOR" --legacy-kl --output out/torch210-mask
```
