# How public graph OOD code forms AIDS/DHFR test batches

We examined the AIDS (ID) and DHFR (OOD) example in each of seven method
repositories and the GOOD-D entry in the UB-GOLD benchmark. We chose this
pair because all eight projects supply an example for it. Several projects
share loader or scoring code. The eight rows describe source paths, with no
estimate of prevalence across independent methods or of changes to published
leaderboards. We inspected the code on 2026-12-31.

[Source lines and hashes](sources.tsv) link each paper to its repository,
launcher, parser, call site, split, loader and score. [Computed counts](summary.csv)
use the 2,000 AIDS and 756 DHFR graphs in the checksummed TU archives. The
counts describe the batches implied by the code. We did not execute any of
the eight launchers or load upstream checkpoints.

| Project | Test ID + OOD | Batches implied by the AIDS/DHFR example | Where other test graphs enter |
| --- | ---: | --- | --- |
| HGOOD | 200 + 200 | Invalid launch command | Graph contrast in the score definition |
| GOOD-D | 200 + 200 | 3 × 128 + 16 | Graph contrast |
| GOODAT | 200 + 200 | 1 × 400 | Test-time adaptation, direct peer effect unresolved |
| HGOE | 200 + 200 | 3 × 128 + 16 | Graph contrast |
| SEGO | 200 + 200 | 3 × 128 + 16 | Graph contrast |
| RedOUT | 200 + 200 | 3 × 128 + 16 | Tree contrast and online updates |
| D2GO | 1,000 + 756 | 13 × 128 + 92 | Graph contrast before dictionary calibration |
| UB-GOLD, GOOD-D entry | 200 + 200 | 3 × 128 + 16 | Graph contrast |

**Sampling.** Every path appends ID and OOD test graphs to one list, shuffles
the pooled list and retains the tail. PyG forwards loader options to PyTorch,
whose default is `drop_last=False`. A single batch can cover the entire test
pool, in which case shuffling changes order alone. For a 128-graph batch and
a 16-graph tail, a graph contributes to a denominator with 127 or 15 peers,
respectively. The paper's controlled 15-peer draws fix this count throughout.
[PyG loader](https://pytorch-geometric.readthedocs.io/en/2.0.4/_modules/torch_geometric/loader/dataloader.html)
· [PyTorch defaults](https://docs.pytorch.org/docs/2.10/data.html#torch.utils.data.DataLoader)

**Reading the examples.** Every parser sets `batch_size_test=9999`.
Six examples use 128 in the loader. D2GO reads the training argument
`batch_size` for testing and reserves half the ID graphs for training. Its
slice requests up to 1,000 OOD graphs, of which 756 exist. The other seven
paths reserve 90% of ID graphs for training and take the first 200 DHFR graphs.
HGOOD's development script spells the entry point `mian.py` and joins the
integer to the next flag as `256-num_epoch`. The Python entry point imports
`HGOOD` and constructs `HCL`. We report the split and score definitions
separately from the invalid command. Its README distinguishes these scripts
from the tuned settings. SEGO builds the training and test loaders in two
separate calls to the split function. The counts concern the second call.

**Scoring.** Seven code paths use both row and column sums over other
graphs' similarities in the returned score. For RedOUT the returned term is
`calc_loss_tree`. Its separate `calc_loss_g` result goes unused. GOODAT adapts
perturbations with a joint term that detaches the outputs before a NumPy
calculation. The existence of that term alone cannot establish a gradient
path between graphs. We leave that effect unresolved. The matching of test
loops to score definitions is a manual code review.

## Reproduce the static checks

Download `data/AIDS.zip` and `data/DHFR.zip` as in the repository README.
From the repository root, run the following with Python 3.11 or later.

```sh
python3 -B src/upstream_batching.py | diff -u results/upstream-batching/summary.csv -
```

The script streams pinned GitHub archives, checks file hashes and line ranges,
and recomputes batch sizes, counts and retained tails from the cited snippets.
It checks the denominator pattern in the manually identified scoring paths.
For an offline check, pass `--checkouts DIR` with the pinned repositories
under DIR using the GitHub repository names and original line endings.

## Additional method checks for matched training

These implementation details guide the choice of control detectors outside
the eight-row comparison.

- [OCGTL](https://doi.org/10.24963/ijcai.2022/305) uses graph-wise
  normalization and compares transformations within the same graph. Check
  the [configuration](https://github.com/boschresearch/GraphLevel-AnomalyDetection/blob/7b2295d477f2ef48cd270c137710bae0445b5481/config_files/config_OCGTL.yml#L1-L20),
  [normalization](https://github.com/boschresearch/GraphLevel-AnomalyDetection/blob/7b2295d477f2ef48cd270c137710bae0445b5481/models/GraphNets.py#L26-L46)
  and [score](https://github.com/boschresearch/GraphLevel-AnomalyDetection/blob/7b2295d477f2ef48cd270c137710bae0445b5481/models/Losses.py#L51-L78).
- [GLocalKD](https://doi.org/10.1145/3488560.3498473) tests one graph at a
  time. Its encoder constructs a new normalization module in each forward
  pass. Batching multiple test graphs through that module could introduce
  live batch statistics. See the [loader](https://github.com/RongrongMa/GLocalKD/blob/1c8c15f4996dd710e8db477b9a8e7ac36f1681a0/main.py#L155-L173)
  and [encoder](https://github.com/RongrongMa/GLocalKD/blob/1c8c15f4996dd710e8db477b9a8e7ac36f1681a0/GCN_embedding.py#L89-L133).
- SIGNET's [test loop](https://github.com/yixinliu233/SIGNET/blob/4c6799d89e8d2b1ecf06bbd33552a87ebe06c789/main.py#L143-L149)
  calls a [cross-graph contrast](https://github.com/yixinliu233/SIGNET/blob/4c6799d89e8d2b1ecf06bbd33552a87ebe06c789/main.py#L64-L79).
  It belongs in the peer-dependent comparison.
