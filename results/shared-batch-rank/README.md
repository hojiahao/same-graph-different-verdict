# Attainable AUROC gaps under a single exchange between real batches

## Fixed protocol

The previously analyzed TU fits motivated this additional stress test. The following choices were written before evaluating the new permutations. They are a retrospective sensitivity analysis on the same fits.

For each of the ten saved splits of AIDS/DHFR, BZR/COX2 and ENZYMES/PROTEINS (pair indices 0, 1, 2), order the target IDs by the existing split file, test_ID then test_OOD. Generate one permutation using NumPy Generator(PCG64([391407, pair_index, fit_seed])).permutation(n). The RNG uses neither scores nor class membership. Write the permutation of target indices to disk before reading model exports. Use exactly these same disjoint batches for both detectors. Each graph is a target once and a companion for everyone else in its batch. The final partial batch of 8, 14 or 4 graphs remains in the AUROC calculation and never changes.

Enumerate every pair of positions in different full batches of size 16. Exchange the graphs at those positions, rescore all 32 affected targets under both fixed fits, and measure the HGOOD minus GOOD-D AUROC gap across all targets with half credit for ties. Include the unchanged partition in the attainable range. Count strict sign reversals against the original gap separately from equalities. The range applies to at most one cross-batch exchange from the chosen partition. It does not characterize all partitions, all arrival orders or expected deployment changes. The moved targets each acquire 15 new companions. The other 30 affected targets each acquire one.

## Replay

Run from the repository root with NumPy and the ten matched exports in `results/multiseed`.

```sh
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B src/shared_batch_rank.py --output rerun/shared-batch-rank
```

The script recomputes within-batch scores from the cached kernels. It counts positive-negative comparisons in integer half-credit units, separating pairs with both, one or neither target affected. It checks both extreme gaps for every fit by rescoring the full partition with the original scoring and ranking routines.

* In `partitions.csv`, the entries index the concatenated target list, starting at zero.
* In `per_fit.csv`, each pair of extremizing positions indexes the permuted list, starting at zero. A pair of -1 values denotes the original arrangement.
* In `summary.csv`, the initial gap and endpoints are equally weighted means over ten fits. The endpoints of that mean are attainable when each fit can take its own exchange or keep its original arrangement. Intermediate values need not be attainable.

| ID / OOD | Paired fits admitting a strict reversal | Strict reversals / exchanges | Equal AUROC after exchange | Initial mean gap | Minimum mean gap | Maximum mean gap |
|---|---:|---:|---:|---:|---:|---:|
| AIDS / DHFR | 0/10 | 0 / 1,704,960 | 0 | −0.00626 | −0.00883 | −0.00360 |
| BZR / COX2 | 2/10 | 507 / 53,760 | 40 | 0.00826 | −0.01061 | 0.03091 |
| ENZYMES / PROTEINS | 2/10 | 3,437 / 140,800 | 167 | −0.00889 | −0.02709 | 0.00932 |

For example, BZR/COX2 fit 41 initially favors HGOOD by 0.00831 AUROC. Exchanging positions 47 and 105 changes the gap to −0.01184. This study has one starting partition for each fit. Exchanges reuse targets and are dependent counterfactuals.
