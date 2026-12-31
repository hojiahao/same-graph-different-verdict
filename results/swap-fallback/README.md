# HGOOD component ablation, stability and reference routing

Run from the repository root with Python 3.12 and NumPy (recorded version 2.5.5).

```sh
OPENBLAS_NUM_THREADS=1 python3 -B src/swap_fallback.py --output rerun/swap-fallback
diff -u results/swap-fallback/certificates.csv rerun/swap-fallback/certificates.csv
diff -u results/swap-fallback/policies.csv rerun/swap-fallback/policies.csv
```

These post hoc CPU analyses reuse the nine H200 fits and the original graph
assignments. The comparison unit is a target in a fit and draw. Each fit
uses twelve draws. Targets may recur across fits. The tables count their
appearances to compare policies on the same trials, including repeated
identical decisions for fixed policies. Rates are conditional on these fits.
Roundoff in continuous metrics can vary across NumPy builds.

## Replacement experiment

The independently drawn starting panels in `hgood/followup/results/replacements`
each contain fifteen ID graphs. In each direction, for exactly j changes,
the lower sum keeps the 15-j smallest current terms and adds the j smallest
eligible terms. The upper sum uses the largest terms. Apply the increasing
logarithms and positive training scale to the two bounds, then take the
envelope over j = 0 through k. Widen each endpoint by 1e-10 in score units
as in the original one-replacement analysis. This numerical allowance is
empirical. The certificate asserts a constant threshold decision, even if
the two directional extrema occur for different sets of graphs.

`certificates.csv` gives numbers certified for every replacement of at most
k distinct companions. The ID pool excludes the original panel. The OOD
pool contains only graphs from the second collection. These are offline,
source-specific guarantees. The blind column uses the global range
[exp(-5), exp(5)] for each incoming term, valid for unit views at temperature
0.2. It covers arbitrary replacements, including mixtures of sources.

For each fit, the script checks one-change counts against the original
exhaustive audit. It recomputes all 260,928 stored changed panels at
k = 1, 3, 7 and 15 from their graph IDs in both arms. At k = 2 it additionally
enumerates all 25,678,800 two-change combinations on the first target of
each class in the first draw of each fit. See `verification.csv`. The bound
follows from order statistics and monotonicity. These numerical checks
cover subsets of the full combinatorial problem at k > 1.

## Primary panels and operating costs

`policies.csv` uses the original paired ID, independent ID redraw and OOD
panels. `switch` counts disagreements between the first and third panels,
and `redraw` between the first and second. TP and FP divide by `positives`
and `trials - positives` respectively. Each review count divides by
`trials`. AUROC and average precision are averaged across draws within
fit, then equally across fits. The per-fit files preserve thresholds.

All scores use the original ID calibration targets. Every standalone score
is calibrated separately with rank ceil(0.95(n+1)) and strict threshold
exceedance. The live cutoff is unchanged across companion draws.

- `s0` removes the graph contrast; `graph` keeps only that contrast.
- `frozen` uses the original random 15 training graphs. `full` uses every
  ID training graph. `held` uses the held-out ID calibration companion pool,
  disjoint from training, calibration targets, test targets and test companions.
- `coreset` chooses the training point closest to the mean of the concatenated
  unit views, then greedily takes the point farthest from the current set.
  Each of the 15 representatives receives the fraction of training points
  assigned to it by nearest squared Euclidean distance. Ties use manifest
  order. See `representatives.csv`. Each fixed reference uses fifteen times
  the weighted mean in each direction.
- `cert1` and `cert3` retain the live decision when the blind interval clears
  the live threshold. Otherwise they use the named bank and its own cutoff.
  Routing observes only the live kernel values, the target and the cutoff.
  `margin1` and `margin3` rescore the same number per fit, draw and arm,
  ranking by absolute distance to the cutoff and breaking ties at random.
  Neither rule observes target labels or the source of incoming replacements.
  Hybrid decisions have no common ranking score or additional calibration.
  The certificate concerns the live decision on the original panel. It does
  not guarantee invariance after rerouting, or a bound on hybrid false alarms.

For each live target the score uses 15 companion evaluations in each direction.
The blind test sorts those terms and reads no extra graphs. Each review adds
`bank_size` evaluations in each direction. Counts describe evaluation work
without caching repeated targets. Offline validation computes all counterfactual
scores. No serving latency was measured.

`paired-intervals.csv` reports policy minus baseline in percentage points
with pointwise percentile intervals. The 5,000 bootstrap draws resample
unique target IDs within class, keep repeated appearances together and
normalize within each fit and class. They condition on the fitted models,
panels and calibration scores and omit multiplicity correction.

## Ten fresh fits per pair

The separate analysis of the A100 refits uses the same draw generator as
the main experiment, including the independent replacement draws. For the
original three fitted models, regenerating these draws from the seeds
reproduces all saved counts and representative weights. The ten-seed run
uses fresh HGOOD checkpoints for all ten seeds, including 17, 41 and 73.

```sh
OPENBLAS_NUM_THREADS=1 python3 -B src/swap_fallback.py --multiseed results/multiseed --output rerun/swap-fallback-multiseed
```

This command requires scikit-learn to import the panel generator. It
checks the split and export digests against each run record. Its
intervals additionally resample fitted splits with replacement, crossing
those multiplicities with the same target weights across all ten fits.
The draws reflect split and target variation for these datasets.
