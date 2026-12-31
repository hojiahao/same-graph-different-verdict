# Seven companions with matched node counts

Run `python3 -B src/multiseed_size_match.py --multiseed results/multiseed --output out`
from the repository root with the six TU archives, the fitted exports and run
records, NumPy and scikit-learn. Set `OPENBLAS_NUM_THREADS=1` and
`OMP_NUM_THREADS=1` to reproduce the single-threaded CPU replay.

Each split has two held-out companion pools. A node count with *a* ID graphs
and *b* OOD graphs provides min(⌊*a*/2⌋, *b*) slots. Seven slots are required
for a batch of eight graphs. We discard a split if it has fewer, before
examining scores. This leaves 6/10 AIDS/DHFR, 1/10 BZR/COX2 and 9/10
ENZYMES/PROTEINS splits. Every fit retains its original test targets.
The matched comparison conditions on these splits and the restricted pools.
The seven-companion design uses a fresh ID calibration cutoff for batch
size eight, fixed across the four arms.

In each of twelve draws per target, the experiment samples seven slots
without replacement. Within every chosen node count, the first ID panel
and the disjoint ID control use successive blocks of one random permutation.
The OOD panel and the independent ID control use separate permutations.
The four panels have identical histograms of node counts. Both detectors
see exactly the same graph IDs. We checked the assignments against all five
archived feasible splits from the first three seeds, including the independent
ID redraws on the restricted pools.

* `support.csv` lists all 30 splits, including each unsampled split.
* `trials.csv` gives counts of decisions that differ from the first ID
  panel for each feasible split and detector. The denominator includes
  all twelve draws. A graph can recur across fits.
* `crossed.csv` reports the switch rate minus each ID control rate as
  a fraction, averaged over feasible fits. The 95% percentile intervals
  use 5,000 resamples of fits and class-stratified original target IDs.
  All appearances of a target receive the same multiplicity across fits.
  Realized companion draws stay fixed. BZR/COX2 has only one eligible fit
  (seed 239), so its interval columns are blank.
* Each NPZ stores the target IDs, companion pool and exact zero-based
  indices into that pool. Each detector's scores have axes arm, draw,
  target. The peer tensor adds the seven positions as its last axis.
  The `arms` array identifies the order. Each decision uses score > cutoff.
