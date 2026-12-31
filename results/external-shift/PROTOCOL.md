# Held-out source contrasts

Frozen locally before scoring either collection. This is a pre-specified
extension of the existing audit, with no external registration. Neither
collection informed detector choice or parameter fitting in the original study.

## Data and estimands

* GOOD-ZINC, official scaffold covariate split. Fit on train, calibrate on
  id_val, compare id_test and test as two sources. Source membership is the
  detection target. The original regression labels play no role.
  [Loader](https://github.com/divelab/GOOD/blob/main/GOOD/data/good_datasets/good_zinc.py)
  [Archive](https://huggingface.co/datasets/citrinegui/GOOD/tree/29cf40c24604cefaf95f9bd8eb055608ad09da86)
* [TU social graphs](https://chrsmrrs.github.io/datasets/docs/datasets/).
  Draw ID graphs from deezer_ego_nets and OOD graphs from twitch_egos.
  The task concerns collection membership, without using TU graph labels.
  Related ego networks can share people. Inference is conditional on the
  sampled graphs and companion pools.

On each collection make one random split, using NumPy default_rng with
[17027, index] (11 ZINC, 12 social). Use 1,024 ID training graphs, 512 ID
calibration targets and 512 calibration companions. For each test source draw
1,024 companions and 768 targets. All roles are disjoint by graph ID.
Permute records in original order within each official partition and assign
the listed roles in order. Ignore node and edge attributes in both methods.

Use the original CCA graph score (training-only standardization, ridge 0.1,
six dimensions, temperature 0.2) and structural LOF (11 training-standardized
coordinates, Euclidean distance, five nearest neighbors including ties).
Both use strict exceedance of the 95% ID threshold in run.threshold.
Draw 15 companions per target and repeat 12 times via
normalization_audit.new_panels(index, 17027, groups). Compare panel 0 with
panel 3 (switch) and with panel 1 after replace_overlap (seed
[39173, index, 17027]). The primary quantity is the difference in flip
probabilities in percentage points. Also report the overlapping independent
redraw and source-conditioned AUROC, FPR and recall. The fixed reference
uses the first 15 training indices drawn by the panel generator and a
separately calibrated cutoff. Reordering that bank must preserve decisions.

For the ID null, randomly repartition the ID peer pool in half for each of
12 repeats. Compare two full disjoint draws from the first half with a
draw from the second half, sharing the initial panel. For the size control,
form disjoint ID/ID/OOD triples of peers with exactly equal node counts,
using as many triples as each node count allows. Within each repeat sample
15 triples without replacement for each target, randomizing the two ID
positions. Keep all targets and the original cutoff. Report supported peer
counts. If fewer than 15 triples are available the result is unavailable.
Report percentile 95% intervals from 5,000 stratified paired target
bootstrap draws, averaging all redraws of the same target before resampling.
These intervals condition on the fitted detector, calibration and pools.

## Forecasts and reporting

Given the same collection and the omission of atom attributes, we expect
absolute switch excess below 5 pp on ZINC for each detector, with less
than 0.05 change in AUROC from fixing the reference. We expect a larger
absolute excess on the social pair, at least 5 pp for each detector before
size matching. The fixed bank is expected to reduce social CCA AUROC
and improve social LOF AUROC relative to the mean of the two pure-source
AUROCs. This sign forecast follows the opposing responses of peer similarity
and local isolation to an OOD-rich panel. These are operational forecasts,
not hypotheses derived from a guarantee. Score every forecast, retain
negative outcomes and report the size control separately. The checks do
not establish transport of neural detector performance.
