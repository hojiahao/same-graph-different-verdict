# A second, prospective test of full-panel source forecasts

The first three CCA tests yielded effects below one percentage point. This
follow-up deliberately includes contrasts with different graph sizes. It was
designed after those tests. Neither the numerical forecasts nor the changed
panels for the collections below have been inspected at design time.

## Fixed contrasts

Use the TUDataset archives from https://chrsmrrs.github.io/datasets/docs/datasets/.
Use NCI1 as a shared anchor. Compare NCI1 to Mutagenicity, the reverse
direction, NCI1 to FRANKENSTEIN and the reverse direction, in this order
(indices 21 through 24). These four directional contrasts reuse collections.
Keep all outcomes. The first pair has similar published mean node counts
and the second has a larger separation. The original class labels and node
attributes have no role. The outcome label is membership in the other source.

Index 25 is a separate stress test. In NCI1, sort eligible graphs by node
count with seeded random tie breaking. Use the smallest 1,536 graphs as
the ID source and the largest 512 as the other source. This constructed
comparison cannot establish a large effect between natural collections.

Reduce each graph to an undirected simple graph. Exclude graphs with isolated
nodes or fewer than two nodes. Give nodes their degree as the initial color
and perform four rounds of neighborhood color refinement. Exclude any graph
whose color histogram occurs in AIDS, the frozen networks' training source.
In each natural pair exclude keys present on both sides and keep only the
first occurrence per key within each side. In the stress test use the same
within-source filter and AIDS exclusion. This conservative filter can remove
distinct topologies. If a source is too small, report the failure.

Permute eligible source IDs with NumPy default_rng([17027, index]), ID first.
Use 512 training graphs, 256 calibration targets, 256 calibration companions,
256 ID companions and 256 ID targets. Draw 256 other-source companions and
256 other-source targets. All roles are disjoint within each contrast.
Use the same panels for every detector, 15 companions, twelve draws per
target, and the original strict 95% ID calibration rule.

## Prediction and scoring

Use the original CCA estimator. Separately evaluate frozen HGOOD and GOOD-D
from AIDS/DHFR at seeds 17, 41 and 73, recalibrating only the cutoff. First
check on the original ID graphs that reconstructed scores and decisions
agree with the exports. Report any unavailable model or failed fit. Use the
existing finite-population moment forecast, hard plug-in and zero baseline.
Record all numerical predictions for each model family before evaluating
its replacement decisions. For neural models average across the three fits
before computing errors. Use the same fixed initial companions for both arms.

The primary outcome is the signed excess at 15 replacements, switch minus
disjoint redraw, in percentage points. A large positive effect is at least
five points. Report forecasts, observed values, absolute errors, and the
direction of threshold mistakes for every contrast. Compute pointwise 95%
intervals conditional on fitted models and pools from 5,000 stratified
target resamples, keeping all fits and draws of each target together.
Report both source AUROCs, recall and false-positive rates. For the natural
pairs repeat the comparison with exact companion node-count matching when
at least 15 disjoint ID/ID/other triples exist. Report supported counts.
No change to the estimator or cutoff after inspecting outcomes.

The experiment conditions on the candidate pools and initial decisions.
It measures transfer of a frozen score and a forecast to new graph sources.
The local forecast record is not a third-party registration.
