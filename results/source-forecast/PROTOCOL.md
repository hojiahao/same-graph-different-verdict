# Conditional forecasts for source interventions

The five previously analyzed molecular/protein pairs are retrospective. We use
all 60 TU fits and all six attributed HGOOD fits. Fit no parameters to these
observations. Compare the same estimator on both detectors. The leave-one-pair-out
baseline for each detector is the unweighted average of observed effects for
that detector on its other pairs. Additional baselines are zero excess and a
hard decision at the two expected kernel sums.

Freeze before evaluating any new panels. Use the original two-view CCA score
(six coordinates, ridge 0.1, temperature 0.2), public features and ID-only
calibration. Run the external scaffold and social splits with seed 17027 and
indices 11 and 12. Add a second stream, BGL from Loghub, index 13 with the same
seed. Use disjoint file-order windows of 128 records, ignoring the final
incomplete window. A window is anomalous if any record carries an anomaly flag.
Build undirected graphs of transitions between consecutive component, level and
normalized message-type tuples, excluding the flag. Use early normal windows
for training (first 1024) and calibration (next 512 targets and 512 companions).
After the chronological midpoint take up to 512 companions per class and up to
768 further targets per class, in order, balancing roles. If either class is
scarce divide its availability in half between the two roles. This is a
controlled perturbation of real log graphs. It does not reproduce the HDFS
timeout policy or use HGOOD weights.

For each frozen target, start with 15 ID companions. Predict the probability
of crossing the cutoff after a complete source switch and after a disjoint
redraw using the two candidate pools, removing the original identities from the
ID pool. Use a second-order log-mean correction and a first-order Gaussian
variance with the exact without-replacement covariance for both directions.
Account for the sign of the original verdict. Average the difference over all
targets and twelve initial panels. Use no switched verdicts or target labels
to fit or select the predictor. Pool membership is known. Predictions are for
this intervention, not for a stream with unknown sources.

Seal the numerical forecasts per new collection before evaluating its
counterfactual scores. Primary endpoint is absolute error of the predicted
excess in percentage points. For interpretation call excess at least 5 points
large and absolute excess below 1 point small, reporting all continuous values.
A target-independent fixed bank should yield zero switch flips. We expect
greater gains in stability where the estimated switch rate is high, and a
recall cost when anomalous companions reinforce one another. Evaluate this last
direction separately using the calibrated fixed training bank and actual
outcomes. No tuning on the external results. These are internal frozen
predictions, not an independent third-party preregistration.

For the CCA forecast check, select a fixed set of 15 distinct training
identities with a uniform draw (NumPy seed [17027, index, 15]) and recalibrate
on the original ID calibration targets. Estimate the signed switch excess
conditional on the initial panel for k = 1, 2, 3, 7, 15. Keep a common random
subset of 15-k initial slots. At k=15 compare against both primary archived
rates. For partial replacements also report how often a two-arm interval
forces the *two final decisions* to coincide even when the initial verdict
could change. Use exact finite-pool sample moments, including the within-peer
covariance. For all forecasts report proportions as fractions in the CSVs.
