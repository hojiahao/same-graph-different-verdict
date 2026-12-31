# Fixed-count review under source and replacement interventions

Run from the repository root with the dependencies for the ten-fit CPU replay.

```sh
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B src/budget_review.py --multiseed results/multiseed --output rerun/budget-review-multiseed
```

This retrospective analysis uses both ten-fit TU detectors on their three published pairs. The live scores, calibration cutoffs, source switches and disjoint ID redraws reproduce the original replay. Each target has 15 companions and 12 paired draws. Each fit, draw and companion condition constitutes one review queue. All its targets are eligible, including initial negative calls. A second score uses a fixed, weighted 15-graph training coreset, with each center weighted by its Voronoi mass. Its two kernel sums are scaled to 15 peers.

## Routing and calibration

The pilot threshold `t` is the 95% ID order statistic on the calibration companion pool. Each pilot target draws 15 other graphs uniformly without replacement from that pool. The ID calibration targets are disjoint from these pilot targets. They use the original calibration panels drawn from the same companion pool.

The three routers review exactly `floor(b * queue_size / 100)` targets for each percentage `b` in 1, 5, 10, 20 and 50. The test queue sizes are 600, 126 and 180 for AIDS/DHFR, BZR/COX2 and ENZYMES/PROTEINS. Thus the 10% condition selects 60, 12 and 18 targets. The corresponding calibration queues have 300, 60 and 90 targets. At 1% the latter two calibration queues have zero reviews. The same random priorities break ties across routers and are shared across the counterfactual queues in each draw.

* **Random** ranks a uniform lottery.
* **Margin** ranks increasing absolute distance from the pilot threshold.
* **Relative** ranks increasing absolute distance divided by the one-swap bound on movement toward the threshold. For live score `s` and interval `[L,U]`, this divisor is `s-L` above the pilot threshold and `U-s` otherwise. The interval uses the live kernel contributions and unit-norm limits, including the numerical guard from `swap_fallback.py`. Every router fills its quota, even when local stability is certified.

Only the live scores, current companion contributions, pilot threshold and lottery enter routing. For each budget and router, the decision score equals the coreset score on routed targets and the live score elsewhere. We calibrate this entire rule on the disjoint ID calibration targets, using rank `min(n,ceil(0.95*(n+1)))` with strict exceedance. Routing stays anchored at the pilot threshold. A local certificate at this pilot threshold cannot certify the final queue-dependent decision. The actual test FPR can vary with queue composition and companion source.

The four controls are the live score, the target-only score `s0`, the unconditional coreset score, and the original uncapped one-swap gate. The last uses the live ID cutoff to route every uncertified graph and a separate coreset ID cutoff for reviewed decisions. The other three use one score and that score's own ID cutoff. The coreset as a sole scorer incurs one bank score per target and zero *additional* reviews. For convenience the replay precomputes the second score for every target. Review counts charge accesses for routed decisions. They do not measure elapsed time, queue delay or implementation overhead.

## Outputs and interpretation

* `by-fit.csv` records counts per fit and the calibration settings. Blank budgets mark controls. The uncapped gate uses two cutoffs, listed in the live and coreset rows for the same fit.
* `policies.csv` pools decisions over the ten equal-size fits per pair. Rates are fractions. Switch and disjoint are disagreements between the original ID-panel decision and the OOD-panel or disjoint ID-panel decision, respectively. Each intervention reruns the entire queue with the same budget and lottery. Excess is the switch rate minus the disjoint rate.
* `paired-intervals.csv` reports relative minus margin or random, in percentage points. The pointwise 95% percentile intervals use 5,000 crossed resamples of fits and original target IDs stratified by class. The twelve draws stay together. A target gets a shared multiplicity wherever it occurs across fits. Intervals condition on the realized panels, queues, routing decisions and calibration. They describe uncertainty in logged paired contrasts and exclude variability from reconstructing new queues. The 30 detector/pair/budget settings overlap and are descriptive.

At 10% on AIDS/DHFR, relative review reduced the disjoint redraw rate versus margin for HGOOD (14.29% vs 16.54%) and GOOD-D (20.47% vs 24.58%). Source switches rose for HGOOD (46.49% vs 40.34%) and GOOD-D (43.43% vs 37.42%). Across the 30 settings, relative review had fewer source switches in 7 comparisons with margin and 20 with random. Inspect both error directions alongside these stability metrics. A zero switch rate can coexist with many missed anomalies.
