# Fixed-list review with known companion pools

From the repository root, run the following after reproducing the archived source forecasts.

```sh
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B src/anchored_review.py --output rerun/anchored-review
```

## Decision and counterfactual

The ten matched TU fits per pair and detector each receive the twelve original ID panels. Rank targets once per draw before scoring either future panel. Keep the first floor(b n / 100) targets on one list at each b in 1, 5, 10, 20 and 50. Each reviewed target receives the same fixed-bank verdict on the initial panel, the disjoint ID redraw and the OOD switch. The other targets keep their live verdicts. A review is one additional reference decision, with identical cost per target in this model. The replay precomputes the bank calls for convenience.

Let p_i be the probability of a change from the original live verdict under the specified OOD switch, conditional on information available when the list is locked. For any fixed list S, the expected number of remaining switches equals the sum of p_i outside S. Linearity of expectation suffices even with dependent decisions. Replacing a listed target with a higher-probability unlisted one weakly reduces the sum. Hence the largest probabilities give an optimum at equal costs and known probabilities. This optimum concerns the switch count alone. The implemented probabilities are estimates.

* Forecast estimates p_i from the original verdict and candidate OOD pool, using the finite-population moments and Gaussian approximation in `source_forecast.alert_chance` for all 15 companions. Membership of the replacement pool is known. Test target labels and realized future panels are unavailable for routing.
* Directed uses the same original verdict and the same OOD pool as forecast. Substitute each kernel sum's expected value into the live score to obtain s̄. Rank by decreasing (1 − 2d) (s̄ − t), where d is the original binary decision and t is the live cutoff. This control retains how far the plug-in score extends toward a flip while omitting the log-mean correction and variance model.
* Margin uses distance to the original live cutoff. Relative divides that distance by the one-swap bound toward this cutoff. Neither uses the potential replacement pool.
* Random uses a uniform lottery, shared as the tie breaker for all methods (NumPy seed [59302, pair index, fit seed]).

The live branch uses the original ID calibration cutoff. The fixed branch uses 15 random training graphs and its own ID calibration cutoff, as in the source forecast. Counts of reviews are matched. Forecast and directed both access the potential replacement pool. This experiment measures the value of locking a list in a known two-pool audit. The separate queue experiment allows each incoming queue to determine its own list and recalibrates the resulting rule. The two experiments have different interventions, banks and cutoffs.

## Output and limits

* `by-fit.csv` records decision counts, cutoffs and the expected remaining switch fraction. The two controls use zero reviews or the fixed bank for every target.
* `policies.csv` pools the ten equal-size fits in each setting. Rates are fractions. The fixed-list policy can only remove switches and disjoint flips, as checked against the original indicators on every draw. The signed excess is their difference and may have either sign.
* `paired-intervals.csv` reports forecast minus each baseline in percentage points. Pointwise 95% percentile intervals use 5,000 crossed resamples of fits and original target identities stratified by class, with the logged panels, rankings and cutoffs fixed. Budgets are nested and share targets. The 30 detector, pair and budget combinations are dependent checks.

At 10% on AIDS/DHFR with HGOOD, forecasting gave 27,420 switches versus 30,703 for margin out of 72,000 target draws. At the same time the switched panels yielded 30,348 versus 31,936 true alerts and 3,759 versus 3,893 false alerts. Fewer changes can include a loss of correct alerts. Inspect both error directions for each source.
