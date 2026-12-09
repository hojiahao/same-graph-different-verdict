# Sensitivity to the ID calibration threshold

This follow-up reuses the frozen complete HGOOD models from the H200 study, seeds 17, 41 and 73, with fifteen companions per target. The archived test replay contains 32,616 paired observations across three collections and twelve draws per target and fit. For each fit, the original one-time ID calibration draws determine three thresholds. The detector flags a score strictly above the order statistic at rank `min(n, ceil((n+1)*(1-alpha)))`. The lower 2.5% nominal alarm rate uses the maximum of 60 calibration scores on BZR. The nine thresholds at 5% exactly reproduced the archived cutoffs in this run.

| ID/OOD collection | 2.5% | 5% | 10% |
| --- | ---: | ---: | ---: |
| AIDS/DHFR | 46.08 | 35.18 | 21.88 |
| BZR/COX2 | 5.89 | 8.02 | 12.63 |
| ENZYMES/PROTEINS | 0.65 | 0.73 | 1.19 |

Entries are pooled differences in percentage points between the source-switch flip rate and the ID-redraw flip rate. Each comparison shares the same first ID-only draw. The [seed and pooled results](summary.csv) include each rate, its numerator and denominator, the paired excess and its 95% interval. Intervals use the original 5,000-replicate stratified target-cluster bootstrap, conditional on the observed fits, calibrations and draws.

The [calibration records](calibration.csv) identify each calibration target, its fifteen ID companions and the complete score. The [cutoff table](cutoffs.csv) records sample sizes, ranks and thresholds. The [input manifest](inputs.csv) identifies the exports, score archives, role manifest and original count table by SHA-256.

From this directory, run `OPENBLAS_NUM_THREADS=1 python3 sensitivity.py` with NumPy installed. The script checks the archived 5% cutoff, then verifies all original counts at that cutoff for each fit and collection before writing the result files.
