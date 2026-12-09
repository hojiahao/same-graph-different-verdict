# Complete HGOOD with an ID-calibrated cap

Each row below pools three fits at B=16. “Introduced” and “corrected” compare decisions on the same target after switching from ID peers to OOD peers. FPR and recall use fixed, method-specific thresholds. The two values in each rate column give ID-peer / OOD-peer performance. All rates are percentages.

| ID–OOD archives | Policy | Introduced | Corrected | Source flips | FPR | Recall | FPR at 80% recall |
|---|---|---:|---:|---:|---:|---:|---:|
| AIDS–DHFR | Live | 1,177 | 8,732 | 45.88 | 4.60 / 13.18 | 21.36 / 99.89 | 41.17 / 2.08 |
| | Clip | 850 | 5,964 | 31.55 | 4.98 / 10.35 | 21.83 / 74.56 | 37.19 / 9.31 |
| | Half blend | 735 | 7,849 | 39.74 | 3.97 / 8.72 | 17.98 / 88.60 | 33.12 / 5.54 |
| | Fixed | 0 | 0 | 0.00 | 3.44 / 3.44 | 17.44 / 17.44 | 42.11 / 42.11 |
| BZR–COX2 | Live | 273 | 663 | 20.63 | 10.71 / 11.68 | 22.57 / 40.74 | 56.53 / 55.82 |
| | Clip | 228 | 608 | 18.43 | 10.63 / 10.14 | 22.62 / 38.89 | 56.35 / 50.26 |
| | Half blend | 151 | 319 | 10.36 | 10.05 / 9.74 | 21.91 / 29.01 | 54.50 / 50.84 |
| | Fixed | 0 | 0 | 0.00 | 8.99 / 8.99 | 17.46 / 17.46 | 53.97 / 53.97 |

The AIDS–DHFR denominator is 21,600 paired target-draws across 1,369 original target graphs. Clipping reduced introduced-error frequency by 1.51 percentage points (target-cluster 95% interval −2.07 to −1.01 for clip minus live). Under OOD peers, recall fell by 25.33 points (−28.27 to −22.45). Clipping preserved 5,930 of 8,732 live corrections (67.91%) and 842 of 1,177 live introduced errors (71.54%). In the OOD-peer setting it worsened 2,745 paired predictions and improved 314 relative to live.

BZR–COX2 contributed 4,536 paired target-draws across 320 original graphs. Clipping reduced introduced-error frequency by 0.99 percentage points (−1.70 to −0.39), and preserved 608 of 663 live corrections (91.70%) and 228 of 273 live introduced errors (83.52%). ID-peer recall rose by 0.04 points (0.00 to 0.14) and OOD-peer recall fell by 1.85 points (−3.43 to −0.55). Under OOD peers clipping worsened 49 paired predictions and improved 42 relative to live.

The locked rule required fewer introduced errors and at most 2 points of recall loss in each environment. The point estimates pass for clipping on BZR–COX2 and fail on AIDS–DHFR. Among individual seeds, the rule passes for seed 73 on BZR–COX2 and seed 17 on AIDS–DHFR. The BZR–COX2 interval includes OOD-peer recall losses above 2 points. Fixed and half blend fail both pooled comparisons. All intervals condition on the existing checkpoints, banks, cutoffs, draws and peer pools. FPR at 80% recall uses test labels retrospectively to describe score rankings.

## Reproduce

From the project root, use Python with NumPy installed. The command regenerates tables and raw outputs.

```bash
OPENBLAS_NUM_THREADS=1 python results/followup/policy/policy.py
```

The driver and protocol use the archived full-HGOOD B=16 score replay, the frozen model exports and the score parity reports. Calibration reserves 100 pilot and 200 cutoff targets per AIDS fit and 20 pilot and 40 cutoff targets per BZR fit. All four policies therefore use smaller cutoff sets than the original full-HGOOD study. The earlier benchmark outcomes were already known when this follow-up design was fixed.

- [PROTOCOL.md](PROTOCOL.md) records the design frozen before generating these new results. [run.json](run.json) records versions and code, protocol and split hashes.
- [parameters.csv](parameters.csv) gives pilot sizes, cutoff ranks, cap, policy thresholds and input hashes. [calibration.csv](calibration.csv) gives the ID peer identities and four scores for every calibration graph.
- [scores](scores) contains a file per checkpoint with one row per target and repeat, including four policies under ID, ID redraw, mixed, OOD and OOD redraw conditions. A flag is a score strictly greater than the method cutoff in parameters.csv.
- [summary.csv](summary.csv) gives seed and pooled counts, rates, event overlaps, paired changes relative to live within a peer condition and the finite screen. [intervals.csv](intervals.csv) gives the paired, class-stratified target-cluster intervals. [matched-recall.csv](matched-recall.csv) gives per-condition FPR at interpolated 80% recall for each seed and repeat.
