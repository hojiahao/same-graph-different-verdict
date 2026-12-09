# H200 HGOOD follow-ups

Nine independent H200 fits cover AIDS–DHFR, BZR–COX2 and ENZYMES–PROTEINS at seeds 17, 41 and 73. Each target has twelve draws. Intervals resample original graph IDs separately within ID and OOD and retain all appearances across seeds. They condition on these fits, cutoffs, peer pools and observed draws. [Frozen protocol](PROTOCOL.md) · [SHA-256 inventory](results/SHA256SUMS).

## Graph-only ablation at batch size 16

Each detector uses its own ID calibration cutoff. Excess is the cross-source flip rate minus the ID-redraw flip rate in percentage points. The ROC supplement records the false-positive rate at 80% recall for each model, draw and peer source. [Matched recall](results/ablation/matched-recall-both-models.csv) · [Per-target data](results/ablation/by-target.csv).

| Pair | Model | Cross / trials | ID redraw / trials | Excess pp [95% interval] |
| --- | --- | --- | --- | --- |
| AIDS-DHFR | graph_only | 11776/21600 | 1635/21600 | 46.95 [45.21, 48.66] |
| AIDS-DHFR | complete | 10129/21600 | 2530/21600 | 35.18 [33.44, 37.00] |
| BZR-COX2 | graph_only | 679/4536 | 117/4536 | 12.39 [9.65, 15.20] |
| BZR-COX2 | complete | 645/4536 | 281/4536 | 8.02 [5.54, 10.59] |
| ENZYMES-PROTEINS | graph_only | 272/6480 | 249/6480 | 0.35 [-0.29, 1.03] |
| ENZYMES-PROTEINS | complete | 233/6480 | 186/6480 | 0.73 [0.14, 1.34] |

## Calibration-split policies at batch size 16

Each row uses a cutoff from the held-out two-thirds of the calibration sample. The finite screen requires fewer source-induced new errors than live and recall within 2 percentage points of live for each peer source. The signed changes use that method’s live baseline for the same pair and draws. [Policy outcomes](results/policy/summary.csv) · [Target-bootstrap intervals](results/policy/intervals.csv) · [Calibration rows](results/policy/calibration.csv).

| Pair | Policy | New errors / trials | Corrections | Δ ID-peer recall, pp | Δ OOD-peer recall, pp | Screen |
| --- | --- | --- | --- | --- | --- | --- |
| AIDS-DHFR | live | 1271/21600 | 8979 | 0.00 | 0.00 | baseline |
| AIDS-DHFR | fixed | 0/21600 | 0 | -5.22 | -86.56 | fail |
| AIDS-DHFR | clip | 898/21600 | 6291 | -0.46 | -25.22 | fail |
| AIDS-DHFR | blend | 605/21600 | 8001 | -3.44 | -12.14 | fail |
| BZR-COX2 | live | 154/4536 | 500 | 0.00 | 0.00 | baseline |
| BZR-COX2 | fixed | 0/4536 | 0 | -2.69 | -19.97 | fail |
| BZR-COX2 | clip | 128/4536 | 448 | -0.09 | -1.68 | pass |
| BZR-COX2 | blend | 68/4536 | 243 | -0.04 | -9.04 | fail |
| ENZYMES-PROTEINS | live | 98/6480 | 150 | 0.00 | 0.00 | baseline |
| ENZYMES-PROTEINS | fixed | 0/6480 | 0 | 0.09 | -0.46 | pass |
| ENZYMES-PROTEINS | clip | 71/6480 | 129 | -0.83 | -0.62 | pass |
| ENZYMES-PROTEINS | blend | 58/6480 | 101 | -0.31 | -0.34 | pass |

## Exact node-count matching

The same peer-size histogram is used in all four arms. The strict design additionally requires disjoint ID graph identities between its first and second arms. Infeasible settings have fewer available peer slots than the batch requires. The ranges below are percentile intervals for cross-source minus ID-redraw flips. [Every seed and its capacity](results/size-match/availability.csv) · [Full-pool and permuted-template controls](results/size-match/summary.csv) · [Independent redraw on strict support](results/size-match/additional-redraw-difference.csv).

| Pair | B | Design | Eligible seeds | Trials | Excess pp [95% interval] |
| --- | --- | --- | --- | --- | --- |
| AIDS-DHFR | 8 | matched | 17,41,73 | 21600 | 12.09 [10.85, 13.34] |
| AIDS-DHFR | 8 | disjoint_id | 41,73 | 14400 | 0.06 [-1.05, 1.24] |
| AIDS-DHFR | 16 | matched | 17,41,73 | 21600 | 10.00 [8.66, 11.30] |
| AIDS-DHFR | 16 | disjoint_id | none | 0 eligible | unavailable |
| BZR-COX2 | 8 | matched | 17,41,73 | 4536 | 12.48 [9.77, 15.18] |
| BZR-COX2 | 8 | disjoint_id | none | 0 eligible | unavailable |
| BZR-COX2 | 16 | matched | 17,41 | 3024 | 5.82 [3.24, 8.73] |
| BZR-COX2 | 16 | disjoint_id | none | 0 eligible | unavailable |
| ENZYMES-PROTEINS | 8 | matched | 17,41,73 | 6480 | 2.31 [1.49, 3.24] |
| ENZYMES-PROTEINS | 8 | disjoint_id | 17,41,73 | 6480 | 0.08 [-0.61, 0.79] |
| ENZYMES-PROTEINS | 16 | matched | 17,41,73 | 6480 | 2.62 [1.70, 3.63] |
| ENZYMES-PROTEINS | 16 | disjoint_id | 73 | 2160 | 1.99 [-0.42, 4.63] |

## Partial and exhaustive replacements at batch size 16

The sampled comparison removes the first graph in each 15-ID base panel and admits either a fresh ID or OOD peer. Exhaustive susceptibility counts panels with at least one crossing among all legal swaps. Finite certificates use separate directional kernel bounds. Coverage is the fraction of all base panels certified stable. [Counts at k = 0, 1, 3, 7 and 15](results/replacements/summary.csv) · [One-swap target-bootstrap intervals](results/one-swap/intervals.csv) · [Actual witnesses](results/one-swap/witnesses.json).

| Pair | Panels | Sampled OOD / ID flips | Excess pp [95% interval] | ID / OOD susceptible, % | ID / OOD certified, % |
| --- | --- | --- | --- | --- | --- |
| AIDS-DHFR | 21600 | 2539 / 407 | 9.87 [9.25, 10.49] | 26.06 / 25.71 | 72.34 / 72.05 |
| BZR-COX2 | 4536 | 99 / 80 | 0.42 [0.02, 0.82] | 8.93 / 9.06 | 90.19 / 89.81 |
| ENZYMES-PROTEINS | 6480 | 53 / 48 | 0.08 [-0.17, 0.34] | 5.51 / 5.73 | 93.86 / 93.67 |

The size audit reconstructed 347,040 decisions with zero mismatches across 23 feasible designs. The exhaustive audit evaluated 139,368,600 legal single swaps. Both certificate rules produced zero false certificates. An independent direct summation checked 99,900 swaps on prespecified panels. [Size verification](results/size-match/verification.csv) · [Exact verification](results/one-swap/verification.csv).

## Reproduction

From the project root run the following with Python, NumPy and GNU patch available. The runner reads the nine H200 exports under hgood/full and uses a private staging directory. Existing archived source files are read throughout. The input hash manifest tracks score replays, fit exports and original analysis code. [Input provenance](results/run.json) · [A100 regression comparison](archive-regression.json).

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python experiments/h200-nvl/hgood/followup/run_followups.py
cd experiments/h200-nvl/hgood/followup/results
sha256sum -c SHA256SUMS
```
