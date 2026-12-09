# Exact peer node-count matching in frozen complete HGOOD

The original ID calibration cutoff is fixed separately for each batch size and checkpoint. Each of twelve repetitions compares four peer sets for the same target. All four have the same histogram of node counts, with distinct graphs within each set. The two ID sets and the two OOD sets are independently sampled conditional on the histogram in the primary analysis. An archive switch can replace every graph identity. A same-archive ID redraw can reuse graph identities, particularly at singleton sizes. [Protocol](PROTOCOL.md)

| Pair, B=8 | Trials | Source-switch flips | ID-redraw flips | Excess, pp (95% interval) |
|---|---:|---:|---:|---:|
| AIDS/DHFR, full pools | 21,600 | 10,100 (46.76%) | 3,762 (17.42%) | 29.34 (27.94 to 30.78) |
| AIDS/DHFR, shared histogram | 21,600 | 4,681 (21.67%) | 1,983 (9.18%) | 12.49 (11.13 to 13.88) |
| AIDS/DHFR, independent histograms on identical finite draws | 21,600 | 4,683 (21.68%) | 3,445 (15.95%) | 5.73 (4.32 to 7.14) |
| BZR/COX2, full pools | 4,536 | 676 (14.90%) | 392 (8.64%) | 6.26 (4.40 to 8.19) |
| BZR/COX2, shared histogram | 4,536 | 979 (21.58%) | 206 (4.54%) | 17.04 (14.15 to 20.04) |
| BZR/COX2, independent histograms on identical finite draws | 4,536 | 997 (21.98%) | 314 (6.92%) | 15.06 (12.10 to 18.16) |

Re-pairing across repetitions gives each arm the exact same empirical distribution of batches and scores as in the shared-histogram experiment. For AIDS/DHFR this change raises the ID-redraw count by 1,462 and the cross-source count by two. The six individual matched B=8 excesses were 8.93, 23.49 and 5.06 percentage points for AIDS/DHFR and 3.44, 7.21 and 40.48 for BZR/COX2, in seed order 17, 41 and 73. The B=16 matched excess was 11.51 pp (10.03 to 13.04) across all AIDS/DHFR seeds and 11.01 pp (7.55 to 14.62) across BZR seeds 17 and 41. Seed 73 had 13 slots for 15 requested peers. Intervals resample original target IDs within labels, retaining all repeats and seed appearances. Training, split, frozen threshold and realized peer draws are held fixed. [Seed and pooled results](summary.csv)

| Pair | Seed | Symmetric slots / original peers per source | Eligible ID / OOD graphs | Slots shared between ID redraws, % | Minimum forced overlap, % of drawn slots |
|---|---:|---:|---:|---:|---:|
| AIDS/DHFR | 17 | 24/200 | 31/78 | 82.3 | 72.0 |
| AIDS/DHFR | 41 | 22/200 | 23/68 | 71.6 | 49.8 |
| AIDS/DHFR | 73 | 28/200 | 33/71 | 63.8 | 34.6 |
| BZR/COX2 | 17 | 17/40 | 21/37 | 71.7 | 52.5 |
| BZR/COX2 | 41 | 15/40 | 16/30 | 85.4 | 74.2 |
| BZR/COX2 | 73 | 13/40 | 14/27 | 72.8 | 54.1 |

Every graph at an eligible size can be drawn. The symmetric slot budget for a size equals the smaller collection's count there. With two sets of k peers drawn from I ID graphs of that size, at least max(0,2k−I) identities must be shared. The last column averages that bound over exact target templates and includes singleton strata. Per-stratum counts and all B=16 and stricter-support diagnostics are available. [Support and observed overlap](support.csv) · [Archive counts by node count](size-strata.csv)

Seven size-matched peers and two completely disjoint ID draws were feasible only for AIDS/DHFR seeds 41 and 73. Across their 14,400 comparisons, 2,001 source switches and 1,828 disjoint ID redraws flipped the decision, giving 1.20 pp excess (−0.13 to 2.54). Fixing this same restricted support, every target template, and the first ID and OOD draws, an additional independent second ID draw reused approximately 45% of slots and flipped 1,386 decisions. Its source excess was 4.27 pp (2.95 to 5.64). Prohibiting reuse on the same inputs increased ID-redraw flips by 3.07 pp (2.47 to 3.70). This last comparison was specified after inspecting the strict results. The remaining variation includes other graph properties and the composition of the archived pools. [Additional design](REDRAW-NOTE.md) · [Paired change](additional-redraw-difference.csv) · [Rates](additional-redraw-summary.csv)

## Raw draws and verification

The matched and disjoint NPZs record each actual graph ID, its node count, target labels, target and peer indices, exact templates, graph-component scores, full scores, threshold and RNG entropy. Indices are zero-based into the file's graph_ids array. Score axes are arm, repeat and target. Peer tensors add the within-set index. Arm order is ID, second ID, OOD and second OOD. An additional ID2 file records just the replacement arm and references its parent disjoint NPZ. The archived B-specific score files supply the unrestricted baseline. [Input hashes and mapping](manifest.json)

CPU re-evaluation of all 260,640 matched and disjoint scores using explicit dot products of the exact saved peer embedding rows reproduced all decisions (largest complete-score residual 2.85 × 10⁻¹⁴). All scores had a margin larger than their checkpoint's largest previously observed direct-forward discrepancy. The direct-forward discrepancy comes from an earlier probe of different draws. [Verification results](verification.csv)

Run from the repository root with NumPy using the archived TU zips and exports.

```sh
OPENBLAS_NUM_THREADS=1 /root/.cache/ozaki-audit-venv/bin/python src/full_size_match.py
OPENBLAS_NUM_THREADS=1 /root/.cache/ozaki-audit-venv/bin/python src/full_size_audit.py
```
