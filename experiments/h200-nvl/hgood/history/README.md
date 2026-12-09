# Constructed OOD-burst history experiment

With the target and current ID batch held fixed, substituting 15 OOD arrivals for the preceding 15 ID arrivals changed the sliding-memory decision on 47.27% of AIDS–DHFR panels, 14.62% of BZR–COX2 panels, and 4.10% of ENZYMES–PROTEINS panels. The fixed training bank and current-batch rules returned identical scores under the two histories at every step. The FIFO policy is an experimental extension to the complete HGOOD scorer. The sequences were built from TU archives and the time unit is one graph arrival. [Frozen protocol](PROTOCOL.md) · [Control rates and counts](controls.csv).

| Held-out pair | Paired changes / panels at end of burst | 95% target-bootstrap interval | Median common ID arrivals until sustained agreement among changed panels |
| --- | --- | --- | --- |
| AIDS–DHFR | 10,211 / 21,600 | 45.71–48.86% | 13 |
| BZR–COX2 | 663 / 4,536 | 12.04–17.35% | 8 |
| ENZYMES–PROTEINS | 266 / 6,480 | 2.97–5.35% | 7 |

Five common ID arrivals into recovery, the histories still produced different decisions on 45.66%, 10.32%, and 3.21% of all panels respectively. After 15 recovery arrivals the two memories contained the same ordered graphs and all scores agreed. The pure-source endpoint reuses the archived replacement panels. It carries the same information as the corresponding full source swap. The intermediate scores measure how long that difference persisted. Intervals condition on the three fitted models and their archived draws, and cluster on targets across seeds and repeats. [Every step and model](trajectory.csv) · [Primary estimates](primary.csv).

An OOD target qualified for the alarm-delay analysis when the clean history flagged it at the end of the burst and the stress history missed it. BZR–COX2 had 40 qualifying panels. Thirteen produced a stress-branch alarm within the next 15 ID arrivals, with median delay 11 among those 13. For ENZYMES–PROTEINS the corresponding count was 43 of 76, with median delay 6. The other 27 and 33 panels were censored. AIDS–DHFR had no qualifying missed alarms. During recovery the clean-branch alarm itself disappeared at least once for 35 of 40 BZR–COX2 and 50 of 76 ENZYMES–PROTEINS panels. This tracks alarm timing on a repeatedly probed target in two evolving histories. [Delays and denominators](delays.csv).

Each raw NPZ contains the original target IDs, labels, the reference and incoming peer identities, complete memory scores for both histories at all 31 pre-update steps, control scores, cutoffs and panel-level delays. A separate deque implementation recomputed 2,232 prespecified scores, with a maximum discrepancy of 2.85 × 10⁻¹⁴ and identical decisions. The initial bank, end-of-burst scores and fully recovered scores were checked against the archived fixed or replacement scores. [Raw files](raw/) · [Per-target counts](by-target.csv) · [Input hashes and checks](verification.json).

Run from the project root with Python and NumPy.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python experiments/h200-nvl/hgood/history/history.py
```
