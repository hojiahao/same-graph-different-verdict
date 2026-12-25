# Batch effects with a structural local outlier factor

Each target was scored jointly with its 15 companions using five-neighbor transductive local outlier factor (LOF) on 11 graph-size and degree descriptors. Changing companions can affect both the target's neighborhood and its neighbors' densities. A separate control scores the target jointly with a fixed bank of 15 ID training graphs. The follow-up protocol was set after examining the primary manuscript and before calculating these LOF scores. [Protocol and original LOF reference](PROTOCOL.md)

| TU pair | Unique targets across splits | Target–repeat records | Switch flips | ID-redraw flips | Difference, pp (95% interval) | ID-target false alarms, ID → OOD companions | OOD-target recall, ID → OOD companions |
|---|---:|---:|---:|---:|---:|---:|---:|
| AIDS/DHFR | 1,369 | 21,600 | 52.87% | 16.88% | +35.98 (34.45, 37.51) | 8.09% → 95.66% | 13.93% → 5.24% |
| BZR/COX2 | 320 | 4,536 | 13.05% | 1.41% | +11.64 (8.82, 14.61) | 1.41% → 25.57% | 0.49% → 1.46% |
| ENZYMES/PROTEINS | 491 | 6,480 | 4.95% | 4.06% | +0.90 (−0.09, 1.96) | 4.32% → 1.51% | 9.35% → 3.12% |

Differences use unrounded counts. A switch replaces a target's original ID companions with OOD companions. The redraw replaces the same original companions with a second ID draw. Each row pools three predefined splits with twelve repeats per target. Intervals resample target identities, retaining all their split appearances and repetitions, stratified by target source. Reference-fixed verdicts have no incoming-companion exposure. Reversing companion order changed zero live verdicts. Cross-checking the same reconstructed memberships against the archived HGOOD component for all five environments reproduced all 163,080 values exactly in the recorded environment.

This is a check on re-estimating local density in the arriving batch. It jointly changes representation and score relative to HGOOD. Comparisons cannot attribute differences in effect size to either change individually. The three original source pairs were reused, and two switch contrasts had positive target-conditional intervals. Clinical or biochemical abnormality was not measured: the benchmark uses held-out collection membership as the OOD label. The weak or reversed recall in parts of this table also matters when interpreting flip rates.

## Reproduce

From the graph-batch-effects project, run the command below with NumPy and SciPy. The original split manifest, TU archives, frozen HGOOD exports, and HGOOD replay scores appear at their original project paths. The versioned inputs and library versions appear in the run manifest.

```sh
OPENBLAS_NUM_THREADS=1 python experiments/structural-lof/replay.py --output replayed-lof
diff -u experiments/structural-lof/results/decision-summary.csv replayed-lof/decision-summary.csv
OPENBLAS_NUM_THREADS=1 python experiments/structural-lof/qa/verify.py --full
```

The raw score files contain graph identity, repeat, cutoffs, fixed-bank score and five live scores. Each memberships NPZ stores the graph-name lookup, actual peer indices in each condition, training and calibration records, training scale estimates, held-out calibration scores and the fixed bank. Read condition axis order from the stored string array. [Paired flip counts and intervals](results/decision-summary.csv) · [Per-split operating rates, AUROCs and parity checks](results/diagnostics.csv) · [Run manifest and hashes](results/manifest.json)

The [independent verification](qa/verify.py) reconstructs sampled raw scores with a scalar LOF implementation, checks all companion memberships and thresholds, and tallies the paper’s pooled counts directly from the score files. The original [verification log](qa/verification.log) records the nine splits.
