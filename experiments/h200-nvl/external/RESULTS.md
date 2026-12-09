# H200 GOOD-D experiment

Each row pools three independently fitted GOOD-D models on fixed archived splits. The denominators count target-repeat comparisons. The intervals resample unique target IDs within class and retain every repeat and seed appearance together.

| ID/OOD pair | Comparisons | Source-switch flips | ID-redraw flips | Excess, pp (95% CI) |
|---|---:|---:|---:|---:|
| BZR/COX2 | 4,536 | 537 (11.84%) | 199 (4.39%) | 7.45 (5.36–9.63) |
| AIDS/DHFR | 21,600 | 10,742 (49.73%) | 3,108 (14.39%) | 35.34 (33.86–36.83) |
| ENZYMES/PROTEINS | 6,480 | 256 (3.95%) | 174 (2.69%) | 1.27 (0.53–2.08) |

The independent four-descriptor distance produced identical scores on every arm over 97,848 direct target forwards. For GOOD-D, all 216 prespecified direct network checks reproduced the replay classifications. The maximum absolute discrepancy was 0.0001103. Post hoc literal scoring of all 1,350 calibration batches gave cutoff changes below 0.0000151. All 12 test scores within 0.001 of a replay threshold retained their classifications under literal scoring and the literal cutoff.

GOOD-D at ENZYMES seed 73 had no decision flips. Changing peer sources moved the scores by a median absolute 0.577 and a maximum 5.520, while the closest of the 6,480 arm-specific scores remained 0.362 from the 0.480 cutoff. Exactly three ID targets crossed the cutoff in each arm and repetition. All 90 OOD targets stayed below it throughout. Mean AUROC was 0.528 with ID peers and 0.524 with OOD peers.

Training nine models took 543.64 seconds summed across concurrent runs, and the primary audits took 59.28 seconds summed across runs. These timings exclude dataset preprocessing before the training loop and the separate post hoc cutoff reruns. Checkpoints identify the NVIDIA H200 NVL, Torch 2.8.0+cu129 and PyG 2.8.1. GPU-output hashes matched the retrieved artifacts byte for byte.
