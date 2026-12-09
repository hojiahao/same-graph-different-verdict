# One-peer replacements in complete HGOOD

The audit enumerated all 129,162,600 legal single substitutions across 26,136 target–panel observations. Each frozen model used its original live threshold. A panel is susceptible if at least one legal substitution flips the decision. The uniform flip rate weights all 15 removable positions and all eligible replacements equally within an arm.

| Archives | Added peer | Sampled flip (%) | Exact uniform flip (%) | Susceptible panels (%) | Certified stable panels (%) | Stable panels certified (%) |
|---|---|---:|---:|---:|---:|---:|
| AIDS–DHFR | ID | 2.68 | 2.51 | 33.49 | 64.31 | 96.70 |
| AIDS–DHFR | OOD | 17.09 | 17.03 | 34.53 | 63.59 | 97.14 |
| BZR–COX2 | ID | 2.91 | 2.96 | 14.35 | 83.99 | 98.07 |
| BZR–COX2 | OOD | 2.73 | 2.93 | 14.31 | 83.60 | 97.56 |

On AIDS–DHFR, 6,258/21,600 base panels were susceptible under both arms, 976 only with an ID replacement and 1,201 only with an OOD replacement. Conditional on arm-specific susceptibility, 7.51% of the legal ID swaps and 49.32% of OOD swaps flipped the base decision. On BZR–COX2, the corresponding counts were 626/4,536, 25 and 23, and the conditional fractions were 20.61% and 20.45%.

## Certificate and scope

For each of the two directional kernels, let R be the sum over the existing 15 peers. Removing peer i and adding peer j changes this sum to R−rᵢ+rⱼ. Evaluating both new sums for the same i,j gives the exact substitution score. The lower bound for each direction subtracts the largest base contribution and adds the smallest eligible contribution. The upper bound subtracts the smallest base contribution and adds the largest eligible contribution. Both log-sums enter the score monotonically because the stored training standard deviation is positive. Combining the two lower endpoints or two upper endpoints therefore bounds the exact complete score. Classify a panel as certified when the interval, widened by 10⁻¹⁰ score units for rounding, is on the original decision side of the threshold.

Given cached kernel values, the certificate scans the 15 current peers and eligible candidates once per direction. Enumeration evaluates 15 times the number of candidates. The certificate proved stability under both arms simultaneously for 12,753/21,600 AIDS–DHFR and 3,768/4,536 BZR–COX2 base panels. The comparison using only the observed base contributions and the unconditional unit-vector kernel range for added peers certified 47.22% and 74.80% of panels, respectively. The exhaustive check found zero false certifications in either method. Finite-pool claims apply to these recorded panels, exclusions, frozen scores and single substitutions. The observed coverage for broader traffic requires separate measurement.

## Files and checks

Use `OPENBLAS_NUM_THREADS=1 python results/followup/one-swap/one_swap.py` from the study root. Python and NumPy versions, frozen protocol hash and source hashes are in [run.json](run.json).

- The [protocol](PROTOCOL.md) fixes arms and checks. The [summary](summary.csv) gives seed and pooled results, crossing swap counts and joint susceptibility.
- The [compressed panel outcomes](panels) contain exact score extrema, bounds and observed flags for each target and repetition. The finite lower and upper endpoints include the numerical guard.
- The [witnesses](witnesses.json) give one crossing per model/arm with all 15 base peer IDs, the removed and admitted IDs, the complete scores and the cutoff.
- All 52,272 archived sampled substitution scores and decisions matched. A separate implementation reconstructed full 15-element lists and re-summed 81,000 swaps on 24 prespecified panels. The largest score difference was 2.85×10⁻¹⁴ and all their decisions agreed. The per-model counts, residuals and input hashes are in [verification.csv](verification.csv).
