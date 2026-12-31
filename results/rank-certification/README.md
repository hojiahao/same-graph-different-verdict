# AUROC and detector order under shared companion replacements

From the repository root, run the following with the CPU replay dependencies.

```sh
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 -B src/rank_certification.py --output rerun/rank-certification
```

The inputs are the ten matched A100 fits per TU pair, the common split and the saved per-draw rankings in `results/multiseed/`. Each target starts with its primary 15 ID companions. The two experiments admit up to k distinct replacements from either the unused ID pool or the OOD pool. A target has its own panel, as in the main audit. Both detectors always receive exactly the same panel. Choices can differ across targets and the 12 draws. This is the target-level audit protocol. It does not enforce a single global partition of a test set into batches.

## Outer bounds

A positive target beating a negative counts one, equality counts one half and a loss counts zero. The lowest possible credit from two score intervals uses the positive lower and negative upper endpoints. Exchanging endpoints gives the upper credit. Average over positive-negative pairs within each draw, then over draws for each fit. At k=1 the replay enumerates all outgoing and incoming companion pairs, including the option to retain the panel. For larger k it uses the finite-pool bounds in `swap_fallback.bounds`, which can combine incompatible extrema of the two kernel directions. Endpoints are widened by the replay's numerical guard of 1e-10.

The signed gap is HGOOD AUROC minus GOOD-D AUROC. Subtracting the two individual AUROC intervals gives the outer box. At k=1 we also bound the score contrast HGOOD minus GOOD-D for every target on shared panels. If the positive's maximum contrast is no greater than the negative's minimum, its HGOOD score margin cannot exceed its GOOD-D margin. Monotonicity of the tie-aware credit caps that pair's gap at zero. The reverse inequality gives a floor of zero. The resulting bounds apply to the finite intervention set conditional on the trained fits and targets. They are deterministic sensitivity bounds, distinct from the bootstrap sampling intervals.

## Perturbation budget

For one swap per affected target, limit changes to at most b targets in each draw. For each positive-negative pair, subtract its lower gap bound from its original gap credit. Sum these nonnegative possible losses over the pairs incident to each target. A change to b targets can affect only pairs incident to those targets. The sum of the b largest incident losses bounds the total loss even if both endpoints change. Cap it by the sum of all pair losses, then divide by the number of pairs. Apply the same calculation to gains for the upper limit. At each b, certify the sign only if the fit's interval averaged across draws strictly excludes zero. The perturbation budget limits the number of edited panels, distinct from any budget for reviewing decisions.

For comparison, in this balanced design a target touches n/2 of the n²/4 pairs and a pair's gap can move by at most two. Thus a count-only guarantee certifies order when the absolute original AUROC gap exceeds 4b/n. Among 30 paired fits each evaluated with two replacement pools, the count-only and score-based bounds certify the following numbers of strict orders. Both pool conditions share each fit.

| Allowed target panels per draw | Count only | Score bounds |
|---|---:|---:|
| One | 44 | 58 |
| floor(0.01 n) | 38 | 54 |
| floor(0.05 n) | 2 | 20 |
| All | 0 | 0 |

Recompute from this folder with Python 3.

```python
import csv

with open("per_fit.csv") as source:
    baseline = {(r["pair"], r["seed"], r["arm"]): abs(float(r["start_gap"]))
                for r in csv.DictReader(source) if r["k"] == "1"}
with open("target_budget.csv") as source:
    rows = list(csv.DictReader(source))
for name in ("one", "pct1", "pct5", "all"):
    simple = 0
    for r in rows:
        n = int(r["targets"])
        b = dict(one=1, pct1=n//100, pct5=n//20, all=n)[name]
        simple += baseline[r["pair"], r["seed"], r["arm"]] > 4*b/n
    print(name, simple, sum(int(r[name + "_certified"]) for r in rows))
```

## Feasible interventions

* The fixed path replaces the first k companion slots in stored order with the first k entries of the corresponding primary disjoint ID redraw or OOD switch. It does not use target labels to select companions. The full switch and original ID areas are checked against both detectors' archived per-draw AUROCs.
* The stress test additionally constructs six panels per target by optimizing either detector's score or their score difference, in both directions, over all legal single replacements and the original panel. To favor one direction, positives receive that direction's choices and negatives receive the opposite choices. Each selected panel is rescored from scratch on both detectors. The best and worst realized gaps over these six assignments and fixed paths from zero through k can be selected separately per draw. These witnesses use labels and both fitted models. They establish existence only. They give neither a probability of reversal under sampling nor a deployment policy. For k above one the stress search keeps the single-swap assignments and extends the fixed path. It does not optimize all k swaps.

## Output

* `per_draw.csv` and `per_fit.csv` give marginal AUROC ranges, box and coupled gap bounds, feasible gap endpoints, and original and fixed-path results. The endpoints in `witness_lower` and `witness_upper` are attained by potentially different assignments.
* `summary.csv` averages the endpoints with equal fit weights. The last three columns count fits with a certified strict order, feasible witnesses of both strict orders, and an actual sign reversal along the fixed path at exactly k. Overlapping bounds alone leave order undecided.
* `target_budget.csv` gives signs and bounds for one edited target, floor(1% of targets), floor(5% of targets) and all targets per draw. A maximum certified budget of -1 denotes a tie at baseline.
* `checks.csv` tabulates target draws, unique candidate moves shared by the two methods (excluding no change) and fixed-path score checks over all 15 replacement counts. ID and OOD arms reuse the same baseline fits and draws.
