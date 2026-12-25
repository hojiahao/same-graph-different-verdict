# Which graph alerts receive a second score?

This is an exploratory follow-up on existing H200 HGOOD fits whose aggregate results were public before this analysis. Use every existing pair and seed (3 × 3), every held-out target and all 12 redraws with either all-ID or all-OOD companions. Do not fit a router on these targets. Detector and cutoff fitting use the prior ID-only protocol. The target source and second score never enter selection.

A review queue holds the initial positive calls for one fit, repeat and peer condition. The review budget is at most 5% of initial alerts, rounded down to k. The second score reuses a frozen bank of 15 training graphs and its own previously calibrated cutoff; it can confirm or withdraw the alert. A queue in this replay is an analytical unit, not a production arrival window. Count a review as one extra score. Latency from waiting for the queue to close is unmeasured.

Four policies share the primary first pass.

- Keep all initial calls with no review.
- Uniformly sample k alerts for rescoring.
- Review the k smallest positive margins from the live cutoff.
- To cap each alert's chance of review at 10%, select k uniformly without replacement among the 10k smallest positive margins. At any seen or unseen prevalence the expected recall is at least 90% of the initial detector's recall, conditional on the queue and frozen scores. An absolute recall floor requires an externally justified lower bound on the initial recall. The 10% cap is on individual inclusion probability; it does not imply a 90% absolute recall or a realized-queue guarantee.

Also replay a stricter regime of at most 1% reviews and at most 2% individual chance, using the 50k smallest margins. Use a label-independent seeded shuffle to break equal live scores. Give each queue its own reproducible draw. Include both exact expectations over the routing lottery and a realized deployment-like draw. Use micro-pooled target decisions within each pair and peer condition, disclose every seed, and do not treat redraws of a graph as independent samples. Report baseline recall as well as false alerts cleared and true alerts lost, each with its own denominator. No trained controller, independent prospective deployment or wall-clock benefit is claimed.
