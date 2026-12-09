# Same Graph, Different Verdict?

Upload this directory to Overleaf and select **ICML2027-Graph-Batch-Effects.tex** as the main document. Compile with pdfLaTeX. The default ICML review format hides the author block. Its first-page code link opens the supplement instructions at the end of Appendix B. Upload the review PDF and the separate `Same-Graph-Review-Code.zip` as manuscript and supplementary material, respectively. The editable source contains the author details.

For a signed preprint, replace `\usepackage{icml2027}` with `\usepackage[preprint]{icml2027}`. The conference `accepted` option also displays the author details. Both signed modes link the first-page code text to the public study repository.

```sh
pdflatex ICML2027-Graph-Batch-Effects
bibtex ICML2027-Graph-Batch-Effects
pdflatex ICML2027-Graph-Batch-Effects
pdflatex ICML2027-Graph-Batch-Effects
```

Figure 1 combines a direct-score example from `results/full/paired-example.json` (BZR graph 99, seed 41, draw one) with the paired rates for all three A100 seeds in each of the two original dataset pairs. Its editable coordinates and TikZ/PGFPlots source are in `figures/source/`. From that directory, compile `graph-peer-flips-by-seed.tex` with pdfLaTeX, then copy the resulting PDF into `figures/`. To refresh the included coordinates from the experiment files, run `python3 figures/source/plot-input.py /path/to/results/full/decision-summary.csv` from the root of this source package with `paired-example.json` next to the summary CSV. This recreates `paired-case-values.tex` and `batch-flips.csv`. The source table in `sections/full-table.tex` uses the pooled rows from the same CSV. The original matched-recall and graph-term comparisons use `results/full/ablation/summary.csv`.

The training-reference and size-matching tables use the pooled rows of `results/followup/policy/summary.csv` and `results/followup/size-match/summary.csv`. Run `python3 tables/followup_rows.py /path/to/results/followup` to regenerate their editable TeX rows. The policy intervals are in `policy/intervals.csv`. The disjoint-redraw comparison uses `size-match/additional-redraw-difference.csv`. The partial-replacement experiment uses `replacements/summary.csv`. The exhaustive single-replacement results and numerical re-sums are in `one-swap/summary.csv` and `one-swap/verification.csv`.

[ICML 2027 author instructions](https://icml.cc/Conferences/2027/AuthorInstructions) · [Official style files](https://media.icml.cc/Conferences/ICML2027/styles/icml2027.zip)

The H200 replication is reported in sections/external.tex and sections/h200-risk.tex. Regenerate the paired-excess coordinates and risk table with `python3 figures/source/h200-figure-data.py /path/to/experiments/h200-nvl`. Compile `h200-paired-excess.tex` within figures/source/ using pdfLaTeX and copy the output PDF one directory up. The history experiment appears in sections/history.tex. The vector figure, source, coordinates and data reader are included in figures/ and figures/source/. The experiment bundle contains the row-level inputs for all plots.

Appendix A, Table 5, uses the seed-pooled rows in `experiments/h200-nvl/hgood/threshold-sensitivity/summary.csv` from the experiment bundle. Its README gives the calibration and replay command.

The HDFS event-time replay appears in `sections/hdfs.tex` and `sections/hdfs-details.tex`. In the experiment bundle, `experiments/hdfs-event-time/scores/*/summary.csv` provides the per-fit error rates and paired intervals. The cohort audit and source checks are under `experiments/hdfs-event-time/audit/`.
