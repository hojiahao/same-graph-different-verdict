# Conditional forecasts on new molecular sources

The [protocol](PROTOCOL.md) was fixed in b0eb655. The numerical forecasts
for all three models were recorded in f0cbc1b before evaluation. We knew the
initial decisions and both candidate pools. The held-out quantities were the
decisions after the switch and disjoint redraw.

## Replay with frozen exports

Run from the repository root in the CPU environment in the main README.
Use a fresh output directory. Each evaluation checks the saved predictions
against the inputs before computing any changed-panel decisions.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for model in cca hgood goodd
do
  python3 -B src/molecular_forecast.py forecast --model "$model" || exit 1
done
for model in cca hgood goodd
do
  python3 -B src/molecular_forecast.py evaluate --model "$model" || exit 1
done
~~~

Compare the six CSV files under `rerun/molecular-forecast/` to the
corresponding predicted and observed files here. Predictions have one row
per fit and direction. The observed files average the fits within each
direction, then take the absolute error. Columns ending in `_pp` are in
percentage points. Recall, false-positive rates and flip rates are fractions.
Intervals resample targets within class, keeping their draws and fits together.

## Rebuild the exports

Put the original AIDS, NCI1, Mutagenicity and FRANKENSTEIN ZIP files from
[TUDataset](https://chrsmrrs.github.io/datasets/docs/datasets/) in `data/`.
The preparation script checks their digests. With PyTorch 2.10.0 CPU and the
six original AIDS/DHFR checkpoints and validation exports in
`results/multiseed/`, run the following in a fresh workspace.

~~~sh
python3 -B src/molecular_holdout.py --data data
python3 -B src/frozen_neural.py --data data
~~~

Repeat the two replay loops with
`--inputs rerun/molecular-forecast --output rerun/transfer-recomputed` on
both commands. Floating-point differences can arise across CPU builds.
[Parity](parity.csv) compares reconstructed and archived decisions on the
original source. The new molecular graphs occupy 10,240 role slots across
five contrasts and 6,608 distinct graph IDs. Roles are disjoint within
each contrast.

## Interpretation

For indices 21–24, the mean absolute errors over the twelve equally weighted
detector–direction comparisons are 0.154 points for the probability forecast,
0.789 for thresholding the mean sums and 7.116 for predicting zero. Both
nonzero rules classify the same three effects as at least five points, all
involving NCI1 and Mutagenicity. The directions reuse sources, graphs and
trained models. Index 25 is a separate constructed size contrast.
