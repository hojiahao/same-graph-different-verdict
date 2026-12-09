# GOOD-D and a graph-wise detector control

The upstream directory contains the authors’ original model, driver, TU graph loader, three dataset scripts, README and license. The source is Yixin Liu et al., *GOOD-D: On Unsupervised Graph Out-of-Distribution Detection*, WSDM 2023. The signed upstream Git commit is preserved in `UPSTREAM-COMMIT.txt`. Each vendored file's SHA-256 digest and original Git blob ID appear in `UPSTREAM.json`. [Paper](https://doi.org/10.1145/3539597.3570446) · [Pinned code](https://github.com/yixinliu233/G-OOD-D/tree/89d00d0784014571ec8ef40e2e5ae64293037984)

## Adaptations

The audit imports the original `HCL` model. It supplies the study's archived train/calibration/test roles and graph IDs. The released TU feature transform and structural encoding match the common project loader. Each fit starts from fresh initialized weights. We preserve both GIN branches, prototype contrast, node contrast, graph contrast and the original unmodified scoring function `scoring_b`, which returns the minimum exponential cosine over fixed prototype columns. The combined score standardizes each of these three terms with its final-epoch training-loss population mean and standard deviation, including the original distinction between the prototype training loss and inference score.

We use the release pair-specific epochs, number of prototypes and adaptive weight exponent, with five 16-unit layers, Adam at 0.0001, 128 training graphs per batch, 16 random-walk and 16 degree features, and contrast temperature 0.2. Training IDs and seeds come from the study. The driver builds GPU minibatches from the original edge and node arrays and uses a seeded Torch permutation each training epoch. It computes the node loss only within each graph's block and computes prototypes in fixed ID order with CPU FAISS using the release's clustering settings. We omit intermediate test evaluations, recompute final ID prototypes at the frozen final epoch, and disable TF32. These choices preserve the target objective across the archived splits while allowing different optimizer trajectories from the authors’ benchmark.

The GOOD-D graph-level score changes with the other graphs in a minibatch. Its `calc_loss_g` is identical to HGOOD's implementation after Python syntax-tree normalization. For all paired trials we evaluate the two directional kernel sums in float64 from exported unit graph vectors, combining these with the fixed per-graph node and prototype scores. For the prespecified first and last ID/OOD targets on repeats 0 and 11, three fresh B=16 forwards per target evaluate the model and literal upstream losses on actual graphs. These comparisons quantify errors from FP32 graph encoding, the block node loss, and the FP64 kernel calculation.

The separate control is a descriptive graph-wise baseline fitted to the same ID training graphs. Its score sums four squared standardized distances from the ID mean using log node count, mean degree, mean squared degree and fraction of degree-one nodes. Each evaluation constructs a new disjoint graph batch, counts vertex degrees from its actual edge index and pools the features by individual graph. Counts and sums use int64 and score arithmetic uses float64. The ID, ID-redraw and OOD-peer evaluations each run this calculation. The control's neural-network-independent preprocessing shares only raw graphs, splits and batch draws with GOOD-D.

## Reproduction and records

From the project root, with the recorded dependencies available in `.venv`, run the following. Logs, checkpoints and audits are stored next to the scripts. Each lane resumes from a completed checkpoint or audit summary.

```bash
bash experiments/h200-nvl/external/run_lane.sh 17
bash experiments/h200-nvl/external/run_lane.sh 41
bash experiments/h200-nvl/external/run_lane.sh 73
.venv/bin/python experiments/h200-nvl/external/aggregate.py
```

Each `runs/*.pt` file contains weights, final ID prototypes, training IDs, moments, settings, hardware and timing. Each `audit/*.raw.npz` contains every arm's actual companion graph indices, target indices and labels, graph IDs, scores, component values, training moments, fitted control parameters, calibration inputs and both thresholds. Test arrays have axes repeat, arm, target. The companion array adds a fourth axis of fifteen graph IDs. Arms are ordered ID, fresh ID and OOD. `*.literal.csv` records the direct network checks. `decision-summary.csv` reports every fit and pooled estimates from 5,000 target-ID cluster bootstraps stratified by class. Intervals are conditional on these fitted models, thresholds and peer pools. `validation.json` counts comparisons and reports direct-forward residuals. `SHA256SUMS` covers the release snapshot, drivers and retrieved outputs. `GPU-SHA256SUMS` was computed on the H200 for the original run artifacts and can be checked locally from this directory.

The post hoc numerical diagnostic in `check_cutoff.py` recomputes all calibration scores with literal B=16 upstream forwards. It uses the resulting literal order-statistic cutoff to recheck every test score within 0.001 of the replay cutoff. Reproduce with `.venv/bin/python experiments/h200-nvl/external/check_cutoff.py SEED` for each seed. The corresponding files are `audit/*.cutoff.csv`.

`source.bundle` contains two local Git commits. The first records the verified source subset and its upstream Git identifiers. The second adds the replication protocol, drivers and analysis. To inspect the commits, clone the bundle with `git clone source.bundle goodd-audit-source`.
