# Timed graph dispatch and HDFS mixtures

The archived HDFS test log supplies 288,992 blocks after the original tail removal. All three HGOOD fits use their archived cutoffs. The original ordering and all archived calls are checked before each experiment. This follow-up reuses an inspected log.

From this directory with Python 3.10, NumPy 2.2.6 and PyTorch 2.6.0+cu124 on an A100, verify the archived files before running the commands in a copy. Fresh timings vary with the host.

```sh
sha256sum -c SHA256SUMS
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 mixtures.py
python3 dispatch.py
python3 phase.py
```

- `windows.csv` uses 15-minute clock intervals. `batch-mix.csv` groups full batches by first release. A batch may span two intervals.
- `prevalence.csv` compares chronological and shuffled orders of the same 64,000 blocks. Twelve class-stratified draws each use nested samples at 640, 1,490, 3,200 and 6,400 anomalies. Labels determine the controlled mixture only. Each draw shares a permutation across rates. The paired outputs and chronological positions are in `thinned.npz`.
- `companions.csv` holds 4,096 normal and 4,096 anomalous target IDs fixed. Each of 12 draws independently samples a normal reference and a second normal set for each target. Replace the first 0, 1, 2, 4, 8 or 15 peers of the latter with anomalous blocks. Exclude the target and duplicates. Subtract the all-normal redraw flip rate from the flip rate against the same reference. `companions.npz` stores position indices and decision bits. Report draw variation conditional on these targets.
- `dispatch.csv` times a single worker from scheduled release to host scores. At 2,000× speed, one recorded second takes 0.5 ms. Tied blocks arrive together. Zero denotes waiting for 16. The 1 and 5 ms timers use the oldest release. A partial batch fills vacant positions with a prefix of 15 fixed normal training blocks. The CUDA graph evaluates three fits together using cached frozen embeddings, fresh FP64 contrast, host input and score return. The measurement covers queueing and scoring, excluding feature construction, graph encoding and thresholding. This is a timed replay. Three rotated runs per condition share the same trace. Each trace records dispatch and return times in nanoseconds, live group sizes and packed verdicts. The CPU replays every actual batch for score and verdict checks.
- `phase.csv` locates changes inside partial batches and full batches whose first position shifted relative to FIFO. Full batches retaining their original members must agree. No outcome label drives scheduling.
