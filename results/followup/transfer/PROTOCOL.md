# Planned external test on ENZYMES / PROTEINS

The third pair has existing structural-encoder pilot scores. Complete HGOOD on this pair has not yet been trained for this project. Treat it as a test of transfer of the complete-model results. It is not a new, unseen raw dataset. Freeze the design before inspecting any additional full-model result.

Use the existing archive graph IDs, seed 41 followed by 17 and 73, ID-only train, held-out ID cutoff, 400 epochs, K=10, alpha=.2 per released development configuration. Primary B=16, 12 paired draws, within-ID redraw vs across-source change. B=8/32 sensitivity. Keep all runs and describe degeneracies. Per-seed parity against release inference precedes interpretation. Carry over the policy pilot split, .90 cap quantile, .5 fixed blend and 2 percentage-point maximum recall-loss criterion from the six-model follow-up without refitting hyperparameters to test labels. The unseen-model result must be reported whether or not policies protect recall. Any change following inspection needs its own data.

On one compatible GPU with the previous Python environment and a fresh output directory, from project root run:

```bash
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out=results/transfer-enzymes/full
mkdir -p "$out/checkpoints" "$out/logs"
for seed in 41 17 73; do
  ckpt="$out/checkpoints/ENZYMES-PROTEINS-$seed.pt"
  python src/full_train.py --device cuda --pair ENZYMES-PROTEINS --seed "$seed" --epochs 400 --out "$ckpt" > "$out/logs/train-$seed.log" 2>&1
  python src/full_export.py "$ckpt" --device cuda --out "$out" > "$out/logs/export-$seed.log" 2>&1
done
python src/full_summary.py --source "$out/replay" --out "$out/decision-summary.csv"
```

The required TU archives are data/ENZYMES.zip and data/PROTEINS.zip. Include results/splits.csv and the pinned vendor sources. For exact model/software provenance use results/full/environment/ and the original training script. Retain the new checkpoints, raw training histories, frozen scores and parity reports and verify their checksums on the ECS. Only then evaluate the frozen-versus-live policies. Running the experiment on a different GPU using FP32 may change fitted weights. Keep the actual model and score-level checks.
