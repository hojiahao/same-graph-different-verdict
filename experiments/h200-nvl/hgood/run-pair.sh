#!/usr/bin/env bash
set -eu
pair=$1
py=.venv/bin/python
dest=experiments/h200-nvl/hgood/full
mkdir -p "$dest"/{checkpoints,logs,training-parity}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OUTDATED_IGNORE=1
for seed in 41 17 73; do
    id="$pair-$seed"
    ckpt="$dest/checkpoints/$id.pt"
    if ! test -s "$ckpt"; then
        "$py" -u src/full_train.py --device cuda --pair "$pair" --seed "$seed" --epochs 400 --out "$ckpt" >"$dest/logs/train-$id.log" 2>&1
    fi
    "$py" -u src/full_export.py "$ckpt" --device cuda --out "$dest" >"$dest/logs/export-$id.log" 2>&1
done
"$py" src/full_training_parity.py --pair "$pair" --seed 41 --device cuda --out "$dest/training-parity/$pair.json" >"$dest/logs/gradient-$pair.log" 2>&1
