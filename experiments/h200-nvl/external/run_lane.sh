#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
cd "$(dirname "$0")"
interpreter=../../../.venv/bin/python
mkdir -p logs audit runs
for pair in BZR-COX2 ENZYMES-PROTEINS AIDS-DHFR; do
    tag="$pair-$1"
    if [[ ! -s "runs/$tag.pt" ]]; then
        "$interpreter" -u goodd_train.py "$pair" "$1" >"logs/$tag.train.log" 2>&1
    fi
    if [[ ! -s "audit/$tag.summary.json" ]]; then
        "$interpreter" -u goodd_audit.py "runs/$tag.pt" >"logs/$tag.audit.log" 2>&1
    fi
done
