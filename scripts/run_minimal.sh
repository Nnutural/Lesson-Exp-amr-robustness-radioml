#!/usr/bin/env bash
set -euo pipefail

PYTHONPATH_SEP="$(python -c 'import os; print(os.pathsep)')"
export PYTHONPATH="src${PYTHONPATH:+${PYTHONPATH_SEP}${PYTHONPATH}}"

if [ "$#" -ne 1 ]; then
  echo "Usage: bash scripts/run_minimal.sh /path/to/RML2016.10a_dict.pkl" >&2
  exit 2
fi

DATASET_PATH="$1"

python -m amr_robustness.cli data-info --dataset-path "$DATASET_PATH"
python -m amr_robustness.cli train --config configs/minimal.yaml --dataset-path "$DATASET_PATH" --model cnn
python -m amr_robustness.cli evaluate --latest --dataset-path "$DATASET_PATH"
python -m amr_robustness.cli attack --latest --dataset-path "$DATASET_PATH" --attack fgsm --spr-db 10
python -m amr_robustness.cli make-figures --latest
