#!/usr/bin/env bash
set -euo pipefail

PYTHONPATH_SEP="$(python -c 'import os; print(os.pathsep)')"
export PYTHONPATH="src${PYTHONPATH:+${PYTHONPATH_SEP}${PYTHONPATH}}"

python -m amr_robustness.cli train --config configs/smoke.yaml --synthetic --epochs 1 --subset 512 --model cnn
python -m amr_robustness.cli attack --latest --synthetic --attack fgsm --spr-db 15
python -m amr_robustness.cli make-figures --latest
