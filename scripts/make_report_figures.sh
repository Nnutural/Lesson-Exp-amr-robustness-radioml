#!/usr/bin/env bash
set -euo pipefail

PYTHONPATH_SEP="$(python -c 'import os; print(os.pathsep)')"
export PYTHONPATH="src${PYTHONPATH:+${PYTHONPATH_SEP}${PYTHONPATH}}"

python -m amr_robustness.cli make-figures --latest
