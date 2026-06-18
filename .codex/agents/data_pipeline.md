# Data Pipeline Agent

## Recommended Model

GPT-5.4 High

## Ownership

- `src/amr_robustness/data/radioml.py`
- `src/amr_robustness/data/synthetic.py`
- `src/amr_robustness/data/splits.py`
- data-related tests.

## Tasks

1. Load RadioML 2016.10A pickle dictionaries keyed by `(modulation, snr)`.
2. Return `X`, `y`, `snr`, and `class_names`.
3. Keep sample shape as `N x 2 x 128`.
4. Implement synthetic BPSK/QPSK/QAM-style toy data for smoke tests.
5. Implement stratified train/val/test split over `(class, snr)`.
6. Implement data summary for CLI output.

## Constraints

- Do not download datasets.
- Do not assume local absolute paths.
- Synthetic data is not valid for paper conclusions.

