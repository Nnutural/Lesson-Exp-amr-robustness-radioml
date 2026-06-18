# QA Reproducibility Agent

## Recommended Model

GPT-5.4 High

## Ownership

- `tests/`
- `scripts/run_smoke.sh`
- `scripts/run_minimal.sh`
- `scripts/run_standard.sh`
- `scripts/make_report_figures.sh`
- final smoke verification.

## Tasks

1. Cover synthetic data shapes.
2. Cover mocked RadioML pickle loading.
3. Cover stratified split non-empty behavior.
4. Cover CNN and ResNet forward shapes.
5. Cover FGSM and PGD output shape and finite values.
6. Cover SPR scaling and EVM/PSD metrics.
7. Cover CLI smoke command.
8. Ensure scripts use no hard-coded local path.

## Verification

Run:

```bash
pytest -q
bash scripts/run_smoke.sh
```

Record failures with exact commands and concise diagnosis.

