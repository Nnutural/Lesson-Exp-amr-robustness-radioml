# AGENTS.md

## Project Goal

Build a reproducible AMR robustness experiment framework for RadioML I/Q signals.

## Research Context

The course-paper topic is: deep learning modulation recognition robustness for 5G/6G intelligent receivers, evaluated with RadioML, communication-aware adversarial perturbations, and defense mechanisms.

Core experiment chain:

1. RadioML 2016.10A or synthetic I/Q data.
2. CNN / Lightweight ResNet AMR classifiers.
3. Clean accuracy and accuracy-vs-SNR baseline.
4. FGSM / PGD attacks with SPR constraints.
5. Communication metrics: SPR, EVM, PSD, constellation plots.
6. Defenses: Gaussian noise smoothing and FGSM adversarial training.
7. Paper-ready CSV and figure exports.

## Rules

- Do not commit real datasets.
- Do not hard-code absolute paths.
- Do not start long training by default.
- Keep smoke tests CPU-friendly.
- Save all outputs under `outputs/`.
- Save resolved configs for every run.
- Set random seeds.
- Prefer small, tested functions.
- Run `pytest -q` before finalizing implementation changes.
- Run `bash scripts/run_smoke.sh` before finalizing runnable pipeline changes.

## Commands

```bash
pytest -q
bash scripts/run_smoke.sh
```

## Data Policy

RadioML files must be supplied by the user via `--dataset-path`.
Synthetic data is only for tests and smoke runs.

## Figure Policy

Figures should be white-background, readable, and suitable for a Chinese course paper.

## Subagent Plan

Detailed model allocation and agent responsibilities live in `.codex/AGENTS.md`.

