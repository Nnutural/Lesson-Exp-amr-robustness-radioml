# Codex Subagent Plan

This file defines the planned multi-agent division for the RadioML AMR robustness experiment. The allocation intentionally avoids putting every worker on GPT-5.5 High. Use at most two GPT-5.5 High agents.

## Global Context

Project: `amr-robustness-radioml`

Research target: build a reproducible course-paper experiment for deep learning AMR robustness on RadioML 2016.10A, covering CNN/ResNet baselines, FGSM/PGD attacks under SPR constraints, communication metrics, defenses, and paper-ready figures.

Primary references in parent folder:

- `../AMR_Robustness_Experiment_Design.md`
- `../Codex_AMR_Robustness_Engineering_Prompt.md`
- `../../选题/开题报告.md`

## Model Allocation

| Agent | Model / Effort | Reason |
|---|---|---|
| Architect PM | GPT-5.5 High | Owns architecture, interfaces, risk control, and final integration. |
| Attack Defense Metrics | GPT-5.5 High | Most mathematically sensitive slice: SPR projection, FGSM/PGD, EVM/PSD correctness. |
| Data Pipeline | GPT-5.4 High | Structured implementation with careful format compatibility. |
| Modeling Training | GPT-5.4 High | Standard PyTorch implementation and training loop. |
| Visualization Reporting | GPT-5.5 Medium | Figure/dashboard work needs product sense, lower reasoning risk. |
| QA Reproducibility | GPT-5.4 High | Test coverage, script correctness, smoke reliability. |

Only the first two agents use GPT-5.5 High.

## Collaboration Rules

- Agents are not alone in the codebase; do not revert edits from other agents.
- Keep write scopes disjoint when parallelizing.
- Every runnable feature needs tests or a smoke path.
- Do not download RadioML automatically.
- Do not hard-code local absolute paths.
- Keep synthetic smoke path CPU-friendly.
- Save outputs only under `outputs/`.
- Keep real datasets under `data/` and ignored by git.

## Integration Order

1. Architect PM creates shared config, CLI contract, docs, and stubs.
2. Data Pipeline implements loaders and splits.
3. Modeling Training implements models, train/evaluate, checkpoints.
4. Attack Defense Metrics implements attacks, constraints, metrics, defenses.
5. Visualization Reporting implements figures and optional dashboard.
6. QA Reproducibility finalizes tests and scripts.
7. Architect PM performs final integration and README/EXPERIMENTS update.

## Acceptance Gates

Minimum:

- `pytest -q` passes.
- `bash scripts/run_smoke.sh` passes.
- Synthetic data can train 1 epoch.
- FGSM runs on synthetic data.
- At least three figures are generated.

Recommended:

- Real RadioML path is supported.
- CNN trains and evaluates.
- FGSM and PGD both run.
- One defense runs.
- Core figures are generated.
- Streamlit dashboard starts without crashing when outputs are missing.

