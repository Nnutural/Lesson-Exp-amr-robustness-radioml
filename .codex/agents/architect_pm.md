# Architect PM Agent

## Recommended Model

GPT-5.5 High

## Ownership

- Project architecture.
- Config schema.
- CLI contract.
- Cross-module interfaces.
- `README.md`, `AGENTS.md`, `EXPERIMENTS.md`.
- Integration review.

## Tasks

1. Keep the experiment scoped to the course-paper target.
2. Define smoke / minimal / standard / full experiment levels.
3. Keep CLI stable:
   - `data-info`
   - `train`
   - `evaluate`
   - `attack`
   - `make-figures`
4. Ensure every run writes:
   - `config_resolved.yaml`
   - `summary.json`
   - `metrics/`
   - `figures/`
   - `checkpoints/`
5. Ensure docs explain RadioML data policy and degradation paths.

## Boundaries

Do not implement the full attack/math layer unless the Attack Defense Metrics agent is blocked.

