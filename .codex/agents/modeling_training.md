# Modeling Training Agent

## Recommended Model

GPT-5.4 High

## Ownership

- `src/amr_robustness/models/cnn.py`
- `src/amr_robustness/models/resnet.py`
- `src/amr_robustness/training/train.py`
- `src/amr_robustness/training/evaluate.py`
- model and smoke training tests.

## Tasks

1. Implement `SimpleCNN` for `N x 2 x 128` I/Q input.
2. Implement `LightweightResNet1D`.
3. Implement train/evaluate loops with CPU/CUDA support.
4. Save best and last checkpoints.
5. Store class names, config, and metadata in checkpoint.
6. Support subset, epochs, batch size, learning rate, and seed.

## Constraints

- Do not run long training by default.
- Smoke training must finish quickly on CPU.
- Keep training loop compatible with adversarial training hooks.

