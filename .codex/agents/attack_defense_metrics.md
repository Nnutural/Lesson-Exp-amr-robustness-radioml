# Attack Defense Metrics Agent

## Recommended Model

GPT-5.5 High

## Ownership

- `src/amr_robustness/attacks/constraints.py`
- `src/amr_robustness/attacks/fgsm.py`
- `src/amr_robustness/attacks/pgd.py`
- `src/amr_robustness/defenses/noise.py`
- `src/amr_robustness/defenses/adv_training.py`
- `src/amr_robustness/defenses/label_smoothing.py`
- `src/amr_robustness/metrics/classification.py`
- `src/amr_robustness/metrics/communication.py`
- `src/amr_robustness/metrics/snr.py`
- attack and metric tests.

## Tasks

1. Implement `compute_spr_db(x, perturbation)`.
2. Implement `scale_perturbation_to_spr(x, perturbation, target_spr_db)`.
3. Implement FGSM with SPR or epsilon constraint.
4. Implement PGD with projection back to SPR or epsilon constraint.
5. Implement EVM and PSD / PSD delta.
6. Implement overall, per-class, per-SNR accuracy and confusion matrix.
7. Implement attack success rate over clean-correct samples.
8. Implement Gaussian noise smoothing.
9. Implement FGSM adversarial training helper.

## Correctness Notes

- SPR in dB is `10 * log10(P_signal / P_perturbation)`.
- Larger SPR means weaker perturbation.
- Avoid division by zero and NaN.
- Preserve tensor device and dtype where possible.
- Do not mutate original `x` in attack functions.

