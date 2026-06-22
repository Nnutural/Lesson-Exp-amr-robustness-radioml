# Defense Extension Results

## Run IDs

| run_id | output_dir | role |
|---|---|---|
| 20260618-110327 | outputs/20260618-110327 | original standard CNN baseline |
| 20260618-234157-defense-eval | outputs/20260618-234157-defense-eval | P0 Gaussian smoothing defended attacks |
| 20260618-234851-fgsm-at | outputs/20260618-234851-fgsm-at | P1 FGSM-AT training and evaluation |

## P0 Gaussian Smoothing

| defense | sigma | attack | spr_db | mode | robust_accuracy | subset_size |
|---|---:|---|---:|---|---:|---:|
| gaussian_noise | 0.01 | fgsm | 10 | static | 0.142822 | 4096 |
| gaussian_noise | 0.01 | fgsm | 10 | adaptive | 0.089355 | 4096 |
| gaussian_noise | 0.01 | pgd | 10 | static | 0.125244 | 4096 |
| gaussian_noise | 0.01 | pgd | 10 | adaptive | 0.050781 | 4096 |

## P1 FGSM-AT

| model | clean_acc | fgsm10_robust_acc | pgd10_robust_acc | subset_size |
|---|---:|---:|---:|---:|
| cnn fgsm_at @ 15 dB | 0.467633 | 0.239372 | 0.087198 | 20480 |

## Judgments

Gaussian smoothing does not provide robust benefit under adaptive evaluation: adaptive PGD@10dB is 0.050781, far below the static estimate 0.125244 and with a clean smoothing cost to 0.181136.

FGSM-AT improves cross-attack robustness in this reduced run: PGD@10dB increases from the standard baseline 0.001886 to 0.087198, while clean accuracy drops from 0.570727 to 0.467633.

## Known Exceptions

- CPU-only environment: P0 used subset_size=4096; P1 used subset=20480 after a full-data FGSM-AT attempt produced no completed epoch in several minutes.
- No attack NaN, OOM, or catastrophic overfitting was observed; best validation accuracy was at epoch 20.

## Paper 4.2.4 Fact Statements

Under adaptive attacks, Gaussian smoothing is mostly gradient masking: its apparent static PGD robustness (0.125244) falls to 0.050781 when the attacker differentiates through smoothing.

FGSM adversarial training at 15 dB trades clean accuracy for real robustness, raising PGD@10dB robust accuracy from 0.001886 to 0.087198 in the reduced-run evaluation.
