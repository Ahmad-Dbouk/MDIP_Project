# Key results (results/final/, seed 0, CPU)

Evaluation set: 26 images (main object confidence >= 0.5). Target: potted plant (the stand-in for "tree").

## Part 1: attacks (`attacks_summary.csv`)
| method | eps | success | PSNR | SSIM |
|---|---|---|---|---|
| PGD | 2 | 81% | 44.6 | 0.988 |
| PGD | 4 | 96% | 39.6 | 0.962 |
| PGD | 8 | 96% | 34.3 | 0.889 |
| PGD | 16 | 96% | 28.8 | 0.729 |
| FGSM | 2/4/8/16 | 4/4/4/0% | 42.2 to 24.3 | 0.98 to 0.57 |
| Noise | 8/16 | 0/0% | 32.7/26.7 | 0.91/0.78 |
New saturated pixels: 0 across all 260 attacks. L-infinity = eps exactly.

## Part 2: defence (`defense_summary.csv`)
Operating point: bilateral d=9, sigma_color=50, sigma_space=50. Recovery 84% (eps 4) and 76% (eps 8), SSIM 0.923, clean labels kept 100%.
Highest recovery: median 7 and NLM h=10 (84% at eps 8), but SSIM 0.68 or loss of clean labels. Gaussian sigma=0.5 gives 0% at every kernel size.

## Part 3: diagnosis (`diagnosis_eval.csv`)
Tool rule (2 of 3), parent in DB: precision 1.00, FPR 0.00, recall 0.62 overall, 0.95 on successful attacks. PGD flagged 92-100% at every eps.
Blind (parent excluded): S1 never fires. The 2-of-3 rule catches 0.50 of successful attacks; "any signal" catches 0.95 at FPR 0.12.
S3 alone: precision 1.00, FPR 0, 0.90 of successful attacks.
CBIR P@1: combined 0.37, HSV distances 0.32, chance 0.06.

## Calibration history (why the thresholds are what they are)
- HSV histogram without achromatic bins: a poisoned copy scored 0.43 HI against its parent. With 16 grey bins it scores 0.97.
- S1 nearest-similarity floor 0.60 gave a 38% FPR on clean images. Raised to 0.80 (different images max 0.71; near-duplicates 0.95+).
- S2 global wavelet sigma had AUC 0.76 at eps 8 (texture dominated). The flat-region (15%) version has AUC 0.92 at eps 8 and 0.975 at eps 16.
- Attack originally created saturated pixels (up to 12k per image). Fixed by projecting onto [1, 254] for pixels that are not already 0 or 255.
