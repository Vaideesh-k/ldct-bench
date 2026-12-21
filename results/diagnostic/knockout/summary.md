# CT-Mamba knock-out diagnostic: summary tables

n = 20 liver patches (subset of the first diagnostic's 44, seed 0; Mayo L067, training patient), tumour contrast −20 HU, real Mayo noise. Pixel size 0.7 mm (ASSUMED). Every cell: mean ± std over the patches. Knock-outs act on the TRAINED network without retraining: they show which parts are involved, not what a retrained network would do.

**kept** = mean HU difference (output A − output B) inside the tumour disc ÷ inserted HU (1 = fully kept). **PSNR / RMSE**: no-tumour output B vs the full-dose patch, window −160..240 HU. **noise std**: std over the patch of (output of B − output of B0), i.e. the noise the model leaves in. **cost** = PSNR of the unmodified model − PSNR of the variant (paired per patch; positive = worse).

## Sanity check (no knock-out vs the first diagnostic)

- contrast kept in the output, 140 pair comparisons: max abs difference 4.5e-06 (limit 1e-3)
- tumour footprint at every stage, 2380 comparisons: max relative difference 9.7e-05 (limit 1e-3)
- output rebuilt from the branch outputs (used for N1-N4) vs the full forward: max abs difference 0.0e+00 in unit space (limit 1e-5)
- result: **PASS**

## Knock-outs: contrast kept, size selectivity and image-quality cost

| variant | placement | kept 2 mm | 4 mm | 6 mm | 10 mm | 15 mm | 2 mm no noise | 10 mm no noise | selectivity 2/15 | PSNR (dB) | cost (dB) | RMSE (HU) | noise std (HU) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| unmodified | — | 0.20 ± 0.05 | 0.28 ± 0.14 | 0.35 ± 0.17 | 0.53 ± 0.13 | 0.66 ± 0.08 | 0.30 ± 0.08 | 0.73 ± 0.12 | 0.31 | 22.94 ± 0.74 | 0.00 ± 0.00 | 28.6 ± 2.4 | 13.8 ± 1.3 |
| K1 | H+V branches | 0.20 ± 0.05 | 0.28 ± 0.14 | 0.35 ± 0.17 | 0.53 ± 0.13 | 0.66 ± 0.08 | 0.30 ± 0.08 | 0.73 ± 0.12 | 0.30 | 22.94 ± 0.74 | 0.00 ± 0.00 | 28.6 ± 2.4 | 13.8 ± 1.3 |
| K1 | H+V+D branches | 0.20 ± 0.05 | 0.28 ± 0.14 | 0.35 ± 0.17 | 0.53 ± 0.13 | 0.66 ± 0.08 | 0.30 ± 0.08 | 0.73 ± 0.12 | 0.30 | 22.94 ± 0.74 | 0.00 ± 0.00 | 28.6 ± 2.4 | 13.8 ± 1.3 |
| K1 | Net_low block | -0.29 ± 0.23 | -0.76 ± 0.55 | -0.84 ± 0.62 | -0.46 ± 0.46 | -0.09 ± 0.29 | -0.12 ± 0.25 | 0.14 ± 0.60 | 3.05 | 18.86 ± 0.94 | 4.08 ± 0.35 | 45.9 ± 4.9 | 30.8 ± 4.6 |
| K1 | everywhere | -0.29 ± 0.23 | -0.77 ± 0.55 | -0.84 ± 0.62 | -0.47 ± 0.46 | -0.10 ± 0.29 | -0.12 ± 0.25 | 0.14 ± 0.60 | 3.05 | 18.86 ± 0.95 | 4.08 ± 0.35 | 45.9 ± 4.9 | 30.8 ± 4.6 |
| K2 | H+V branches | 0.21 ± 0.05 | 0.35 ± 0.13 | 0.43 ± 0.17 | 0.60 ± 0.13 | 0.71 ± 0.08 | 0.31 ± 0.06 | 0.74 ± 0.11 | 0.30 | 22.88 ± 0.73 | 0.06 ± 0.04 | 28.8 ± 2.4 | 14.2 ± 1.0 |
| K2 | H+V+D branches | 0.21 ± 0.05 | 0.35 ± 0.13 | 0.43 ± 0.17 | 0.60 ± 0.13 | 0.71 ± 0.08 | 0.31 ± 0.06 | 0.74 ± 0.11 | 0.30 | 22.88 ± 0.73 | 0.06 ± 0.04 | 28.8 ± 2.4 | 14.2 ± 1.0 |
| K2 | Net_low block | 0.24 ± 0.02 | 0.41 ± 0.03 | 0.53 ± 0.03 | 0.71 ± 0.03 | 0.79 ± 0.02 | 0.29 ± 0.05 | 0.76 ± 0.04 | 0.30 | 22.84 ± 0.73 | 0.10 ± 0.07 | 28.9 ± 2.4 | 13.8 ± 1.4 |
| K2 | everywhere | 0.25 ± 0.02 | 0.47 ± 0.03 | 0.61 ± 0.02 | 0.76 ± 0.01 | 0.84 ± 0.01 | 0.31 ± 0.04 | 0.78 ± 0.02 | 0.30 | 22.73 ± 0.73 | 0.21 ± 0.09 | 29.3 ± 2.4 | 14.6 ± 1.3 |
| K3 | H+V branches | 0.21 ± 0.05 | 0.34 ± 0.13 | 0.43 ± 0.16 | 0.60 ± 0.13 | 0.71 ± 0.08 | 0.32 ± 0.06 | 0.74 ± 0.11 | 0.29 | 22.83 ± 0.73 | 0.11 ± 0.05 | 29.0 ± 2.4 | 14.1 ± 1.1 |
| K3 | H+V+D branches | 0.21 ± 0.05 | 0.34 ± 0.13 | 0.43 ± 0.16 | 0.60 ± 0.12 | 0.71 ± 0.08 | 0.32 ± 0.06 | 0.74 ± 0.11 | 0.29 | 22.83 ± 0.73 | 0.11 ± 0.05 | 29.0 ± 2.4 | 14.1 ± 1.1 |
| K3 | Net_low block | -0.43 ± 0.17 | -0.60 ± 0.19 | -0.35 ± 0.18 | 0.13 ± 0.09 | 0.36 ± 0.06 | -0.83 ± 0.29 | -0.27 ± 0.12 | -1.20 | 16.83 ± 0.26 | 6.12 ± 0.62 | 57.7 ± 1.7 | 44.9 ± 3.1 |
| K3 | everywhere | -0.43 ± 0.17 | -0.54 ± 0.19 | -0.27 ± 0.18 | 0.20 ± 0.09 | 0.41 ± 0.06 | -0.82 ± 0.28 | -0.24 ± 0.11 | -1.04 | 16.89 ± 0.29 | 6.05 ± 0.58 | 57.3 ± 1.9 | 44.4 ± 2.8 |
| K4 | H+V branches | 0.19 ± 0.06 | 0.35 ± 0.14 | 0.45 ± 0.17 | 0.61 ± 0.12 | 0.72 ± 0.07 | 0.27 ± 0.06 | 0.74 ± 0.11 | 0.27 | 22.52 ± 0.76 | 0.42 ± 0.10 | 30.0 ± 2.6 | 15.0 ± 1.5 |
| K4 | H+V+D branches | 0.19 ± 0.06 | 0.35 ± 0.14 | 0.45 ± 0.17 | 0.61 ± 0.13 | 0.71 ± 0.07 | 0.27 ± 0.06 | 0.74 ± 0.11 | 0.27 | 22.52 ± 0.76 | 0.42 ± 0.10 | 30.0 ± 2.6 | 15.0 ± 1.5 |
| K4 | Net_low block | -0.10 ± 0.11 | 0.08 ± 0.16 | 0.43 ± 0.11 | 0.88 ± 0.10 | 1.01 ± 0.09 | -0.46 ± 0.22 | 0.74 ± 0.18 | -0.10 | 18.59 ± 0.41 | 4.35 ± 0.45 | 47.1 ± 2.2 | 34.3 ± 2.5 |
| K4 | everywhere | -0.11 ± 0.13 | 0.14 ± 0.17 | 0.52 ± 0.11 | 0.94 ± 0.08 | 1.06 ± 0.08 | -0.48 ± 0.22 | 0.77 ± 0.18 | -0.10 | 18.45 ± 0.42 | 4.49 ± 0.43 | 47.8 ± 2.3 | 35.0 ± 2.3 |
| K5_fft | Net_low block | 0.20 ± 0.05 | 0.29 ± 0.14 | 0.35 ± 0.17 | 0.53 ± 0.12 | 0.66 ± 0.08 | 0.30 ± 0.08 | 0.72 ± 0.12 | 0.31 | 22.94 ± 0.74 | -0.00 ± 0.01 | 28.6 ± 2.4 | 13.8 ± 1.3 |
| K5_resnet | Net_low block | 0.35 ± 0.02 | 0.57 ± 0.03 | 0.67 ± 0.04 | 0.79 ± 0.03 | 0.85 ± 0.02 | 0.44 ± 0.04 | 0.87 ± 0.02 | 0.41 | 22.50 ± 0.71 | 0.44 ± 0.15 | 30.1 ± 2.4 | 19.2 ± 1.5 |

selectivity 2/15 = mean kept(2 mm) ÷ mean kept(15 mm); 1 would mean small and large tumours are kept equally. Negative kept = the tumour comes out brighter than its surroundings (inverted).

## Blending control: out' = (1 − t)·output + t·input (unmodified model)

| t | kept 2 mm | 4 mm | 10 mm | 15 mm | PSNR (dB) | cost (dB) | noise std (HU) |
|---|---|---|---|---|---|---|---|
| 0.0 | 0.20 ± 0.05 | 0.28 ± 0.14 | 0.53 ± 0.13 | 0.66 ± 0.08 | 22.94 ± 0.74 | 0.00 ± 0.00 | 13.8 ± 1.3 |
| 0.1 | 0.28 ± 0.05 | 0.36 ± 0.12 | 0.58 ± 0.12 | 0.69 ± 0.07 | 22.79 ± 0.72 | 0.15 ± 0.05 | 17.7 ± 1.5 |
| 0.2 | 0.36 ± 0.04 | 0.43 ± 0.11 | 0.63 ± 0.10 | 0.73 ± 0.07 | 22.38 ± 0.72 | 0.56 ± 0.09 | 22.1 ± 1.8 |
| 0.3 | 0.44 ± 0.04 | 0.50 ± 0.10 | 0.67 ± 0.09 | 0.76 ± 0.06 | 21.77 ± 0.73 | 1.17 ± 0.12 | 26.7 ± 2.3 |
| 0.4 | 0.52 ± 0.03 | 0.57 ± 0.08 | 0.72 ± 0.08 | 0.79 ± 0.05 | 21.05 ± 0.75 | 1.89 ± 0.15 | 31.4 ± 2.8 |
| 0.5 | 0.60 ± 0.03 | 0.64 ± 0.07 | 0.77 ± 0.06 | 0.83 ± 0.04 | 20.28 ± 0.76 | 2.66 ± 0.18 | 36.2 ± 3.3 |
| 0.6 | 0.68 ± 0.02 | 0.71 ± 0.06 | 0.81 ± 0.05 | 0.86 ± 0.03 | 19.50 ± 0.77 | 3.44 ± 0.20 | 41.1 ± 3.9 |
| 0.7 | 0.76 ± 0.02 | 0.79 ± 0.04 | 0.86 ± 0.04 | 0.90 ± 0.02 | 18.76 ± 0.77 | 4.18 ± 0.21 | 46.0 ± 4.4 |
| 0.8 | 0.84 ± 0.01 | 0.86 ± 0.03 | 0.91 ± 0.03 | 0.93 ± 0.02 | 18.07 ± 0.76 | 4.87 ± 0.21 | 50.9 ± 5.0 |
| 0.9 | 0.92 ± 0.01 | 0.93 ± 0.01 | 0.95 ± 0.01 | 0.97 ± 0.01 | 17.42 ± 0.75 | 5.52 ± 0.22 | 55.8 ± 5.5 |
| 1.0 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 16.82 ± 0.74 | 6.12 ± 0.22 | 60.7 ± 6.1 |

## Is a knock-out SELECTIVE? (compared with blending at the same PSNR cost, per patch)

margin = kept(variant) − kept(blending at that patch's cost of the variant). A variant counts as **selective** only if the mean margin is positive, more than 2 standard errors above 0, and positive in at least 80 % of patches. Variants that invert the tumour (mean kept < 0 at 2 mm) are marked *broken*.

| variant | placement | cost (dB) | 2 mm: kept | blend at same cost | margin | patches > 0 | 4 mm: margin | patches > 0 | verdict |
|---|---|---|---|---|---|---|---|---|---|
| K1 | H+V branches | 0.00 ± 0.00 | 0.20 ± 0.05 | 0.20 ± 0.05 | -0.00 ± 0.00 | 1/20 | -0.00 ± 0.00 | 0/20 | not selective |
| K1 | H+V+D branches | 0.00 ± 0.00 | 0.20 ± 0.05 | 0.20 ± 0.05 | -0.00 ± 0.00 | 1/20 | -0.00 ± 0.00 | 0/20 | not selective |
| K1 | Net_low block | 4.08 ± 0.35 | -0.29 ± 0.23 | 0.75 ± 0.04 | -1.04 ± 0.21 | 0/20 | -1.54 ± 0.51 | 1/20 | broken (inverts tumour) |
| K1 | everywhere | 4.08 ± 0.35 | -0.29 ± 0.23 | 0.75 ± 0.04 | -1.04 ± 0.21 | 0/20 | -1.54 ± 0.51 | 1/20 | broken (inverts tumour) |
| K2 | H+V branches | 0.06 ± 0.04 | 0.21 ± 0.05 | 0.24 ± 0.04 | -0.02 ± 0.02 | 2/20 | +0.03 ± 0.02 | 18/20 | selective (4 mm only) |
| K2 | H+V+D branches | 0.06 ± 0.04 | 0.21 ± 0.05 | 0.24 ± 0.04 | -0.02 ± 0.02 | 2/20 | +0.03 ± 0.02 | 18/20 | selective (4 mm only) |
| K2 | Net_low block | 0.10 ± 0.07 | 0.24 ± 0.02 | 0.26 ± 0.06 | -0.01 ± 0.06 | 9/20 | +0.07 ± 0.12 | 17/20 | selective (4 mm only) |
| K2 | everywhere | 0.21 ± 0.09 | 0.25 ± 0.02 | 0.29 ± 0.05 | -0.04 ± 0.05 | 4/20 | +0.10 ± 0.11 | 18/20 | selective (4 mm only) |
| K3 | H+V branches | 0.11 ± 0.05 | 0.21 ± 0.05 | 0.26 ± 0.04 | -0.05 ± 0.02 | 0/20 | +0.01 ± 0.02 | 13/20 | not selective |
| K3 | H+V+D branches | 0.11 ± 0.05 | 0.21 ± 0.05 | 0.26 ± 0.05 | -0.05 ± 0.02 | 0/20 | +0.01 ± 0.02 | 15/20 | not selective |
| K3 | Net_low block | 6.12 ± 0.62 | -0.43 ± 0.17 | 0.96 ± 0.04 | -1.40 ± 0.19 | 0/20 | -1.57 ± 0.21 | 0/20 | broken (inverts tumour) |
| K3 | everywhere | 6.05 ± 0.58 | -0.43 ± 0.17 | 0.96 ± 0.04 | -1.39 ± 0.19 | 0/20 | -1.50 ± 0.21 | 0/20 | broken (inverts tumour) |
| K4 | H+V branches | 0.42 ± 0.10 | 0.19 ± 0.06 | 0.33 ± 0.05 | -0.14 ± 0.03 | 0/20 | -0.06 ± 0.04 | 1/20 | not selective |
| K4 | H+V+D branches | 0.42 ± 0.10 | 0.19 ± 0.06 | 0.33 ± 0.05 | -0.14 ± 0.03 | 0/20 | -0.06 ± 0.04 | 1/20 | not selective |
| K4 | Net_low block | 4.35 ± 0.45 | -0.10 ± 0.11 | 0.78 ± 0.06 | -0.88 ± 0.12 | 0/20 | -0.72 ± 0.17 | 0/20 | broken (inverts tumour) |
| K4 | everywhere | 4.49 ± 0.43 | -0.11 ± 0.13 | 0.80 ± 0.06 | -0.90 ± 0.14 | 0/20 | -0.68 ± 0.18 | 0/20 | broken (inverts tumour) |
| K5_fft | Net_low block | -0.00 ± 0.01 | 0.20 ± 0.05 | 0.20 ± 0.05 | -0.00 ± 0.00 | 7/20 | -0.00 ± 0.01 | 11/20 | not selective |
| K5_resnet | Net_low block | 0.44 ± 0.15 | 0.35 ± 0.02 | 0.34 ± 0.04 | +0.01 ± 0.04 | 14/20 | +0.16 ± 0.11 | 18/20 | selective (4 mm only) |

## Which branch's tumour information does the output depend on? (N1-N4)

In the run WITH the tumour, one branch output is replaced by the same branch's output from the run WITHOUT the tumour (same noise), so that branch no longer carries the tumour. **change** = kept(swapped) − kept(unmodified): negative = the output needs that branch to keep the tumour; POSITIVE = the output keeps MORE of the tumour once that branch no longer sees it, i.e. the branch uses the tumour to cancel it (treats it as noise). **relative** = change ÷ kept(unmodified). The swap uses the tumour-free run, so it is an oracle test, not a buildable fix. 

| swapped branch | 2 mm change | 4 mm change | 6 mm change | 10 mm change | 15 mm change | 2 mm relative | 15 mm relative | 2 mm no noise change | 10 mm no noise change |
|---|---|---|---|---|---|---|---|---|---|
| N1: cA_output | +0.14 ± 0.05 | +0.28 ± 0.13 | +0.32 ± 0.17 | +0.26 ± 0.13 | +0.20 ± 0.08 | +71% | +31% | +0.13 ± 0.05 | +0.15 ± 0.11 |
| N2: H_output | +0.10 ± 0.01 | +0.11 ± 0.01 | +0.10 ± 0.01 | +0.07 ± 0.01 | +0.05 ± 0.01 | +48% | +8% | +0.06 ± 0.01 | +0.04 ± 0.01 |
| N3: V_output | +0.12 ± 0.02 | +0.13 ± 0.03 | +0.11 ± 0.03 | +0.06 ± 0.03 | +0.04 ± 0.02 | +62% | +6% | +0.07 ± 0.03 | +0.02 ± 0.02 |
| N4: D_output | +0.00 ± 0.00 | +0.00 ± 0.00 | +0.00 ± 0.00 | +0.00 ± 0.00 | +0.00 ± 0.00 | +0% | +1% | +0.00 ± 0.00 | +0.00 ± 0.00 |

## Part 1: the tumour footprint inside Net_low

Footprint (tumour region) relative to Net_low's input cA. The FFT path sees channels 0-15 of cA and the ResNet path channels 16-31, so their rows are relative to their OWN input half (marked †). Raw feature scales differ between stages: compare sizes within a row; the tumour-to-noise table is scale-free.

| stage | 2 mm | 4 mm | 6 mm | 10 mm | 15 mm | 2 mm no noise | 10 mm no noise |
|---|---|---|---|---|---|---|---|
| cA (Net_low input) | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 | 1.00 ± 0.00 |
| FFT path in (ch 0-15) | 0.69 ± 0.01 | 0.68 ± 0.00 | 0.65 ± 0.00 | 0.64 ± 0.00 | 0.63 ± 0.00 | 0.69 ± 0.01 | 0.64 ± 0.00 |
| FFT path out † | 0.04 ± 0.00 | 0.05 ± 0.00 | 0.05 ± 0.00 | 0.05 ± 0.00 | 0.05 ± 0.00 | 0.04 ± 0.00 | 0.05 ± 0.00 |
| ResNet path in (ch 16-31) | 0.72 ± 0.01 | 0.73 ± 0.00 | 0.75 ± 0.00 | 0.76 ± 0.00 | 0.77 ± 0.00 | 0.72 ± 0.01 | 0.76 ± 0.00 |
| ResNet path out † | 2.04 ± 0.10 | 2.00 ± 0.03 | 1.86 ± 0.02 | 1.65 ± 0.03 | 1.50 ± 0.03 | 1.96 ± 0.07 | 1.64 ± 0.02 |
| concat (FFT|ResNet) | 1.46 ± 0.06 | 1.46 ± 0.02 | 1.40 ± 0.01 | 1.26 ± 0.02 | 1.16 ± 0.02 | 1.41 ± 0.03 | 1.25 ± 0.01 |
| low: ResBlock | 5.32 ± 0.32 | 5.39 ± 0.40 | 5.31 ± 0.40 | 4.65 ± 0.47 | 4.05 ± 0.43 | 6.93 ± 0.74 | 5.89 ± 0.80 |
| low: CZSS 1 | 6.54 ± 0.40 | 6.95 ± 0.56 | 7.01 ± 0.61 | 6.29 ± 0.65 | 5.46 ± 0.55 | 8.12 ± 0.98 | 8.22 ± 1.18 |
| low: scale 1 (32x32) | 16.92 ± 1.18 | 16.32 ± 1.41 | 15.80 ± 1.47 | 13.37 ± 1.32 | 11.18 ± 1.09 | 20.77 ± 2.36 | 17.41 ± 2.32 |
| low: scale 2 (16x16) | 9.42 ± 2.02 | 14.47 ± 3.89 | 19.07 ± 4.88 | 20.94 ± 4.65 | 19.45 ± 3.50 | 10.90 ± 2.32 | 22.76 ± 4.58 |
| low: scale 3 (8x8) | 0.15 ± 0.05 | 0.29 ± 0.07 | 0.49 ± 0.11 | 0.72 ± 0.13 | 0.74 ± 0.13 | 0.19 ± 0.05 | 0.68 ± 0.13 |
| low: concat | 19.69 ± 1.45 | 22.30 ± 3.00 | 25.26 ± 3.95 | 25.33 ± 4.05 | 22.92 ± 3.19 | 23.93 ± 2.05 | 29.13 ± 4.14 |
| low: conv block | 2.20 ± 0.16 | 3.04 ± 0.32 | 3.67 ± 0.60 | 3.88 ± 0.75 | 3.42 ± 0.64 | 2.21 ± 0.29 | 3.28 ± 0.62 |
| low: final CZSS = cA_output | 2.30 ± 0.18 | 3.16 ± 0.37 | 3.82 ± 0.68 | 4.00 ± 0.79 | 3.53 ± 0.67 | 2.23 ± 0.30 | 3.30 ± 0.64 |

Tumour-to-noise ratio (footprint ÷ noise, both measured over the tumour region with the same paired method; higher = the tumour stands out more from the noise at that stage):

| stage | 2 mm | 4 mm | 6 mm | 10 mm | 15 mm | 2 mm ÷ 15 mm |
|---|---|---|---|---|---|---|
| 0 input image | 0.090 ± 0.019 | 0.186 ± 0.027 | 0.213 ± 0.028 | 0.272 ± 0.036 | 0.320 ± 0.039 | 0.28 |
| cA (Net_low input) | 0.119 ± 0.024 | 0.224 ± 0.037 | 0.249 ± 0.040 | 0.296 ± 0.048 | 0.337 ± 0.049 | 0.35 |
| FFT path in (ch 0-15) | 0.124 ± 0.020 | 0.231 ± 0.035 | 0.246 ± 0.038 | 0.287 ± 0.043 | 0.322 ± 0.045 | 0.38 |
| FFT path out | 0.132 ± 0.028 | 0.267 ± 0.047 | 0.288 ± 0.047 | 0.334 ± 0.054 | 0.354 ± 0.055 | 0.37 |
| ResNet path in (ch 16-31) | 0.118 ± 0.029 | 0.225 ± 0.043 | 0.258 ± 0.043 | 0.312 ± 0.054 | 0.360 ± 0.054 | 0.33 |
| ResNet path out | 0.138 ± 0.028 | 0.258 ± 0.046 | 0.272 ± 0.045 | 0.293 ± 0.047 | 0.310 ± 0.048 | 0.44 |
| concat (FFT|ResNet) | 0.138 ± 0.028 | 0.258 ± 0.046 | 0.272 ± 0.045 | 0.293 ± 0.047 | 0.310 ± 0.048 | 0.44 |
| low: ResBlock | 0.133 ± 0.024 | 0.251 ± 0.045 | 0.275 ± 0.047 | 0.285 ± 0.045 | 0.283 ± 0.042 | 0.47 |
| low: CZSS 1 | 0.132 ± 0.023 | 0.263 ± 0.048 | 0.295 ± 0.054 | 0.315 ± 0.053 | 0.311 ± 0.048 | 0.43 |
| low: scale 1 (32x32) | 0.138 ± 0.032 | 0.251 ± 0.053 | 0.268 ± 0.050 | 0.266 ± 0.045 | 0.254 ± 0.039 | 0.54 |
| low: scale 2 (16x16) | 0.137 ± 0.035 | 0.391 ± 0.096 | 0.570 ± 0.124 | 0.737 ± 0.173 | 0.778 ± 0.164 | 0.18 |
| low: scale 3 (8x8) | 0.037 ± 0.032 | 0.131 ± 0.085 | 0.243 ± 0.123 | 0.383 ± 0.138 | 0.412 ± 0.115 | 0.09 |
| low: concat | 0.136 ± 0.025 | 0.289 ± 0.048 | 0.360 ± 0.053 | 0.425 ± 0.068 | 0.439 ± 0.062 | 0.31 |
| low: conv block | 0.189 ± 0.048 | 0.489 ± 0.112 | 0.632 ± 0.113 | 0.785 ± 0.155 | 0.793 ± 0.146 | 0.24 |
| low: final CZSS = cA_output | 0.127 ± 0.023 | 0.330 ± 0.062 | 0.439 ± 0.077 | 0.548 ± 0.110 | 0.554 ± 0.104 | 0.23 |

Edge ring vs interior (noisy, tumour footprint per pixel; 2 mm has no interior):

| stage | 4 mm interior | 4 mm ring | 10 mm interior | 10 mm ring | 15 mm interior | 15 mm ring |
|---|---|---|---|---|---|---|
| cA (Net_low input) | 0.16 ± 0.01 | 0.10 ± 0.00 | 0.18 ± 0.01 | 0.11 ± 0.00 | 0.19 ± 0.01 | 0.11 ± 0.00 |
| FFT path in (ch 0-15) | 0.10 ± 0.01 | 0.07 ± 0.00 | 0.11 ± 0.01 | 0.07 ± 0.00 | 0.11 ± 0.01 | 0.08 ± 0.00 |
| FFT path out | 0.01 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.00 | 0.00 ± 0.00 | 0.01 ± 0.00 | 0.00 ± 0.00 |
| ResNet path in (ch 16-31) | 0.13 ± 0.01 | 0.07 ± 0.00 | 0.15 ± 0.01 | 0.08 ± 0.00 | 0.15 ± 0.01 | 0.08 ± 0.00 |
| ResNet path out | 0.19 ± 0.01 | 0.14 ± 0.01 | 0.19 ± 0.02 | 0.16 ± 0.01 | 0.19 ± 0.01 | 0.17 ± 0.01 |
| concat (FFT|ResNet) | 0.19 ± 0.01 | 0.14 ± 0.01 | 0.19 ± 0.02 | 0.16 ± 0.01 | 0.19 ± 0.01 | 0.17 ± 0.01 |
| low: ResBlock | 0.63 ± 0.08 | 0.54 ± 0.05 | 0.66 ± 0.13 | 0.63 ± 0.06 | 0.62 ± 0.11 | 0.64 ± 0.06 |
| low: CZSS 1 | 0.82 ± 0.13 | 0.70 ± 0.07 | 0.91 ± 0.19 | 0.84 ± 0.08 | 0.85 ± 0.14 | 0.85 ± 0.07 |
| low: scale 1 (32x32) | 2.83 ± 0.32 | 1.57 ± 0.18 | 2.17 ± 0.36 | 1.62 ± 0.17 | 1.84 ± 0.28 | 1.59 ± 0.15 |
| low: scale 2 (16x16) | 1.86 ± 0.38 | 1.43 ± 0.36 | 3.59 ± 0.79 | 2.38 ± 0.47 | 3.52 ± 0.72 | 2.33 ± 0.30 |
| low: scale 3 (8x8) | 0.03 ± 0.01 | 0.03 ± 0.01 | 0.11 ± 0.02 | 0.09 ± 0.02 | 0.12 ± 0.03 | 0.11 ± 0.02 |
| low: concat | 3.42 ± 0.32 | 2.17 ± 0.29 | 4.27 ± 0.68 | 2.94 ± 0.42 | 4.05 ± 0.67 | 2.87 ± 0.28 |
| low: conv block | 0.43 ± 0.04 | 0.30 ± 0.03 | 0.69 ± 0.12 | 0.43 ± 0.07 | 0.62 ± 0.12 | 0.40 ± 0.06 |
| low: final CZSS = cA_output | 0.45 ± 0.05 | 0.31 ± 0.04 | 0.71 ± 0.13 | 0.44 ± 0.08 | 0.64 ± 0.13 | 0.42 ± 0.06 |
