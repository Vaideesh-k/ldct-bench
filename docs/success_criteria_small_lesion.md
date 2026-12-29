# Pre-registration: small liver tumours, denoisers and dose (study of 29 Dec 2026 onwards)

Written 29 Dec 2026 on branch `research-small-lesions`, BEFORE any result of the experiments below.
Not changed afterwards; later changes go under "Deviations" at the bottom, with the reason and
whether results had been seen. Plan: `docs/plan_small_lesion_week.md`.

## Questions
1. **Dose:** how low can the dose go before small liver tumours are missed, with and without a
   denoiser?
2. **Model:** does a denoiser built for small lesions (model S, plan section 4) keep more small tumours
   than model B (our tumour-aware CT-Mamba) at the same dose?
3. **Why model B works:** is model B's gain from the tumour-weighted loss, or only from fine-tuning on
   LiTS data (the comparison not yet run)?

## What was already seen (disclosed)
- LiTS detection of all existing models on the main, extended and fresh sets (dgx_results/detect_*.json),
  including the 3-10 mm recount of 29 Dec: fresh set, 113 tumours of 3-10 mm, found 38 at full dose,
  33 at quarter dose, 42 with model B (paired: 37 both, 5 only B, 1 only full; sign test p = 0.22).
- So the fresh set is **no longer blind** for these models. Its role from now on: the final test for
  NEW models (model S, model B without tumour weighting, the new tumour finder) and NEW dose levels,
  each scored once. Old-model numbers on it are reported as already known.
- Mayo L067 synthetic-lesion results at quarter dose (results/lesion_posthoc/).

## Definitions
- **Small tumour:** a LiTS tumour component (26-connectivity) with equivalent-sphere diameter
  **3 to < 10 mm**. Components < 3 mm are excluded from the primary analysis (mostly 1-voxel annotation
  fragments; at or below the limit of clinical CT). All-component results are reported as secondary.
- **Detected:** any voxel overlap with the prediction (as before, scripts/detect_eval.py). A stricter
  rule (overlap fraction >= 0.1) is reported as secondary.
- **False positive:** a predicted component that overlaps no ground-truth tumour; per patient.
- **Dose levels:** 10, 15, 25, 35, 50, 75, 100 % of the original scan. On Mayo: noise scaled from the
  paired quarter-dose data, image = full + k (quarter - full), k = sqrt((1/alpha - 1) / 3) (Mayo's
  quarter dose = full dose + added noise of variance 3x the full-dose noise). Below 25 % (k > 1) this is
  an extrapolation and is labelled as such. On LiTS: projection-domain simulation as before, calibrated
  per patient.

## Primary end points
- **E1, dose (LiTS):** for each model, the **minimum passing dose** = the lowest dose at which all of:
  1. non-inferiority of 3-10 mm detection against the full-dose images: the lower 95 % bound of
     (model rate - full-dose rate) >= **-5 percentage points** (paired patient bootstrap, 2000
     resamples, seed 0);
  2. false positives per patient <= full dose + 0.25;
  3. Mayo L506 PSNR >= CT-Mamba at the same dose - 0.3 dB.
- **E2, model S vs model B:** per-tumour Dice on 3-10 mm tumours at each dose, paired patient bootstrap,
  two-sided p < 0.05. Win = significantly higher Dice at quarter dose AND no loss on E1.
- **E3, tumour weighting:** model B vs "model B without tumour weighting" (same data, patches, iterations,
  seed; tumour weight 1, no tumour-centred patches), per-tumour Dice on 3-10 mm tumours, paired patient
  bootstrap, two-sided p < 0.05.
- **Tumour finder:** every E1-E3 result is reported with BOTH the existing nnU-Net (41 patients,
  250 epochs, fold 0) and a stronger one (nnU-Net default 1000 epochs, 5-fold ensemble, and ResEnc-L
  if it fits), trained only on training patients. A claim counts as confirmed only if it holds with
  the stronger finder; disagreement is reported.

## Mac study: dose ladder on Mayo L067 (synthetic lesions)
- Patches: the 260 patches of results/lesion_posthoc (slices 420-459 and 470-530), every second one
  in sorted order (131), fixed before running. Lesions as before (soft disc, 0.7 mm pixels assumed),
  sizes 2, 3, 4, 6, 8, 10 mm, contrasts -20 and -40 HU, inserted after the noise (as in the earlier
  study). The same noise realisation, scaled, is used at every dose (paired across doses).
- Images per dose: noisy input and CT-Mamba output (dgx_results/best_from11.pth).
- Measures per dose, size and contrast: LG-CHO and NPW d' and AUC (2-fold CV by patch, per-fold mean),
  contrast kept, noise std; 95 % slice-cluster bootstrap CIs.
- **Read-outs (descriptive, no win/lose):**
  - d' vs dose curves, input vs CT-Mamba, for each observer;
  - **minimum dose for NPW AUC >= 0.80** (d' >= 1.19) per size and contrast, input vs CT-Mamba;
  - **equivalent dose:** the input dose whose NPW d' equals CT-Mamba's NPW d' at 25 % dose (if
    CT-Mamba's is lower than the input's at 25 %, the denoiser costs dose for a human-like viewer).
- Limits stated: one patient (a CT-Mamba training patient), synthetic lesions, model observers,
  image-domain noise scaling.

## Data discipline
- Settings and model choices: LiTS validation patients only (not in any test set), chosen in the plan.
- Locked: Mayo L506; LiTS fresh-set patients for every new model and dose (scored once each).
- No result of a test run is used to change a setting; if it happens, it is a deviation.

## Deviations
(none yet)
