# Pre-registration: post-hoc lesion-preserving methods for CT-Mamba (Mac study)

Written 26 Dec 2026 on branch `research-small-lesions`, BEFORE any of the methods below was run on
the test patches. Not changed after test results come in; any later change is listed under
"Deviations" at the bottom with its reason.

## Question
Can a method added AFTER the trained CT-Mamba (no retraining of CT-Mamba) keep small, low-contrast
liver lesions better than simply blending the output with the noisy input, at the same noise cost?

Background: diagnostic parts 1-3 (branch `diagnostic`) showed CT-Mamba keeps 20 % of a 2 mm, -20 HU
lesion's contrast; fixed knock-outs and fixed band gates were at most +0.02 better than blending.
The literature review (`reports/Preserving small lesions in LDCT.md`) says only content-aware
methods can beat blending: (i) a training loss that rewards keeping inserted signals (signal
promoter, Lantz et al. 2024; needs retraining, so the DGX), (ii) adding the removed residual back
only where a lesion-sized matched filter finds structure, (iii) uncertainty-guided fusion,
(iv) a small learned gate trained with inserted lesions. This study tests what fits on the Mac.

## Data (Mayo L067 only; L506 is never touched; DGX unreachable)
- Paired full / quarter dose slices of L067 (training patient of CT-Mamba: a limitation, stated).
- Real noise = quarter minus full dose at the same place. Lesion-present A = quarter + lesion,
  lesion-absent B = quarter, identical noise.
- Lesion: soft-edged disc at the patch centre (same profile as the diagnostic), pixel 0.7 mm
  ASSUMED. Sizes 2, 3, 4, 6, 8, 10 mm; contrasts -10, -20, -40 HU.
- Patches 64 x 64 inside the liver: full-dose mean 100-170 HU, std < 45 HU, left image half.
- **Split by slice, fixed before running:**
  - tune / fit: slices 420-459 (thresholds, scales, the learned gate's training);
  - gap: 460-469 unused;
  - **test: slices 470-530**, used once, after all choices are frozen.
  - Within each set, patches do not overlap (centres >= 64 px apart in-plane), fixed seed 0.

## Methods (each with ONE strength knob, swept)
- **M0** CT-Mamba output. **Control: blend** out_t = (1-t) out + t * input, t = 0..1 step 0.05.
- **M1 matched-filter residual gate (training-free).** Residual r = input - out. For blob scales
  sigma in {0.7, 1.1, 1.6, 2.4, 3.5} px (matched to 2-10 mm discs) compute z_sigma = (G_sigma * r)
  normalised by its noise std measured on lesion-free TUNE patches. Gate g = max over sigma of
  sigmoid((|z_sigma| - tau) / 0.5) (two-sided: no dark-lesion prior). Output = out + g * (G_s * r),
  where G_s smooths the residual at the gate's winning scale. Knob: tau.
- **M2 SOS boosting** (Romano & Elad 2015): out2 = f(input + rho * out) - rho * out. Knob rho in
  {0.25, 0.5, 0.75, 1.0}. (2 CT-Mamba passes.)
- **M3 small learned gate** (only if time allows): < 50k-parameter CNN on [input, out, r], output a
  correction added to out; trained on TUNE slices with random inserted lesions, loss = MSE to
  (full + lesion) + lambda * signal-promoter term; knob: a scalar on the correction.

## Metrics on the TEST patches
1. Contrast kept = mean over the disc of (out(A) - out(B)) / inserted contrast, per size x contrast.
2. **Detectability**: Laguerre-Gauss channelized Hotelling observer (10 channels, width matched
   to the lesion size), signal known exactly at the centre; d' and AUC from A vs B images,
   two-fold cross-validation over patches (template trained on one half, tested on the other),
   averaged over the two folds. Also non-prewhitening matched filter d'.
3. Noise cost: std (HU) of out(B) - full in lesion-free patches; PSNR of out(B) vs full
   (-160..240 HU window).
4. False structure: fraction of lesion-free pixels where the M1 gate is > 0.5.

## Pre-registered comparison and success rule
For each method setting, find the blend weight t with the same noise std (linear interpolation on
the blend curve). A method is **better than blending** if, at matched noise, its CHO d' for the
primary condition (**2, 3 and 4 mm at -20 HU**, averaged) is higher than the blend's AND the paired
bootstrap 95 % CI of the difference (2000 resamples of test SLICES, all patches of a slice
together, seed 0) excludes 0, AND it is
higher for at least 2 of the 3 sizes separately. The setting is chosen on the TUNE slices
(largest d' gain at matched noise); only that one setting is scored on TEST as the confirmatory
result. All other settings are reported as exploratory.

## What this can and cannot show
- Can show: whether a content-aware post-hoc step beats blending on this model and patient.
- Cannot show: performance on real tumours, other patients, or a retrained network. A positive
  result must be confirmed on LiTS real tumours with model B on the DGX before any claim.

## Deviations
- 26 Dec, before any test result: M2 (SOS) uses rho in {0.5, 1.0} only and is run only for the
  lesion-absent image and the primary conditions (2, 3, 4 mm at -20 HU), to keep the Mac run
  under ~3 h (CT-Mamba costs 1.5 s per patch on the M1; a faster chunked scan was tried and gave
  identical outputs but no speed-up, so it was dropped).
- 26 Dec, before any test result: the CHO / NPW signal template is estimated from the paired
  differences A - B of the training fold (identical noise cancels). With unpaired estimation the
  NPW template is dominated by noise at n = 85-175 (checked on white noise: NPW d' 0.64 vs ideal 2.36;
  paired: 2.38).

## Settings chosen on the tune split (recorded 26 Dec 2026, before any test result was computed)

Rule: largest mean primary CHO d' gain over blending at matched noise, on tune.

| Method | Chosen setting | Tune primary d' gain | Tune noise std (HU) |
|---|---|---|---|
| M1 matched-filter gate | tau = 1.0 | +0.075 | 39.5 |
| M2 SOS | rho = 1.0 | +0.065 | 31.7 |
| M3 learned gate | lambda = 0.05, k = 1.5 (knob 6.5) | +0.076 (on its own training data, biased upward) | 37.6 |

Notes:
- M3 with lambda = 0 (plain MSE, no signal promoter) learned almost no correction (noise 30.8 HU, d' unchanged), so it is reported as an ablation only.
- The tune gains are about the size of the d' estimation noise at n = 85 (d' is not even monotonic in lesion size on tune), so only the test result with its slice bootstrap counts.

### Deviation 3 (recorded before any test result): M3 overshoot
On tune, M3 with lambda = 0.05 amplifies lesions beyond the inserted contrast (kept 1.7 for 10 mm at -20 HU
at k = 1, 2.3 at k = 1.5): the linear signal-promoter term rewards making dark blobs darker. A method that
changes lesion HU this way is not acceptable even if d' rises. Added rule, applied on tune: a setting is
eligible only if contrast kept <= 1.1 for every size and contrast. Smaller lambdas (0.01, 0.02) are trained on
tune and the eligible M3 setting with the largest primary d' gain is chosen. The lambda = 0.05 choice above is
withdrawn. M1 and SOS are unaffected (M1 kept <= 0.8; SOS kept < 0.35).
- Result of deviation 3 on tune (knob = lambda*1000 + k): eligible settings are lambda 0 (all k; no measurable
  effect), lambda 0.01 with k <= 2 and lambda 0.02 with k = 0.5. Largest primary d' gain among them:
  **lambda 0.02, k 0.5 (knob 20.5): +0.019, noise 31.0 HU, max kept 0.91.** This is the M3 setting for the test.
  Final test settings: M1 tau 1.0, M2 rho 1.0, M3 knob 20.5.

### Deviation 4: CHO bug found on the test split (26 Dec 2026, AFTER the first test run)
The first confirmatory run (all three methods NOT better than blending) exposed a bug: `observers.cho` pooled
the test statistics of the two cross-validation folds, which use two different templates (different scale and
offset), inflating the variance. Symptom: d' fell with lesion size (test, unprocessed input: 10 mm 0.35 vs
3 mm 0.54) while the NPW and contrast kept rose. Fix: d' and AUC are computed per fold and averaged (NPW
changed the same way; its two templates are nearly identical so it was barely affected). The bootstrap now
keeps every copy of a patch in its original fold. White-noise check after the fix: ideal 2.36, NPW 2.40,
CHO 2.36.
Because the test split had already been scored once, the rerun below is NOT blind. To limit the damage the
settings are re-chosen on tune with the SAME rules (largest primary CHO d' gain; M3 kept <= 1.1), without
looking at test numbers for the new settings, and the first run's result is reported alongside.
Corrected-tune choices: M1 tau = 5.0 (gain -0.007; every tau loses to blending), M2 rho = 0.5 (gain -0.026;
both rho lose), M3 knob 11.5 = lambda 0.01, k 1.5 (gain +0.011, max kept 0.98).
