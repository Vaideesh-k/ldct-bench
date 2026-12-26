# Can small lesions be rescued after CT-Mamba, without retraining it?

26 Dec 2026, branch `research-small-lesions`. Rules fixed beforehand: docs/success_criteria_lesion_posthoc.md
(including four recorded deviations). Literature behind the methods: reports/Preserving small lesions in LDCT.md.

## Short answer

**No.** None of the three add-on methods from the literature beats plainly blending the noisy input back into
CT-Mamba's output at the same noise level. That holds on the main detectability measure and on the second
observer. The study did produce one useful finding, though:

**CT-Mamba does not destroy the small-lesion information. It hides it.** A prewhitening observer (the CHO) can still
find a 2 mm lesion in CT-Mamba's output almost as well as in the noisy input (96% of the input's d'). A human-like
observer that does not prewhiten (the NPW) keeps only 30%. The lesion's contrast is cut to 22% while the remaining
noise is low-frequency and blotchy, so the lesion is still there in principle but no longer stands out to a
human-like viewer.

## What was done

- **Data.** Mayo L067 (the only patient on this Mac), 64x64 liver patches. Slices 420-459 were used to choose
  settings (85 patches) and slices 470-530 to test (175 patches, 61 slices), with a 10-slice gap between them.
  Synthetic disc lesions of 2-10 mm at -10, -20 and -40 HU, with paired identical real quarter-dose noise.
- **Model.** Base CT-Mamba (epoch 237), frozen, run on the Mac.
- **Methods**, each with one strength knob:
  - **M1, matched-filter residual gate.** Adds back removed detail only where a lesion-sized filter finds a blob
    (method-noise idea).
  - **M2, SOS boosting.** Feeds the output back into the denoiser.
  - **M3, small learned correction.** 20k parameters, trained on the tuning slices with the signal-promoter loss
    of Lantz et al. 2024.
- **Control.** out' = (1-t)·output + t·input. Each method is compared with the blend that has the same noise std.
- **Primary measure.** Laguerre-Gauss CHO d' for 2, 3 and 4 mm lesions at -20 HU. A method wins only if the gain
  is > 0, the 95% slice-bootstrap CI excludes 0, and the gain is > 0 for at least 2 of the 3 sizes.

## Results (test slices)

| Method (setting chosen on tune) | Noise (HU) | CHO d' gain vs blend, 2 / 3 / 4 mm | 95% CI of mean | NPW d' gain | Verdict |
|---|---|---|---|---|---|
| M1 matched-filter gate (tau 5) | 29.1 | -0.005 / -0.018 / -0.001 | [-0.018, -0.000] | ~0 | not better |
| M2 SOS (rho 0.5) | 29.6 | +0.002 / +0.012 / -0.075 | [-0.045, +0.013] | negative | not better |
| M3 learned gate (lambda 0.01, k 1.5) | 29.6 | -0.005 / -0.020 / -0.016 | [-0.046, +0.030] | ~0 | not better |

The first test run, with the CHO bug described below and settings chosen with it, reached the same verdict for all
three methods (confirmatory_first_run_buggy_cho.md).

**What CT-Mamba keeps** (test, -20 HU; output / input):

| Size | Contrast kept | CHO d' kept | NPW d' kept |
|---|---|---|---|
| 2 mm | 0.22 | 0.96 | 0.30 |
| 4 mm | 0.31 | 0.86 | 0.38 |
| 10 mm | 0.54 | 0.73 | 0.56 |

Plot: plot_tradeoff_test.png (left: detectability against noise with the blending curve; middle: contrast kept;
right: the table above).

## Things that went wrong, and what was done about them

1. **M3 exaggerated lesions.** At the first setting (lambda 0.05) the learned gate made a 10 mm lesion up to 2.3x
   darker than the lesion that was inserted. The signal-promoter term rewards making dark blobs darker without
   limit. Before any test number was seen, a rule was added: contrast kept must be at most 1.1. Smaller lambdas were
   trained. This kind of overshoot would look like a "detectability gain" while actually inventing contrast, so
   anyone using this loss should check for it.
2. **Bug in the CHO, found on the test split.** The two cross-validation halves were pooled, which mixed two
   templates with different scales. As a result d' *fell* with lesion size. It is now computed per half and
   averaged; after the fix, white noise gives ideal 2.36 against CHO 2.36. Because the test split had already been
   scored, the corrected run is **not blind**. Settings were re-chosen on tune with the same rules, and both runs
   are reported. Both reach the same verdict, so the bug does not change the conclusion.
3. **The tuning gains were noise.** With the buggy CHO, M1 and SOS looked +0.07 better on tune. With the fixed CHO,
   every M1 and SOS setting loses to blending on tune too.

## What this means

- **Post-hoc fixes on a frozen CT-Mamba are not worth pursuing further.** Fixed knock-outs and band gates
  (diagnostic parts 2-3) and three published add-on methods (here) all come out level with or below blending.
  Blending is already close to the best that simple post-processing of this output can do.
- **The information is still in the output, so the problem is presentation, not erasure.** That is consistent with
  Kc & Zeng (FDA, 2024): denoisers gain PSNR without gaining CHO detectability. A fix has to change what the network
  outputs for small dark blobs, which means retraining. The candidates the literature supports are tumour-weighted
  training (already +0.07 Dice in model B) and a signal-promoter or detectability loss **with a cap on overshoot**
  (point 1). Both need the DGX.
- **For the report:** state the 2 mm result as "detectable by an ideal linear observer but not by a human-like
  one". Do not say "erased".

## Confidence and limits

- One patient (L067), who is a CT-Mamba **training** patient. Synthetic discs; pixel size assumed 0.7 mm. Base
  CT-Mamba, not the tumour-aware model B.
- The d' values are small (0.3-0.6 at 2-4 mm, -20 HU), because liver texture and correlated noise limit detection
  even in the input. The bootstrap CIs are about ±0.03-0.05. Gains smaller than that cannot be ruled out.
- The NPW is a stand-in for human readers. A reader study, or a CHO with an eye filter and internal noise, would be
  the next level of evidence.
- The corrected confirmatory run is not blind (deviation 4).
