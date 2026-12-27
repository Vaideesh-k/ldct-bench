# One-week plan: a denoiser that keeps small liver tumours, and the dose it needs

**Dates:** Sun 27 Dec 2026 to Sat 2 Jan 2027. **Your time:** 4 hours a day. Claude runs compute in between.
**Branch:** `research-small-lesions`. **Status:** draft for you and Prof. Mishra to agree on before any GPU
time is spent.

---

## 1. The question

> **For liver tumours of a given size and contrast, which denoiser design keeps them findable at the lowest
> dose, and what is that dose?**

The search for a better model and the dose escalation are one study:

1. Build a denoiser from components that each target one clue separating a small tumour from noise (section 4).
2. Test it at quarter dose. If it does not reach the target, test the same models at 35%, 50% and 75% dose.
3. Report the **minimum dose at which each model finds small tumours as well as full dose does**.

This design always ends with a reportable result. Either a model works at low dose (a method result), or we
learn which dose each model needs (a dose-finding result, clinically useful either way).

## 2. Targets, fixed before anything runs

These go into `docs/success_criteria_small_lesion.md` and are committed on Day 1, before any result.

- **"Small tumour"**: a LiTS tumour component of **3-10 mm** (equivalent diameter). Components under 3 mm are
  excluded: most are 1-voxel annotation fragments (17 of 240 in the fresh set), and lesions under about 2-3 mm
  are near the limit of clinical CT anyway. All-component numbers are still reported as a secondary result.
- **"Finds small tumours properly" at a dose level** means all three hold:
  1. 3-10 mm detection rate **>= full-dose rate minus 5 percentage points** (lower 95% CI bound, patient bootstrap);
  2. false positives per patient **<= full dose + 0.25**;
  3. Mayo L506 PSNR **no worse than CT-Mamba at that dose minus 0.3 dB** (image quality kept).
- **Primary model comparison:** per-tumour Dice on 3-10 mm tumours, paired patient bootstrap, against model B
  (our tumour-aware CT-Mamba) at the same dose.
- **Data discipline:** components and settings are chosen on **validation patients only**. The locked LiTS
  test patients (fresh set, 10 patients) are scored **once per final model per dose**. Mayo L506 stays locked.
- **Synthetic-lesion check (Mac):** CHO and NPW detectability with paired noise (the protocol from
  results/lesion_posthoc), against the blend control at matched noise. Contrast kept must be <= 1.1 (no
  invented contrast).

## 3. Literature review

Two parts. Part A is the project's existing review (docs/paper/main.tex, section "Literature Review"). Part B
condenses the small-lesion review (reports/Preserving small lesions in LDCT.md, with full links there).

### A. Low-dose CT denoisers and task-based evaluation (from the project paper)
- **RED-CNN** (Chen et al. 2017): residual encoder-decoder CNN for LDCT.
- **CTformer** (Wang et al., Phys Med Biol 2023): convolution-free Token2Token dilated vision transformer on overlapping
  patches. *Our best baseline on tumour Dice (0.416, extended set).*
- **CoreDiff** (Gao et al., IEEE TMI 2023): generalised (cold) diffusion that starts from the low-dose image and
  uses **neighbouring slices as context**. It gave the most accurate lesion HU among its comparators.
- **CT-Mamba** (Li et al., Comput Med Imaging Graph 2025): convolutions + Mamba state-space blocks + a noise-power-spectrum loss. Best PSNR of the
  three on Mayo L506.
- **Task-based evaluation:** the Mayo 2016 challenge was judged by radiologists detecting liver lesions, but most
  later papers report only PSNR/SSIM. We use an automatic reader: nnU-Net trained on LiTS.
- **Gap:** denoisers are compared almost only on image scores, and none uses tumour information in training.

### B. Small lesions under DL denoising (from the small-lesion review)
**Evidence that the problem is real:**
- **Jensen et al., Radiology 2022:** a 65%-reduced-dose DL reconstruction had *higher* lesion CNR but found only
  **47 of 65 metastases of 5 mm or smaller, against 63 of 65** at standard dose. Larger lesions were preserved.
- **McCollough et al., Med Phys 2017 (Mayo challenge):** of 22 denoisers, only 2 matched full dose in reader
  detection.
- **Solomon et al., Med Phys 2020:** commercial DL kept high-contrast sharpness but lost **up to 36%** of
  low-contrast resolution. The blurring depends on contrast.
- **Kc & Zeng (FDA) 2024:** denoisers gained 2.4-3.8 dB PSNR on Mayo data but **no CHO detectability** for a
  3 mm insert.
- **Li et al., IEEE TMI 2021:** deeper MSE denoisers improve RMSE/SSIM while ideal-observer efficiency *falls*,
  fastest for the smallest signals.
- **Positive studies** (Njolstad 2022; Lyu, Eur Radiol 2023) only cover moderate dose cuts and lesions >= 4-8 mm.
  Together with the negative studies they mark where DL denoising stops being safe, and quarter dose with
  2-10 mm lesions is beyond that edge.

**How to measure it:**
- **LG-CHO** (FDA LCD-CT tool, about 200 lesion-present/absent pairs); validated against human readers at
  **R = 0.97** for FBP/IR (Yu et al., Med Phys 2017), not yet for DL. Insert lesions **before** denoising, use
  paired noise, and report a non-prewhitening observer as well (closer to a human eye).

**What might fix it:**
- **Signal-promoter loss** (Lantz et al. 2024): rewards the network's response to inserted signals. Detection AUC
  went from 0.53 to above the add-back ceiling (~0.80) at matched MSE. *Our test: without a cap it invents
  contrast (up to 2.3x).*
- **Hybrid observer losses** (Li, Li & Anastasio 2022; Han et al. 2021; DEMIST in SPECT, 2024): fine-tune with a
  detection term.
- **Uncertainty-guided fusion** (Gong et al., Mayo, SPIE 2025): +0.04-0.10 localisation AUC on inserted liver
  metastases, but compared with raw DL output, not a tuned blend.
- **Method noise / residual re-injection** (Buades 2005; SOS boosting, Romano & Elad 2015). *Our test: does not
  beat the blend.*
- **GAN losses** can shrink lesions; learned priors can hallucinate (Bhadra et al., TMI 2021). Any generative
  component must be checked for invented lesions.

**What our own work adds** (results/diagnostic, results/lesion_posthoc):
- size-selective suppression inside CT-Mamba, present even without noise;
- three branches that actively cancel small blobs;
- "hidden, not erased": CHO keeps 96% of 2 mm detectability but NPW only 30%;
- six post-hoc fixes that do not beat blending;
- simple tumour-aware training that restores full-dose tumour detection on LiTS.

## 4. Components to combine, one hypothesis each

Each component targets one clue for telling a small tumour from noise. Each is tested by **switching it off**
(ablation), so the paper can say what each part contributes.

| Clue | Component | Hypothesis | Source architecture |
|---|---|---|---|
| 1. Lesion-to-noise ratio | **Noise-map input**: local noise level fed as an extra channel | the network shrinks less where a blob stands out from local noise | FFDNet-style conditioning |
| 2. Shape | **Segmentation head** trained on tumour masks (joint denoise + segment) | learning tumour shape stops the denoiser treating round blobs as noise | multi-task; our nnU-Net reader |
| 2. Shape (alt.) | **Diffusion-style refinement** | a generative prior keeps lesion texture instead of averaging it away | CoreDiff (cold diffusion) |
| 3. Slice consistency | **3-5-slice input** | real tumours repeat across slices, noise does not | CoreDiff context; 2.5D |
| 4. Context | **Long-range backbone** | knowing it is liver and not a vessel | CTformer (best baseline Dice) or CT-Mamba |
| Training | **Tumour-weighted loss + 30% tumour-centred patches** (model B recipe) **+ capped signal-promoter** with inserted 3-10 mm lesions | reward keeping lesion contrast, but never above the true value | model B; Lantz 2024 + overshoot cap |

**Main candidate (model S):** CT-Mamba (or CTformer) backbone + 3-slice input + noise map + segmentation head,
trained with the model B recipe + capped signal promoter. **Variant S-D:** the same with CoreDiff-style
refinement, run only if time allows, since diffusion is slow.

**Dose handling:** train **once on mixed doses** (25-75%, dose given as an input), not once per dose. Low dose
is simulated on LiTS with the existing per-patient calibrated pipeline. Half dose is just a different target
noise level.

## 5. Day-by-day plan (4 h/day for you)

"You" = Vaideesh. "Claude" = runs and writes code between sessions. Most GPU steps need the **DGX** (campus
network / VPN).

### Day 1, Sun 27 Dec: agree the plan, fix the rules
- **You (4 h):** read this plan and section 3 (1.5 h). Write 2-3 ideas of your own into section 7 (1 h). Send a
  short message to Prof. Mishra with the question, targets and dose design (0.5 h). Check DGX access (1 h).
- **Claude:** write `docs/success_criteria_small_lesion.md` from section 2 and commit it. Recompute the existing
  LiTS detection results with the 3 mm rule from saved per-tumour data (no GPU) to get the baseline for every
  model.
- **Decision at end of day:** final targets and dose levels agreed.

### Day 2, Mon 28 Dec: build the dose ladder and baselines at every dose
- **You (4 h):** look at sample images at 25/35/50/75% dose (1 h): does half dose "look" right? Pick 20
  validation patients from LiTS volumes not used in any test set (1 h). Read CoreDiff and CTformer papers'
  method sections (2 h).
- **Claude (DGX):** simulate LiTS at 35/50/75% dose for validation and fresh-test patients. Run the existing
  models (CT-Mamba, CTformer, CoreDiff, model B) on all doses, **validation only**. nnU-Net detection with the
  3 mm rule.
- **Output:** "detection vs dose" curves for existing models on validation. This is the first paper figure.

### Day 3, Tue 29 Dec: implement model S and its ablations
- **You (4 h):** review the model S code with Claude (2 h). Decide the segmentation-head design (shared encoder
  vs separate) (1 h). Draft the paper's introduction (1 h).
- **Claude:** code model S (3-slice input, noise map, segmentation head, capped signal promoter, lesion
  insertion into clean LiTS before low-dose simulation). Unit tests: batches identical to model B except the
  tested component. Submit training: S full + 3 ablations (no slices / no noise map / no seg head), mixed dose,
  same budget as model B.

### Day 4, Wed 30 Dec: training runs; Mac experiments in parallel
- **You (4 h):** write Methods (2 h). Prepare a 2-3 reader mini study: 40 patches, half with a lesion, at full,
  half and quarter dose, CT-Mamba vs model B (2 h). Readers can be teammates.
- **Claude (Mac):** 3D-lesion multi-slice experiment on L067 (does slice consistency beat the blend at matched
  noise?) and the dose-ladder CHO/NPW study on L067 (synthetic lesions, 25-100% dose, with and without
  CT-Mamba).
- **Check:** training curves healthy; no overshoot on validation inserts.

### Day 5, Thu 31 Dec: validation results, choose final models
- **You (4 h):** look at validation results with Claude (1.5 h). Run the reader mini study with 2-3 people
  (1.5 h). Pick the figures for the paper (1 h).
- **Claude:** score S and ablations on validation at every dose. Choose the final configuration by the Day-1
  rule (validation only). If S fails at quarter dose on validation, the dose escalation is already in the curves.

### Day 6, Fri 1 Jan: the one locked test run
- **You (2-4 h, holiday):** sanity-check the test outputs with Claude (1 h). Write Results (rest).
- **Claude:** run final models once on the locked fresh test set at all doses, plus Mayo L506. Pre-registered
  statistics. Report the minimum passing dose for each model. Figures.

### Day 7, Sat 2 Jan: write up
- **You (4 h):** finish Results and Discussion, write Limitations honestly, read the whole draft.
- **Claude:** assemble the paper (LaTeX), tables, figures, reproducibility appendix. Update PROGRESS.md and
  MORNING_REPORT.md, then commit and push.
- **Output:** a full draft to send to Prof. Mishra.

## 6. Risks and fallbacks

| Risk | Fallback |
|---|---|
| DGX unreachable | Days 2-6 shift; the Mac experiments (L067 dose ladder, 3D lesions) still give a smaller paper |
| GPU queue too slow for 4 trainings | train S full + 1 ablation (no seg head) first; others later |
| Model S does not beat model B | still report the dose-finding curves + "hidden, not erased" mechanism; that is the paper |
| Diffusion too slow | drop S-D, mention as future work |
| Overshoot or false alarms rise | the cap and FP target catch it; report it |
| One week is tight | priority: dose curves for existing models (Day 2) > model S > ablations > reader study |

## 7. Your ideas

Space for your own ideas. For each one, write the clue it targets and how we would test it against the blend or
model B.

- 
- 
- 

## 8. What the paper will claim (if things go as planned)

1. Dose-detectability curves: how much dose each denoiser needs to keep 3-10 mm liver tumours findable on real
   LiTS tumours, not only phantoms.
2. Mechanism: CT-Mamba suppresses small blobs size-selectively in specific branches, and hides them
   (detectable for a CHO, not for a human-like observer) rather than erasing them.
3. Method: whether components targeting slice consistency, shape and local noise, with capped lesion-aware
   training, lower the required dose, and which component matters (ablations).
4. Honest negatives: post-hoc fixes do not beat blending; the uncapped signal promoter invents contrast.

**Limits to state:** simulated low dose on LiTS (image-domain Mayo noise for L067 experiments), synthetic lesions
for the observer studies, a tiny reader study, a single test centre mix (LiTS).
