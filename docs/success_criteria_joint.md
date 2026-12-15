# Success criteria for the joint model (fixed BEFORE it is trained)

Written 15 Dec 2026, branch `final-week`, before `ct_mamba_joint` was trained or scored. Not changed
after results come in.

## Why this model
The two refiners (20 Nov) were trained with the tumour-aware recipe but sat on a **frozen** CT-Mamba,
which still smooths faint tumours away; they did not beat the control (CT-Mamba itself fine-tuned
with the recipe). The 2.5D refiner had the best image scores of all models (neighbouring slices add
real information). The joint model tests whether an architecture change helps once CT-Mamba is no
longer frozen:

**joint model = CT-Mamba (unfrozen) + the 2.5D refiner U-Net, trained end to end** (ldct/models/
ct_mamba_joint.py). Input: noisy slices z-1, z, z+1; CT-Mamba denoises slice z; the refiner gets
[z-1, z, z+1, CT-Mamba output] and adds a correction (zero-initialised, so at iteration 0 the joint
model is exactly CT-Mamba).

**Everything else is the control's setup** (configs/tumour_train.yaml, mode `joint`): CT-Mamba
initialised from `runs/ct_mamba/best_from11.pth`, refiner from scratch; 50 % Mayo / 50 % LiTS train
patients, 30 % tumour-centred LiTS patches, the identical patch draws (same seed, same index -> same
patch; checked in tests/check_joint.py), 64 x 64^2 pixels per step, 30,000 iterations, AdamW 2e-4 ->
1e-6 cosine, loss mean|e| + 4 mean(mask |e|) on the final output, checkpoint = lowest 1000-iteration
training-window loss. So joint minus control measures the architecture, at an equal training budget.
Inference: 64x64 tiles, stride 32, like CT-Mamba.

## Test data
- **Primary: `lits_fresh`** (10 patients, 240 tumours, 137 under 10 mm), as for the edge model. It
  was seen when the control was chosen as the final model, which is a disadvantage to the joint model
  only if anything (the control is the bar).
- Mayo L506 for image quality.
- Secondary, reported: the locked 10 patients (`lits`) and the 20-patient set (`lits_ext`).
- Same nnU-Net, scorer, window (-160..240 HU), bootstrap (10,000, seed 0). Re-made test inputs must
  match the stored simulation (checked in slurm/joint_pipeline.sbatch).

## The joint model WINS (replaces the control as the proposed model) only if ALL hold
| | criterion | rule |
|---|---|---|
| a | image quality on Mayo kept | L506 mean PSNR >= 29.42 dB (CT-Mamba) |
| b | better image quality on LiTS than every baseline | lits_fresh mean PSNR > the best of CT-Mamba / CTformer / CoreDiff |
| c | better tumour Dice than every baseline | lits_fresh per-tumour Dice > the best baseline's, paired Wilcoxon p < 0.05 AND paired bootstrap 95% CI excludes 0 |
| d | the architecture adds to the recipe | lits_fresh per-tumour Dice > the control's, same significance test |

If a-c pass and d is not significant in either direction, the result is reported as **"equal to the
control on tumours"** (the architecture neither helps nor hurts) and the control stays the final model.
If the joint model is significantly below the control, that is reported as such.

Reported, not criteria: detection counts, tumours under 10 mm, false positives per patient, Dice
under 10 mm, per-patient Dice, the secondary sets, parameters and seconds per slice.
Masks are used only in the training loss; the joint model sees only images at test time.
