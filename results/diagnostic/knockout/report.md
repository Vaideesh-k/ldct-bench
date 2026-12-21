# Which parts of CT-Mamba cause small liver tumours to be lost? Knock-out tests

*Part 2 of the CT-Mamba diagnostic (branch `diagnostic`). Part 1 is `results/diagnostic/report.md`.
All tables: `summary.md` in this folder. Code: `ldct/diagnostic/knockout.py`, `scripts/knockout_run.py`,
`scripts/knockout_report.py`.*

**Read this first.** Every test here switches off or swaps a part of the **already trained** CT-Mamba
(base model, epoch 237) without retraining it. That shows which parts are *involved* in losing a
small tumour. It does **not** show what a network built or retrained without that part would do: the
rest of the network was trained to work with the part we removed.

## What was done, and why

1. **Same setup as part 1.** Same model, loaded the same way, running on this Mac with the
   pure-PyTorch scan; same liver patches, real noise pairs and tumour discs. To keep the run near an
   hour, we used **20 of the 44 patches** (fixed seed 0) and one contrast: **−20 HU**. Sizes were 2, 4, 6,
   10 and 15 mm with real noise, plus the no-noise control at 2 and 10 mm. The no-tumour images (B
   and B0) were run **once per patch per variant**, not once per size. The total run took 4,304 s
   (72 min) for 20 patches × 19 variants × 9 images.
2. **Sanity check (passed).** With nothing switched off, every number matches part 1 for the same
   patches: output contrast to within 4.5 × 10⁻⁶ (140 comparisons) and stage footprints to within
   0.01 % (2,380 comparisons). Rebuilding the output from the branch outputs, which N1–N4 rely on,
   reproduces the full forward pass exactly (difference 0.0).
3. **Part 1: inside the low-frequency branch (Net_low).** Net_low splits its 32 input channels in two.
   Channels 0–15 go through an FFT path and channels 16–31 through a "ResNet" path. Their outputs are
   joined and passed through Net_low's own multi-scale Mamba block. We measured the tumour at every
   one of these steps, the same way as inside Net_H in part 1.
4. **Knock-outs.** Inside each multi-scale block, the three scales (32×32, 16×16, 8×8) are merged by a
   conv block. We changed them exactly where they enter the merge:
   K1 zeroes the 8×8 scale, K2 zeroes the 16×16 scale, K3 zeroes both, and K4 ("no vote") replaces
   both coarse scales with copies of the fine one. Each was applied in four places: H+V branches,
   H+V+D branches, Net_low's block, and everywhere. K5 zeroes Net_low's FFT path output, or
   separately its ResNet path output.
5. **Necessity (N1–N4).** In the run with the tumour, we replaced one branch's output with the same
   branch's output from the run without it. That branch then "never saw" the tumour, and the change
   in output contrast tells us what that branch does with the tumour.
6. **A fair control.** Switching parts off can keep more tumour simply because the model denoises
   less. So each knock-out is compared with plain blending, out' = (1 − t)·output + t·input, at the
   **same PSNR cost, patch by patch**. It counts as *selective* only if it keeps more contrast than
   blending by more than 2 standard errors, in at least 16 of the 20 patches.

How things are measured: **kept** is the output's HU change inside the tumour divided by the inserted
HU. **PSNR cost** is measured on the no-tumour output against full dose, in a −160…240 HU window.

## Findings

### 1. No knock-out recovers 2 mm tumours better than simply blending the noisy input back in

The unmodified model keeps **20 %** of a 2 mm tumour's contrast (4 mm: 28 %, 15 mm: 66 %). Blending
in 10 % of the input raises the 2 mm figure to 28 %, for a cost of 0.15 dB. Blending in 20 % raises it to
36 %, for 0.56 dB.

| knock-out (where) | 2 mm kept | 4 mm kept | PSNR cost | 2 mm margin vs blending | 4 mm margin vs blending |
|---|---|---|---|---|---|
| none (unmodified) | 0.20 | 0.28 | 0 | — | — |
| K5: Net_low ResNet path off | **0.35** | **0.57** | 0.44 dB | +0.01 (14/20 patches), not selective | **+0.16 (18/20), selective** |
| K2: 16×16 scale off, everywhere | 0.25 | 0.47 | 0.21 dB | −0.04 | **+0.10 (18/20), selective** |
| K2: 16×16 scale off, Net_low only | 0.24 | 0.41 | 0.10 dB | −0.01 | +0.07 (17/20), selective |
| K2: 16×16 scale off, H+V | 0.21 | 0.35 | 0.06 dB | −0.02 | +0.03 (18/20), selective but tiny |
| K3: both coarse scales off, H+V | 0.21 | 0.34 | 0.11 dB | −0.05 | +0.01, not selective |
| K4: "no vote", H+V | 0.19 | 0.35 | 0.42 dB | −0.14 | −0.06, worse than blending |
| K1: 8×8 scale off, H+V | 0.20 | 0.28 | 0.00 dB | no effect at all | no effect at all |
| K5: Net_low FFT path off | 0.20 | 0.29 | 0.00 dB | no effect at all | no effect at all |
| K1, K3 or K4 inside Net_low | −0.10 to −0.43 | | 4.1–6.1 dB | **breaks the model**: image quality collapses and the tumour is inverted | |

- **2 mm:** nothing beats blending. The best case, Net_low's ResNet path off, keeps 0.35, while
  blending keeps 0.34 at the same cost. That only means "denoise less". Its noise std also rises from
  13.8 to 19.2 HU.
- **4 mm and larger:** removing the 16×16 scale, or Net_low's ResNet path, *is* selective. It keeps
  0.07–0.16 more contrast than blending at the same cost. So for 4–10 mm tumours, part of the loss is
  tied to specific parts of the network.
- **The D branch does nothing here.** Results for "H+V" and "H+V+D" are identical to 2 decimals,
  and so are the N4 swap results.
- **The 8×8 scale in H and V does nothing**: switching it off changes no number.
- **Net_low depends heavily on its coarse scales.** Switching them off costs 4–6 dB and turns dark
  tumours bright. Those variants say nothing about tumours; they just break the image.

### 2. The branches do not "drop" the tumour: they use it to cancel it

This was the clearest result. In the N1–N4 swaps, taking the tumour out of any one branch made
the output keep **more** of the tumour, never less:

| branch that no longer sees the tumour | 2 mm | 4 mm | 6 mm | 10 mm | 15 mm |
|---|---|---|---|---|---|
| Net_low (low-frequency) | +0.14 (+71 %) | +0.28 | +0.32 | +0.26 | +0.20 (+31 %) |
| Net_H | +0.10 (+48 %) | +0.11 | +0.10 | +0.07 | +0.05 (+8 %) |
| Net_V | +0.12 (+62 %) | +0.13 | +0.11 | +0.06 | +0.04 (+6 %) |
| Net_D | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

*(Change in contrast kept, mean over 20 patches, −20 HU, real noise. In brackets: relative to what the
unmodified model keeps. The no-noise control points the same way, e.g. Net_low +0.13 at 2 mm.)*

In plain words: the tumour reaches the output only through the model's input shortcut
(output = input + correction). Each branch responds to the tumour, and that response ends up in the
correction **with the opposite sign**, wiping part of the tumour out as if it were noise.

- **Net_low cancels the most at every size.** Its effect is largest for 4–10 mm tumours.
- **Net_H and Net_V are the size-selective ones.** They wipe out about half of what is left of a
  2 mm tumour, but under a tenth of a 15 mm one.

This matches part 1's finding that the final correction (PFFN) removes most of a small tumour.

### 3. Inside Net_low, nothing ever separates a 2 mm tumour from noise

The scale-free measure is the tumour-to-noise ratio (TNR). It is the tumour's footprint divided by the
noise's footprint at the same stage, measured the same paired way. Higher means the stage tells the
tumour apart from noise better.

| stage in Net_low | 2 mm | 6 mm | 15 mm |
|---|---|---|---|
| Net_low input (cA) | 0.12 | 0.25 | 0.34 |
| after FFT path / ResNet path (joined) | 0.14 | 0.27 | 0.31 |
| after ResBlock, first CZSS, 32×32 scale | 0.13–0.14 | 0.27–0.30 | 0.25–0.31 |
| **16×16 scale** | **0.14** | **0.57** | **0.78** |
| 8×8 scale | 0.04 | 0.24 | 0.41 |
| merge conv block | 0.19 | 0.63 | 0.79 |
| final CZSS = Net_low output | 0.13 | 0.44 | 0.55 |

- For a 2 mm tumour, the TNR stays at its input level (~0.13) through **every** step. The 16×16
  scale, which lifts 6–15 mm tumours 2–2.5× above the noise, does nothing for 2 mm, and the 8×8 scale
  loses it almost completely. So Net_low has no stage where a 2 mm tumour looks different from noise,
  which is why it is cancelled along with the noise.
- The final CZSS lowers the TNR again for every size, by about 30 %.
- The ratio 2 mm ÷ 15 mm falls from 0.44 after the two paths to 0.18 at the 16×16 scale. **Net_low's
  size bias starts at its 16×16 scale.**
- A high TNR here only means the stage *responds* to the tumour. As Finding 2 shows, Net_low
  turns that response into cancellation. So a stage "seeing" a tumour clearly is not the same as the
  model keeping it.
- Edges vs interiors: inside Net_low, interiors are stronger than edges at almost every step, as in the
  input. The exceptions are a 15 mm tumour after ResBlock and the first CZSS, where they are equal.
  There is no sign that edges are removed first.

### 4. Two code facts found on the way

- **The "ResNet" path is really a single convolution.** `ResNet10.forward`
  (`third_party/CT-Mamba/resnet.py`, line 73) recomputes `out` from the input on its last line. Both
  residual layers are computed and then thrown away, so the path is one 3×3 conv + BatchNorm + PReLU.
  We left it as is, since the trained weights expect it.
- **The FFT path is practically inert.** Its output carries 4–5 % of its input's tumour footprint.
  Switching it off changes PSNR by 0.00 dB and contrast by 0.00.

## What this means for the planned fixes

- **Gated scale fusion in the detail branches** (letting the network down-weight the coarse scales).
  On the trained weights, the scale knock-outs in H/V change 2 mm contrast by at most ±0.01. Every
  one is at or below the blending line, and K4 is clearly worse. The 8×8 scale in H/V does nothing. A
  gate over these scales is **unlikely to rescue 2 mm tumours**. It may give a small gain at 4 mm
  (+0.03 over blending). A retrained network could behave differently; this test can't rule that out.
- **Net_low** is the biggest single source of tumour cancellation at every size. Its size bias starts at
  its 16×16 scale. Changing Net_low (for example, its 16×16 scale or the single-conv ResNet path) is
  the best-supported target for **4–10 mm** tumours: these were the only selective knock-outs, at
  +0.07 to +0.16 over blending. Its coarse scales can't simply be removed; that breaks the image. The
  FFT path could be removed at no cost.
- **A band keep-gate** (keeping part of the noisy input in a band instead of letting the branch
  cancel it). The oracle swaps show where 2 mm contrast is available in principle: up to about +0.10
  from H, +0.12 from V and +0.14 from Net_low. The H and V parts are strongly size-selective. But the
  oracle knows where the tumour is, and a real gate does not. A gate that keeps more of the input band
  everywhere is blending restricted to one band. **Whether that beats whole-image blending was not
  tested here**; it is the obvious next cheap test (blend only the H/V bands, same control).
- **Overall:** on the trained network, the loss of 2 mm tumours is not caused by one removable part.
  It is spread over Net_low, Net_H and Net_V, which all respond to a 2 mm tumour as they do to noise
  and cancel it. Only for 4 mm and larger did a specific part (Net_low's 16×16 scale or ResNet path)
  account for loss beyond plain denoising.

## How sure we are

- **Solid.** The sanity check passed exactly. The sign of the branch swaps is consistent: contrast
  went up in 18–20 of 20 patches for Net_low and 19–20 of 20 for Net_H and Net_V, at every size.
  (Net_D's changes are also mostly positive, but below 0.01.) "Nothing selective at 2 mm" holds with clear margins: the best is +0.01 ± 0.04, positive in
  only 14 of 20 patches.
- **Moderate.** The 4 mm "selective" verdicts are real but small: +0.03 to +0.16, positive in 17–18 of 20
  patches. The 4 mm results also vary more between patches (std 0.13–0.14 in the unmodified model).
- **Limits:**
  - These are knock-outs on a trained network, not retraining; zeroing a part also feeds later layers
    inputs they never saw in training, which is why some variants break.
  - 20 patches from one training patient (L067).
  - Synthetic discs at one contrast (−20 HU).
  - The pixel size is assumed to be 0.7 mm.
  - Quality is measured on 64×64 patches only.
  - This is the base CT-Mamba, not our tumour-aware fine-tune (model B).
  - The PyTorch scan has not been compared against the CUDA kernel, because the DGX was unreachable.
