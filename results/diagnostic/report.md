# Where does CT-Mamba lose a small liver tumour? (diagnostic, 20 Dec 2026)

Branch `diagnostic`. Model: trained CT-Mamba, `dgx_results/best_from11.pth` (epoch 237: the base
paper's model as we reproduced it, **not** our tumour-aware fine-tune). Run on a Mac (Apple GPU,
pure-PyTorch selective scan). Numbers: `summary.md`; raw measurements: `footprints.csv`,
`band_shares.csv`; method: `scripts/diagnostic_run.py`, `ldct/diagnostic/`.

## What we did, in plain words

1. **Made CT-Mamba run on a Mac.** Its Mamba layers need a CUDA-only kernel. We wrote the same
   calculation in plain PyTorch (a line-by-line copy of mamba_ssm's own reference version) and
   swapped it in while the program runs, without editing the official code. Checks
   (`sanity.md`): the recording version of the model gives *exactly* the same output as the
   unmodified model (difference 0.0), and it denoises real liver patches by +5.9 to +6.5 dB,
   which is what we expect from CT-Mamba.
2. **Built 44 test patches** from liver of training patient L067 (never L506). Each is a
   64×64 patch of uniform liver; every one was checked by eye (`patches_overview.png`). The
   spec's 40–90 HU rule picked thigh muscle, because this liver is contrast-enhanced
   (126–145 HU), so the rule was changed to 100–170 HU on the liver slices (agreed with you).
3. **Inserted a fake tumour** (a dark disc, soft 1-pixel edge, 2–15 mm, −10/−20/−40 HU) and made
   pairs with **identical real noise**: A = patch + tumour + noise, B = patch + noise. Subtracting
   B from A at any point inside the network cancels the noise and leaves only what the tumour
   changed: its **footprint**. The same was done without noise as a control.
4. **Recorded every stage** of the network (17 stages, plus 8 steps inside one detail branch) and
   measured the footprint at each.

## The answer

### 1. In the final image, small tumours lose most of their contrast

Fraction of the tumour's HU contrast still there in CT-Mamba's output (−20 HU tumour, mean ± std
over 44 patches):

| | 2 mm | 4 mm | 6 mm | 8 mm | 10 mm | 15 mm |
|---|---|---|---|---|---|---|
| with real noise | **0.20** ± 0.05 | 0.29 ± 0.12 | 0.36 ± 0.15 | 0.46 ± 0.15 | 0.53 ± 0.13 | 0.65 ± 0.08 |
| no noise at all | 0.29 ± 0.07 | 0.41 ± 0.14 | 0.51 ± 0.15 | 0.64 ± 0.12 | 0.72 ± 0.10 | 0.83 ± 0.07 |

- A 2 mm tumour keeps only a fifth of its contrast; a 15 mm tumour keeps about two thirds.
- **Most of the loss happens even with no noise** (2 mm: 29 % kept on a perfectly clean image).
  So CT-Mamba does not just lose tumours "because they are hidden in noise": it has learned to
  flatten small dark blobs as such. Noise makes it worse by roughly a third.
- For 2 mm the kept fraction is the same at −10, −20 and −40 HU (0.20 each): a stronger small
  tumour is not spared. From 6 mm up, stronger tumours survive better (15 mm: 0.62 at −10 HU,
  0.79 at −40 HU).

### 2. The tumour is removed by the final correction, which is built across the whole network

CT-Mamba's output is the input plus a learned correction (stage 8, PFFN). The tumour's footprint
inside that correction is 82 % of the inserted tumour for 2 mm but 44 % for 15 mm (table (a),
row "8 PFFN"). In other words the correction contains an "anti-tumour" that cancels most of a
small tumour and less of a large one. There is no single layer where the small tumour suddenly
disappears; the bias towards removing small tumours builds up in several places:

**Size selectivity of each step**: how much the tumour footprint grows (after / before) for a
2 mm tumour compared with a 15 mm tumour (from table (b), noisy, −20 HU). 1.0 = treats both
sizes alike; lower = suppresses the small tumour more.

| step | 2 mm gain | 15 mm gain | 2 mm relative to 15 mm | share of the 2 mm footprint in this band at the input |
|---|---|---|---|---|
| low band, Net_low (cA → cA_output) | 2.24 | 3.39 | 0.66 | 64 % |
| horizontal detail, Net_H (cH → H_output) | 4.83 | 16.29 | **0.30** | 11 % |
| vertical detail, Net_V (cV → V_output) | 5.36 | 15.86 | **0.34** | 22 % |
| diagonal detail, Net_D (cD → D_output) | 0.15 | 2.20 | **0.07** | 2 % |
| recombination (reconstructed → residual_sum) | 1.07 | 1.05 | 1.02 | – |
| whole network (input → output) | 0.33 | 0.71 | 0.46 | – |

- **The detail branches are the most size-selective.** The H and V branches boost a 15 mm
  tumour's footprint about 3× more than a 2 mm tumour's. The D branch almost deletes small
  tumours (it keeps 15 % of a 2 mm footprint while it amplifies a 15 mm one 2.2×), but the D
  band carries only ~2 % of a small tumour, so this matters little.
- **The low-frequency branch carries most of a small tumour (64 % of a 2 mm footprint) and is
  milder (0.66), but because it carries so much, it still matters.** Scale-free check (table
  (a2), tumour-to-noise ratio): Net_low raises the tumour-to-noise ratio of tumours ≥ 6 mm by
  1.5–1.8× but leaves the 2 mm ratio unchanged (0.117 → 0.117). It removes a 2 mm tumour at the
  same rate as it removes noise: to this branch a 2 mm tumour looks like noise.
- In the detail branches, the tumour-to-noise ratio of a 15 mm tumour rises ~4× (H: 0.061 →
  0.265) but a 2 mm tumour's only ~1.3× (0.086 → 0.114).
- Inside the H branch (bottom row of `plot_stages.png`), the coarse scales are where size matters
  most: at the 8×8 scale (scale 3) the 2 mm footprint is about half of the 4 mm one and a third of
  the 6 mm one (table (a), relative to the input, 0.56 vs 1.00 vs 1.52). A 2 mm tumour is less
  than one cell at that scale.

### 3. Edges vs interiors: the tumour fades and smears, rather than losing its edge first

At the output, the interior keeps less than the edge ring (4 mm: 0.29 vs 0.40; 10 mm: 0.56 vs
0.69; table (a3)). The edge ring here includes 1.5 px *outside* the tumour, so this pattern is what
blurring looks like: contrast leaves the centre and spreads outward. We see no sign that edges are
removed first. For 2 mm and 4 mm tumours there is little or no "interior" at all: the whole tumour
is edge, which is exactly the frequency content CT-Mamba treats as noise.

### 4. Band shares (table (d))

At the input, a 2 mm tumour's footprint is 64 % low band, 34 % H+V, 2 % D; a 15 mm tumour's is
96 % low band. After cleaning, the D band contributes almost nothing (≤ 0.2 %) for every size, and the low
band's share falls (2 mm: 64 % → 27 %) because the H and V branches amplify their part more.
Shares after cleaning are in the network's feature units, so read them as "who carries the
footprint", not as "how much survives".

## How sure are we?

- **The size effect in the final image is solid.** 44 patches, small spread: 2 mm keeps
  0.20 ± 0.05, 15 mm keeps 0.65 ± 0.08, with no overlap. The same ordering holds at all three
  contrasts and with and without noise.
- **The "which branch" ranking is consistent but indirect.** The before/after ratios have a
  patch-to-patch spread of 10–40 % (e.g. Net_H 2 mm: 4.83 ± 0.58; Net_V 15 mm: 15.86 ± 3.11),
  yet the 2-mm-vs-15-mm gaps are several standard deviations wide. However:
  - feature magnitudes are not comparable *between* different stages (each layer has its own
    scale), so we compare sizes *within* a step, or use the scale-free tumour-to-noise ratio;
  - this is measurement, not intervention: we did not swap a branch's output to prove it causes
    the loss. A follow-up "knock-out" test (replace one branch's tumour footprint with its input
    value and see how much contrast comes back) would make it causal.
- **Limits of the setup:**
  - one patient (L067), and it is a *training* patient, so the model has seen these exact noisy
    slices (the tumours, however, are new);
  - synthetic disc tumours, not real lesions;
  - assumed pixel size of 0.7 mm: there is no Mayo pixel-spacing metadata on this Mac, so all
    millimetre sizes could be off by about ±10 %;
  - this is the base CT-Mamba, not our tumour-aware fine-tuned model.
- **Numerics:** the CPU scan was checked only end to end (identical outputs between the two code
  paths, sensible denoising). It was not compared number-for-number against the CUDA kernel,
  because the DGX was unreachable today.

## What it means for the project

CT-Mamba's loss of small tumours is a learned preference, not just noise: even on a clean image it
flattens a 2 mm dark spot to 29 % of its contrast. That preference sits mainly in how the
low-frequency branch and the H/V detail branches treat small structures. This is consistent with
why our tumour-weighted fine-tune (same network, new loss) helped, and why adding a refiner after
a frozen CT-Mamba did not.

The natural next test is to run this same diagnostic on our fine-tuned model
(`ct_mamba_control`) and see which of these numbers changed.

Side observation, not a conclusion: in the official code the "H" fusion U-Net is fed the
low-frequency band (`H_fusion = UNet_H(cA)`, model.py line 289), not the H band. We kept it
exactly as written.
