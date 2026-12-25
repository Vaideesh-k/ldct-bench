# Does a band keep-gate beat plain blending? (diagnostic part 3)

*Follows parts 1–2 (`results/diagnostic/report.md`, `results/diagnostic/knockout/report.md`). Tables:
`summary.md`; plot: `plot_bandgate.png`; code: `scripts/bandgate_run.py`, `scripts/bandgate_report.py`.*

**Read this first.** As in part 2, this uses the **trained** base CT-Mamba (epoch 237) without retraining,
with fixed, hand-set gates. It shows what a simple gate can do on these weights. It does not show what
a gate learned during training could do.

## Why this test

Part 2's branch swaps showed that Net_low, Net_H and Net_V each use a small tumour to *cancel* it.
Stopping one branch from seeing the tumour gave +0.10 to +0.14 contrast at 2 mm. But that swap
needed to know where the tumour was. A real "band keep-gate" doesn't know that: it has to keep more
of a band **everywhere**, noise included. Here we tested whether such a gate gets more small-tumour
contrast than plain whole-image blending at the same image-quality cost.

## What was done

All 44 liver patches from part 1, −20 HU, sizes 2–15 mm with real noise, plus the no-noise control.
For each patch the model was run once, and every gate below was built from that run, at strengths
t = 0.1 … 1:

- **Image-level band blending:** split the output and the noisy input into wavelet bands, and move
  only some bands of the output toward the input. The versions were H+V, H+V+D, or only the
  low-frequency band A.
- **Gates inside the network:** scale a branch's output by (1 − t) before the inverse wavelet
  transform, which turns that branch's correction down. The versions were Net_H + Net_V, Net_low,
  or all branches.
- **Control:** whole-image blending, out' = (1 − t)·output + t·input. The comparison is made per
  patch, at the same PSNR cost. A setting counts as *selective* if it keeps more contrast than
  blending by more than 2 standard errors, in at least 80 % of patches.

**Sanity check (passed):** the unmodified output matches part 1 to within 4.5 × 10⁻⁶. Every gate at
t = 0 reproduces the model exactly. Run time: 857 s on the Mac.

## Findings

### 1. At 2 mm, the best band gate beats blending by only about 0.02

| gate (best setting for 2 mm) | 2 mm kept | PSNR cost | blending at same cost | margin | patches > 0 |
|---|---|---|---|---|---|
| none (unmodified) | 0.20 | 0 | — | — | — |
| Net_low output × 0.7 | 0.24 | 0.04 dB | 0.22 | **+0.019** | 37/44 |
| Net_H + Net_V output × 0.9 | 0.22 | 0.02 dB | 0.21 | +0.013 | 42/44 |
| image H+V+D bands, t = 0.1 | 0.25 | 0.06 dB | 0.24 | +0.012 | 39/44 |
| image H+V bands, t = 0.1 | 0.24 | 0.06 dB | 0.23 | +0.009 | 37/44 |
| all branch outputs × 0.9 | 0.24 | 0.08 dB | 0.25 | −0.007 | 12/44 |
| image A band, t = 0.1 | 0.23 | 0.09 dB | 0.24 | −0.013 | 5/44 |

- Gentle gates on Net_low or Net_H+Net_V are statistically better than blending at 2 mm, but only by
  1–2 points of contrast. Turned up further, they fall back onto the blending line or below it.
- Image-level band blending is clearly **worse** than whole-image blending beyond t = 0.1: at 3.6 dB
  cost, the H+V version keeps 0.60 against 0.69 for blending. This fits part 1's finding that 64 % of a
  2 mm tumour's footprint sits in the low-frequency band, not the detail bands.
- So the +0.10 to +0.14 at 2 mm from part 2's branch swaps is **not reachable by a fixed gate**. That
  gain depended on knowing where the tumour is. A gate that treats the whole band the same keeps
  the noise along with the tumour, and ends up about where blending does.

### 2. For 4 mm and larger, gating Net_low works well

- **Net_low output × 0.5:** 4 mm kept 0.28 → 0.42 at only 0.12 dB cost. That is +0.08 over blending,
  positive in 40 of 44 patches.
- **Net_low output removed completely (× 0):** costs only 0.41 dB. It keeps 0.55 / 0.78 / 0.85 at
  4 / 10 / 15 mm, against 0.28 / 0.53 / 0.66 unmodified; that is +0.15 over blending at 4 mm.
  Noise std rises from 13.8 to 19.4 HU.
- Net_H + Net_V gates also help at 4 mm, but less (+0.02 to +0.05). Image-level H+V blending does
  not help at 4 mm at all (−0.02 to −0.33).

This agrees with part 2: Net_low is the main source of the loss for 4–10 mm tumours (zeroing its
16×16 scale or its ResNet path was selective at 4 mm). It also shows that, on these weights, Net_low's
output adds little image quality: removing it entirely costs 0.4 dB.

## What this means for the fixes

- **A fixed band keep-gate is not enough for 2 mm tumours.** The ceiling is about +0.02 over blending.
  Getting more needs a gate that responds to *where* small blob-like structures are (content-aware),
  and that has to be **trained**. These fixed-gate tests can't say whether training would succeed.
- **For 4–10 mm, turning Net_low down is cheap and works on the existing weights.** For example,
  Net_low × 0.5 gives 4 mm 0.28 → 0.42 for 0.12 dB. It is the most promising quick change, and could
  be tried on the fine-tuned model B with no retraining. It must be checked on the real LiTS tumours,
  not just synthetic discs, before anyone relies on it.
- **Image-level detail-band blending can be dropped as an idea.** It does worse than plain blending.

## How sure we are

- **Solid.** All 44 patches were used, and the sanity check passed exactly. "No fixed gate gives more
  than about +0.02 at 2 mm" holds for all six gate types across the whole t range. The Net_low gain at
  4 mm is positive in 40–43 of 44 patches.
- **Caveat.** Picking the best t per gate after looking at the data slightly favours the gates; the
  2 mm margins are small enough that this matters.
- **Limits, as before:**
  - one training patient (L067);
  - synthetic discs at one contrast;
  - an assumed 0.7 mm pixel size;
  - 64×64 patches only;
  - the base model, not the fine-tune;
  - the PyTorch scan has not been compared against the CUDA kernel.
