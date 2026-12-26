# Status report — final week, 21 Nov 2026 night

Branch **`final-week`** (pushed after every step). Full log: docs/PROGRESS.md.

**15 Dec update:** joint model (CT-Mamba unfrozen + 2.5D refiner, end to end, control's setup) submitted as job 47108; criteria fixed beforehand in docs/success_criteria_joint.md. Result pending.

**26 Dec update (branch `research-small-lesions`):** small-lesion research. Diagnostic (parts 1-3, branch `diagnostic`): CT-Mamba keeps 20% of a 2 mm lesion's contrast vs 65% at 15 mm; Net_low, Net_H and Net_V cancel small blobs; fixed knock-outs and band gates do not beat blending at 2 mm. Post-hoc study (results/lesion_posthoc/report.md): three literature methods on the frozen model, none beats blending; CT-Mamba keeps 96% of 2 mm detectability for a prewhitening observer but 30% for a human-like one, so the lesion is hidden, not erased. Next step needs the DGX: retraining with a capped signal-promoter / detectability loss on model B, confirmed on LiTS.

## Steps
| step | status |
|---|---|
| 1 success criteria | DONE before any result |
| 2 Stage A | DONE (node-local scratch) |
| 3 refiner 2D + 2.5D variant | DONE |
| 4 control | DONE |
| 5 first evaluation (10 patients) | DONE: dgx_results/final_existing10{,_25d}.md |
| 6 extended set (20 patients, 106 tumours, 57 < 10 mm) | **DONE**: dgx_results/final_extended20{,_25d}.md |
| 7 report material | **DONE**: 4 figures in docs/report/figures, deck 37 slides |

## Final result (20 LiTS patients, 106 tumours; Mayo L506)
| input | L506 PSNR | detected | < 10 mm | FP/pt | per-tumour Dice |
|---|---|---|---|---|---|
| normal dose | - | 70/106 | 26/57 | 0.40 | 0.417 |
| quarter dose | 24.47 | 60/106 | 18/57 | 0.35 | 0.365 |
| CT-Mamba | 29.42 | 64/106 | 20/57 | 0.30 | 0.354 |
| CTformer | 28.56 | 68/106 | 23/57 | 0.40 | 0.416 |
| CoreDiff | 29.28 | 64/106 | 19/57 | 0.40 | 0.378 |
| **control** | 29.41 | **71/106** | **26/57** | 0.65 | **0.417** |
| refiner 2D | 29.42 | 69/106 | 24/57 | 0.50 | 0.399 |
| refiner 2.5D | **29.64** | 68/106 | 23/57 | 0.50 | 0.371 |

**Verdict: NOT A WIN** for both refiners (2D fails a-e; 2.5D passes only a).
- The fine-tuned control (CT-Mamba + LiTS data + tumour-weighted loss) recovers normal-dose
  tumour Dice and small-tumour detection; the refiner design adds nothing (2D is significantly
  below the control, p 0.0007).
- The 2.5D refiner has the best PSNR but a significantly lower Dice than the control, CTformer
  and normal dose: better image scores again do not mean better tumour outlines.

## Issues found and handled
- LiTS masks of volumes 48-130 have an identity NIfTI header; conversion flipped them left-right.
  Fixed before any extended-set use. Training patients lits_048-050 (3 of 41) had flipped masks
  in nnU-Net and refiner/control training; not retrained, reported as a limitation.
  All test patients verified aligned.

## Edge model (24 Nov, fresh 10-patient set, 240 tumours)
NOT A WIN: identical to the control (Dice 0.333 vs 0.334, p 0.41). Both beat the best baseline
on fresh-set PSNR (31.2 vs 30.0) and Dice (+0.011 vs CTformer, p < 0.05); Mayo PSNR ties
CT-Mamba (29.41 vs 29.42). dgx_results/final_fresh_edge.md.

## Next
- Nothing queued. All brief steps done; write-up of the report text from these tables and figures.

- Edge model secondary sets (old 20 patients) done: within 0.01 dB PSNR and 0.004 Dice of the control on both halves. Job 42871 finished; no jobs running.

## 15 Dec
Report (B.Tech template, 36 pages) and 49-slide deck done: docs/report_btech/ and ~/sem7/LDCT_for_team/. Fill in roll numbers, supervisor and course code. Detection-rule wording fixed in the IJCAI draft.
