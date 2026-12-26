# First confirmatory run (test slices 470-530) — CHO with the fold-pooling bug

Kept for the record (see docs/success_criteria_lesion_posthoc.md, deviation 4). Settings chosen on tune with the buggy CHO.

## mf_gate (tau 1.0)
- noise std 36.56 HU; blend at the same noise: t = 0.406
- CHO d' gain over blend, 2 / 3 / 4 mm at -20 HU: -0.061 / -0.113 / -0.017
- mean gain -0.063, slice-bootstrap 95% CI [-0.190, +0.032], sizes with gain > 0: 0/3
- **verdict: NOT better than blending**

## sos (rho 1.0)
- noise std 30.30 HU; blend at the same noise: t = 0.155
- CHO d' gain over blend: +0.017 / +0.029 / +0.019
- mean gain +0.022, slice-bootstrap 95% CI [-0.189, +0.087], sizes with gain > 0: 3/3
- **verdict: NOT better than blending**

## gate (lambda 0.02, k 0.5)
- noise std 29.35 HU; blend at the same noise: t = 0.064
- CHO d' gain over blend: -0.041 / -0.105 / -0.051
- mean gain -0.066, slice-bootstrap 95% CI [-0.061, +0.065] (point outside the CI: a symptom of the same bug), sizes with gain > 0: 0/3
- **verdict: NOT better than blending**
