# Step 1 sanity checks (CT-Mamba on this Mac)

- Weights: `dgx_results/best_from11.pth` (epoch 237), loaded with strict=True through `ldct.models.build_model('ct_mamba')`; denoiser parameters: 50,826,263
- Device: **mps** (PyTorch 2.14.1); selective scan: pure-PyTorch port of mamba_ssm's selective_scan_ref
- One 64x64 forward pass: **2.86 s**

## Wrapper vs instrumented forward (same real quarter-dose patch)
max |difference| = **0.00e+00** in unit space (must be < 1e-4): PASS

## Denoising check on 3 real liver patches (L067, training patient)
| patch (slice, x, y) | quarter dose PSNR | CT-Mamba PSNR | gain |
|---|---|---|---|
| 480, 96, 160 | 16.66 dB | 23.12 dB | +6.45 dB |
| 500, 128, 128 | 17.03 dB | 22.89 dB | +5.86 dB |
| 500, 96, 192 | 17.60 dB | 23.98 dB | +6.38 dB |

Denoising is sensible (every patch gains > 1 dB): PASS

**Overall: ALL CHECKS PASSED**
