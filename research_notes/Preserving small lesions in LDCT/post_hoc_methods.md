# Post-hoc and small add-on methods to recover small low-contrast detail removed by a trained LDCT denoiser (no retraining of the denoiser)

Context of the question: a trained CT-Mamba denoiser cancels small (2-10 mm), low-contrast (-10 to -40 HU) liver lesions. Our diagnostic showed that the lost lesion signal ends up in the removed residual r = y - f(y), and that fixed knock-outs or band gates barely beat the whole-image blend x_a = a*y + (1-a)*f(y) at equal PSNR cost. Hardware: Apple M1, 16 GB, PyTorch MPS, about 3 s per 64x64 CT-Mamba forward pass, one Mayo patient (L067) with paired full- and quarter-dose slices.

## 1. Method-noise and residual analysis: twicing, SOS boosting, SAIF, residual tests

### Takeaway
The classical denoising literature has studied our exact failure mode for 20 years: signal left in the method noise y - f(y). It offers three families of fixes that need no retraining: twicing and back-projection (denoise the residual and add it back), SOS boosting (denoise y + rho*f(y) and subtract), and SAIF (pick per patch between twicing and diffusion, and how many iterations, using a local MSE estimate). All of them call the frozen denoiser again (1 to K extra passes). The reported gains are small for strong denoisers (about 0.01-0.14 dB for BM3D), and twicing-style methods drift back toward the noisy image as iterations grow. So they must be stopped early or applied only locally, and that local, content-aware gating is the part we can add.

### Cited Findings
- **Method noise definition.** Buades, Coll and Morel define method noise as n(D_h, u) = u - D_h(u). A good method's method noise should look like white noise and contain little structure. They argue that visualising the method noise is the most powerful way to evaluate a denoiser, and that most denoisers cannot tell small details from noise, so fine structure gets removed. Citation: A. Buades, B. Coll, J.-M. Morel, "A Review of Image Denoising Algorithms, with a New One," Multiscale Modeling & Simulation 4(2):490-530, 2005, DOI 10.1137/040616024 (reprinted in SIAM Review 2010). — [PDF (SIAM Review reprint)](https://math.ucdavis.edu/~saito/data/acha.read.s11/buades-coll-morel-siamrev.pdf); [HAL](https://hal.archives-ouvertes.fr/hal-00271141)
- **SOS boosting update.** x^{k+1} = f(y + rho*x^k) - rho*x^k, with x^0 = 0 ("Strengthen, Operate, Subtract"). The generalised form is x^{k+1} = tau*f(y + rho*x^k) - (tau*rho + tau - 1)*x^k. The steady state for a linear filter W is x* = (I + rho(I - W))^-1 W y. For a fixed filter W, convergence requires ||W - I||_2 < 1, with the optimal tau* = 2 / (2(rho+1) - rho(lambda_min + lambda_max)). With rho = 1.1 and tau = 1 the iteration can diverge. Citation: Y. Romano, M. Elad, "Boosting of Image Denoising Algorithms," SIAM J. Imaging Sciences 8(2):1187-1219, 2015, DOI 10.1137/140990978; arXiv 1502.06220. — [ar5iv full text](https://ar5iv.arxiv.org/html/1502.06220); [arXiv](https://arxiv.org/abs/1502.06220)
- **SOS gains, averaged over 5 images.**
  - K-SVD: +0.13 / 0.22 / 0.26 / 0.77 / 1.26 / 0.81 dB at sigma = 10 / 20 / 25 / 50 / 75 / 100.
  - NLM: +0.30 to 0.56 dB.
  - EPLL: +0.13 to 0.32 dB.
  - BM3D: only +0.01 to 0.14 dB. The authors attribute this to BM3D already being close to a known denoising bound.
  - Best single example: K-SVD at sigma = 75 on Fingerprint, 19.93 to 21.88 dB.
  - Source: [Romano & Elad 2015 (ar5iv)](https://ar5iv.arxiv.org/html/1502.06220)
- **Twicing and Bregman versus SOS.** The same paper describes twicing as x^{k+1} = x^k + f(y - x^k), which "extracts signal leftovers from the residual", and Bregman iterations as x^{k+1} = f(y + sum_i (y - x^i)). It notes that for twicing and Bregman the estimate returns toward the noisy image y as k grows, so noise is re-injected. It claims SOS "hardly increase[s] the noise level", under the assumption that the noise in the clean estimate is small. — [Romano & Elad 2015](https://ar5iv.arxiv.org/html/1502.06220)
- **Iterative Twicing Regularization (ITR).** Charest and Milanfar generalise Tukey's twicing (1977) into ITR, which adds a filtered version of the data residual back to the estimate at each step. Citation: M. R. Charest Jr., P. Milanfar, "On Iterative Regularization and Its Application," IEEE Trans. Circuits and Systems for Video Technology 18(3), 2008 (the venue is TCSVT, not TIP). — [PDF](https://users.soe.ucsc.edu/%7emilanfar/publications/journal/IterativeReg_Final.pdf); [Charest, Elad, Milanfar, CISS 2006](https://elad.cs.technion.ac.il/wp-content/uploads/2018/02/CISS_Iterated_Denoising.pdf)
- **SAIF.** SAIF controls denoising strength locally for any spatial-domain filter (bilateral, NLM, LARK). It iterates the base filter per patch. The type of iteration (diffusion, which removes more, or twicing, which adds residual signal back) and the iteration count are chosen automatically per patch from an estimated MSE (a SURE-type risk). The motivation is that a single global smoothing parameter is suboptimal across image content. Citation: H. Talebi, X. Zhu, P. Milanfar, "How to SAIF-ly Boost Denoising Performance," IEEE Trans. Image Processing 22(4):1470-1485, April 2013, DOI 10.1109/TIP.2012.2231691. — [PDF](https://users.soe.ucsc.edu/%7emilanfar/publications/journal/SAIF.pdf); [typeset record](https://typeset.io/papers/how-to-saif-ly-boost-denoising-performance-3m8zqat3bt). (I could not open the PDF because of a certificate error, so the PSNR numbers from SAIF are not verified here.)
- **Residual Whiteness Principle (RWP).** RWP selects regularisation parameters by minimising the normalised autocorrelation of the residual, so that the residual looks like white noise. The noise variance does not need to be known, unlike the discrepancy principle, which sets ||residual|| to tau times the expected noise norm. RWP has been extended to Poisson data and to spatially varying, per-pixel parameter maps in a bilevel weighted-TV scheme. Citations:
  - Lanza, Pragliola, Sgallari, ETNA 2020 — [ETNA PDF](https://cris.unibo.it/bitstream/11585/766087/3/ETNA.pdf)
  - Bevilacqua et al., Poisson RWP — [arXiv 2207.10481](https://arxiv.org/abs/2207.10481)
  - Pragliola, Calatroni, Lanza, bilevel space-variant maps — [arXiv 2503.07814](https://arxiv.org/html/2503.07814v1)
- **Two-pass re-denoising on biomedical images.** Noise2Detail (2025) re-runs or briefly re-fits the same network with a modified residual loss after a first pass, to restore foreground details the first pass lost. It relies on the network not being able to predict random noise from the denoised output. — [arXiv 2510.15611](https://arxiv.org/pdf/2510.15611)

### Inferences
- Our diagnostic result (lesion signal ends up in r = y - f(y)) is the textbook "structured method noise" that Buades et al. say should be inspected. A content-aware fix should test r for local structure rather than scale r globally.
- **Candidate A: gated twicing.** x_tw = f(y) + M ⊙ f_s(r).
  - f_s is a cheap, lesion-matched smoother of the residual: a Gaussian or LoG at sigma about 1-4 px for 2-10 mm lesions at about 0.7 mm pixels (pixel size to be confirmed from the DICOM header).
  - M is a mask from a local statistical test on r. Under the noise-only hypothesis, a Gaussian-weighted local mean of r has a predictable variance, which we can estimate from flat liver regions, or from the paired (quarter - full) dose difference, which gives a real noise sample.
  - Re-inject only where the matched-filter z-score is beyond about -3 (hypo-attenuating lesions are negative in r).
  - Cost: one extra Gaussian/LoG convolution, so negligible; no extra CT-Mamba passes.
- **Candidate B: SOS with the frozen CT-Mamba.** x^{k+1} = f(y + rho*x^k) - rho*x^k, with rho of about 0.5-1 and 2-3 iterations. Cost: 2-3 extra forwards, about 6-9 s per 64x64 patch on the M1, which is feasible. Because CT-Mamba is far from a linear filter, the convergence guarantee does not hold, so monitor divergence. The BM3D results suggest gains may be small for strong learned denoisers.
- Whiteness or chi-square tests on r can act as a per-patch stopping rule (SAIF- or RWP-like): keep adding residual back while the remaining residual still shows local autocorrelation above what the noise model predicts. CT noise is correlated, not white, so "whiteness" must be measured against the noise autocorrelation from the paired-dose difference images, not against a delta function.

### Gaps
- I found no paper that applies twicing, SOS or SAIF to a deep LDCT denoiser and reports lesion detectability. Expected gains for CT-Mamba are unknown.
- I did not find a published "matched-filter or LoG test on the denoising residual to decide where to add detail back" for CT. Candidate A is our own design, combining method noise and detection theory.
- SAIF's exact PSNR numbers were not verified (PDF unreachable).

## 2. Noise-level and uncertainty-aware blending; tunable denoising strength

### Takeaway
Commercial DLR exposes only global strength levels (low, medium, high), and observer studies find similar hypo-attenuating liver lesion detectability across them. Research methods give either a global continuous knob (conditional networks, the Deep Interactive Denoiser) or pixel-wise uncertainty, from post-hoc MC dropout, physics-based test-time augmentation or ensembles, that could drive spatially adaptive blending. Only one (unverified) source reports "adaptive local fusion guided by mean-to-uncertainty ratio" for pre-trained LDCT denoisers. Uncertainty maps typically light up at edges, not at the lesions the denoiser removed confidently, which is a key risk.

### Cited Findings
- **Global DLR strength levels and lesion detectability.**
  - GE TrueFidelity: a 20-reader semi-anthropomorphic liver phantom study estimated low-contrast dose-reduction potential versus FBP of 39% at medium and 55% at high DLIR strength. — [PMC8980706](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8980706/)
  - A Radiology patient and phantom study concluded that detectability of hypo-attenuating liver lesions was similar for low-, medium- and high-strength DLIR. — [Radiology 10.1148/radiol.232749](https://pubs.rsna.org/doi/pdf/10.1148/radiol.232749)
  - In a review context, iterative reconstruction dose reduction is usually limited to 15-30% to preserve low-contrast detectability, against the 44-83% reported in initial DLR observer studies. — [search summary; Eur Radiol Exp 2024](https://eurradiolexp.springeropen.com/counter/pdf/10.1186/s41747-024-00486-6.pdf)
- **Conditional, tunable CNN.** A RED-CNN-style CT denoiser takes a resolution hyper-parameter sigma as a second input, so the user sets the noise-bias trade-off at inference time. This requires training with the conditioning input, so it is not post-hoc for our frozen CT-Mamba. — [Stayman group, PMC8506264](https://pmc.ncbi.nlm.nih.gov/articles/PMC8506264); [SPIE 11595 115950K](https://www.spiedigitallibrary.org/conference-proceedings-of-spie/11595/115950K/A-CT-denoising-neural-network-with-image-properties-parameterization-and/10.1117/12.2582145.full)
- **Deep Interactive Denoiser (DID).** Bai, Nguyen, Wang, Jiang et al., arXiv 2011.14873 (2020).
  - It is a training-free add-on to a pretrained denoiser. At test time it fine-tunes the pretrained weights on a single image, toward a high-resolution bound (the noisy input) or a low-noise bound (the denoiser applied K = 3 times).
  - Optimiser: SGD with momentum 0.9 and learning rate 1e-2, stopping when outputs change by less than 1%; each iteration takes tens of milliseconds for 512x512 on a Titan X.
  - Base model trained on AAPM data: 8 patients (4,800 slices), 25% dose.
  - It reported an NDCT reference CNR of 0.857 comparable to the default output, and found that the default output was not always the lowest-RMSE candidate.
  - It does not compare against linear blending of the noisy and denoised images.
  - Source: [ar5iv 2011.14873](https://ar5iv.labs.arxiv.org/html/2011.14873)
- **Post-hoc uncertainty for pre-trained LDCT denoisers.** A framework estimates aleatoric uncertainty with physics-based inference-time augmentation and epistemic uncertainty with training-free post-hoc MC dropout, then applies non-parametric recalibration. It was tested on pre-trained U-Net and ResNet denoisers with cadaver scans and a model observer for lesion detectability. It also explores "adaptive local fusion (ALF)" guided by the local mean-to-uncertainty ratio. — [synapsesocial listing](https://synapsesocial.com/papers/69fd7d94bfa21ec5bbf0601b). Caveat: only a listing summary was available. The venue, authors and numbers (the listing shows garbled NRMSE and calibration-error figures of roughly 1-2%) are unverified.
- **Single-pass uncertainty (PULSE).** A Beta output head reports an all-pixel AUSE of 0.106 against 0.460 for a Gaussian head on LDCT. MC dropout (0.229) and deep ensembles (0.237) are worse, at 5-20x the inference cost. — [arXiv 2611.36411](https://arxiv.org/pdf/2611.36411). Caveat: very recent and only seen via snippet. It also requires training a head, so it is not post-hoc.
- **Bayesian deep image prior with MC dropout.** It separates aleatoric from epistemic uncertainty on OCT, ultrasound and low-dose X-ray. It is not CT-specific. — [arXiv 2008.08837](https://arxiv.org/pdf/2008.08837)

### Inferences
- Uncertainty-guided blending x = f(y) + M(u) ⊙ (y - f(y)) is the direct content-aware generalisation of our whole-image blend. Two cheap ways to get u on the M1:
  - (a) TTA: 8 flips and rotations of the 64x64 patch, so 8 forwards (about 24 s per patch), with u = per-pixel standard deviation across the outputs.
  - (b) Noise re-sampling: add synthetic noise drawn from the paired-dose noise model to y, re-denoise N times, and take the standard deviation. This is closer to "physics-based inference-time augmentation".
- Expected failure mode: a denoiser that confidently flattens a lesion will have low output variance there. The uncertainty map may then highlight edges and vessels rather than suppressed lesions, and re-inject noise along edges. Test this directly on our 44 liver patches by correlating u with lesion masks before relying on it.
- Commercial strength knobs and DID are global per image, so on their own they cannot beat the blend's Pareto curve by much. The gain must come from spatial selectivity.

### Gaps
- I found no published LDCT study that compares uncertainty-guided spatial blending against a global blend at matched noise, and none that reports small-lesion detectability for it.
- MC dropout cannot be applied post-hoc to CT-Mamba unless it has dropout layers (to check in the code). Inserting dropout post-hoc changes the function, so its calibration is uncertain.

## 3. Plug-and-play / RED with data consistency in the image domain

### Takeaway
RED and PnP turn a fixed denoiser into a prior inside an optimisation with a data-fidelity term. In LDCT, PnP with a learned denoiser has given slightly worse PSNR/MSE than the network alone, but a better match to the full-dose power spectrum and better segmentation of small structures (airways under 0.61 cm²). With only an image-domain fidelity term (||x - y||² weighted by the noise model), PnP and RED effectively become iterated, regularised blends with y. They may preserve texture, but they cannot create lesion contrast that a projection-domain model would add. Each iteration costs one CT-Mamba forward.

### Cited Findings
- **RED.** It defines an explicit regulariser rho(x) = ½ xᵀ(x - f(x)), whose gradient is x - f(x) under local homogeneity and Jacobian symmetry assumptions. It can be used with any denoiser as a "structured smoothness penalty". It contrasts with PnP-ADMM, where the regularisation is only implicit. Citation: Y. Romano, M. Elad, P. Milanfar, "The Little Engine that Could: Regularization by Denoising (RED)," SIAM J. Imaging Sciences 10(4), 2017; arXiv 1611.02862. — [arXiv](https://arxiv.org/pdf/1611.02862)
- **PnP versus network alone in LDCT.** PnP was slightly worse on MSE and PSNR than DL-only methods. It better matched the full-dose power spectrum and preserved texture. Airway segmentation improved for 10/10 test patients, with larger gains for airways under 0.61 cm² cross-section, and lobar segmentation improved for 45/50 lobes. Citation: Q. Xu, Q. Lyu, D. Ruan, K. Sheng, "To what extent can Plug-and-Play methods outperform neural networks alone in low-dose CT reconstruction," IEEE ISBI 2022; arXiv 2202.07173. — [arXiv](https://arxiv.org/abs/2202.07173)
- **Image-domain PnP for LDCT.** A half-quadratic-splitting PnP with a learned denoiser (DRBNet) and TV is reported to beat state-of-the-art methods on noise, artifacts and texture and edge preservation. Citation: Ma et al., Frontiers in Physics 2025, DOI 10.3389/fphy.2025.1563756. — [Frontiers](https://www.frontiersin.org/articles/10.3389/fphy.2025.1563756/full)
- **Dual-domain PnP-ADMM.** It uses an N2N-trained denoiser and sinogram data consistency at each iteration. — [arXiv 2601.00669](https://arxiv.org/abs/2601.00669v1)

### Inferences
- Without sinograms (Mayo L067 image pairs only), the data term is image-domain: min_x ½||x - y||²_{Σ^-1} + λ·rho_RED(x). For a quadratic data term with identity forward operator, the fixed point satisfies (x - y) + λΣ(x - f(x)) = 0. That is a denoiser-weighted blend toward y. Gains over the global blend would come from the nonlinearity of f, which is re-applied to partially re-noised images (similar to SOS), and from a spatially varying Σ or λ, the content-aware part. Expect behaviour similar to SOS or twicing. Budget 5-20 iterations, about 15-60 s per 64x64 patch.
- Xu et al.'s small-airway result is the strongest published evidence that PnP helps small structures, but it used projection-domain fidelity. Image-domain-only benefits are not established.

### Gaps
- I found no study of image-domain-only PnP or RED with a frozen deep LDCT denoiser that measures small low-contrast lesion detectability.
- Xu et al.'s abstract gives no PSNR gap size.

## 4. Small learned add-ons on a frozen denoiser (detail recovery, refinement, lesion-aware training)

### Takeaway
Two-stage "base plus corrective residual" refiners are common in general denoising (NTIRE 2026 entries, DudeNet, Noise2Detail), and lesion-aware joint training exists (LIDnet). However, I found no published LDCT work that trains a lightweight corrector on a frozen denoiser's (y, f(y), r) with synthetic lesion insertion and reports data needs. This is a gap our project can fill. Evidence that PSNR does not track small-lesion detectability means any add-on must be judged by a task metric.

### Cited Findings
- **Two-stage refinement.** An NTIRE 2026 denoising team used an Attention U-Net base, then a second network predicting a corrective residual added to the base output to recover fine structure. — [arXiv 2606.16031](https://arxiv.org/pdf/2606.16031)
- **Noise2Detail.** A lightweight, data-free second pass that restores foreground detail lost in the first pass. — [arXiv 2510.15611](https://arxiv.org/pdf/2510.15611)
- **LIDnet.** Couples a denoiser with a lesion detector in collaborative training, and reports better denoising and detection on LDCT data. It is joint training, not a frozen-denoiser add-on. — [arXiv 2104.08845](https://ar5iv.labs.arxiv.org/html/2104.08845)
- **GAN denoisers can shrink lesions.** DU-GAN was reported to shrink lesion size at 5% dose, and CNR was used for low-contrast lesion assessment. — [CoreDiff, arXiv 2304.01814](https://arxiv.org/pdf/2304.01814)
- **PSNR/SSIM versus detectability.** Deep denoisers improved PSNR by 2.4-3.8 dB and SSIM by 0.05-0.11 over quarter-dose. Yet on a Laguerre-Gauss CHO low-contrast detectability task, the quarter-dose denoised outputs were worse than normal-dose CT. Citation: P. Kc, R. Zeng, IEEE NSS/MIC/RTSD 2024; arXiv 2412.02920. — [arXiv](https://arxiv.org/abs/2412.02920)
- **Detectability loss for Noise2Noise denoisers.** At one tested contrast, detectability fell after denoising in every run, by about 7-8% for supervised models, and the effect was contrast-dependent. — [arXiv 2609.31670](https://arxiv.org/pdf/2609.31670) (recent preprint, seen via snippet)

### Inferences
- **Feasible M1 add-on: a tiny corrector g.** Input channels are [y, f(y), r], plus optionally the matched-filter z-map from Section 1. The output is a mask or gain map M in [0,1], with x = f(y) + M ⊙ r, or a small residual correction.
  - Size: about 10-50k parameters, 3-5 conv layers.
  - Training data: L067 full and quarter-dose pairs with synthetic lesions inserted. Insert the same Gaussian or disc lesion (2-10 mm, -10 to -40 HU) into both the full-dose and the quarter-dose image (the noise is then real), so the target is full-dose + lesion. The f(y) outputs must be precomputed. At about 3 s per 64x64 patch, 2,000 patches take about 1.7 h, which is feasible.
  - Loss: MSE plus a lesion-region term, for example contrast error inside the mask.
  - Train g on precomputed outputs: f is frozen and never back-propagated.
- Constraining g to output a gating mask on r (rather than free pixels) bounds hallucination. The output can only contain things present in y or f(y).
- **Main overfitting risk:** one patient, synthetic lesion shape priors. Hold out slices and z-ranges, and test on real lesions in L067 (if annotated) separately from inserted ones.

### Gaps
- I found no reported data needs or gain numbers for frozen-denoiser lesion-aware correctors in LDCT.
- I did not find a CT paper on synthetic-lesion-insertion training for a post-hoc corrector (I searched once with these terms and got nothing).

## 5. Expected effect, cost, failure modes, and fair comparison against the whole-image blend

### Takeaway
Every method above can be written as x = f(y) + M ⊙ T(r), for some transform T and spatial gate M. The whole-image blend is the special case M = a, T = identity. A fair comparison therefore traces each method's full operating curve, not single points. Plot (noise or PSNR cost) against (lesion contrast recovered, or CHO/NPW detectability) by sweeping each method's strength parameter. Compare curves at matched noise standard deviation in flat liver, matched PSNR, and matched noise power spectrum.

### Cited Findings
- PSNR/SSIM improvements did not translate into low-contrast detectability, so a task-based observer (LG-CHO) is required. — [Kc & Zeng 2024](https://arxiv.org/abs/2412.02920)
- Twicing and Bregman iterations converge toward the noisy image y, so too many iterations re-inject noise. SOS can diverge at rho > 1 with tau = 1. — [Romano & Elad 2015](https://ar5iv.arxiv.org/html/1502.06220)
- PnP trades a small PSNR loss for better texture, a closer NPS match and better small-structure segmentation. — [Xu et al. 2022](https://arxiv.org/abs/2202.07173)
- Method noise of a good denoiser should look like noise, so residual structure is the diagnostic signal. — [Buades et al. 2005](https://math.ucdavis.edu/~saito/data/acha.read.s11/buades-coll-morel-siamrev.pdf)

### Inferences (summary table; costs are estimates for our M1 setup, not from sources)

| Method | Extra CT-Mamba passes per 64x64 | Expected effect | Main failure mode |
|---|---|---|---|
| Matched-filter / LoG-gated residual re-injection (Section 1, Candidate A) | 0 | Restores blob-like low-contrast signal where the residual is statistically non-noise | False positives from noise clumps (choose the z threshold by false-positive rate on lesion-free patches); edge and vessel leakage |
| Twicing with a smoothed residual | 0 (f_s is classical) or 1 (f_s = CT-Mamba) | Adds back low-frequency structure | Converges to y; re-adds correlated noise |
| SOS boosting | 2-3 (6-9 s) | Small global gains; nonlinearity of f may favour structure | Divergence; gains about 0.1 dB for strong denoisers |
| SAIF / RWP-style per-patch strength selection | 0-K | Local strength choice by estimated MSE or residual whiteness | Needs a correlated-noise model; patch-boundary artifacts |
| TTA / noise-resampling uncertainty blend | 8-16 (24-48 s) | Re-injects where the denoiser is unstable | Uncertainty is low on confidently removed lesions; highlights edges |
| Image-domain RED / PnP | 5-20 (15-60 s) | Texture/NPS closer to full dose | Becomes a fancy blend without a projection-domain model |
| Tiny learned gate g on (y, f(y), r) with lesion insertion | 0 at test time (f(y) precomputed) | Content-aware, task-tuned gate | Overfits to one patient and to the synthetic lesion shape; hallucination is bounded if the output is a gate on r |

- **Fair protocol.**
  - (1) For each method, sweep its parameter: z-threshold, rho, iteration count, lambda, or the gate scale.
  - (2) Measure noise cost: flat-liver standard deviation, NPS, and PSNR/SSIM against full dose on lesion-free regions.
  - (3) Measure lesion benefit: contrast recovery (mean HU inside the lesion relative to its true HU), CNR, and LG-CHO AUC/d' on inserted lesions with paired lesion-absent patches.
  - (4) Plot each method's curve against the a-sweep of the global blend. Report the gain in d' at equal noise standard deviation, and the noise reduction at equal d'.
  - (5) Report false-positive rate: the number of "detail" pixels re-injected in lesion-free patches.
  - Use the same 44 liver patches and the paired noise realisations from our diagnostic.

### Gaps
- None of the sources provides a published benchmark of content-aware residual re-injection against global blending at matched noise in LDCT. The protocol above is our own synthesis.
- The cost numbers are my estimates from the 3 s per patch figure, not measured.
