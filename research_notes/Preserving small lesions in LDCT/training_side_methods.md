# Training-time methods that make LDCT denoisers keep small low-contrast lesions

Scope: loss functions and training-data strategies for a CT-Mamba-style post-reconstruction denoiser. Context: a tumour-weighted MSE fine-tune (5x tumour weight, 30% tumour-centred patches) raised LiTS tumour Dice from 0.26 to 0.33, but 2 mm lesions are still mostly erased.

Verification legend: **[V]** = checked this session against the paper page or abstract. **[K]** = well-known citation from background knowledge, not re-fetched this session. Treat any [K] numbers as needing a check before they go in a paper. Where I give no numbers, I could not confirm any.

---

## 1. Task-based / observer losses

### Takeaway
There is direct, peer-reviewed or preprint evidence that (a) MSE-trained denoisers lose task information for *small* signals even while RMSE and SSIM improve, and (b) adding an observer-derived term during a **short fine-tune of an MSE-pretrained network** recovers detectability at a small MSE cost. The best match to our problem is the Lantz et al. "signal promoter" loss. It needs no observer network, just inserted signals and a correlation term, and it ran as a 1-epoch fine-tune.

### Cited Findings
- **Theory: denoising cannot add information, and deeper MSE denoisers lose more.** Li K, Zhou W, Li H, Anastasio MA, "Assessing the impact of deep neural network-based image denoising on binary signal detection tasks," *IEEE TMI* 40(9):2295-2305, 2021, doi:10.1109/TMI.2021.3076810 [V]. Findings:
  - Ideal-observer (CNN-IO), Hotelling (HO) and regularized-HO performance on denoised images *decreased* as denoiser depth increased.
  - Over the same depths, RMSE improved from 75.4 (noisy) to 13.1 (3 layers) and 11.5 (13 layers), and SSIM rose from 0.366 to 0.937 and 0.954.
  - For a large signal (width 3), detection efficiency stayed near 1. For **smaller signals, efficiency fell more steeply with depth**.
  - CHO and NPW results were fairly insensitive to depth. So the cheap linear observers can *miss* the information loss.
  - Source: [PMC8673589](https://pmc.ncbi.nlm.nih.gov/articles/PMC8673589)
- **Task-informed fine-tuning.** Li K, Li H, Anastasio MA, "On the impact of incorporating task-information in learning-based image denoising," arXiv:2211.13303, 2022 [V, abstract only]:
  - The DNN is pre-trained with a conventional loss, then **fine-tuned with a hybrid loss** (fidelity plus a numerical-observer detection-performance term). Signals are known statistically and backgrounds are known statistically (SKS/BKS), in a stylized LDCT study.
  - The paper studies depth and **restricting fine-tuning to specific layers**, and tests how well the result holds up when the test task differs from the training task.
  - The abstract reports only that task-informed training "can improve observer performance" and lets you trade off traditional against task-based image quality. A search snippet says the training data was built from a thoracic CT database with realistic inserted nodules.
  - Source: [arXiv 2211.13303](https://arxiv.org/abs/2211.13303). I could not extract numbers from the PDF.
- **Model-observer-inspired "signal promoter" loss (most directly usable).** Lantz M, Sidky EY, Reiser IS, Pan X, Ongie G, "Enhancing signal detectability in learning-based CT reconstruction with a model observer inspired loss function," arXiv:2402.10010, 2024 [V, full HTML]. Source: [arXiv html](https://arxiv.org/html/2402.10010v1)
  - **Loss:** `MSE + λ·SigPro`, with `SigPro = −(1/KN) Σ_k Σ_n ŝ_kᵀ [f(y_n + s_k) − f(y_n)]`. The term rewards a signal-present minus signal-absent output difference that correlates with the true signal. It approximates a linear-template SNR without the variance normalisation.
  - **Signals:** Gaussian blobs (FWHM 0.44 mm, amplitude 0.04 cm⁻¹) are added to the *noisy input*. Two variants: K = 1000 signals at random locations, or 1 fixed signal.
  - **Training:** pretrain with MSE only for 10 epochs, then **fine-tune for 1 epoch at lr 1e-5** with λ in [0, 0.2]. Twenty networks were trained across that λ range.
  - **Result:** the MSE-only U-Net had CHO AUC = **0.53 (near chance)**. The ideal observer on the data had AUC ≈ 0.86. "Add back the noise" (output = denoised + α·input) saturates at AUC ≈ 0.80.
  - The random-location signal promoter gave **higher AUC than add-back at equal MSE across the whole range**. The fixed-location variant did worse at large λ.
  - Chosen settings: λ = 0.005 (random locations), λ = 0.007 (fixed). Exact AUC/MSE pairs appear only in a figure.
  - Domain caveat: this is sparse-view breast CT, not LDCT.
- **Observer loss from a lesion-classification CNN.** Han M, Shim H, Baek J, "Low-dose CT denoising via convolutional neural network with an observer loss function," *Medical Physics* 2021 (also SPIE Med Imaging 2021, doi:10.1117/12.2581914) [V, abstract/snippet level]:
  - A CNN trained to classify lesion-present versus lesion-absent CT images is used as a feature extractor, in "SKE loss" and "SKS loss" variants.
  - Compared with pixel losses, it is reported to "preserve structure, edge, and texture" and "small structures and edges ... without introducing bias in CT number."
  - Sources: [SPIE](https://opticalengineering.spiedigitallibrary.org/conference-proceedings-of-spie/11595/1159544/Low-dose-CT-denoising-via-CNN-with-an-observer-loss/10.1117/12.2581914.full); [KAIST repository](https://koasas.kaist.ac.kr/handle/10203/297165). I did not get numbers.
- **SPECT analogue with an AUC result.** DEMIST (Rahman MA, Yu Z, Jha AK et al., IEEE TMI 2024) uses a hybrid fidelity plus detection-task loss. Its denoised images gave **significantly higher AUC** than the low-dose images and than a task-agnostic DL denoiser — [PMC11101197](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11101197/) [V, snippet]. Related work: Yu Z, et al., *Medical Physics* 2023, showed that a fidelity-trained denoiser gave **no** defect-detection gain, because it reduced defect contrast — [arXiv 2303.02110](https://arxiv.org/pdf/2303.02110) [V, snippet].
- **Evaluation confirms the problem on real LDCT denoisers.** Kc P, Zeng R (FDA), "Assessing the performance of CT image denoisers using LG-CHO for lesion detection," IEEE NSS/MIC/RTSD 2024, doi:10.1109/NSS/MIC/RTSD57108.2024.10658147 [V, abstract]. DL denoisers gained **2.4-3.8 dB PSNR** and **0.05-0.11 SSIM** over quarter-dose input, yet LG-CHO detectability stayed **below normal-dose**. A snippet gives the low-contrast insert as 3 mm, 14 HU — [arXiv 2412.02920](https://arxiv.org/abs/2412.02920).

### Inferences
- Our failure mode (2 mm lesions erased after the weighted-MSE fine-tune) is the textbook one predicted by Li et al. 2021. Small signals are the first to go, and more pixel-loss capacity makes it worse.
- **Cheapest high-value experiment:** add a Lantz-style SigPro term to the existing fine-tune. Insert random small low-contrast blobs into the noisy LiTS input and compute `ŝᵀ[f(y+s) − f(y)]`. This costs two forward passes per sample, needs no observer network and no full retraining, and uses λ around 1e-3 to 1e-2 with a low lr. It targets exactly the "keep the lesion difference signal" property that weighted MSE does not.
- Use a *random-location* signal set, and validate with a held-out CHO/LG-CHO on 2-10 mm, −10 to −40 HU inserts. Li et al. warn that CHO can be insensitive, so also check with a CNN observer or with our segmentation Dice.

### Gaps
- No numeric AUC/d' gains for Li, Li & Anastasio 2022 or Han et al. 2021 (PDF and full text were not readable here).
- No observer-loss study on liver LDCT (LiTS/Mayo) or on Mamba or wavelet architectures was found.

---

## 2. Synthetic lesion insertion, lesion-weighted losses and hard-example mining

### Takeaway
Inserting signals into the *training inputs* is the mechanism inside the best task-based losses: Lantz 2024 adds random signals, and Li 2022 adds inserted nodules. I found **no paper** that uses lesion insertion purely as data augmentation for a denoiser and reports detectability gains. Projection-domain lesion insertion is validated as realistic.

### Cited Findings
- Lantz et al. 2024: random-location inserted signals beat a single fixed-location signal at matched MSE — [arXiv 2402.10010](https://arxiv.org/html/2402.10010v1) [V].
- Li, Li & Anastasio 2022 built training pairs with realistic inserted nodules from a thoracic CT database, per a search snippet — [arXiv 2211.13303](https://arxiv.org/abs/2211.13303) [V, snippet].
- **Realistic insertion is feasible.** "Lesion insertion in the projection domain: methods and initial results" (Mayo Clinic, *Medical Physics* 2015): radiologists could not tell inserted lesions from real ones — [OSTI 22482434](https://www.osti.gov/biblio/22482434-lesion-insertion-projection-domain-methods-initial-results) [V, snippet].
- Lesion-blending augmentation improved a *classifier* on small chest CT training sets (IEEE TMI 2016), per a search snippet — [PMC5509514](https://pmc.ncbi.nlm.nih.gov/articles/PMC5509514) [V, snippet]. This is not a denoiser.
- A segmentation-oriented hybrid (Dice-loss) denoising is mentioned in the related-work search results ("Zhang et al."), but I could not pin down the citation.

### Inferences
- For us: insert 2-10 mm, −10 to −40 HU blobs (ideally lesion-shaped, with soft edges) into the *clean* LiTS slice **before** noise simulation. Then the label contains the lesion and the input has it under correct Poisson noise.
- Inserting in the sinogram domain and then simulating low dose is more faithful than image-domain addition. We already simulate low dose, so this is cheap.
- This extends our existing tumour-centred sampling to an unlimited supply of small lesions, which LiTS lacks. A curriculum that shrinks size and contrast over training is one form of hard-example mining.
- A weighted MSE on inserted-lesion pixels is still an MSE. Pairing insertion with the SigPro difference term (Section 1) is what directly rewards the contrast being kept.

### Gaps
- I found no reported numbers for "lesion-insertion augmentation only" in a CT denoiser.
- I found no hard-example mining (OHEM / focal-style) study for LDCT lesion preservation.

---

## 3. Perceptual / adversarial / edge / frequency / SSIM losses

### Takeaway
VGG and WGAN losses restore noise *texture* and edge sharpness. Task-based studies say they bring tSNR closer to normal-dose for most signals, but **not reliably for the smallest signal at low dose**. GAN-type losses also bring a hallucination risk. Frequency and wavelet losses are plausible for CT-Mamba's wavelet branches, but I found no lesion-detectability evidence for them.

### Cited Findings
- **Loss-function comparison with task-based metrics.** Kim B, Han M, Shim H, Baek J, "A performance comparison of CNN-based image denoising methods: the effect of loss functions on low-dose CT images," *Medical Physics* 46(9):3906-3923, 2019 [V, citation via search; content via the PMC9555720 snippet, which may be this paper or a follow-up]:
  - VGG-loss CNNs denoise more "naturally" than CNNs without VGG loss, and adding WGAN-GP improved the VGG-based networks.
  - VGG-loss CNNs gave tSNR closer to normal-dose "for all signals in most cases, though **not for a small signal at 25% dose**."
  - Source: [PMC9555720](https://pmc.ncbi.nlm.nih.gov/articles/PMC9555720). The page was blocked by a captcha, so I only have the snippet.
- In Li et al. 2021, a ResNet with perceptual loss reached RMSE 11.26 and SSIM 0.956. The observer-performance trends still held, so a perceptual loss did not escape the depth-related loss of task information — [PMC8673589](https://pmc.ncbi.nlm.nih.gov/articles/PMC8673589) [V].
- In CoreDiff's comparisons, **DU-GAN shrinks lesion size** at 5% dose. This is an explicit adversarial-loss failure on lesions — [CoreDiff arXiv 2304.01814](https://arxiv.org/html/2304.01814v2) [V, snippet].
- WGAN-VGG: Yang Q, Yan P, Zhang Y, Yu H, Shi Y, Mou X, Kalra MK, Zhang Y, Sun L, Wang G, *IEEE TMI* 37(6):1348-1357, 2018, doi:10.1109/TMI.2018.2827462 [K]. Readers judged it better for texture and noise, but its PSNR is lower than MSE-trained nets.
- Hallucination framework: Bhadra S, Kelkar VA, Brooks FJ, Anastasio MA, "On hallucinations in tomographic image reconstruction," *IEEE TMI* 40(11):3249-3260, 2021, doi:10.1109/TMI.2021.3077857 [K]. It defines hallucination maps (the null-space component of the error) and shows learned priors can add false structure.
- Focal frequency loss: Jiang L, Dai B, Wu W, Loy CC, ICCV 2021 [K]. It is generic image synthesis. I found no CT lesion-detectability evaluation.

### Inferences
- VGG and GAN losses mainly fix the "plastic" look. They are not a targeted fix for 2 mm, −20 HU lesions, and GAN losses can shrink or invent lesions. Low priority for our goal. If used, use a small weight and audit for hallucinations with lesion-absent inserts.
- A wavelet-subband-weighted L1 (up-weighting the mid-frequency bands where 2-10 mm blobs live) is a cheap add-on for CT-Mamba. It is unproven, so treat it as exploratory.
- SSIM / MS-SSIM: I found no lesion-specific evidence this session.

### Gaps
- No quantitative small-lesion results for focal frequency, wavelet-domain or gradient losses in LDCT.
- No confirmed numbers from Kim et al. 2019.

---

## 4. Noise2Noise / Noise2Sim / self-supervised denoisers

### Takeaway
I found no peer-reviewed evidence that self-supervised denoisers keep low-contrast detectability better than supervised MSE. The one CHO comparison found, a recent preprint, has them slightly *worse* (≈0.92 versus ≈0.93 of input detectability kept).

### Cited Findings
- "One Step Is Optimal: Unconditional Rectified Flows as Noise2Noise Denoisers for Low-Dose CT," arXiv:2609.31670 (2026 preprint, not peer-reviewed; venue unverified) [V, snippet]:
  - CHO on a signal-known-exactly / background-known-statistically (SKE/BKS) task.
  - Mean detectability kept relative to the input: **0.934 for supervised** models versus **0.919 for Noise2Sim and Noise2Void**.
  - Detectability was **lower after denoising in all 27 runs at 160 HU**. The effect depended on contrast, and the paper establishes no clear ranking.
  - Source: [arXiv 2609.31670](https://arxiv.org/pdf/2609.31670)
- Probabilistic self-learning LDCT (arXiv 2006.00327) reported lesion CNR 0.399, against 0.202 for the low-dose input and 0.359 for normal dose. CNR is not detectability, and a CNR above normal dose suggests over-smoothing of the background — [arXiv 2006.00327](https://arxiv.org/pdf/2006.00327) [V, snippet].
- A clinical self-supervised denoiser study (*Radiol Phys Technol* 2024) had better noise and edge reader scores, but slightly lower CNR/SNR than other algorithms — [PubMed 38413510](https://pubmed.ncbi.nlm.nih.gov/38413510/) [V, snippet].
- Background references [K]:
  - Noise2Inverse: Hendriksen AA, Pelt DM, Batenburg KJ, *IEEE TCI* 6:1320-1335, 2020.
  - Noise2Sim: Niu C, et al., *IEEE TMI* 2023.
  - Neighbor2Neighbor: Huang T, et al., CVPR 2021.
  - None of these reports a lesion-detectability metric, as far as I know.

### Inferences
- Noise2Noise-type training converges to the same conditional-mean (MMSE) estimator as supervised MSE, so it should share MSE's small-lesion smoothing. The preprint's numbers are consistent with that.
- These methods are not a fix for our problem. Their value would be training on real LDCT without paired data, which we don't need.

### Gaps
- No peer-reviewed observer-study comparison of N2N, Noise2Inverse or Neighbor2Neighbor against supervised training on LDCT.

---

## 5. Diffusion / posterior sampling / score-based LDCT

### Takeaway
CoreDiff reports the best lesion CT-number fidelity among its comparators, but on a single-paper, CNR-level evaluation. I found no independent small-lesion or hallucination study of diffusion LDCT denoisers. Diffusion models need full retraining with a new architecture, so they are not a small add-on.

### Cited Findings
- CoreDiff: Gao Q, Li Z, Zhang J, Zhang Y, Shan H, *IEEE TMI* 2024, doi:10.1109/TMI.2023.3320812 [K for DOI; content V, snippet]:
  - Generalized diffusion that starts from the LDCT image, not Gaussian noise, with an error-modulated module.
  - Its lesion evaluation uses CNR and mean lesion CT number. CoreDiff's lesion HU was closest to ground truth, and DU-GAN shrank the lesion.
  - Simulated dose only, with no observer or hallucination study.
  - Source: [arXiv 2304.01814](https://arxiv.org/html/2304.01814v2)
- Newer diffusion LDCT preprints (e.g. noise-inspired diffusion [arXiv 2506.22012](https://arxiv.org/pdf/2506.22012), and tunable-generalization diffusion [arXiv 2509.23885](https://arxiv.org/html/2509.23885v2)) focus on generalization. The search found no lesion-detectability results in them [V, snippet].
- Background [K]: Bhadra et al. 2021 TMI (above) is the standard warning that strong generative priors can hallucinate. Posterior sampling allows pixel-wise uncertainty maps (variance over samples), which could flag erased or invented lesions.

### Inferences
- Swapping CT-Mamba for diffusion is a full retrain with high hallucination risk for exactly the lesion sizes we care about. Low priority.
- An uncertainty map (from MC-dropout or a small ensemble of fine-tuned CT-Mamba heads) is a cheaper add-on for flagging regions where small lesions may have been erased.

### Gaps
- No d'/AUC for any diffusion LDCT method on 2-10 mm, −10 to −40 HU lesions.

---

## 6. Plug-and-play / unrolled data-consistency methods

### Takeaway
I found little LDCT-specific evidence. The one relevant item is a sparse-view CT plug-and-play (PnP) preprint that uses lesion insertion to test detectability and false lesions. Data-consistency approaches need projection data and a different pipeline, so they would be a full change, not an add-on to an image-domain CT-Mamba.

### Cited Findings
- "Learned Regularization for Sparse-View CT: Accuracy, Lesion Detectability and Distribution Shift of a Plug-and-Play Prior against Tuned Total Variation," arXiv:2611.18936 (2026 preprint) uses a lesion-insertion protocol to test detectability and false lesions. The search snippet gives no numbers — [arXiv 2611.18936](https://arxiv.org/pdf/2611.18936) [V, snippet].
- Lantz et al. 2024 is itself a learned-reconstruction (post-FBP U-Net) setting and shows the task loss transfers there — [arXiv 2402.10010](https://arxiv.org/html/2402.10010v1) [V].

### Inferences
- Since we simulate low dose ourselves, we have sinograms, so a data-consistency step (a few CG/SART steps after CT-Mamba) is technically possible. Data consistency can only restore what the measurements support, so it guards against hallucination more than it rescues erased 2 mm lesions.

### Gaps
- No peer-reviewed unrolled or PnP LDCT study with small-lesion d'/AUC was found this session.

---

## Summary: what to try, ranked by cost and evidence (author's synthesis)

| Method | Retrain? | Evidence for small low-contrast lesions |
|---|---|---|
| SigPro / observer-inspired difference loss with random inserted signals (Lantz 2024) | **Add-on fine-tune** (1 epoch, low lr) | Strong: AUC from 0.53 (MSE) to above add-back (≈0.80 ceiling) at equal MSE |
| Synthetic lesion insertion (2-10 mm, −10 to −40 HU) before the noise simulation | Add-on (data change) | Indirect: the mechanism behind the task losses; no standalone numbers |
| Hybrid CNN-observer loss (Han 2021; Li 2022) | Add-on fine-tune plus a separate observer CNN | Qualitative gains; numbers not retrieved |
| Add-back-the-noise blend (output + α·input) | None (inference-time) | AUC up to ≈0.80 versus 0.53 in Lantz; costs noise and MSE |
| VGG / WGAN losses | Fine-tune | Mixed: texture better, small-signal tSNR not reliably better, lesion shrinkage with GANs |
| Self-supervised (N2N, Noise2Sim) | Full retrain | Not better than supervised (preprint) |
| Diffusion (CoreDiff) | Full retrain, new architecture | Better lesion HU on CNR-level tests only; hallucination risk unquantified |
| PnP / data consistency | Pipeline change | No LDCT small-lesion evidence found |
