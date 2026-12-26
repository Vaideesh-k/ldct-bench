# Task-based image quality evaluation for low-contrast lesion detectability in CT (for judging DL low-dose CT denoisers)

Scope note: 17 tool calls were used. Several PMC full texts were behind a browser check, so some details come from Europe PMC abstracts, arXiv HTML, FDA pages or search snippets. Where a number comes only from a snippet, it is flagged. The formulas in the "implementation" sub-sections are the standard textbook forms (Barrett & Myers lineage, as used by the FDA LCD-CT tool and TG-233). The fetched pages name these methods but do not print the equations, so those items are labelled **[standard form, not verified from a fetched page]**.

---

## 1. Model observers (CHO with LG / Gabor / DDoG channels, NPW / NPWE), d' and AUC: computation, sample size, correlation with humans, validity for nonlinear DL denoisers

### Takeaway
The accepted practical surrogate is a **Laguerre-Gauss channelized Hotelling observer (LG-CHO)**, with Gabor or DOG channels as options. It is trained and tested on separate signal-present (SP) and signal-absent (SA) ROI sets, and reports AUC and d'. The FDA LCD-CT tool uses 200 SP/SA pairs, with about 100 pairs to train the template. Mayo work shows CHO performance correlates with human readers at R ≈ 0.95–0.97 on phantoms across dose levels and FBP/IR. For DL denoisers, independent studies find that **PSNR/SSIM gains of 2.4–3.8 dB do not translate into better CHO detectability**. Fourier-domain (TTF/NPS) NPW calculations can **overstate** the benefit of denoising, while spatial-domain (image-ensemble) observers agree better with humans.

### Cited Findings
**FDA LCD-CT tool (regulatory reference implementation)**
- The FDA "LCD-CT" Regulatory Science Tool (RST24MD08.01, 2023) is built to assess "advanced nonlinear CT image reconstruction and denoising methods." It implements a CHO with Laguerre-Gauss channels as the primary choice and Difference-of-Gaussian (DOG) and Gabor channels as options. It reports AUC and d'_snr per insert. Hotelling, NPW and NPWE are named in the literature but are not part of the tool. — [FDA LCD-CT RST page](https://www.fda.gov/medical-devices/regulatory-science-tools-catalog/lcd-ct-low-contrast-detectability-lcd-test-assessing-advanced-nonlinear-ct-image-reconstruction-and)
- Sample size: the LCD test example uses **200 SP/SA image pairs**. A nonsingular channel covariance needs at least **N(N+1)/2 samples for N channels** (for example, at least 15 for a 5-channel LG-CHO), and the page recommends **about 100 pairs for training**. The tool outputs mean ± SD of AUC and d', and ΔAUC and Δd' between two reconstructions. — [FDA LCD-CT RST page](https://www.fda.gov/medical-devices/regulatory-science-tools-catalog/lcd-ct-low-contrast-detectability-lcd-test-assessing-advanced-nonlinear-ct-image-reconstruction-and)
- MITA-LCD phantom inserts used by the tool: **3 mm/14 HU, 5 mm/7 HU, 7 mm/5 HU, 10 mm/3 HU**. — [FDA LCD-CT RST page](https://www.fda.gov/medical-devices/regulatory-science-tools-catalog/lcd-ct-low-contrast-detectability-lcd-test-assessing-advanced-nonlinear-ct-image-reconstruction-and)
- Stated limitations: the uniform background does not represent anatomy, patient size or clinical tasks; the simulated scanners are idealized (point focal spot, monoenergetic, Poisson noise only); and different model observers can give different AUCs on the same images. — [FDA LCD-CT RST page](https://www.fda.gov/medical-devices/regulatory-science-tools-catalog/lcd-ct-low-contrast-detectability-lcd-test-assessing-advanced-nonlinear-ct-image-reconstruction-and)
- The code is open source in Python and MATLAB, with fan-beam simulation through MIRT. It covers the uniform MITA-LCD phantom and a **nonuniform anatomical "Liver-LCD" phantom**, and has a dose-reduction estimation module (Python only) that compares AUC-vs-dose curves against an FBP reference. — [DIDSR/LCD_CT GitHub](https://github.com/DIDSR/LCD_CT)
- Methodological references the FDA tool cites:
  - Gallas & Barrett 2003, JOSA A, doi:10.1364/josaa.20.001725 (CHO variance and sample-size estimation)
  - Abbey & Barrett 2001, JOSA A, doi:10.1364/josaa.18.000473 (human/model observer efficiency)
  - Wunderlich et al. 2015, IEEE TMI, doi:10.1109/TMI.2014.2360496 (exact CIs for CHO AUC/d' with a train/test split)
  - Zeng et al. 2022, Med Phys, doi:10.1002/mp.15430
  - Zeng et al. 2020, JMI, doi:10.1117/1.JMI.7.4.042802
  - Ba et al. 2018, Med Phys, doi:10.1002/mp.12940
  - Vaishnav et al. 2014, Med Phys, doi:10.1118/1.4881148 (CT CHO with ROI/edge-mask channels vs human)
  - NEMA/MITA WP 1-2017

  — [FDA LCD-CT RST page](https://www.fda.gov/medical-devices/regulatory-science-tools-catalog/lcd-ct-low-contrast-detectability-lcd-test-assessing-advanced-nonlinear-ct-image-reconstruction-and)

**Applying LG-CHO to DL denoisers trained on Mayo data (FDA group)**
- Kc P & Zeng R, "Assessing the performance of CT image denoisers using Laguerre-Gauss Channelized Hotelling Observer for lesion detection," 2024 IEEE NSS/MIC/RTSD, arXiv:2412.02920.
  - Denoisers were trained on the 2016 Mayo LDGC data (6 patients, 1,560 slices of 512×512, 3 mm slices, sharp kernel) and tested on L506.
  - Denoisers: Bilateral, TV, BM3D, CNN3, REDCNN, GAN, DnCNN and U-Net.
  - LCD testing used **200 simulated CCT189 (MITA) scans** per dose (25/50/75/100%) plus 100 uniform water scans. Each scan gave 1 SP ROI per insert and **5 SA ROIs**, so **200 SP and 500 SA ROIs per insert**. **100 SP/SA pairs trained the CHO**; the rest were used for testing.

  — [arXiv:2412.02920 HTML](https://arxiv.org/html/2412.02920v1)
- In that study, quarter-dose PSNR/SSIM were:

  | Method | PSNR / SSIM |
  |---|---|
  | FBP | 35.2 dB / 0.83 |
  | REDCNN | 39.0 / 0.94 |
  | DnCNN | 38.6 / 0.94 |
  | BM3D | 37.7 / 0.90 |
  | GAN | 34.2 / 0.89 |
  | U-Net | 34.7 / 0.85 |

  Yet LG-CHO AUC for the 3 mm/14 HU insert was "not substantially better" than unprocessed quarter dose, and stayed **below normal-dose FBP**. Numeric AUCs appear only in a figure. — [arXiv:2412.02920 HTML](https://arxiv.org/html/2412.02920v1); [arXiv abstract](https://arxiv.org/abs/2412.02920)

**Correlation with human observers (Mayo Clinic)**
- Yu L, Chen B, Kofler JM, Favazza CP, Leng S, Kupinski MA, McCollough CH. "Correlation between a 2D channelized Hotelling observer and human observers in a low-contrast detection task with multislice reading in CT." Med Phys 2017;44(8):3990–3999, doi:10.1002/mp.12380.
  - Phantom with **18 low-contrast spheres** (6 sizes × 3 contrasts), scanned at **5 doses (CTDIvol 27, 13.5, 6.8, 3.4, 1.7 mGy)** with **100 repeats each**, reconstructed with FBP and ADMIRE.
  - **16 2AFC studies × 100 trials** (1,600 trials, 3 physicists).
  - Correlations with humans:

    | Comparison | R (95% CI) |
    |---|---|
    | 2D CHO vs 2D human reading | 0.972 (0.919–0.990) |
    | Multislice CHO vs multislice reading | 0.952 (0.865–0.984) |
    | 2D CHO vs multislice reading | 0.957 |

  — [Europe PMC / Wiley](https://aapm.onlinelibrary.wiley.com/doi/10.1002/mp.12380); [PubMed 28555878](https://pubmed.ncbi.nlm.nih.gov/28555878/)
- Earlier Mayo SPIE 2012 work (Leng/Yu/McCollough group) found that a **Gabor-channel CHO** "is highly correlated with human observer performance in CT images at different dose levels and lesion sizes when signal location is uncertain" (location-uncertain task, using a scanning observer). — [SPIE 2012 8313-58 PDF](https://iacl.ece.jhu.edu/proceedings/spie2012/DATA/8313_58.PDF); [Mayo Pure record](https://mayoclinic.elsevierpure.com/en/publications/correlation-between-model-observer-and-human-observer-performance/)
- A related search snippet reports a Pearson correlation of **0.93 (FBP) and 0.98 (MBIR)** between human and CHO performance in an iterative-reconstruction study. The specific paper was not verified. — [ResearchGate listing of Yu et al. 2017](https://www.researchgate.net/publication/317275654_Correlation_between_a_2D_Channelized_Hotelling_Observer_and_Human_Observers_in_a_Low-contrast_Detection_Task_with_Multi-slice_Reading_in_CT) (snippet only)
- A CHO often **overestimates** human performance. An **internal-noise** term is added to the channel covariance to match humans. (From a search summary of Mayo/Vaishnav-type work; the primary text was not read.) — [ResearchGate: Correlation between model observer and human observer…](https://www.researchgate.net/publication/255713688_Correlation_between_Model_Observer_and_Human_Observer_Performance_in_CT_Imaging_when_Lesion_Location_is_Uncertain)

**Validity for nonlinear and DL denoisers (caveats)**
- Poludniowski G, Titternes R, Flores J, Thor D. "Nonprewhitening model observers in the Fourier and spatial domain: a comparison of predictions for iterative and deep learning reconstruction in CT." Radiat Prot Dosimetry 2026;202(3-4):305–313, doi:10.1093/rpd/ncaf160.
  - Covers GE Revolution (IR and DLIR/TrueFidelity) and Siemens NAEOTOM Alpha, against a reader study.
  - **Fourier-domain NPW (TTF/NPS) calculations can overstate the benefits of denoising**, whereas **spatial-domain NPW** computed from image ensembles agreed well with human observers.
  - The Gaussian observer-response assumption added no substantial error.

  — [Europe PMC record PMC13152208](https://pmc.ncbi.nlm.nih.gov/articles/PMC13152208/)
- Sidky EY, Phillips JP, Zhou W, Ongie G, Cruz-Bastida J, Reiser IS, Anastasio MA, Pan X. "A signal detection model for quantifying over-regularization in non-linear image reconstruction." Med Phys 2021, doi:10.1002/mp.14703; arXiv:2010.03472.
  - Global-fidelity metrics such as RMSE "favor removal of subtle details in the image."
  - Proposes measuring the **loss of detectability between data domain and image domain** for a small signal as a proxy for lost fine detail.

  — [arXiv:2010.03472](https://arxiv.org/abs/2010.03472)
- Training with an MSE-only loss gave the best MSE but **AUC = 0.53** (near chance) for signal detection, which motivated a model-observer-inspired loss. — [arXiv:2402.10010](https://arxiv.org/pdf/2402.10010) (search snippet; full text not read)
- Tivnan M, Lee TC, Zhang R, Boedeker K, Cai L, Sulam J, Stayman JW. "Task-Driven CT Image Quality Optimization for Low-Contrast Lesion Detectability with Tunable Neural Networks." Proc SPIE 12463, 124631M (2023), doi:10.1117/12.2653936.
  - Used a 2 mm, +50 HU disc inserted in 50% of 64×64 patches, with a shallow NN observer (dense 32→8→1).
  - Best AUC was **0.775** at denoising strength α = 20%, against **0.698** for the MSE-trained baseline (α = 50%). Over-smoothing (α = 70–90%) was worst.
  - Detectability peaks at **partial** denoising.

  — [PMC10769460](https://pmc.ncbi.nlm.nih.gov/articles/PMC10769460/)
- Gong H, Kharat SA, Leng S, Yu L, Hsieh SS, Fletcher JG, McCollough CH (Mayo). "Improving low-contrast liver metastasis detectability in deep-learning CT denoising using adaptive local fusion driven by total uncertainty and predictive mean." Proc SPIE 13405, 134051K (2025), doi:10.1117/12.3047080.
  - Used patient abdominal CT with inserted lesions of **7, 9, 11 mm** at **15, 20, 25 HU** contrast, at 25/50/100% dose, with a ResNet denoiser.
  - Detectability was measured with a "clinically validated **deep-learning model observer**," reported as **LAUC** (localization AUC), with a Wilcoxon signed-rank test.
  - Fusing denoised and noisy images improved LAUC by **0.04–0.10** (P = 0.008) over the raw DL output.
  - The abstract states that DL denoising at aggressive dose reduction "can impair" detectability of small, low-contrast liver lesions.

  — [Europe PMC PMC12070600](https://pmc.ncbi.nlm.nih.gov/articles/PMC12070600/); [AMiner](https://aminer.org/pub/6824f5e6163c01c850f6c34f/improving-low-contrast-liver-metastasis-detectability-in-deep-learning-ct-denoising-using)
- Learned observers: a transformer-based observer was trained to approximate the LG-CHO for sinogram-denoising evaluation. — [arXiv:2212.12838](https://arxiv.org/pdf/2212.12838). For PET, a CNN observer agreed better with humans than NPWMF or CHO. — [SPIE 11316 (2020)](https://www.spiedigitallibrary.org/conference-proceedings-of-spie/11316/2547505/Deep-learning-based-model-observers-that-replicate-human-observers-for/10.1117/12.2547505.full)
- Human-reader counter-evidence: a 12-reader phantom study found a DL denoiser's low-contrast detectability **non-inferior to ADMIRE and superior to FBP**. — [Eur Radiol 2021, doi:10.1007/s00330-021-07810-3](https://link.springer.com/article/10.1007/s00330-021-07810-3)
- At 65% dose reduction, DL reconstruction had **inferior detection of small (≤0.5 cm) liver lesions** compared with standard dose (clinical reader study; snippet only). — [PMC12417284](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12417284/)

### Implementation details [standard form, not verified from a fetched page; consistent with the FDA tool and Gallas & Barrett 2003]
- **Data.** Let g be an ROI vectorized to length P, for example 64×64 centred on the lesion location (known location, SKE/BKE-like). Signal-present: g1 = denoise(b + s + n). Signal-absent: g0 = denoise(b + n). For a nonlinear denoiser, the signal must be inserted **before** denoising.
- **LG channels.** u_j(r) = (√2 / a) · exp(−π r² / a²) · L_j(2π r² / a²), with Laguerre polynomial L_j(x) = Σ_{k=0}^{j} C(j,k) (−x)^k / k!, for j = 0…J−1.
  - Typical J is 5–10. The width a is chosen relative to the lesion diameter (often around 1–2 × the lesion radius in pixels; tune per size).
  - Stack the channels into U (P × J) and compute channel outputs v = Uᵀ g.
- **CHO.** Δv̄ = mean(v1) − mean(v0). Pooled channel covariance K = ½(K0 + K1), with optional internal noise added to the diagonal. Template w = K⁻¹ Δv̄, applied to the training set. Test statistic t = wᵀ v on a **held-out** test set.
- **Detectability.** d' = (t̄1 − t̄0) / sqrt(½(σ0² + σ1²)). AUC is the Mann-Whitney U on test t values. Under a Gaussian assumption, AUC = Φ(d'/√2).
- **NPW / NPWE (spatial domain).** Template w = s̄ (mean signal difference, e.g. mean(g1) − mean(g0), which captures the nonlinear "effective signal"). NPWE convolves s̄ with an eye filter E(f) = f^n exp(−c f²) before taking t = wᵀ g. Compute d' empirically from t. The spatial-domain version is preferred for DL outputs (see Poludniowski 2026).
- **Gabor channels.** Use several frequency bands (for example 4–6 octave bands), orientations (0, 45, 90, 135°) and phases (0, π/2).
- **DDoG channels.** Abbey & Barrett: about 10 channels with σ_j = σ0 · αʲ (typical α ≈ 1.67, Q ≈ 1.67). These parameter values are recalled from the literature and were not verified here.

### Inferences
- For a liver-patch benchmark, the defensible primary metric is an **LG-CHO AUC/d' per (lesion size, contrast, dose, method)**, with **≥100 SP/SA training pairs and ≥100 independent test pairs** per condition, following FDA practice. Spatial-domain NPW is a secondary metric.
- The finding that PSNR rose 2.4–3.8 dB while CHO AUC did not improve, in Kc & Zeng 2024 (also Mayo data and REDCNN-class models), is directly analogous to the user's CT-Mamba setting. A similar dissociation should be expected and tested for.
- Because DL denoisers are nonlinear and signal-dependent, the "signal" that should be fed to template estimation is the **denoised SP minus denoised SA with matched noise**. The analytic inserted disc should not be used. This needs paired noise realizations, which the user's diagnostic pipeline already has.
- CHO validity has been established for FBP/IR. For DL there is no published CHO-vs-human correlation on patient liver data. Report CHO as a surrogate, and optionally add a CNN or deep-learning observer, which Mayo now uses for liver metastases.

### Gaps
- The exact LG width a, channel count and ROI size used by the FDA tool and by Kc & Zeng were not found on the fetched pages. Check `LCD-CT-UserManual.pdf` and `src/lcdct` in the GitHub repo.
- No numeric LG-CHO AUC values were extracted from Kc & Zeng (figure only).
- The Vaishnav et al. 2014 and Zeng et al. 2022 Med Phys results were not read, so no numbers are given for them.
- No peer-reviewed CHO-vs-radiologist correlation specifically for DL denoisers on patient data was found.

---

## 2. Lesion insertion (image vs projection domain), realistic lesion profiles, LDCT Grand Challenge lesion results, Mayo lesion annotations

### Takeaway
Mayo's **projection-domain insertion** (Chen B, Yu Z, Leng S, Yu L, McCollough CH, Med Phys 2015) is the gold standard. It was validated by radiologists, who could not distinguish 51 inserted real liver lesions from real ones. Image-domain insertion before denoising is the practical surrogate when sinograms are unavailable. It must be done **before** noise and denoising. The 2016 LDCT Grand Challenge showed that most denoisers barely changed reader detection of liver metastases at quarter dose. The mean per-lesion score was −24.2%, 11 of 20 sites showed a numerical JAFROC gain, and only 2 matched full dose.

### Cited Findings
- Chen B, Leng S, Yu L, Yu Z, Ma C, McCollough CH (Mayo), "Lesion insertion in the projection domain: Methods and initial results," Med Phys 2015, doi:10.1118/1.4935530. The paper is a framework for inserting segmented lesions into commercial-scanner raw projection data, which "can be potentially expanded to all geometries of CT scanners." — [OSTI record](https://www.osti.gov/biblio/22482434-lesion-insertion-projection-domain-methods-initial-results); [Zendy](https://zendy.io/title/10.1118/1.4935530)
- "Validation of a Projection-domain Insertion of Liver Lesions into CT Images," Acad Radiol 2016;23(10). **51 proven liver lesions** were segmented, forward projected and inserted into patient projection data. **Radiologists could not distinguish inserted from real lesions.** The author list was not confirmed in the fetched results. — [PubMed 27432267](https://pubmed.ncbi.nlm.nih.gov/27432267/); [summary](https://clinicaltree.github.io/posts/validation-of-a-projection-domain-insertion-of-liver-lesions-into-ct-images)
- The method has been extended to photon-counting CT for hepatic lesions (Mayo; Gong, Chang, Fletcher et al.), validated by CT number accuracy, SSIM and radiomics. — [Mayo Pure](https://mayoclinic.elsevierpure.com/en/publications/insertion-of-hepatic-lesions-into-clinical-photon-counting-detect/)
- Lesion parameters used by Mayo for DL denoiser detectability: inserted liver lesions of **7/9/11 mm at −15/−20/−25 HU contrast** (the abstract gives contrast magnitudes), at 25/50/100% dose. — [Gong et al. SPIE 2025, doi:10.1117/12.3047080](https://pmc.ncbi.nlm.nih.gov/articles/PMC12070600/)
- 2016 LDCT Grand Challenge: McCollough CH, Bartley AC, Carter RE, Chen B, … Yu L, Fletcher JG. "Low-dose CT for the detection and classification of metastatic liver lesions: Results of the 2016 Low Dose CT Grand Challenge." Med Phys 2017;44(10):e339–e352, doi:10.1002/mp.12345.
  - **Participation:** 103 registered, 22 submitted.
  - **Test data and readers:** 20 test cases at 25% dose (CTDIvol 3.0 ± 1.8 mGy, SSDE 3.5 ± 1.3 mGy), read by **11 senior residents/fellows**.
  - **Scoring:** JAFROC-type lesion localization.
  - **Results:** mean per-lesion normalized score **−24.2% (range −75.8% to +3%)**; per-case **47% (10–70%)**. **11/20** sites showed a numerical JAFROC improvement over quarter-dose commercial images, and **2 sites** were comparable to full-dose.
  - **Authors' caution:** wide CIs, so the results only motivate future testing.

  — [Europe PMC/PMC5656004](https://pmc.ncbi.nlm.nih.gov/articles/PMC5656004); [AAPM challenge page](https://www.aapm.org/GrandChallenge/LowDoseCT/); [Mayo CTCIC blog](https://ctcicblog.mayo.edu/2017/10/25/new-med-phys-publication-mccollough-et-al)
- The Grand Challenge data (30 abdominal CT studies) have been requested by more than 500 investigators. Access is through the corresponding author or TCIA. — [CTCIC blog](https://ctcicblog.mayo.edu/?p=589)
- Lesion edge profile: Tivnan et al. 2023 used a hard-edged 2 mm, +50 HU disc inserted **before** blur and noise. This is image-domain, and they acknowledge it as a limitation compared with projection-domain insertion. — [PMC10769460](https://pmc.ncbi.nlm.nih.gov/articles/PMC10769460/)

### Inferences
- For Mayo quarter/full-dose patch pairs without access to the reconstruction chain, the practical design is as follows:
  1. Make a lesion template: a soft-edged disc or sphere slice, for example c · ½[1 − tanh((r − R)/w)] with R = 1–5 mm and w ≈ 0.5–1 pixel. Then blur it by an approximation of the system PSF/TTF so that it looks like it passed through the scanner.
  2. Add the template to the **full-dose** patch.
  3. Add the paired quarter-minus-full-dose noise. Under a near-linear FBP assumption, this approximates the quarter-dose image with the lesion. In other words, x_QD+les = x_QD + (blurred lesion).
  4. Run the denoiser on both the SP and SA versions.

  This is "image-domain insertion before denoising." It ignores the dependence of quantum noise on lesion attenuation, which is small for −10 to −40 HU.
- Contrast −10 to −40 HU and size 2–10 mm overlaps Mayo's range (7–11 mm, 15–25 HU) and extends it to harder cases. Choose sizes and contrasts so that full-dose FBP AUC falls in about 0.7–0.95, which avoids ceiling effects.
- The Grand Challenge per-lesion score is a human JAFROC endpoint and cannot be reproduced without readers. Cite it as evidence that PSNR-style improvements did not reliably improve detection.

### Gaps
- No public per-lesion annotation format was verified for the "Low Dose CT Image and Projection Data" (TCIA LDCT-and-Projection-data) collection. Whether it includes lesion coordinates needs checking on TCIA.
- No recommended soft-edge width or contrast profile from a Mayo paper was retrieved. The tanh/sigmoid profile above is a suggestion.
- Grand Challenge winner identities and the specific winning methods were not retrieved.

---

## 3. Contrast-detail curves, CNR, TTF and NPS for nonlinear algorithms (AAPM TG-233), detectability index from TTF/NPS

### Takeaway
AAPM TG-233 (Samei et al., Med Phys 2019) defines a Fourier-domain detectability index d' built from the **task function W_task, the TTF (contrast- and noise-dependent resolution measured on the actual nonlinear output), and the NPS**. The default observer is NPW or NPWE. For DL outputs this formulation is known to **overstate** the benefits of denoising, because shift-invariance and stationarity break down. Spatial-domain, image-ensemble observers are preferred for DL, with TTF/NPS kept as descriptive characterizations.

### Cited Findings
- Samei E, Bakalyar D, Boedeker KL, et al. "Performance evaluation of computed tomography systems: Summary of AAPM Task Group 233." Med Phys 2019;46(11):e735–e756, doi:10.1002/mp.13763.
  - Characterizes CT in terms of a Fourier-domain, task-based detectability index.
  - Defines **d', W_task, NPW and the estimability index e'**.
  - Uses the **TTF** in place of the MTF, because MTF "may not represent" the response of nonlinear systems.

  — [AAPM RPT 233 PDF](https://www.aapm.org/pubs/reports/RPT_233.pdf); [Bohrium summary](https://www.bohrium.com/paper-details/performance-evaluation-of-computed-tomography-systems-summary-of-aapm-task-group-233/812746524936110081-10496); [arXiv:2301.08691](https://arxiv.org/pdf/2301.08691)
- An example application (arXiv:2301.08691, 2023) measured NPS, nNPS and TTF per TG-233 for three vendors' MBIR. It used an **NPWE observer for a 5 mm, 100 HU lesion**. Advanced MBIR gave higher d' than full or partial MBIR, and nNPS/NPS/TTF behaved differently across systems. — [arXiv:2301.08691](https://arxiv.org/pdf/2301.08691)
- For nonlinear reconstruction, resolution is contrast- and noise-dependent. A **low-contrast, patient-specific TTF** has been proposed (Smith et al., Med Phys 2021, doi:10.1002/mp.15309). — [search summary citing doi 10.1002/mp.15309](https://scholars.duke.edu/publication/1500592) (not read in full)
- An automated TG-233 TTF measurement software was validated on several phantoms (J. Imaging 2025;11(8):277). — [MDPI J Imaging](https://www.mdpi.com/2313-433X/11/8/277); [PMC12387721](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12387721/)
- The AAPM 2018 symposium noted that nonlinear iterative reconstruction "creates new challenges for quantitative assessment." — [AAPM 2018 abstract](https://w3.aapm.org/meetings/2018AM/programInfo/programAbs.php?aid=40495)
- For DL reconstruction, Fourier-domain NPW calculations overstate denoising benefit, while spatial-domain NPW matches readers. — [Poludniowski et al. 2026, doi:10.1093/rpd/ncaf160](https://pmc.ncbi.nlm.nih.gov/articles/PMC13152208/)

### Implementation details [standard TG-233 forms, not verified line by line from the fetched report]
- **Task function.** W_task(f) = FT of the lesion profile (designer contrast × disc of diameter D, optionally with a soft edge).
- **NPW.** d'²_NPW = [∬ |W|² TTF² df]² / ∬ |W|² TTF² NPS df.
- **NPWE.** d'²_NPWE = [∬ |W|² TTF² E² df]² / ∬ |W|² TTF² NPS E⁴ df (+ internal noise term N_i), with eye filter E(f) = f^n · exp(−c f²). TG-233 uses specific n and c values for a typical viewing distance and display; check the report.
- **NPS from paired data.** In a uniform liver ROI, take the difference images (x_QD,denoised − x_FD,denoised)/√2 or repeated noise realizations. NPS(f) = (Δx Δy / (N_x N_y)) · ⟨|FT(ROI − mean)|²⟩. Note that full-dose is not noise-free, so this measures combined noise.
- **TTF.** Edge-spread from a circular insert of the **same low contrast** as the task (e.g. −20 HU). Radially bin to an ESF, differentiate to an LSF, then FFT. Low-contrast TTF needs many averaged realizations.
- **CNR and contrast-detail.** CNR = |μ_lesion − μ_bg| / σ_bg. A contrast-detail curve plots the threshold contrast at which d' or AUC reaches a criterion (for example AUC = 0.8, or d' = 1.5) against lesion diameter, per method.

### Inferences
- TTF/NPS/d'_TG233 should be reported as a **characterization** (texture shift and resolution loss at low contrast). It should not be the primary detectability endpoint for CT-Mamba and the other DL denoisers, because the Fourier assumptions fail. The primary endpoint should be an ensemble CHO/NPW on inserted lesions.
- Contrast-dependent TTF is directly relevant to the user's "low-pass footprint" diagnostics: a denoiser whose TTF at −20 HU is much lower than at high contrast is signalling exactly the loss of small, low-contrast lesions.

### Gaps
- The exact TG-233 eye-filter constants and the recommended NPS ROI size and count were not extracted from the report PDF.
- Smith et al. 2021 was not read.

---

## 4. Practical recommendations: paired designs, bootstrap CIs, accepted surrogate when MRMC is unavailable

### Takeaway
When human MRMC studies are not feasible, the accepted surrogate (FDA LCD-CT, Mayo CTCIC) is **CHO-based AUC/d' with train/test separation and reported uncertainty**, plus difference statistics (ΔAUC, Δd') between methods on the **same** noise realizations. Mayo has moved toward **deep-learning model observers with localization AUC (LAUC)** and paired **Wilcoxon signed-rank** tests for patient-background liver lesions.

### Cited Findings
- The FDA tool reports mean ± SD of AUC and d' and, for method comparison, **ΔAUC and Δd' between two reconstructions**. It also has a dose-reduction estimator that compares AUC-vs-dose curves against FBP. — [FDA LCD-CT RST](https://www.fda.gov/medical-devices/regulatory-science-tools-catalog/lcd-ct-low-contrast-detectability-lcd-test-assessing-advanced-nonlinear-ct-image-reconstruction-and); [GitHub](https://github.com/DIDSR/LCD_CT)
- Statistical references for CHO uncertainty: Gallas & Barrett 2003 (doi:10.1364/josaa.20.001725) and Wunderlich et al. 2015 IEEE TMI (doi:10.1109/TMI.2014.2360496), both cited by the FDA tool. — [FDA LCD-CT RST](https://www.fda.gov/medical-devices/regulatory-science-tools-catalog/lcd-ct-low-contrast-detectability-lcd-test-assessing-advanced-nonlinear-ct-image-reconstruction-and)
- Mayo 2025 used a paired Wilcoxon signed-rank test across lesion conditions to compare LAUC between denoising variants (P = 0.008). — [Gong et al. SPIE 2025](https://pmc.ncbi.nlm.nih.gov/articles/PMC12070600/)
- Mayo 2017 validated the CHO against 2AFC human studies of 100 trials each, with 100 repeated scans per condition. — [Yu et al. Med Phys 2017](https://aapm.onlinelibrary.wiley.com/doi/10.1002/mp.12380)
- The Grand Challenge used JAFROC with 11 readers, and the authors warned that CIs were wide even then. This shows that small reader studies are underpowered. — [McCollough et al. 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5656004)

### Inferences (recommended protocol for ldct-bench)
1. **Paired design.** For each liver patch location and each noise realization, generate SP and SA from the same background and the same quarter-dose noise. Run all methods (FBP-QD, FD, CT-Mamba, REDCNN, …) on identical inputs. Methods then differ only by the denoiser.
2. **Grid.** Sizes {2, 3, 5, 7, 10} mm × contrasts {−10, −20, −30, −40} HU. Aim for at least 200 SP/SA pairs per cell (100 train / 100 test, as in FDA practice). Use 5–10 LG channels with width tuned per size.
3. **Background.** Patient liver backgrounds are not stationary. Either use an SKE/BKS CHO with many different background locations, or use the FDA Liver-LCD phantom as a second, uniform-texture check.
4. **Uncertainty.** Bootstrap over **patches/backgrounds (cases)**, resampling train/test splits together, to get 95% CIs for AUC, d', ΔAUC and Δd'. Also report a paired test (Wilcoxon) across the size × contrast cells.
5. **Secondary metrics.** Spatial-domain NPW/NPWE d'; TG-233 NPS/TTF at low contrast; CNR; contrast-detail curves (threshold contrast at AUC = 0.8 vs size).
6. **Reporting.** State explicitly that CHO is validated against humans for FBP/IR (R ≈ 0.95–0.97), and that for DL it is a surrogate.

### Gaps
- No published consensus sample size for bootstrapping CHO CIs on patient-background patches was found. The 100/100 split comes from FDA phantom practice.
- The specific Mayo "clinically validated deep-learning model observer" architecture and its validation paper were not retrieved.
- Whether the FDA LCD-CT Python package supports localization (LROC/LAUC) or only known-location tasks was not confirmed.
