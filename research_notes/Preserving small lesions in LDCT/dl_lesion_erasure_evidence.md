# Evidence that DL low-dose CT denoisers / DL reconstruction remove, blur or hallucinate small low-contrast (liver) lesions

Scope note: about 20 tool calls. RSNA (pubs.rsna.org) returned 403 and PMC returned a bot check on several pages, so some Radiology and Eur Radiol numbers come from PubMed abstracts and search-result snippets, not full texts. Those items are marked "(abstract/snippet)". Nothing below is invented. Items I could not verify are listed under Gaps.

## Q1. Studies showing DL denoising/reconstruction lowers low-contrast detectability or removes small lesions

### Takeaway
The strongest patient evidence is on liver metastases. At large dose cuts (about 65%) and for lesions of 5 mm or less, commercial DLR (GE TrueFidelity) misses many lesions that standard-dose FBP finds. Lesions larger than 5 mm are mostly preserved. Model-observer and phantom studies show the same pattern: PSNR/SSIM gains do not carry over to detecting small low-contrast signals, and DLR reduces low-contrast spatial resolution and lesion contrast by a few HU.

### Cited Findings
**Patient studies (liver)**
- Jensen CT et al., "Reduced-Dose Deep Learning Reconstruction for Abdominal CT of Liver Metastases", *Radiology* 2022;303(1):90-98, doi:10.1148/radiol.211838, PMID 35014900, NCT03151564. Prospective study of 51 patients with biopsy-proven colorectal liver metastases. Standard-dose and 65%-reduced-dose portal venous scans were taken in the same breath hold. Metastasis CNR was higher with reduced-dose DLIR (3.9) than with standard-dose FBP (3.5), so image quality looked better. Even so, standard-dose FBP detected 63/65 lesions of 0.5 cm or less, while reduced-dose DLIR detected only 47/65 (about 72% vs 97%). Lesions larger than 0.5 cm were preserved. Overall lesion accuracy was 67.1% vs 80.1%, and reader confidence was lower. (abstract/snippet) — [PubMed](https://pubmed.ncbi.nlm.nih.gov/35014900/); [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC8962777)
- Same study, from a search summary: a 0.5 cm low-contrast metastasis was missed by all readers at reduced dose but detected at standard-dose FBP. Reduced-dose DLIR also gave inferior lesion characterisation. (snippet) — [Radiology](https://pubs.rsna.org/doi/10.1148/radiol.211838)
- A 2025 *European Radiology* multireader study (DOI 10.1007/s00330-025-11596-z, standard vs reduced dose with DLR) found no detection difference between algorithms within a dose level. Detection of the 233 lesions of 10 mm or less fell as dose dropped despite DLR denoising: 185 detected (79.4%) at standard-dose IR vs 128 (54.9%) at medium-dose DLR. (snippet; full text blocked) — [PMC12417284](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12417284/)
- Low-dose liver CT (33% dose) with DL denoising vs standard-dose MBIR (*Radiology: AI* 2023): noise fell significantly, but lesion characterisation and reader confidence were inferior overall. (snippet) — [Radiol AI](https://pubs.rsna.org/doi/pdf/10.1148/ryai.230192)
- Cao J, Mroueh N, et al., "Detectability of Hypoattenuating Liver Lesions with Deep Learning CT Reconstruction: A Phantom and Patient Study", *Radiology* 2024, doi:10.1148/radiol.232749. Readers scored 86 hypoattenuating liver lesions. They found no significant difference in qualitative low-contrast detectability between ASIR-V 40% and DLIR low/medium/high (P > .05). DLIR lowered low-contrast lesion attenuation by 2.8-3.6 HU. (abstract/snippet) — [Radiology](https://pubs.rsna.org/doi/abs/10.1148/radiol.232749)
- Mayo Clinic project description: greater dose reductions compromised signal detectability for low-contrast lesions such as liver metastases, in DL reconstruction and denoising evaluated with projection-domain lesion insertion. — [Mayo project page](https://mayoclinic.elsevierpure.com/en/projects/diagnostic-performance-assessment-and-dose-optimization-using-pat-7/)
- McCollough CH et al., "Low-dose CT for the detection and classification of metastatic liver lesions: Results of the 2016 Low Dose CT Grand Challenge", *Med Phys* 2017, doi:10.1002/mp.12345. This used the same Mayo 2016 data that CT-Mamba is trained on. Radiologists read quarter-dose images processed by challenge denoisers, and there were large differences in liver-metastasis detection between noise-reduction methods. A search summary gave mean per-lesion and per-case normalized scores of -24.2% and 47%, which I could not check against the paper. — [Med Phys PDF](https://aapm.onlinelibrary.wiley.com/doi/pdfdirect/10.1002/mp.12345); [Semantic Scholar](https://www.semanticscholar.org/paper/Low%E2%80%90dose-CT-for-the-detection-and-classification-of-McCollough-Bartley/e7a2ff4a560b80be767f02182688cc217a034623)

**Phantom / model-observer studies**
- Solomon J, Lyu P, Marin D, Samei E, "Noise and spatial resolution properties of a commercially available deep learning-based CT reconstruction algorithm", *Med Phys* 2020;47(9):3961-71, doi:10.1002/mp.14319 (Duke). High-contrast resolution was essentially unchanged (less than 3% change in TTF f50). Low-contrast TTF f50 dropped by up to 36% with TrueFidelity and up to 42% with ASiR-V compared with FBP. Noise was locally nonstationary near high-contrast edges. This is the clearest measurement showing that DLR blurs low-contrast edges specifically. (abstract) — [Duke](https://physics.duke.edu/publications/noise-and-spatial-resolution-properties-commercially-available-deep-learning-based-ct); [Zendy](https://zendy.io/title/10.1002/mp.14319)
- Kc P, Zeng R (FDA), "Assessing the performance of CT image denoisers using Laguerre-Gauss Channelized Hotelling Observer for lesion detection", IEEE NSS/MIC/RTSD 2024, arXiv:2412.02920. Quarter-dose DL-denoised outputs gained 2.4-3.8 dB PSNR and 0.05-0.11 SSIM, yet their LG-CHO detectability was below that of normal-dose CT. — [arXiv](https://arxiv.org/abs/2412.02920)
- FDA pediatric-phantom framework: the gain in low-contrast lesion detectability from DL denoising showed no advantage in the youngest and smallest patients. — [FDA](https://www.fda.gov/media/168525/download)
- FDA LCD-CT tool: an FDA regulatory-science model-observer test meant for nonlinear reconstruction and denoising, DL included, because standard metrics do not capture low-contrast detectability. It notes that different model observers can give different AUCs on the same images. — [FDA LCD-CT](https://www.fda.gov/medical-devices/regulatory-science-tools-catalog/lcd-ct-low-contrast-detectability-lcd-test-assessing-advanced-nonlinear-ct-image-reconstruction-and)
- Li K, Zhou W, Li H, Anastasio MA, "Assessing the Impact of Deep Neural Network-Based Image Denoising on Binary Signal Detection Tasks", *IEEE TMI* 2021;40(9):2295-2305, doi:10.1109/TMI.2021.3076810. Under SKE/BKS tasks with ideal-observer and linear-observer efficiencies, linear CNN, nonlinear CNN and ResNet denoisers can lose task-relevant information. Deeper networks did not necessarily mean better detection. — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC8673589); [arXiv](https://arxiv.org/abs/2104.14037v1)
- Lantz M, Sidky EY, Reiser IS, Pan X, Ongie G, "Enhancing signal detectability in learning-based CT reconstruction with a model observer inspired loss function", arXiv:2402.10010 (2024). This is sparse-view breast CT, not LDCT. The MSE-only network had the lowest test MSE (0.43e-5) but signal-detection AUC of only 0.53, near chance. Test signals were Gaussian, FWHM 0.44 mm, amplitude about 0.02 cm^-1, and the ideal-observer AUC on the data was 0.86. Adding the noisy FBP back raised AUC to about 0.80. — [arXiv HTML](https://arxiv.org/html/2402.10010)

**Hallucination**
- Bhadra S, Kelkar VA, Brooks FJ, Anastasio MA, "On hallucinations in tomographic image reconstruction", *IEEE TMI* 2021;40(11):3249-3260, arXiv:2012.00646. They define a hallucination map from the measurement-component and null-component split. A U-Net applied to an out-of-distribution object produced false structures that PLS-TV and DIP did not. — [arXiv](https://arxiv.org/abs/2012.00646); [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC8673588)
- A comparison of interpretable DL LDCT denoisers states that possible hallucinations call for interpretation methods. In that study, noise and denoising did not significantly affect detectability of the abdominal lesions tested. — [ResearchGate](https://www.researchgate.net/publication/374098799_Reducing_the_risk_of_hallucinations_with_interpretable_deep_learning_models_for_low-dose_CT_denoising_comparative_performance_analysis)

### Inferences
- The size threshold matches our finding. Patient-level erasure clusters at 5 mm or less (Jensen: 97% down to 72% detection) and degrades up to 10 mm (2025 Eur Radiol: 79% down to 55%). Our 2 mm lesion keeping 20% of its contrast and our 15 mm lesion keeping 65% fit the same curve. Even our 15 mm retention looks worse than commercial DLR, where Cao reports only a 2.8-3.6 HU loss on low-contrast lesions.
- Lantz et al. found an MSE-optimal network with AUC near chance. That is the closest published analogue to our noise-free result, where a 2 mm lesion keeps only 29% of its contrast. The loss of contrast is a property of the learned mapping, not of noise.
- "Better PSNR, worse detectability" is reproduced by FDA (Kc and Zeng), by Jensen (higher CNR but fewer small lesions detected) and by Lantz.

### Gaps
- I could not get full texts of Jensen 2022, Cao 2024 or the 2025 Eur Radiol study to extract CTDIvol values, per-reader AUCs or lesion HU contrast.
- I found no FDA paper by "Li, Badano, Zeng" comparing generative and MSE-trained denoisers. The closest FDA items are Kc and Zeng (2024) and the LCD-CT tool. That attribution may be a mix-up with Li K, ..., Anastasio (IEEE TMI 2021).
- I found no PixelShine-specific liver reader study, and no Canon AiCE liver-lesion reader study in this pass.
- Greffier et al.: I found only their chest and abdominal phantom d' studies. I found no patient study by them showing detectability loss.

## Q2. Mechanistic explanations

### Takeaway
The literature's main explanation is that pixel-wise (MSE/L1) losses are insensitive to small, low-contrast features and turn CNNs into low-pass filters that act like a conditional mean. A small, faint blob is statistically indistinguishable from a noise fluctuation, so the MSE-optimal output averages it away. DLR measurably lowers low-contrast resolution but not high-contrast resolution, which shows the nonlinearity depends on contrast. I found no published per-layer or per-frequency-band attribution analysis of where small signals are lost.

### Cited Findings
- Pixel-wise losses "are insensitive to small and/or low-contrast features" and are not aligned with detection tasks. MSE-trained CNNs can act as low-pass filters that reduce the visibility of high-frequency elements, while perceptual losses preserved mid and high frequencies better. — [Lantz et al. arXiv:2402.10010](https://arxiv.org/html/2402.10010)
- The fix in that paper is a "signal promoter" loss term, λ·SigPro, the negative correlation between a signal template and f(y+s)-f(y), averaged over signals and images. At fixed MSE it gives higher AUC than adding noisy FBP back. This is essentially a linearised "signal transfer" penalty, which is exactly the quantity we measure as contrast retention. — [arXiv HTML](https://arxiv.org/html/2402.10010)
- Contrast-dependent nonlinearity: with DLR, low-contrast TTF f50 drops by up to 36% while high-contrast TTF stays within 3%. This explains why small low-contrast lesions blur while edges and vessels look sharp. — [Solomon et al. Med Phys 2020](https://physics.duke.edu/publications/noise-and-spatial-resolution-properties-commercially-available-deep-learning-based-ct)
- Out-of-distribution input leads to prior-driven null-space structures (hallucinations) in U-Net reconstructions. — [Bhadra et al. IEEE TMI 2021](https://arxiv.org/abs/2012.00646)
- Training-dose dependence: a generalizability study of REDCNN found that training with mixed-dose data preserved low-contrast resolution better than training with quarter-dose data only. — [Generalizability over dose, kernel, slice thickness (UMich deepblue)](https://backend.production.deepblue-documents.lib.umich.edu/server/api/core/bitstreams/07e9ed1a-5066-4012-a2e9-5091210d603c/content)
- A systematic review notes that MSE-only U-Nets produce over-smoothed images with reduced perceptual quality for identifying low-contrast lesions. — [PMC11502640](https://pmc.ncbi.nlm.nih.gov/articles/PMC11502640/)

### Inferences
- In the conditional-mean view, the output at a 2 mm, -20 HU blob is E[x|y]. When the training set rarely contains such blobs, the posterior puts most mass on "uniform liver plus noise", so the estimate shrinks toward the background. This predicts that retention falls with smaller size and lower contrast, and that it persists without noise because the learned prior is unchanged. That matches our 29% noise-free retention.
- Our finding that the low-frequency branch plus the H/V detail branches cancel small blobs is consistent with the low-pass, conditional-mean account, but no prior paper localises the loss to specific sub-bands or layers. That would be a novel contribution worth stating as such.

### Gaps
- I found no paper that formally analyses spectral bias (Rahaman et al. style) for CT denoisers on lesions, and no layer-wise or wavelet-band attribution of signal loss.
- I found no quantitative count of small lesions in the Mayo 2016 training data. The training-data scarcity argument stays an inference.

## Q3. Conditions under which DL denoisers DID preserve detectability

### Takeaway
DLR preserved or improved low-contrast detectability when dose cuts were moderate (about 30-50%), when lesions were larger than about 5 mm, when tested in uniform phantoms against FBP, and with high-strength vendor DLR trained on high-quality targets. Task-informed losses (signal promoter, model-observer losses) and uncertainty-guided blending restore detectability in research settings.

### Cited Findings
- Njølstad T, Jensen K, Dybwad A, Salvesen Ø, Andersen HK, Schulz A, *Eur J Radiol Open* 2022;9:100418, doi:10.1016/j.ejro.2022.100418. Phantom study with 20 readers in 2AFC, a semi-anthropomorphic liver phantom (Weq 29.8 cm), lesions 4/6/8 mm hyperdense and 8 mm hypodense, 5-25 mGy CTDIvol, GE TrueFidelity. Against FBP, DLH improved percent-correct by 9.6 p.p. at 5 mGy and 12.3 p.p. at 10 mGy (p ≤ .004). Adjusted odds ratios vs FBP were DLL 1.41, DLM 2.05, DLH 3.20. Estimated dose-reduction potential vs FBP was 20%, 39% and 55%, and vs ASiR-V 50% it was 21% (DLM) and 42% (DLH). DLL was never significantly better than IR50, and DLM was not significant vs IR50 at any dose. Lesion HU contrast is not reported, and the authors have GE research agreements. — [PMC8980706](https://pmc.ncbi.nlm.nih.gov/articles/PMC8980706/)
- Racine D, Becce F, Viry A, et al., *Physica Medica* 2020, Lausanne. NPW-eye model observer with simulated low-contrast (|ΔHU| = 50) and high-contrast (500 HU) abdominal lesions. DLIR outperformed ASiR-V at all doses tested. — [Serval UNIL](https://serval.unil.ch/notice/serval:BIB_81C7788CA0E0)
- Greffier et al., *QIMS* 2022, Canon AiCE vs AIDR 3D, d' task-based. Estimated dose reduction was 79% for a small calcification and 57% for a large mass. In the chest, high-strength AiCE gave higher d' than TrueFidelity high, but changed noise texture. — [PMC8666764](https://pmc.ncbi.nlm.nih.gov/articles/PMC8666764); [PubMed 37949769](https://pubmed.ncbi.nlm.nih.gov/37949769)
- A TrueFidelity phantom study (Montpellier, HAL) found higher d' for DLIR-H than for ASiR-V 100% on a small low-contrast lesion. — [HAL](https://hal.umontpellier.fr/hal-03349978)
- A 24-reader phantom study found some DLIR weightings non-inferior for low-contrast detectability at up to 90% dose reduction vs routine-dose FBP/IR. This claim is from a snippet and should be checked before citing. — [search result via PMC11269546](https://pmc.ncbi.nlm.nih.gov/articles/PMC11269546)
- Lyu P et al. (Duke), *Eur Radiol* 2023, doi:10.1007/s00330-023-10033-3. At 30% and 50% dose reduction, DLIR was non-inferior to full-dose FBP/IR for hepatic-metastasis detection. (snippet) — [Springer](https://link.springer.com/content/pdf/10.1007/s00330-023-10033-3.pdf)
- A Mayo AJR study of frequency-split multiband-filtration denoising found that at 50% dose reduction, liver-metastasis detection did not differ significantly for any reader. Note that this method is not DL. — [AJR](https://ajronline.org/doi/10.2214/AJR.22.27806)
- Kanan et al., *Insights Imaging* 2024: high-strength DLR found more liver metastases than hybrid IR at the same dose. — [Insights Imaging](https://insightsimaging.springeropen.com/counter/pdf/10.1186/s13244-024-01753-1.pdf)
- Mitigation methods. Gong H, Kharat SA, Leng S, Yu L, Hsieh SS, Fletcher JG, McCollough CH, "Improving low-contrast liver metastasis detectability in deep-learning CT denoising using adaptive local fusion driven by total uncertainty and predictive mean", *Proc SPIE* 2025. Locally blends the DL output with the input where uncertainty is high, evaluated with a DL model observer on Mayo lesion-inserted data. I could not retrieve the numbers. — [AMiner](https://aminer.org/pub/6824f5e6163c01c850f6c34f/improving-low-contrast-liver-metastasis-detectability-in-deep-learning-ct-denoising-using); [ResearchGate](https://www.researchgate.net/publication/390617578_Improving_low-contrast_liver_metastasis_detectability_in_deep-learning_CT_denoising_using_adaptive_local_fusion_driven_by_total_uncertainty_and_predictive_mean)
- A 2026 uncertainty-quantification framework for a pre-trained CT denoiser, evaluated with a clinically validated DL model observer, reported improved lesion detectability. — [PMC13244360](https://pmc.ncbi.nlm.nih.gov/articles/PMC13244360/)
- Tunable, task-driven networks have been optimised for low-contrast lesion detectability. — [PMC10769460](https://ncbi.nlm.nih.gov/pmc/articles/PMC10769460); [SPIE 12463](https://journals.spiedigitallibrary.org/conference-proceedings-of-spie/12463/124631M/Task-driven-CT-image-quality-optimization-for-low-contrast-lesion/10.1117/12.2653936.full)

### Inferences
- "Positive" studies are mostly phantoms compared against FBP at the same dose, with lesions of 4-8 mm or larger. "Negative" studies are patient studies at about 65% dose reduction with lesions of 5 mm or less. The disagreement is mostly about dose level, size and the reference standard, not a real contradiction.
- Our band keep-gate and blending experiments (diagnostic part 3) belong to the same family as Gong et al.'s adaptive local fusion and the "add noisy FBP back" baseline in Lantz et al. Both are published precedents for recovering signal by blending.

### Gaps
- Most positive DLR studies are vendor DLR (GE, Canon) trained on proprietary high-dose and MBIR targets, so they are not directly comparable to an academic MSE-trained denoiser trained on Mayo 2016.

## Q4. Liver-specific context (hypoattenuating metastases, PV-phase contrast, LiTS sizes)

### Takeaway
The clinically critical lesions are hypoattenuating colorectal metastases of 5 mm or less in the portal venous phase, which is exactly where DLR at reduced dose fails (Jensen). I found no specific citable numbers in this pass for typical portal-venous lesion-to-liver contrast or for the LiTS size distribution.

### Cited Findings
- The Jensen 2022 cohort was colorectal liver metastases in the portal venous phase. The most-missed category was lesions of 0.5 cm or less, and metastasis CNR was about 3.5-3.9. — [PubMed 35014900](https://pubmed.ncbi.nlm.nih.gov/35014900/)
- Cao 2024 studied 86 hypoattenuating liver lesions in patients, and DLIR reduced low-contrast lesion attenuation by 2.8-3.6 HU. — [Radiology](https://pubs.rsna.org/doi/abs/10.1148/radiol.232749)
- A 2026 dual-energy phantom study used 5-10 mm hypovascular liver lesions with an anthropomorphic model observer. DLIR-H gave contrast equivalent to ASIR-V, lower noise and better resolution. — [Eur Radiol Exp](https://link.springer.com/article/10.1186/s41747-026-00759-2)
- The Mayo 2016 Grand Challenge task was detection of metastatic liver lesions in quarter-dose data, the same data source as our training set. — [McCollough et al. Med Phys 2017](https://aapm.onlinelibrary.wiley.com/doi/pdfdirect/10.1002/mp.12345)

### Inferences
- A -20 HU, 2 mm lesion is lower in contrast and smaller than most patient-study lesions, and below the 4 mm minimum in Njølstad. It sits in a regime where even commercial DLR loses detection, so our result is plausible and not anomalous.

### Gaps
- Typical lesion-to-liver contrast of hypoattenuating metastases in the portal venous phase (often quoted as about -20 to -60 HU): I found no primary source in this pass.
- LiTS lesion size distribution (Bilic et al., *Med Image Anal* 2023, "The Liver Tumor Segmentation Benchmark (LiTS)"): not retrieved. It should be computed directly from our LiTS masks.
- PixelShine (AlgoMedica) liver-lesion reader studies: none found.
