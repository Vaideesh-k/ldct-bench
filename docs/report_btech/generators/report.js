const d = require("docx");
const fs = require("fs");
const { Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, WidthType, AlignmentType,
  HeadingLevel, BorderStyle, ShadingType, TabStopType, PageBreak, Footer, PageNumber } = d;

const SC = "/private/tmp/claude-501/s/171676297761/scratchpad/";
const TPL = SC + "tpl/u/word/media/";
const ST = SC + "study/", DK = SC + "deck/";
const CH = "/Users/vaideeshk/sem7/ldct-bench/docs/slides_sample/charts/";
const RF = "/Users/vaideeshk/sem7/ldct-bench/docs/report/figures/";
const OUT = process.argv[2] || SC + "rep/LDCT_Report.docx";
const PN = fs.existsSync(SC + "rep/pages.json") ? JSON.parse(fs.readFileSync(SC + "rep/pages.json")) : {};
const F = "Times New Roman";
const TEXTW = 9617; // twips between margins (template: A4, left 1440, right 849)

// ---------------------------------------------------------------- helpers
const body = [];
const toc = [], lof = [], lot = [];
function runs(text, opts = {}) {
  // **bold** and _italic_ markup
  const out = [];
  text.split(/(\*\*[^*]+\*\*|_[^_]+_)/).forEach(t => {
    if (!t) return;
    if (t.startsWith("**")) out.push(new TextRun({ text: t.slice(2, -2), bold: true, font: F, size: opts.size || 24 }));
    else if (t.startsWith("_") && t.length > 2) out.push(new TextRun({ text: t.slice(1, -1), italics: true, font: F, size: opts.size || 24 }));
    else out.push(new TextRun({ text: t, font: F, size: opts.size || 24, bold: opts.bold, italics: opts.italics }));
  });
  return out;
}
const P = (t, o = {}) => body.push(new Paragraph({ children: runs(t, o), alignment: o.align || AlignmentType.JUSTIFIED,
  spacing: { after: 160, line: 360 } }));
const EQ = t => body.push(new Paragraph({ children: [new TextRun({ text: t, italics: true, font: F, size: 24 })],
  alignment: AlignmentType.CENTER, spacing: { before: 120, after: 200 } }));
const B = items => items.forEach(t => body.push(new Paragraph({ children: runs(t), numbering: { reference: "bul", level: 0 },
  alignment: AlignmentType.JUSTIFIED, spacing: { after: 100, line: 340 } })));
const NB = () => body.push(new Paragraph({ children: [new PageBreak()] }));
function H1(t) { NB(); toc.push([t, 0]); body.push(new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun({ text: t, font: F, size: 32, bold: true })], alignment: AlignmentType.CENTER, spacing: { before: 200, after: 300 } })); }
function H2(t) { toc.push([t, 1]); body.push(new Paragraph({ heading: HeadingLevel.HEADING_2, keepNext: true, children: [new TextRun({ text: t, font: F, size: 28, bold: true })], spacing: { before: 280, after: 140 } })); }
function H3(t) { toc.push([t, 2]); body.push(new Paragraph({ heading: HeadingLevel.HEADING_3, keepNext: true, children: [new TextRun({ text: t, font: F, size: 24, bold: true })], spacing: { before: 200, after: 100 } })); }

const { imageSize } = (() => { try { return require("image-size"); } catch (e) { return {}; } })();
function pngSize(path) { const b = fs.readFileSync(path); return [b.readUInt32BE(16), b.readUInt32BE(20)]; }
let figN = {};
function FIG(ch, path, caption, wIn = 6.2, maxH = 8.2) {
  figN[ch] = (figN[ch] || 0) + 1;
  const label = `Figure ${ch}.${figN[ch]}`;
  let [w, h] = pngSize(path); let W = wIn, H = wIn * h / w;
  if (H > maxH) { H = maxH; W = maxH * w / h; }
  body.push(new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 120 },
    children: [new ImageRun({ type: "png", data: fs.readFileSync(path), transformation: { width: Math.round(W * 96), height: Math.round(H * 96) } })] }));
  body.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 240 },
    children: [new TextRun({ text: label + ": ", bold: true, font: F, size: 22 }), new TextRun({ text: caption, font: F, size: 22 })] }));
  lof.push([label + ": " + caption.split(". ")[0].replace(/\.$/, ""), label]);
  return label;
}
let tabN = {};
function TAB(ch, caption, rows, widths, hl = []) {
  tabN[ch] = (tabN[ch] || 0) + 1;
  const label = `Table ${ch}.${tabN[ch]}`;
  body.push(new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 200, after: 100 },
    children: [new TextRun({ text: label + ": ", bold: true, font: F, size: 22 }), new TextRun({ text: caption, font: F, size: 22 })] }));
  const tot = widths.reduce((a, b) => a + b, 0);
  const tw = widths.map(x => Math.round(x / tot * TEXTW));
  tw[tw.length - 1] += TEXTW - tw.reduce((a, b) => a + b, 0);
  const brd = { style: BorderStyle.SINGLE, size: 4, color: "808080" };
  body.push(new Table({ width: { size: TEXTW, type: WidthType.DXA }, columnWidths: tw,
    rows: rows.map((r, i) => new TableRow({ cantSplit: true, tableHeader: i === 0, children: r.map((c, j) => new TableCell({
      width: { size: tw[j], type: WidthType.DXA }, borders: { top: brd, bottom: brd, left: brd, right: brd },
      margins: { top: 50, bottom: 50, left: 90, right: 90 },
      shading: i === 0 ? { type: ShadingType.CLEAR, fill: "E7E6E6", color: "auto" } : (hl.includes(i) ? { type: ShadingType.CLEAR, fill: "FCE4D6", color: "auto" } : undefined),
      children: [new Paragraph({ children: runs(String(c), { size: 20, bold: i === 0 || hl.includes(i) }) })] })) })) }));
  body.push(new Paragraph({ children: [], spacing: { after: 160 } }));
  lot.push([label + ": " + caption.replace(/\.$/, ""), label]);
  return label;
}

// ================================================================= CONTENT
// ---------- ABSTRACT (separate, front matter)
const ABSTRACT = [
  "Low-dose computed tomography (CT) reduces the radiation given to a patient by up to 75 %, but the images become noisy, and small liver tumours are the first structures to disappear in that noise. Deep-learning denoisers are designed to remove this noise, yet they are almost always judged by image-similarity scores such as PSNR and SSIM rather than by whether a tumour can still be found. This project asks whether state-of-the-art denoisers actually preserve liver tumours, and whether a denoiser can be trained to keep them.",
  "We reproduced the most recent published denoiser, CT-Mamba (Computerized Medical Imaging and Graphics, 2025), exactly: on the paper's own test patient and scoring protocol we obtain 47.29 dB against the paper's 47.28 dB. We then evaluated it, together with CTformer and CoreDiff, with a task-based protocol: a frozen nnU-Net tumour segmenter reads every denoised scan of held-out liver-tumour patients from the LiTS dataset, for which we built a physics-based low-dose simulator calibrated per patient to the noise of the Mayo low-dose data. The result was surprising: CT-Mamba, the best denoiser by image score, lowers the tumour Dice from 0.330 on the noisy input to 0.260 and finds eight fewer tumours than the noisy scan itself.",
  "We therefore propose a tumour-aware fine-tuning of CT-Mamba. The network is unchanged (50.8 M parameters, zero extra cost at test time); only the training is changed: half of every batch comes from liver-tumour scans, 30 % of those patches are centred on a tumour, and a tumour-weighted loss makes every tumour pixel count five times. On 10 unseen patients with 240 tumours the final model gives the best tumour Dice of all denoisers (0.334, +28 % over CT-Mamba, p < 10^-17), finds as many tumours as the normal-dose scan (132/240), finds more small tumours under 10 mm than the normal-dose scan (43 against 39) and has the best liver image quality (31.22 dB). Four alternative designs (a hybrid attention network, two add-on refiner networks and an edge loss) were built and tested and did not improve on it, which shows that the gain comes from how the network is trained rather than from a larger network. The result is repeated on a second set of 20 patients, where the final model equals the normal-dose tumour Dice (0.417)."
];

// ---------- CHAPTER 1
H1("Chapter 1: Introduction");
H2("1.1 Background");
P("Computed tomography is the most widely used imaging test for the liver. It is the standard examination for detecting liver cancer, for staging it and for following a patient through treatment. Every CT scan, however, exposes the patient to ionising radiation, and patients with cancer are scanned many times. Reducing the dose is therefore one of the main goals in CT research and practice: a quarter-dose scan gives the patient 75 % less radiation than a normal scan.");
P("The price of a lower dose is noise. Fewer X-ray photons reach the detector, so each measurement is less certain and the reconstructed image becomes grainy. In the liver, where a tumour often differs from healthy tissue by only a few tens of Hounsfield units (HU), this grain can hide a tumour completely. The smallest tumours, under 10 mm, are affected first, and they are exactly the tumours whose early detection matters most for treatment.");
FIG(1, CH + "l506_examples.png", "The same slice of Mayo test patient L506 at normal dose, at quarter dose, after CT-Mamba and after our final model (top: full slice; bottom: enlarged liver region). The quarter-dose image is grainy; a denoiser removes the grain.", 6.0);
P("Deep-learning denoisers learn to map a noisy low-dose image to its normal-dose version. Over the last decade they have moved from convolutional networks (RED-CNN, 2017) to transformers (CTformer, 2023), diffusion models (CoreDiff, 2024) and, most recently, state-space models (CT-Mamba, 2025). Each new model reports better image-similarity scores, mainly the peak signal-to-noise ratio (PSNR) and the structural similarity index (SSIM).");
H2("1.2 Motivation and real-world application");
P("A radiologist does not read PSNR; a radiologist reads the image to find disease. An image-similarity score averages the error over every pixel of the image, and a small tumour occupies only a tiny fraction of those pixels. A denoiser can therefore improve its PSNR while it smooths a faint tumour into the surrounding liver, and the score will barely notice. If such a denoiser is used to make low-dose scanning safe, it could produce clean-looking images that miss cancer.");
P("The practical application of this project is low-dose liver CT for patients who need repeated scans: cancer screening, follow-up of known tumours and monitoring of treatment. A denoiser that keeps tumours visible at a quarter of the dose would allow these patients to be scanned with much less radiation while keeping the diagnostic value of the scan. Because our method changes only the training of an existing network, it can be applied to a published model without any extra cost when the model is used.");
H2("1.3 Problem definition");
P("The project answers the following questions:");
B(["**Q1.** Do state-of-the-art low-dose CT denoisers keep liver tumours visible, or do they only make the image look clean?",
  "**Q2.** Can a denoiser be trained to preserve tumours without losing image quality, and without making the network larger?",
  "**Q3.** Where does any improvement come from: from the network architecture or from the way the network is trained?",
  "**Q4.** Does the result hold on patients and tumours that were never used for training or for any design decision?"]);
P("**Mathematical formulation.** Let x be a quarter-dose CT image and y the normal-dose image of the same slice. A denoiser is a function f with parameters θ that produces an estimate ŷ = f(x; θ). The usual training objective minimises the average pixel error over N pixels:");
EQ("L_standard(θ) = (1/N) Σ_i | f(x; θ)_i − y_i |");
P("This objective treats every pixel equally. Our objective adds a weight for the pixels of a tumour mask m (m_i = 1 inside a tumour and its immediate border, 0 elsewhere), with weight w = 5:");
EQ("L_tumour(θ) = (1/N) Σ_i | e_i | + (w − 1) · (1/N) Σ_i m_i · | e_i |,   e = f(x; θ) − y");
P("The quality of a denoiser is measured twice. Image quality is measured with PSNR = 10 · log10(R² / MSE), where R is the intensity range of the display window and MSE the mean squared error against the normal-dose image. Diagnostic quality is measured with a frozen tumour segmenter S that is never retrained: for every tumour, the Dice overlap between S(f(x)) and the doctor's tumour outline G is");
EQ("Dice = 2 · | S(f(x)) ∩ G | / ( | S(f(x)) | + | G | )");
P("together with the number of tumours detected and the number of false detections. A good denoiser must score well on both: a high PSNR and a tumour Dice at least as high as the noisy input.");
H2("1.4 Novelty");
P("To our knowledge, this project contributes the following:");
B(["**Task-based test of the newest denoisers.** The first evaluation of the most recent low-dose CT denoisers, including the 2025 state-space model CT-Mamba, on whether liver tumours survive denoising, measured with a frozen expert segmenter on 346 held-out tumours.",
  "**Tumour-aware fine-tuning.** The first fine-tuning of such a model designed specifically to preserve tumours: tumour-rich training data and a tumour-weighted loss, with the network itself unchanged, so there is no extra cost at test time and the tumour mask is never needed at test time.",
  "**Per-patient noise calibration.** A low-dose simulator whose exposure is calibrated per patient to the noise of the Mayo low-dose data, which turns any normal-dose tumour dataset into realistic low-dose training data.",
  "**Exact reproduction and pre-registered evaluation.** CT-Mamba reproduced to the paper's published numbers, and success criteria written down before any result was seen, so the conclusions cannot be the product of choosing the best-looking result.",
  "**Ablations that locate the gain.** Four alternative designs (a hybrid attention network, a 2D and a 2.5D add-on refiner, and an edge loss) that show the improvement comes from the training objective, not from a larger network."]);
H2("1.5 Organisation of the report");
P("Chapter 2 reviews the literature on low-dose CT denoising and task-based evaluation and describes the base paper, CT-Mamba. Chapter 3 presents the proposed work: the datasets and how they were prepared, the validation strategy, the tumour-aware fine-tuning, the alternative designs and the evaluation protocol. Chapter 4 reports the results with tables, statistical tests and visual examples. Chapter 5 gives the conclusion, the future scope, the limitations and the challenges met during the project.");

// ---------- CHAPTER 2
H1("Chapter 2: Literature Review");
H2("2.1 Low-dose CT and its noise");
P("A CT scanner measures how much of an X-ray beam passes through the body along many lines (the projections) and reconstructs an image from them, usually with filtered back-projection (FBP). The number of photons that reach a detector follows a Poisson distribution, so the relative noise of a measurement grows as the dose falls. After reconstruction this noise appears as fine, streaky grain whose strength depends on the dose, on the size of the patient and on the reconstruction kernel. Classical remedies are iterative reconstruction and image filters; since 2017 most research has used deep networks trained on pairs of low-dose and normal-dose images.");
P("The standard data for this research is the 2016 AAPM-Mayo Clinic Low-Dose CT Grand Challenge [8]. It contains abdominal CT scans of 10 patients at normal dose and at quarter dose; the quarter-dose data were produced by Mayo Clinic's validated projection-domain noise-insertion method [9], which adds the noise a quarter-dose acquisition would have. Patient L506 is commonly held out as the test patient, which allows results from different papers to be compared.");
H2("2.2 RED-CNN: convolutional denoising");
P("Chen et al. [4] introduced the residual encoder-decoder convolutional neural network (RED-CNN), one of the first deep networks for low-dose CT. It stacks convolution and deconvolution layers with shortcut connections and is trained with a mean-squared-error loss on image patches. RED-CNN showed that a network can outperform iterative reconstruction in image quality at a fraction of the computation. Its main shortcoming is that the mean-squared-error loss produces over-smoothed images: fine texture and low-contrast detail are averaged away, which is exactly the behaviour that endangers small lesions.");
H2("2.3 CTformer: a transformer denoiser");
P("Wang et al. [2] proposed CTformer, a convolution-free transformer. It cuts the image into overlapping tokens with a token-to-token module, uses dilated token gathering so that each token sees a wider area, and applies self-attention so that every part of a patch can influence every other part. CTformer is light (1.45 M parameters) and gives good image scores. Its weaknesses are the quadratic cost of attention in the number of tokens and visible grid artefacts at the borders of its tokens, which we also observe in our outputs (Figure 4.13).");
H2("2.4 CoreDiff: a diffusion denoiser");
P("Gao et al. [3] proposed CoreDiff, a generalised diffusion model for low-dose CT. Instead of starting from pure noise, its diffusion process starts from the low-dose image, which cuts the number of sampling steps to a few, and an error-modulation module uses neighbouring slices as context. CoreDiff gives sharp, natural-looking texture and the best SSIM of the published models we tested. Like the other models it is trained and evaluated only on image-similarity scores.");
H2("2.5 CT-Mamba: the base paper of this project");
P("Li et al. [1] proposed CT-Mamba, a hybrid convolutional and state-space model, published in Computerized Medical Imaging and Graphics in 2025. It reports the best image scores among recent denoisers on the Mayo data and is the base model of this project. Figure 2.1 shows its architecture, which we keep unchanged in our final model.");
FIG(2, RF + "ctmamba_internals.png", "Architecture of CT-Mamba, drawn from the official code. Top: the whole network. Bottom: the multi-scale MSC-Mamba block used in each of the four branches.", 6.3);
P("The network works on 64 × 64 patches in five steps:");
B(["**Feature extraction (PFEN).** A few 3 × 3 convolutions lift the single-channel image to 32 feature channels and keep copies of the input so that the original values are not lost.",
  "**Wavelet split.** A one-level Haar wavelet transform splits the features into four half-size bands: a low-frequency band (cA) that carries the shape of the organs and three detail bands (cH, cV, cD) that carry horizontal, vertical and diagonal edges, and most of the noise (Figure 2.2).",
  "**Four branches.** Each band is cleaned by its own multi-scale Mamba network (MSC-Mamba). The low-frequency branch also uses an FFT branch and a ResNet-10 branch; the detail branches exchange information through small U-Nets.",
  "**Inverse wavelet.** The four cleaned bands are recombined into a full-size feature map.",
  "**Output and residual.** Convolutions return to one channel and the input image is added back, so the network learns a correction to the noisy image (residual learning)."]);
FIG(2, ST + "f_wavelet.png", "One Haar wavelet level applied to a quarter-dose slice of test patient L506. The organs are in the low-frequency band; the grain is mostly in the three detail bands.", 6.3);
P("The detail bands are the reason CT-Mamba removes noise so well, and also the reason it can harm small tumours: the soft edge of a small, faint tumour is high-frequency information, and it lives in the same bands that the network is trained to clean.");
P("CT-Mamba is trained with a 'Deep NPS' loss: an L1 pixel loss (weight 100), a term that matches the noise power spectrum of the output to that of the target so that the remaining noise has a natural texture, and a perceptual term computed with a frozen ResNet-50. The official recipe trains for 250 epochs; the first 10 epochs use only the L1 and perceptual terms. None of these terms refers to lesions.");
H2("2.6 State-space models and Mamba");
P("Gu and Dao [5] introduced Mamba, a selective state-space model. It reads a sequence of tokens one at a time and keeps a small hidden state (16 values per channel in CT-Mamba) that summarises everything seen so far; input-dependent gates decide what to keep and what to forget. Every token therefore receives information from all previous tokens, as in a transformer, but the cost grows linearly with the length of the sequence instead of quadratically. To apply this one-dimensional model to an image, CT-Mamba flattens each band along a Z-order (Morton) curve, which keeps neighbouring pixels close in the sequence, and runs four scans (Z-order, transposed Z-order and both reversed) whose outputs are added (Figure 2.3). Because the scan tables are fixed to grid sizes of 32, 16 and 8, the network accepts only 64 × 64 inputs; whole slices are denoised in overlapping tiles.");
FIG(2, ST + "f_scan.png", "Left: a plain row-by-row scan separates vertical neighbours. Right: the Z-order scan used by CT-Mamba keeps nearby pixels close in the sequence.", 5.6);
H2("2.7 Tumour segmentation: LiTS and nnU-Net");
P("The Liver Tumor Segmentation benchmark (LiTS) [7] provides 131 contrast-enhanced abdominal CT scans from seven hospitals with liver and tumour outlines drawn by experts. It is the standard public dataset for liver tumour segmentation, but it contains normal-dose scans only.");
P("nnU-Net [6] is a self-configuring segmentation framework that sets its own pre-processing, network and training parameters from the properties of a dataset. It wins or matches the state of the art on most medical segmentation benchmarks without manual tuning. Because it is a strong, standard and reproducible segmenter, we use a trained and frozen nnU-Net as an automatic 'reader' of every denoised image.");
H2("2.8 Task-based evaluation of denoisers");
P("It is known that image-similarity scores and diagnostic performance do not always agree. The Mayo challenge itself [8] asked radiologists to detect liver lesions in the denoised images rather than ranking them by PSNR alone, and found that the ranking by readers differed from the ranking by image scores. Reader studies, however, are expensive and were not repeated for the newest deep-learning denoisers. A frozen segmentation network is a practical substitute: it is consistent, it can read thousands of slices and it gives per-tumour measurements that can be tested statistically. Wilcoxon's signed-rank test [10] and the bootstrap are standard tools for comparing two methods on the same set of cases.");
TAB(2, "Summary of the denoisers reviewed and what they were evaluated on.", [
  ["Method", "Year", "Type", "Parameters", "Evaluated with", "Trained to keep tumours?"],
  ["RED-CNN [4]", "2017", "CNN encoder-decoder", "~1.8 M", "PSNR, SSIM, RMSE", "No"],
  ["CTformer [2]", "2023", "Transformer (token-to-token)", "1.45 M", "PSNR, SSIM, RMSE", "No"],
  ["CoreDiff [3]", "2024", "Diffusion, uses neighbouring slices", "4.8 M", "PSNR, SSIM, RMSE", "No"],
  ["CT-Mamba [1]", "2025", "Wavelet + state-space (Mamba)", "50.8 M", "PSNR, SSIM, RMSE", "No"],
  ["**This project**", "2026", "CT-Mamba, tumour-aware fine-tune", "50.8 M", "PSNR + tumour Dice + detection", "**Yes**"]], [2.2, 0.9, 3.0, 1.3, 2.4, 1.9], [5]);
H2("2.9 Research gap");
P("Every recent denoiser, including the newest, is trained with a loss that treats all pixels equally and is evaluated by image-similarity scores. None of them is tested on whether tumours remain detectable, and none is trained to keep them. A further obstacle is data: the public low-dose dataset (Mayo) has no tumour outlines, and the public tumour dataset (LiTS) has no low-dose scans. This project closes the gap by building realistic low-dose tumour data, by testing the newest denoisers with a frozen tumour segmenter, and by training a denoiser that keeps tumours.");

// ---------- CHAPTER 3
H1("Chapter 3: Proposed Work");
H2("3.1 Overview");
P("The work has five stages: (1) prepare the two datasets and build calibrated low-dose versions of the tumour scans; (2) reproduce CT-Mamba and two other published denoisers (CTformer and CoreDiff) on the Mayo data; (3) train a frozen tumour segmenter (nnU-Net) on normal-dose tumour scans; (4) design and train the tumour-aware fine-tune and four alternative designs; and (5) evaluate every model for image quality and tumour quality on held-out patients with pre-registered statistical rules. Figure 3.1 shows the final pipeline.");
FIG(3, RF + "final_pipeline.png", "The final model. Stage 1 is the original CT-Mamba training, reproduced. Stage 2 is our tumour-aware fine-tune. At test time only the image is used.", 6.3);
H2("3.2 Datasets and their preparation");
H3("3.2.1 Mayo 2016 low-dose CT");
P("We use the 1 mm slices of the 10 Mayo patients. Nine patients (L067, L096, L109, L143, L192, L286, L291, L310, L333) are used for training and patient L506 is locked for testing, as in the published papers. Each slice is converted from HU to the range [0, 1] by (HU + 1024) / 4096, the scaling used by the official CT-Mamba code, and training uses random 64 × 64 patches.");
FIG(3, DK + "mayo_pair.png", "A Mayo slice at normal dose and at quarter dose: the same scan, so the two images can be compared pixel by pixel.", 5.6);
H3("3.2.2 LiTS liver tumours");
P("We use the LiTS scans with their liver and tumour labels (label 1 = liver, 2 = tumour). The 51 patients of the first part (volumes 0 to 50) are split by patient with a fixed random seed into 41 training patients and 10 locked test patients. Five of the 51 patients have no tumour. Two further test sets were taken later from the second part of LiTS (Section 3.3). For every patient the volume is cut into axial slices, stored with its tumour mask, and its voxel spacing is kept for measuring tumour sizes in millimetres.");
H3("3.2.3 Physics-based low-dose simulation");
P("LiTS has only normal-dose scans, so we simulate the quarter-dose scan of every slice following the principle of the Mayo noise-insertion tool [9]:");
B(["The slice is converted from HU to linear attenuation and forward-projected into parallel-beam line integrals p (the Radon transform).",
  "Each line integral is turned into an expected photon count I0 · exp(−p), where I0 is the number of incident photons.",
  "Poisson noise (the photon statistics) and Gaussian electronic noise with standard deviation σe = 10 are added to the counts.",
  "The noisy counts are converted back to line integrals and reconstructed with filtered back-projection; the result is converted back to HU."]);
FIG(3, DK + "lits_sim.png", "Low-dose simulation of a LiTS test slice. Left: original with the doctor's tumour outline. Centre: our simulated quarter dose. Right: the added noise.", 6.3);
H3("3.2.4 Per-patient noise calibration");
P("With one fixed I0 for every patient, the added noise in the liver ranged from 32 to 686 HU across the 51 patients (median 70 HU), whereas the Mayo quarter-dose data span 37 to 62 HU. The reason is that a fixed exposure gives large patients far more noise; real scanners avoid this with automatic exposure control. We therefore calibrate I0 per patient: starting from a common value, I0 is adjusted iteratively on up to 12 liver slices until the added noise in the liver is within 3 % of 48.2 HU, the median measured on the Mayo quarter-dose data. All slices of the patient are then simulated with that I0, and the value and its history are stored with the patient. After calibration every patient lies between 45.9 and 51.9 HU (Figure 3.4).");
FIG(3, ST + "f_noise.png", "Added liver noise across the 51 LiTS patients with one fixed exposure (grey, 32 to 686 HU) and with per-patient calibration (orange, 45.9 to 51.9 HU). Blue band: the range of the Mayo quarter-dose data.", 5.8);
H3("3.2.5 Data quality checks");
P("Two data problems were found and fixed during preparation. First, some LiTS mask files have a different orientation header from their scans, which flips the mask left to right. We detected this by measuring the mean HU inside the liver mask (for example 79.8 HU as stored against −83.5 HU flipped for one patient); the conversion now takes the scan's orientation when the headers disagree and prints an alignment check for every patient. All test patients were verified to be aligned; three of the 41 training patients had flipped masks during training, which is reported as a limitation. Second, tumour diameters of one test set were first computed with the mask header's spacing instead of the scan's; they were recomputed with the scan's spacing before any result on that set was used.");
TAB(3, "The datasets after preparation.", [
  ["Dataset", "Patients", "Dose pairs", "Tumour labels", "Role"],
  ["Mayo 2016 (1 mm)", "10 (9 train, 1 test)", "Normal + quarter (Mayo noise insertion)", "No", "Denoiser training and image-quality test"],
  ["LiTS part 1", "51 (41 train, 10 test)", "Normal + our calibrated simulation", "Yes", "Fine-tune training, nnU-Net training, test set 1"],
  ["LiTS part 2", "20 new test patients", "Normal + our calibrated simulation", "Yes", "Test sets 2 and 3"]], [2.2, 2.2, 3.0, 1.4, 3.2]);
H2("3.3 Data splits and validation strategy");
P("All splits are made by patient, never by slice, so no patient contributes slices to both training and testing. Test patients are locked: they are never used for training, for choosing hyper-parameters or for choosing a checkpoint. The checkpoint of every model is chosen by its training loss only.");
TAB(3, "Data splits. The three LiTS test sets are independent of training.", [
  ["Set", "Patients", "Tumours", "Tumours < 10 mm", "Used for"],
  ["Mayo training", "9", "-", "-", "Training (all denoisers)"],
  ["Mayo L506", "1", "-", "-", "Test: image quality"],
  ["LiTS training", "41", "-", "-", "Fine-tune and nnU-Net training"],
  ["LiTS test set 1 (locked)", "10", "34", "9", "Test"],
  ["LiTS test set 2 (extended)", "20 (set 1 + 10 new)", "106", "57", "Test (second test set)"],
  ["LiTS test set 3 (fresh)", "10 new", "240", "137", "Test (main results)"]], [3.4, 2.4, 1.4, 1.8, 3.0]);
P("**Why held-out test sets instead of k-fold cross-validation.** One training run of the fine-tune takes about 11 hours on a GPU slice, CT-Mamba itself needs 250 epochs on a full A100, and the university cluster allowed our account only one GPU job at a time. A k-fold cross-validation of every model was therefore not feasible. Instead we validated on three independent held-out test sets (30 test patients and 346 different tumours in sets 2 and 3), we report 95 % bootstrap confidence intervals with 10,000 resamples for every number, and we fixed the success criteria before seeing any result. Test set 3 was drawn after the design was finished, so it is completely fresh for the final comparison.");
H2("3.4 Reproduction of the base model and the baselines");
P("CT-Mamba was trained from the official code with the official loss and schedule (250 epochs on one A100); the checkpoint with the lowest training loss after epoch 11 (when the full loss is active) is epoch 237. CTformer and CoreDiff were trained from their official code on the same nine Mayo patients. To check the reproduction, the outputs on L506 were scored with the CT-Mamba paper's own protocol (Section 4.1).");
H2("3.5 Tumour-aware fine-tuning: the final model");
P("The final model keeps the CT-Mamba network exactly as it is and changes only the training (Figure 3.1). It starts from the reproduced CT-Mamba checkpoint and is trained further with three changes.");
H3("3.5.1 Tumour-rich mixed data");
P("Every batch contains 50 % Mayo patches and 50 % LiTS patches from the 41 training patients. Of the LiTS patches, 30 % are centred on a randomly chosen tumour; the rest are random. Without this, a random 64 × 64 patch would rarely contain a tumour, and the network would rarely learn what one looks like. Keeping half of every batch from Mayo keeps the original image quality, so the network does not forget its first task.");
H3("3.5.2 Tumour-weighted loss");
P("The loss is the tumour-weighted L1 of Section 1.3 with weight w = 5: L = mean|e| + 4 · mean(m · |e|). The mask m is the tumour label dilated by 3 pixels so that it includes the tumour edge, which is the part that blurring destroys. Figure 3.5 shows why this matters: in a patch with a 7 mm tumour, the tumour and its edge are about 4 % of the pixels, so erasing it barely changes a plain L1 loss; with the weighting it accounts for about 17 % of the loss. Mayo patches have no mask and receive the plain L1. The mask is used only in the loss and never as an input, so the model needs no mask at test time.");
FIG(3, ST + "f_loss.png", "Left: a training patch with a 7 mm tumour. Centre: the tumour mask dilated by 3 pixels. Right: the per-pixel loss weight (1 outside, 5 on the tumour and its edge).", 6.3);
H3("3.5.3 Optimisation");
TAB(3, "Training settings of the final model.", [
  ["Setting", "Value"],
  ["Initial weights", "Reproduced CT-Mamba, epoch 237"],
  ["Trainable parameters", "50.8 M (the whole denoiser)"],
  ["Optimiser", "AdamW, learning rate 2e-4, cosine decay to 1e-6, weight decay 1e-4"],
  ["Iterations", "30,000"],
  ["Batch", "64 patches of 64 × 64 pixels (2 × 32 with gradient accumulation)"],
  ["Checkpoint", "Lowest 1,000-iteration mean training loss: iteration 28,000"],
  ["Hardware and time", "A100 MIG slice (20 GB), about 11 hours"],
  ["Inference", "64 × 64 tiles, stride 32, overlaps averaged; about 3.5 s per 512 × 512 slice"]], [3.0, 7.0]);
H2("3.6 Alternative designs evaluated");
P("Before arriving at the final model we tested whether the problem should be solved by changing the network or by changing the training. Figure 3.6 summarises the five designs. All designs that were trained used the same data, the same loss and the same number of training pixels, so they can be compared fairly.");
FIG(3, ST + "f_timeline.png", "The designs considered after the main finding. Design B, the tumour-aware fine-tune, became the final model.", 6.3);
H3("3.6.1 Design A: hybrid Mamba and attention network");
P("The idea was that exact attention, in which every token sees every other token, might model the shape of organs and lesions better than directional Mamba scans. We replaced Mamba blocks with CTformer's token-to-token dilated attention block in three ways: in the low-frequency branch only, at the coarsest scale of every branch only, or in parallel with each Mamba block with a learned mixing weight (Figure 3.7). All three variants were implemented and tested for size, memory and speed. They have 59.4 M, 197.9 M and 61.7 M parameters against CT-Mamba's 50.8 M; the second is four times larger because the coarsest scale has the widest channels. Each variant would need training from scratch, and even the planned short 50-epoch comparison of the four networks did not fit the one-GPU limit of the cluster. Because the variants also do not address the cause identified in Chapter 4, the loss and the data, the hybrid was not trained to completion.");
FIG(3, ST + "f_hybrid.png", "The three hybrid variants: attention in the low-frequency branch, attention at the smallest scale, and attention in parallel with Mamba.", 6.3);
H3("3.6.2 Design C: 2D refiner");
P("The idea was to keep CT-Mamba frozen, so that its image quality cannot fall, and to add a small U-Net (2.1 M parameters; 4 levels with 32, 64, 128 and 256 channels, group normalisation and SiLU activations) that sees both the noisy slice and CT-Mamba's output and adds a correction (Figure 3.8). The information that CT-Mamba removes is still present in the noisy slice, so the refiner could put the tumour back. Its last layer is initialised to zero, so before training it returns exactly CT-Mamba's image. It was trained with the same data and loss as the final model on 128 × 128 patches, with the same number of pixels per step.");
FIG(3, ST + "f_refiner.png", "The add-on refiner. CT-Mamba is frozen; a small U-Net receives the noisy slice (or three neighbouring slices in the 2.5D version) and CT-Mamba's output, and adds a correction.", 6.3);
H3("3.6.3 Design D: 2.5D refiner");
P("The same refiner receives the slice and its two neighbours (z − 1, z, z + 1). A tumour is a three-dimensional object that continues across slices while the noise of neighbouring slices is independent, so three slices should separate tumour from noise better.");
H3("3.6.4 Design E: edge loss");
P("The final model's setup with an additional term: a tumour-weighted L1 loss on the horizontal and vertical image gradients, which directly penalises blurred edges and flattened texture. Its success criteria were written down before it was trained.");
H2("3.7 Evaluation protocol");
H3("3.7.1 Image quality");
P("PSNR, SSIM [11] and RMSE are computed against the normal-dose image in the soft-tissue window −160 to 240 HU, for Mayo L506 and for the LiTS test sets. For the comparison with the CT-Mamba paper the same outputs are also scored with the paper's own protocol.");
H3("3.7.2 Tumour quality");
P("The nnU-Net (3D full resolution configuration, 250 epochs) is trained once on the normal-dose LiTS training patients and then frozen. It segments every test patient from each input: normal dose, quarter dose and each denoiser's output. Tumours are the 3D connected components of the doctor's tumour label (26-connectivity). A tumour counts as detected if any predicted tumour voxel overlaps it; a predicted component that touches no tumour is a false positive. We report the per-tumour Dice (computed in a box around each tumour), the number of tumours detected, the number of tumours under 10 mm equivalent diameter detected, and the false positives per patient.");
H3("3.7.3 Statistics and pre-registered criteria");
P("Two inputs are compared on the same tumours with a paired Wilcoxon signed-rank test and a paired bootstrap of the mean difference (10,000 resamples). A difference counts as significant only if p < 0.05 and the 95 % confidence interval excludes zero. These rules and the success criteria for each new model were committed to the project repository before the model's results existed.");
H2("3.8 Tools and computing resources");
TAB(3, "Tools and resources used.", [
  ["Item", "Details"],
  ["Language and libraries", "Python 3.10, PyTorch 2.7, mamba-ssm 2.2, NumPy, SciPy, scikit-image (Radon transform), nibabel, matplotlib"],
  ["Models", "Official code of CT-Mamba, CTformer and CoreDiff; nnU-Net v2"],
  ["Compute", "University DGX A100 cluster with SLURM (gpu_student partition): full A100 40 GB GPUs and MIG slices"],
  ["Constraints", "One GPU job at a time, 7-day job limit, 50 GB storage quota"],
  ["Reproducibility", "Git repository with all code, configurations, job scripts, tests and logs; fixed random seeds; pre-registered success criteria"]], [3.0, 7.0]);

// ---------- CHAPTER 4
H1("Chapter 4: Results");
H2("4.1 Reproduction of the base paper");
P("Table 4.1 compares our numbers with the CT-Mamba paper on test patient L506 with the paper's own scoring protocol. The quarter-dose input matches the paper to four decimal places (42.3509 dB), which shows that our data and scoring are identical, and our retrained CT-Mamba matches the paper's model (47.29 against 47.28 dB). Every later comparison is therefore made against a faithful CT-Mamba. Our final model keeps this level exactly.");
TAB(4, "Mayo L506 with the CT-Mamba paper's scoring protocol.", [
  ["Input", "PSNR (dB)", "SSIM", "RMSE"],
  ["Quarter dose (paper)", "42.3509", "0.9471", "31.9809"],
  ["Quarter dose (ours)", "42.35", "0.9462", "31.98"],
  ["CT-Mamba (paper)", "47.2825", "0.9842", "17.9850"],
  ["CT-Mamba (our retraining)", "47.29", "0.9840", "17.97"],
  ["CTformer (ours)", "46.16", "0.9795", "20.47"],
  ["CoreDiff (ours)", "47.03", "0.9828", "18.51"],
  ["**Final model (ours)**", "47.29", "0.9839", "17.98"]], [4.0, 2.0, 2.0, 2.0], [7]);
H2("4.2 The finding: the best-looking denoiser loses tumours");
P("Figure 4.1 shows the result that motivated the project. On test set 3, the frozen nnU-Net reaches a per-tumour Dice of 0.330 on the noisy quarter-dose scans, but only 0.260 on CT-Mamba's output, a loss of 21 %. CT-Mamba also lets the segmenter find 116 of the 240 tumours, eight fewer than the noisy scan (124). The denoiser with the best image score is the worst for the tumours.");
FIG(4, CH + "1_problem_dice.png", "Tumour Dice of the frozen nnU-Net on the noisy quarter-dose scans and on CT-Mamba's output (test set 3, 240 tumours).", 4.6);
H2("4.3 Main results on the fresh test set");
P("Table 4.2 gives every measure for every input on test set 3 (10 new patients, 1,839 slices, 240 tumours of which 137 are under 10 mm).");
TAB(4, "Image and tumour quality on test set 3 (fresh, 240 tumours). PSNR in dB; Dice with 95 % bootstrap CI for the references and the final model.", [
  ["Input", "Mayo PSNR", "LiTS PSNR", "Detected /240", "< 10 mm /137", "FP / patient", "Per-tumour Dice"],
  ["Normal dose", "-", "-", "132", "39", "0.8", "0.349 [0.302, 0.394]"],
  ["Quarter dose", "24.47", "23.98", "124", "34", "1.0", "0.330"],
  ["CT-Mamba", "29.42", "29.96", "116", "36", "0.8", "0.260"],
  ["CTformer", "28.56", "28.77", "125", "38", "1.0", "0.323"],
  ["CoreDiff", "29.28", "29.60", "122", "40", "0.9", "0.297"],
  ["2D refiner (design C)", "29.42", "31.00", "124", "36", "1.0", "0.322"],
  ["2.5D refiner (design D)", "29.64", "31.62", "122", "36", "1.0", "0.321"],
  ["Edge loss (design E)", "29.41", "31.23", "132", "43", "1.1", "0.333"],
  ["**Final model (design B)**", "29.41", "31.22", "132", "43", "1.1", "0.334 [0.289, 0.378]"]], [2.8, 1.3, 1.3, 1.4, 1.4, 1.3, 2.4], [9]);
H3("4.3.1 Tumour segmentation accuracy");
P("The final model gives the highest per-tumour Dice of all denoisers, 0.334, against 0.260 for CT-Mamba (+28 %), 0.297 for CoreDiff and 0.323 for CTformer (Figure 4.2). It is also above the noisy quarter-dose input (0.330), so denoising with it no longer costs tumour accuracy.");
FIG(4, CH + "2_dice_all.png", "Per-tumour Dice of each denoiser on test set 3. Dashed line: normal dose.", 4.8);
H3("4.3.2 Tumour detection and small tumours");
P("With the final model the segmenter detects 132 of the 240 tumours, exactly as many as on the normal-dose scans, and 16 more than with CT-Mamba. For the tumours under 10 mm, the hardest and most clinically important group, it detects 43 of 137: more than any other denoiser and more than the normal-dose scan itself (39), at a quarter of the radiation (Figure 4.3). A likely reason is that the tumour-centred training makes the network keep small tumours while it removes the noise around them, so that some faint tumours become clearer than in the noisy normal-dose image.");
FIG(4, CH + "3_small_tumours.png", "Tumours under 10 mm detected (of 137) on test set 3.", 4.8);
H3("4.3.3 Image quality");
P("On the liver scans the final model also gives better images: 31.22 dB, 1.3 dB above CT-Mamba and 7.2 dB above the quarter-dose input (Figure 4.4). On Mayo L506 it keeps the state-of-the-art level (29.41 dB against 29.42 dB for CT-Mamba; SSIM 0.8775 against 0.8776). The gain on LiTS comes from training on liver-tumour data with matched noise; the unchanged Mayo score comes from keeping half of every batch from Mayo.");
FIG(4, CH + "4_psnr_lits.png", "PSNR on the LiTS test set 3 scans (higher is better).", 4.8);
H3("4.3.4 False positives");
P("The final model has 1.1 false detections per patient, against 0.8 for the normal-dose scan and for CT-Mamba. This is the cost of keeping small bright structures: a few of them are not tumours. Reducing it is part of the future work.");
H2("4.4 Statistical significance");
P("Table 4.3 compares the final model with every other input on the same 240 tumours. It is significantly better than CT-Mamba (p = 3.6 × 10^-18), CoreDiff and both refiners. Against CTformer the difference (+0.011) has p = 0.042 but the confidence interval just touches zero, so under our pre-registered rule it is borderline. The difference from the normal-dose scan is not significant: at a quarter of the dose the final model is statistically level with the full-dose scan.");
TAB(4, "Paired per-tumour Dice, final model minus each other input (test set 3).", [
  ["Compared with", "Difference", "95 % CI", "Wilcoxon p", "Verdict"],
  ["CT-Mamba", "+0.074", "[+0.056, +0.093]", "3.6e-18", "Significantly better"],
  ["CoreDiff", "+0.037", "excludes 0", "1e-8", "Significantly better"],
  ["2D refiner", "+0.012", "excludes 0", "0.004", "Significantly better"],
  ["2.5D refiner", "+0.012", "excludes 0", "0.002", "Significantly better"],
  ["CTformer", "+0.011", "[−0.000001, +0.023]", "0.042", "Borderline"],
  ["Quarter dose", "+0.004", "includes 0", "0.84", "Not significant"],
  ["Normal dose", "−0.015", "[−0.031, +0.001]", "-", "Not significant (equal to full dose)"]], [2.4, 1.5, 2.6, 1.6, 3.0]);
H2("4.5 Image quality is not tumour quality");
P("Figure 4.5 places every input by its image quality and its tumour Dice. If PSNR predicted the diagnosis, the points would form a rising line. They do not: CT-Mamba has a high PSNR and the lowest Dice, and the 2.5D refiner has the highest PSNR but not the highest Dice. The final model is the only one that is high on both. This answers Q1: image-similarity scores alone cannot tell whether a denoiser is safe for diagnosis.");
FIG(4, ST + "f_psnr_dice.png", "Image quality (PSNR on LiTS) against tumour Dice for every input on test set 3. Dashed line: normal dose.", 5.6);
H2("4.6 Results on the second test set");
P("Table 4.4 repeats the evaluation on test set 2 (20 patients, 106 tumours). The final model again reaches the normal-dose tumour Dice (0.417 against 0.417), detects 71 tumours against 70 on the normal-dose scans, and equals the normal dose for tumours under 10 mm (26 of 57). CT-Mamba again falls below the noisy input (0.354 against 0.365). On this set CTformer is almost level with the final model (0.416), and the refiners are again below it; the 2D refiner is significantly worse than the final model (−0.018, p = 0.0007).");
TAB(4, "Results on test set 2 (20 patients, 106 tumours).", [
  ["Input", "Detected /106", "< 10 mm /57", "FP / patient", "Per-tumour Dice [95 % CI]"],
  ["Normal dose", "70", "26", "0.40", "0.417 [0.348, 0.486]"],
  ["Quarter dose", "60", "18", "0.35", "0.365 [0.296, 0.438]"],
  ["CT-Mamba", "64", "20", "0.30", "0.354 [0.288, 0.421]"],
  ["CTformer", "68", "23", "0.40", "0.416 [0.346, 0.485]"],
  ["CoreDiff", "64", "19", "0.40", "0.378 [0.311, 0.448]"],
  ["2D refiner", "69", "24", "0.50", "0.399 [0.330, 0.469]"],
  ["2.5D refiner", "68", "23", "0.50", "0.371 [0.302, 0.441]"],
  ["**Final model**", "71", "26", "0.65", "0.417 [0.350, 0.484]"]], [2.8, 1.7, 1.7, 1.6, 2.8], [8]);
FIG(4, RF + "detection.png", "Detection and Dice on test set 2. Dashed line: normal dose.", 6.3);
H2("4.7 Comparison of the designs: what worked and what did not");
TAB(4, "All designs on test set 3.", [
  ["Design", "Change", "Extra parameters", "LiTS PSNR", "Detected", "< 10 mm", "Dice", "Outcome"],
  ["A. Hybrid attention", "Architecture", "+8.6 M to +147 M", "-", "-", "-", "-", "Not trained to completion"],
  ["**B. Tumour-aware fine-tune**", "Training", "0", "31.22", "132", "43", "0.334", "**Final model**"],
  ["C. 2D refiner", "Add-on network", "+2.1 M", "31.00", "124", "36", "0.322", "Worse than B"],
  ["D. 2.5D refiner", "Add-on network", "+2.1 M", "31.62", "122", "36", "0.321", "Worse than B"],
  ["E. Edge loss", "Training", "0", "31.23", "132", "43", "0.333", "Equal to B (p = 0.41)"],
  ["F. Joint CT-Mamba + 2.5D refiner", "Architecture and training", "+2.1 M", "Running", "-", "-", "-", "Results due 16 Dec (Section 5.2)"]], [2.6, 1.6, 1.7, 1.1, 1.1, 1.0, 0.9, 2.2], [2]);
P("**Refiners (C, D).** On Mayo the 2D refiner learned almost nothing (29.42 dB, equal to CT-Mamba), and its Dice stays below the final model on both test sets. CT-Mamba is frozen in this design, so its features still treat a faint tumour as noise; a small network on top can only patch the output. The fine-tune instead changes the 50.8 M-parameter network itself, so it stops removing the tumour in the first place.");
P("**2.5D refiner (D).** It has the best image scores of all models (29.64 dB on Mayo, 31.62 dB on LiTS) but a lower Dice and 10 fewer tumours than the final model. A likely explanation is that averaging over neighbouring slices removes more noise but also averages away a small tumour that is present in only one or two slices. This repeats the main lesson: more smoothing gives a higher PSNR and worse small-tumour detection.");
P("**Edge loss (E).** It had no measurable effect (Dice −0.0002, p = 0.41). Its value fell only from 0.00421 to 0.00414 during training: the normal-dose targets are themselves slightly noisy, so most of their gradient is noise that the model cannot and should not learn, and the dilated mask of the final model already covers the tumour edge.");
P("Together these results answer Q3 for the designs completed so far: the improvement comes from the training objective and the data, not from a larger or extended network. One further architecture, F, is being trained at the time of writing (Section 5.2).");
H2("4.8 Visual results");
P("Figures 4.7 to 4.9 show outputs on Mayo test patient L506. A region of the liver is circled in each full slice and enlarged below it. CT-Mamba and the 2D refiner give a smooth, 'plastic' liver; the final model removes the grain while keeping more of the natural liver texture of the normal-dose image.");
FIG(4, DK + "zoom_L506_0460.png", "Mayo L506, slice 460: normal dose, quarter dose, CT-Mamba, 2D refiner and final model; circled region enlarged below.", 6.3);
FIG(4, DK + "zoom_L506_0430.png", "Mayo L506, slice 430, same layout.", 6.3);
FIG(4, DK + "zoom_L506_0490.png", "Mayo L506, slice 490, same layout.", 6.3);
P("Figures 4.10 to 4.13 show tumours of the locked LiTS test set 1. The slices were chosen by a rule fixed before looking at any output: for each test patient with a tumour, the slice with the largest tumour area, plus the slice of the largest tumour under 10 mm. The doctor's outline is drawn in yellow and the frozen nnU-Net's outline on each image in cyan; the Dice values are for that slice only.");
FIG(4, DK + "gal_overview.png", "Four tumours of test set 1 (rows) on the normal-dose, quarter-dose, CT-Mamba and final-model images. Yellow: doctor's outline. Cyan: nnU-Net's outline.", 5.6);
FIG(4, DK + "gal_lits_028_0041.png", "Patient lits_028, slice 41: every input, the circled region enlarged, and the outlines. With CT-Mamba the segmenter misses part of the tumour (slice Dice 0.64); with the final model it recovers most of it (0.82; normal dose 0.90).", 6.3);
FIG(4, DK + "gal_lits_026_0068.png", "Patient lits_026, slice 68, same layout. Slice Dice: CT-Mamba 0.77, final model 0.92, normal dose 0.95.", 6.3);
FIG(4, CH + "small_tumour.png", "A 9.4 mm tumour of test set 1 on every input (yellow: doctor's outline). CT-Mamba and CoreDiff blur its edge, CTformer adds grid artefacts, and the final model ('control') keeps the edge and the texture.", 6.0);
H2("4.9 Discussion");
P("The results answer the four questions of Section 1.3. (Q1) State-of-the-art denoisers do not reliably keep tumours: the best of them by image score, CT-Mamba, makes the segmenter perform worse than on the noisy scan. (Q2) A denoiser can be trained to keep tumours without losing image quality: the tumour-aware fine-tune has the best tumour Dice of all denoisers, finds as many tumours as the normal-dose scan and more small ones, and has the best liver image quality, with the same network and cost. (Q3) The improvement comes from the training: larger or extended networks did not help. (Q4) The result holds on two independent test sets that were never used for training or design.");
P("The main trade-off is a small increase in false detections (1.1 per patient against 0.8). The comparison with CTformer is the closest: the final model has a higher Dice and a much higher PSNR (+2.5 dB on LiTS), but the Dice difference is only borderline significant.");

// ---------- CHAPTER 5
H1("Chapter 5: Conclusion, Future Scope, Limitations and Challenges");
H2("5.1 Conclusion");
P("This project showed that low-dose CT denoisers must be judged by the diagnosis and not only by image scores. We reproduced the newest published denoiser, CT-Mamba, to the paper's numbers and found that, although it gives the cleanest images, it makes liver tumours harder to find than in the noisy scan. We built a calibrated low-dose simulator that turns a public tumour dataset into realistic low-dose training data, and a tumour-aware fine-tuning that changes only how the network is trained. The final model has the best tumour accuracy of all denoisers (+28 % over CT-Mamba), finds as many tumours as the full-dose scan and more small tumours, gives the best liver image quality, and keeps the state-of-the-art image quality on the standard Mayo test patient. It uses the same network as CT-Mamba, so it costs nothing extra when it is used.");
H2("5.2 Future scope");
P("**Ongoing experiment: a jointly trained architecture (design F).** The refiners C and D did not beat the final model, and the likely reason is that CT-Mamba was frozen in them: its features still treat a faint tumour as noise, so a small network on top can only patch the output. Design F removes this restriction. It joins CT-Mamba and the 2.5D refiner into one network (Figure 5.1) and trains both parts together with the tumour-aware recipe of Chapter 3. CT-Mamba denoises the middle slice; the refiner receives the three noisy slices and CT-Mamba's output and adds a correction. Its last layer starts at zero, so at the start of training F is exactly CT-Mamba. The network has 52.97 M trainable parameters (CT-Mamba 50.83 M, refiner 2.14 M).");
FIG(5, ST + "f_joint.png", "Design F, in progress: CT-Mamba (now trained) and the 2.5D refiner joined into one network and trained end to end with the tumour-weighted loss.", 6.3);
P("To make the comparison fair, F uses exactly the training budget of the final model: the same starting weights, the same data and the same training patches, 30,000 iterations, the same loss and the same rule for choosing the checkpoint. The pass criteria were fixed and recorded before training started: F replaces the final model only if it keeps the Mayo image quality, has a higher LiTS image quality than every baseline, and has a tumour Dice significantly higher than both the best baseline and the final model on test set 3 (Wilcoxon p < 0.05 and a bootstrap 95 % confidence interval that excludes zero). At the time of writing F is being trained on the university DGX A100; the results are due on 16 December. Based on design D, we expect a higher image quality; whether the tumour accuracy also improves is the open question this experiment answers.");
P("Further directions:");
B(["**Real low-dose data.** Validate the model on real reduced-dose liver acquisitions from a hospital.",
  "**Radiologist reader study.** Ask radiologists to detect tumours on the denoised images, to confirm the automatic reader.",
  "**Other denoisers.** Apply the same tumour-aware training to CTformer, CoreDiff and future models; the method does not depend on the architecture.",
  "**Other organs and lesions.** Extend the approach to lung nodules, kidney lesions and other low-contrast findings.",
  "**Fewer false alarms.** Add a penalty for created structures or train with healthy-tissue patches that resemble tumours."]);
H2("5.3 Limitations");
B(["The low-dose LiTS scans are simulated with a parallel-beam model, calibrated to the Mayo noise level, not acquired on a scanner.",
  "Tumour quality is measured by one frozen automatic reader (nnU-Net), not by radiologists.",
  "Each model was trained once; we report confidence intervals over tumours, not over training runs.",
  "Three of the 41 LiTS training patients had left-right flipped masks during training (found afterwards); all test patients were verified.",
  "The final model has slightly more false detections per patient (1.1) than the normal-dose scan (0.8).",
  "Its Dice advantage over CTformer is borderline significant on the main test set and absent on test set 2."]);
H2("5.4 Challenges");
B(["**No low-dose tumour dataset exists.** We built a physics-based simulator following the Mayo noise-insertion principle.",
  "**Uneven simulated noise.** One fixed exposure gave 32 to 686 HU of noise between patients; we introduced per-patient calibration (45.9 to 51.9 HU).",
  "**Data errors.** Flipped mask headers and a wrong spacing were found through automatic checks and fixed before the affected data were used for testing.",
  "**Computing limits.** The cluster allowed one GPU job at a time and a 50 GB storage quota; we used gradient accumulation to fit the batch in a 20 GB GPU slice, chained the jobs, and kept large temporary files on node scratch storage.",
  "**A model that does not fit in memory as specified.** A batch of 64 CT-Mamba patches did not fit in 20 GB, so we trained with two accumulated batches of 32."]);

// ---------- REFERENCES
H1("References");
const REFS = [
  "[1] L. Li, W. Wei, L. Yang, W. Zhang, J. Dong, Y. Liu, H. Huang and W. Zhao, \"CT-Mamba: A hybrid convolutional state space model for low-dose CT denoising,\" Computerized Medical Imaging and Graphics, 2025, doi:10.1016/j.compmedimag.2025.102595. (Base paper.)",
  "[2] D. Wang, F. Fan, Z. Wu, R. Liu, F. Wang and H. Yu, \"CTformer: Convolution-free Token2Token dilated vision transformer for low-dose CT denoising,\" Physics in Medicine & Biology, vol. 68, no. 6, 065012, 2023.",
  "[3] Q. Gao, Z. Li, J. Zhang, Y. Zhang and H. Shan, \"CoreDiff: Contextual error-modulated generalized diffusion model for low-dose CT denoising and generalization,\" IEEE Transactions on Medical Imaging, vol. 43, no. 2, pp. 745-759, 2024.",
  "[4] H. Chen, Y. Zhang, M. K. Kalra, F. Lin, Y. Chen, P. Liao, J. Zhou and G. Wang, \"Low-dose CT with a residual encoder-decoder convolutional neural network,\" IEEE Transactions on Medical Imaging, vol. 36, no. 12, pp. 2524-2535, 2017.",
  "[5] A. Gu and T. Dao, \"Mamba: Linear-time sequence modeling with selective state spaces,\" arXiv:2312.00752, 2023.",
  "[6] F. Isensee, P. F. Jaeger, S. A. A. Kohl, J. Petersen and K. H. Maier-Hein, \"nnU-Net: A self-configuring method for deep learning-based biomedical image segmentation,\" Nature Methods, vol. 18, no. 2, pp. 203-211, 2021.",
  "[7] P. Bilic, P. Christ, H. B. Li et al., \"The Liver Tumor Segmentation Benchmark (LiTS),\" Medical Image Analysis, vol. 84, 102680, 2023.",
  "[8] C. H. McCollough, A. C. Bartley, R. E. Carter et al., \"Low-dose CT for the detection and classification of metastatic liver lesions: Results of the 2016 Low Dose CT Grand Challenge,\" Medical Physics, vol. 44, no. 10, pp. e339-e352, 2017.",
  "[9] L. Yu, M. Shiung, D. Jondal and C. H. McCollough, \"Development and validation of a practical lower-dose-simulation tool for optimizing computed tomography scan protocols,\" Journal of Computer Assisted Tomography, vol. 36, no. 4, pp. 477-487, 2012.",
  "[10] F. Wilcoxon, \"Individual comparisons by ranking methods,\" Biometrics Bulletin, vol. 1, no. 6, pp. 80-83, 1945.",
  "[11] Z. Wang, A. C. Bovik, H. R. Sheikh and E. P. Simoncelli, \"Image quality assessment: From error visibility to structural similarity,\" IEEE Transactions on Image Processing, vol. 13, no. 4, pp. 600-612, 2004.",
  "Datasets and code: Mayo 2016 Low Dose CT Grand Challenge data (AAPM / Mayo Clinic, The Cancer Imaging Archive); LiTS on Kaggle (andrewmvd/liver-tumor-segmentation); official code of CT-Mamba, CTformer and CoreDiff on GitHub; nnU-Net v2 (github.com/MIC-DKFZ/nnUNet)."];
REFS.forEach(r => body.push(new Paragraph({ children: runs(r), alignment: AlignmentType.JUSTIFIED, spacing: { after: 140, line: 320 }, indent: { left: 440, hanging: 440 } })));

// ================================================================= FRONT MATTER
const C = (t, o = {}) => new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: o.after ?? 120, before: o.before ?? 0 },
  children: [new TextRun({ text: t, font: F, size: o.size || 24, bold: o.bold })] });
const img = (p, w, h) => new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 200, after: 200 },
  children: [new ImageRun({ type: "png", data: fs.readFileSync(p), transformation: { width: w, height: h } })] });
const TITLE = "Tumour-Aware Fine-Tuning of a State-Space Denoiser for Low-Dose Liver CT";
const front = [
  C("A Project Report", { size: 28, before: 400 }), C("On", { size: 24 }), C(TITLE, { size: 28, bold: true, after: 240 }),
  C("BY", {}), C("Vaideesh  ([Roll No.])", { bold: true }), C("Manasa  ([Roll No.])", { bold: true }), C("Vallika  ([Roll No.])", { bold: true }), C("Pradyumna  ([Roll No.])", { bold: true }), C("Shriyans  ([Roll No.])", { bold: true }), C("Nidhi  ([Roll No.])", { bold: true, after: 300 }),
  C("Under the supervision of", {}), C("[SUPERVISOR NAME]", { bold: true, after: 300 }),
  C("SUBMITTED IN PARTIAL FULFILLMENT OF THE REQUIREMENTS FOR", { bold: true }), C("DEGREE OF BACHELOR OF TECHNOLOGY", { bold: true }),
  C("PR [XXX]: [PROJECT TYPE] COURSE", { bold: true }),
  img(TPL + "image1.png", 220, 128), img(TPL + "image2.png", 300, 43),
  C("ECOLE CENTRALE SCHOOL OF ENGINEERING", { bold: true }), C("MAHINDRA UNIVERSITY", { bold: true }), C("HYDERABAD", { bold: true }),
  C("(December 2026)", { bold: true }),
  new Paragraph({ children: [new PageBreak()] }),
  C("ACKNOWLEDGMENTS", { size: 32, before: 200, after: 300 }),
  ...["We thank our supervisor, [SUPERVISOR NAME], for guidance and feedback throughout this project.",
    "We thank Ecole Centrale School of Engineering, Mahindra University, for access to the DGX A100 computing cluster, without which training the models in this report would not have been possible.",
    "We thank the authors of CT-Mamba, CTformer, CoreDiff and nnU-Net for releasing their code, and the organisers of the 2016 Low Dose CT Grand Challenge (AAPM and Mayo Clinic) and of the LiTS benchmark for making their data public."]
    .map(t => new Paragraph({ children: runs(t), alignment: AlignmentType.JUSTIFIED, spacing: { after: 200, line: 360 } })),
  new Paragraph({ alignment: AlignmentType.RIGHT, spacing: { before: 400 }, children: runs("Vaideesh, Manasa, Vallika, Pradyumna, Shriyans, Nidhi") }),
  new Paragraph({ children: [new PageBreak()] }),
  img(TPL + "image2.png", 300, 43),
  C("Ecole Centrale School of Engineering", { bold: true }), C("Mahindra University", { bold: true }), C("Hyderabad", { bold: true, after: 300 }),
  C("Certificate", { size: 32, after: 300 }),
  new Paragraph({ alignment: AlignmentType.JUSTIFIED, spacing: { line: 400 }, children: [new TextRun({ font: F, size: 24, bold: true,
    text: `This is to certify that the project report entitled "${TITLE}" submitted by Vaideesh ([Roll No.]), Manasa ([Roll No.]), Vallika ([Roll No.]), Pradyumna ([Roll No.]), Shriyans ([Roll No.]) and Nidhi ([Roll No.]) in partial fulfillment of the requirements of the course PR [XXX], Project Course, embodies the work done by them under my supervision and guidance.` })] }),
  new Paragraph({ spacing: { before: 1400 }, children: [new TextRun({ text: "([SUPERVISOR NAME] & Signature)", font: F, size: 24, bold: true })] }),
  new Paragraph({ children: runs("Ecole Centrale School of Engineering, Hyderabad.") }),
  new Paragraph({ children: runs("Date:") }),
  new Paragraph({ children: [new PageBreak()] }),
  C("ABSTRACT", { size: 32, before: 200, after: 300 }),
  ...ABSTRACT.map(t => new Paragraph({ children: runs(t), alignment: AlignmentType.JUSTIFIED, spacing: { after: 200, line: 340 } })),
  new Paragraph({ children: [new PageBreak()] }),
];
// static contents with dot leaders (page numbers filled from the rendered PDF)
const line = (text, key, indent = 0, size = 24, bold = false) => new Paragraph({
  tabStops: [{ type: TabStopType.RIGHT, position: TEXTW - 10, leader: "dot" }], indent: { left: indent },
  spacing: { after: 60 }, children: [new TextRun({ text, font: F, size, bold }), new TextRun({ text: "\t" + (PN[key] ?? "00"), font: F, size, bold })] });
const contents = [C("CONTENTS", { size: 32, after: 240 }),
  line("Title page", "Title page"), line("Acknowledgements", "ACKNOWLEDGMENTS"), line("Certificate", "Certificate"),
  line("Abstract", "ABSTRACT"), line("List of Figures", "LIST OF FIGURES"), line("List of Tables", "LIST OF TABLES"),
  ...toc.map(([t, lv]) => line(t, t, lv * 360, lv === 0 ? 24 : 22, lv === 0)),
  new Paragraph({ children: [new PageBreak()] }),
  C("LIST OF FIGURES", { size: 32, after: 240 }), ...lof.map(([t, k]) => line(t, k, 0, 22)),
  new Paragraph({ children: [new PageBreak()] }),
  C("LIST OF TABLES", { size: 32, after: 240 }), ...lot.map(([t, k]) => line(t, k, 0, 22))];

fs.writeFileSync(SC + "rep/keys.json", JSON.stringify({ toc: toc.map(x => x[0]), figs: lof.map(x => x[1]), tabs: lot.map(x => x[1]) }));

const border = { style: BorderStyle.SINGLE, size: 4, color: "auto", space: 24 };
const doc = new Document({
  title: TITLE,
  styles: { default: { document: { run: { font: F, size: 24 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: F, size: 32, bold: true }, paragraph: { spacing: { before: 200, after: 300 }, keepNext: true, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: F, size: 28, bold: true }, paragraph: { spacing: { before: 280, after: 140 }, keepNext: true, outlineLevel: 1 } },
      { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true, run: { font: F, size: 24, bold: true }, paragraph: { spacing: { before: 200, after: 100 }, keepNext: true, outlineLevel: 2 } }] },
  numbering: { config: [{ reference: "bul", levels: [{ level: 0, format: d.LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 540, hanging: 300 } } } }] }] },
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 }, margin: { top: 1440, right: 849, bottom: 993, left: 1440 },
      borders: { pageBorderTop: border, pageBorderBottom: border, pageBorderLeft: border, pageBorderRight: border, pageBorders: { offsetFrom: "page" } } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: [PageNumber.CURRENT], font: F, size: 22 })] })] }) },
    children: [...front, ...contents, ...body] }] });
Packer.toBuffer(doc).then(b => { fs.writeFileSync(OUT, b); console.log("wrote", OUT, "figs", lof.length, "tabs", lot.length); });
