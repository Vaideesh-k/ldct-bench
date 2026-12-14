from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Image, PageBreak, Table, TableStyle,
                                KeepTogether)
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from PIL import Image as PILImage

MPL = "/Library/Frameworks/Python.framework/Versions/3.12/lib/python3.12/site-packages/matplotlib/mpl-data/fonts/ttf/"
pdfmetrics.registerFont(TTFont("DV", MPL + "DejaVuSans.ttf"))
pdfmetrics.registerFont(TTFont("DVB", MPL + "DejaVuSans-Bold.ttf"))
pdfmetrics.registerFontFamily("DV", normal="DV", bold="DVB", italic="DV", boldItalic="DVB")

S = "/private/tmp/claude-501/s/171676297761/scratchpad/study/"
R = "/Users/vaideeshk/sem7/ldct-bench/docs/report/figures/"
P = "/Users/vaideeshk/sem7/ldct-bench/docs/paper/figures/"
OUT = "/Users/vaideeshk/sem7/LDCT_for_team/LDCT_Architecture_Study_Guide.pdf"
ORANGE = colors.HexColor("#eb6834"); BLUE = colors.HexColor("#2a78d6")

st = {
    "h0": ParagraphStyle("h0", fontName="DVB", fontSize=22, leading=27, spaceAfter=8),
    "h1": ParagraphStyle("h1", fontName="DVB", fontSize=17, leading=21, textColor=ORANGE, spaceBefore=4, spaceAfter=6),
    "h2": ParagraphStyle("h2", fontName="DVB", fontSize=12.5, leading=16, textColor=BLUE, spaceBefore=8, spaceAfter=3, keepWithNext=1),
    "b": ParagraphStyle("b", fontName="DV", fontSize=10, leading=14.2, spaceAfter=4),
    "bl": ParagraphStyle("bl", fontName="DV", fontSize=10, leading=14, leftIndent=14, bulletIndent=3, spaceAfter=2),
    "box": ParagraphStyle("box", fontName="DV", fontSize=10, leading=14),
    "cap": ParagraphStyle("cap", fontName="DV", fontSize=8.5, leading=11, textColor=colors.HexColor("#555"), spaceAfter=8),
}
W = A4[0] - 3.6 * cm
story = []


def h0(t): story.append(Paragraph(t, st["h0"]))
def h1(t): story.append(Paragraph(t, st["h1"]))
def h2(t): story.append(Paragraph(t, st["h2"]))
def p(t): story.append(Paragraph(t, st["b"]))
def bl(*items):
    for t in items:
        story.append(Paragraph(t, st["bl"], bulletText="•"))


def img(path, width=W, cap=None):
    w, h = PILImage.open(path).size
    story.append(Image(path, width=width, height=width * h / w))
    if cap:
        story.append(Paragraph(cap, st["cap"]))
    else:
        story.append(Spacer(1, 6))


def callout(t, color=ORANGE, bg="#fdf0ea"):
    tb = Table([[Paragraph(t, st["box"])]], colWidths=[W])
    tb.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 1.2, color), ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(bg)),
                            ("LEFTPADDING", (0, 0), (-1, -1), 8), ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                            ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 7)]))
    story.append(Spacer(1, 4)); story.append(tb); story.append(Spacer(1, 8))


def table(rows, widths, hl=None):
    data = [[Paragraph(str(c), st["box"]) for c in r] for r in rows]
    tb = Table(data, colWidths=widths, repeatRows=1)
    sty = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#bbb")),
           ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e9e8e4")), ("VALIGN", (0, 0), (-1, -1), "TOP"),
           ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]
    for r in (hl or []):
        sty.append(("BACKGROUND", (0, r), (-1, r), colors.HexColor("#fde8df")))
    tb.setStyle(TableStyle(sty)); story.append(tb); story.append(Spacer(1, 8))


# ---------------- COVER + PLAN ----------------
h0("Our Architecture, Why We Changed It,<br/>and How It Shows in the Results")
p("A 3-hour self-study guide for the LDCT presentation. Read it in order. Each hour ends with a self-test: "
  "if you can answer those questions out loud without looking, move on.")
callout("<b>The one idea to hold on to.</b> We did <b>not</b> invent a new network. The final model is the "
        "<b>same CT-Mamba network</b> (50.8 M parameters, unchanged). We tried changing the architecture "
        "(hybrid attention, add-on refiner networks) and those did <b>not</b> help. What worked was changing "
        "<b>how the network is trained</b>: what data it sees and what its loss punishes. The whole talk is the story "
        "of why that is the right lever.")
h2("Your 3-hour plan")
table([["Time", "What to cover", "Pages", "Goal by the end of the hour"],
       ["Hour 1<br/>0:00-1:00", "The base network: CT-Mamba, block by block. Wavelets, Mamba, multi-scale, the "
        "residual trick, the original loss, tiling.", "Part 1",
        "Draw CT-Mamba from memory on a whiteboard and say why each block exists."],
       ["Hour 2<br/>1:00-2:00", "What we changed and why: the finding, the 5 ideas (A-E), the final "
        "tumour-aware fine-tune, the data simulation.", "Part 2",
        "Explain why the final model is a TRAINING change, and why each architecture idea was rejected."],
       ["Hour 3<br/>2:00-3:00", "Correlation with results: which change caused which number. PSNR vs Dice. "
        "Weak spots. Mock questions.", "Part 3",
        "Point at any number in the results table and say which design choice produced it."]],
      [2.2 * cm, 7.0 * cm, 1.6 * cm, W - 10.8 * cm])
h2("Suggested timing inside each hour")
bl("<b>40 min</b> reading the pages with the figures open.",
   "<b>10 min</b> closing the PDF and drawing / explaining it out loud (to a teammate or to yourself).",
   "<b>10 min</b> self-test questions at the end of the part. Re-read only what you got wrong.")
story.append(PageBreak())

# ---------------- HOUR 1 ----------------
h1("HOUR 1 - The base network: CT-Mamba")
p("CT-Mamba (Li et al., 2025) is the published denoiser we built on. It had the best image scores of the models "
  "we compared, and we reproduced it exactly (our L506 input 42.3509 dB = paper's 42.3509 dB; our CT-Mamba 47.29 vs "
  "paper's 47.28 dB on their scoring protocol). So everything below is <b>their</b> design; you need to understand it "
  "because our final model keeps it untouched.")
h2("1.1 The job: input and output")
bl("Input: one quarter-dose CT patch, 1 channel, <b>64 x 64 pixels</b>, HU scaled to [0, 1] by (HU + 1024) / 4096.",
   "Output: the same patch, denoised. Trained to match the normal-dose patch of the same patient.",
   "Why 64 x 64? Mamba's scan-order tables are pre-computed for fixed grid sizes (32/16/8 after the wavelet), so "
   "the network only accepts 64 x 64. A full 512 x 512 slice is denoised as overlapping <b>tiles</b> "
   "(stride 32, overlaps averaged): ~3.5 s per slice.")
h2("1.2 The full picture (read left to right)")
img(R + "ctmamba_internals.png", cap="Figure 1. Inside CT-Mamba. Top: the whole network. Bottom: the MSC-Mamba block "
    "used in each of the four branches. Made from third_party/CT-Mamba/model.py.")
p("The five steps, in plain words:")
bl("<b>PFEN (feature extraction):</b> a few 3x3 convolutions lift the 1-channel image to <b>32 channels</b>. "
   "It also concatenates copies of the raw input, so the original pixel values are never lost.",
   "<b>Haar wavelet (DWT):</b> splits the 32-channel 64x64 map into <b>4 bands of 32x32</b>: cA (low frequency), "
   "cH, cV, cD (horizontal, vertical, diagonal detail).",
   "<b>Four branches, one per band:</b> each band is cleaned by its own MSC-Mamba network. The low band also gets an "
   "FFT branch and a ResNet-10 branch. The detail bands share information through small U-Nets (HFEN, 'cross-band "
   "fusion').",
   "<b>Inverse wavelet:</b> puts the 4 cleaned bands back into a 64x64 map.",
   "<b>PFFN + residual:</b> convolutions go back to 1 channel, and the input is <b>added back</b>. So the network "
   "really predicts a <i>correction</i> to the noisy image (residual learning), not the whole image.")
story.append(PageBreak())
h2("1.3 Why a wavelet? (the most important design idea in CT-Mamba)")
img(S + "f_wavelet.png", cap="Figure 2. One Haar level on a real quarter-dose L506 slice (our data). The organs live in cA; "
    "the grainy CT noise lives mostly in the three detail bands.")
bl("CT noise is <b>high-frequency</b> (grain). Organ shape is <b>low-frequency</b>. The wavelet separates them, so each "
   "branch has an easier job: the cA branch keeps anatomy, the detail branches decide <i>which edges are real and which "
   "are noise</i>.",
   "Each band is half the size (32x32), so the Mamba blocks run on 4x fewer tokens: cheaper.",
   "<b>Link to our project:</b> a small tumour is a faint blob with a soft edge. Its edge lives in the detail bands, "
   "exactly where the network is trained to throw energy away. That is the mechanism by which a denoiser can "
   "'clean away' a small tumour. Remember this; it is the root of our finding in Hour 2.")
h2("1.4 What is Mamba, and why the Z-scan?")
img(S + "f_scan.png", width=W * 0.92)
bl("<b>Mamba</b> is a <i>state-space model</i>: it reads a sequence one token at a time and keeps a small running "
   "memory (state size 16) of what it has seen, with <i>selective</i> gates that decide what to remember. Every token "
   "gets information from all earlier tokens.",
   "<b>Why not a Transformer?</b> Attention compares every token with every other token: cost grows with tokens<super>2</super>. "
   "Mamba's cost grows <b>linearly</b>. Same global view, much cheaper. That is why CT-Mamba could be large (50.8 M) and still train.",
   "<b>Why the Z-scan (CZSS block)?</b> An image is 2D, Mamba reads 1D. A row-by-row scan puts vertical neighbours far "
   "apart. The Z-order curve keeps nearby pixels nearby. CT-Mamba runs 4 scans (Z, transposed Z, and both reversed) and "
   "adds them, so every pixel sees context from all directions.")
h2("1.5 MSC-Mamba: multi-scale")
bl("Inside every branch (Figure 1, bottom): a ResBlock, then Mamba at <b>3 scales</b>: 32x32 tokens, 16x16 (patches "
   "merged 2x2, Mamba applied twice), 8x8 (merged 4x4, applied 4 times). The 3 scales are concatenated and fused, "
   "then one more Mamba block.",
   "<b>Why?</b> Fine scale = texture and small detail; coarse scale = big structures like organ boundaries. Noise "
   "looks different at each scale, so mixing scales helps separate noise from structure.")
h2("1.6 The original training recipe (Stage 1)")
table([["Item", "CT-Mamba official (we reproduced it)"],
       ["Data", "Mayo 2016: 9 training patients (L067 ... L333), real quarter dose -> normal dose. L506 = test, never trained on."],
       ["Loss", "'Deep NPS loss' = 100 x L1 (pixel error) + noise-power-spectrum match (makes the noise <i>texture</i> "
        "look natural) + ResNet-50 perceptual term. First 10 epochs only L1 + perceptual."],
       ["Training", "250 epochs on one full A100, best checkpoint = epoch 237."],
       ["Result on L506", "PSNR 29.42 dB (our window), 47.29 dB in the paper's protocol (paper 47.28)."]],
      [3.2 * cm, W - 3.2 * cm])
callout("<b>Notice what this loss does NOT contain:</b> nothing about tumours. Mayo is a general abdomen set; the loss "
        "is averaged over every pixel. A 5 mm tumour is a few dozen pixels out of 4,096 in a patch, so erasing it "
        "barely changes the loss. The network is never told 'this blob matters'. Hold that thought.", BLUE, "#eaf2fc")
h2("Hour 1 self-test (answer out loud)")
bl("Draw the 5 stages of CT-Mamba from input to output.",
   "What does each wavelet band contain? Which band holds the noise? Which holds a small tumour's edge?",
   "Why Mamba and not a Transformer? What is the cost difference?",
   "Why does the network only accept 64 x 64? How do we denoise a full 512 x 512 slice?",
   "What does 'residual learning' mean in the last step?",
   "What is in the original loss, and what is missing from it?")
story.append(PageBreak())

# ---------------- HOUR 2 ----------------
h1("HOUR 2 - What we changed, and why")
h2("2.1 The finding that started everything")
p("We ran a frozen tumour detector (nnU-Net, trained on normal-dose LiTS scans) on every denoiser's output. "
  "CT-Mamba had the best image score, but the detector did <b>worse</b> on its images than on the raw noisy scan:")
table([["Input to the tumour detector", "Tumour Dice", "Tumours found (of 240)", "Small < 10 mm (of 137)"],
       ["Normal dose", "0.349", "132", "39"], ["Quarter dose (raw noisy)", "0.330", "124", "34"],
       ["CT-Mamba", "<b>0.260</b>", "<b>116</b>", "36"]],
      [6 * cm, 3 * cm, 4 * cm, W - 13 * cm], hl=[3])
p("Reason (from Hour 1): the wavelet detail branches + an all-pixel loss + no tumours in the training data = the "
  "network learns that faint soft blobs are 'noise' and smooths them. A prettier image, a worse diagnosis.")
h2("2.2 The question: change the NETWORK or change the TRAINING?")
img(S + "f_timeline.png", cap="Figure 3. Every idea we tried. Orange = the one that became the final model.")
p("We tested both directions. Here is each idea, the reasoning behind it, and what happened.")
story.append(PageBreak())

h2("A. Hybrid attention (architecture change) - built, then dropped")
img(S + "f_hybrid.png", width=W * 0.95)
bl("<b>Idea</b> (designed early, before the tumour results): exact attention, where every token sees every token, "
   "might model long-range structure like the liver and lesions better than directional Mamba scans. So swap some Mamba blocks "
   "for CTformer's 'token-to-token dilated attention' block.",
   "<b>What we did:</b> wrote all 3 variants and tested them on the GPU (sizes, memory, speed).",
   "<b>Why we dropped it:</b> (1) the variants are 59-198 M parameters vs 50.8 M; the 'small' variant was 4x bigger "
   "because the coarsest scale has the widest channels. (2) Each needs training from scratch; even the planned short 50-epoch comparison of 4 runs did not fit, because the "
   "cluster allows our account only ONE GPU job at a time. (3) It does not address the real cause: the loss "
   "and data never mention tumours. A bigger network trained on the same objective learns the same smoothing.")
callout("<b>How to say it:</b> 'We designed a hybrid with attention, but it quadrupled the model size without "
        "touching the cause, which is the training objective. So we moved to the cheaper lever.' (This is true. "
        "Do not claim the hybrid was trained and lost; it was not trained to the end.)")

h2("B. Tumour-aware fine-tune - THE FINAL MODEL")
img(R + "final_pipeline.png", cap="Figure 4. The final model. Stage 1 = the original CT-Mamba (Hour 1). Stage 2 = our "
    "contribution. Test time uses only the image.")
p("Three changes, all to <b>training</b>, none to the network:")
table([["Change", "What exactly", "Why (the reasoning)"],
       ["1. Tumour data", "Each batch = 50 % Mayo patches + 50 % LiTS liver-tumour patches. 30 % of LiTS patches are "
        "centred on a tumour.", "The network must SEE tumours to learn they are not noise. Random patches would rarely "
        "contain one. Keeping 50 % Mayo keeps the original image quality (no forgetting)."],
       ["2. Tumour-weighted loss", "L = mean|e| + 4 x mean(mask x |e|). Mask = tumour dilated by 3 px. A tumour pixel "
        "counts 5x.", "Makes erasing a tumour EXPENSIVE (see Figure 5). Dilation includes the tumour edge, which is the "
        "part that gets blurred. Plain L1 (not the NPS loss), so the gradient is simple and direct."],
       ["3. Fine-tune, don't restart", "Start from the epoch-237 CT-Mamba weights. AdamW lr 2e-4 -> 1e-6 cosine, "
        "30,000 iterations, 2 x 32 patches (gradient accumulation). Best = iteration 28,000.",
        "Keeps everything CT-Mamba already learned about noise. Gradient accumulation because 64 patches did not fit "
        "in a 20 GB GPU slice."]],
      [3.2 * cm, 6.3 * cm, W - 9.5 * cm])
img(S + "f_loss.png", cap="Figure 5. Why the weighted loss works. In plain L1 the tumour (with its edge) is ~4 % of a "
    "patch's error budget; with weight 5 it becomes ~17 %. The mask is used ONLY for the loss. At test time the "
    "model sees only the image, so it can be used on any scan.")
callout("<b>Why it's called 'control' in our logs:</b> it was originally planned as the <i>control experiment</i> "
        "for the refiner (same data and loss, no extra network). It beat the refiner, so the control became the "
        "final model. If the professor sees 'control' in a figure, that is our final model.", BLUE, "#eaf2fc")
story.append(PageBreak())

h2("C. 2D refiner (architecture add-on) - not kept")
img(S + "f_refiner.png")
bl("<b>Idea:</b> leave CT-Mamba frozen (so its PSNR cannot drop), and add a small U-Net (2.1 M params) that sees "
   "both the noisy slice and CT-Mamba's output and adds a correction. The information CT-Mamba threw away is still in "
   "the noisy slice, so the U-Net could put the tumour back. Its last layer starts at zero, so before training the "
   "refiner = CT-Mamba exactly (a safe start).",
   "<b>Trained with the same data, loss and number of pixels as B</b> (16 x 128<super>2</super> = 64 x 64<super>2</super> "
   "pixels per step), so the comparison is fair.",
   "<b>Result:</b> Dice 0.322 vs 0.334 for B; significantly worse than B on the 20-patient set (p = 0.0007). On Mayo "
   "it learned almost nothing (29.42 dB = CT-Mamba).",
   "<b>Why it lost:</b> the backbone was frozen, so its <i>features</i> still treat tumours as noise. A 2 M add-on "
   "on top can only patch the output. Fine-tuning (B) changes the 50.8 M network itself, so it stops removing the "
   "tumour in the first place.")
h2("D. 2.5D refiner - not kept (but very instructive)")
bl("<b>Idea:</b> same as C, but give the U-Net the neighbouring slices (z-1, z, z+1). Tumours are 3D blobs that continue "
   "across slices; noise is independent from slice to slice. So 3 slices should separate them better.",
   "<b>Result:</b> the BEST image score of everything (Mayo 29.64 dB, LiTS 31.62 dB) but a LOWER Dice (0.321) and "
   "fewer tumours found (122 vs 132).",
   "<b>Likely why:</b> averaging across slices removes more noise (higher PSNR) but also averages away a tiny tumour that is "
   "only present in 1-2 slices. Same lesson as CT-Mamba: <b>more smoothing = better PSNR = worse small-tumour detection.</b>")
h2("E. Edge loss - not kept")
bl("<b>Idea:</b> B + an extra loss on image <i>gradients</i> (differences between neighbouring pixels), weighted on "
   "tumours, to punish blurred edges directly.",
   "<b>Result:</b> identical to B (Dice 0.333 vs 0.334, p = 0.41).",
   "<b>Why no effect:</b> the normal-dose target images are themselves slightly noisy, so their gradients are mostly "
   "noise the model cannot (and should not) copy. The weighted pixel loss in B already captures the edge, because "
   "the mask is dilated to include it.")
story.append(PageBreak())
h2("2.3 The data change that made B possible: calibrated low-dose simulation")
p("LiTS has tumour outlines but only normal-dose scans. To train B we needed realistic <b>quarter-dose</b> LiTS images.")
bl("We simulate the CT physics: forward-project the slice into X-ray measurements (radon transform), add "
   "<b>Poisson</b> photon noise plus electronic noise (Yu et al. 2012 method), reconstruct back (filtered back-projection).",
   "<b>Problem found:</b> one fixed X-ray dose gave noise from 32 to 686 HU across patients (big patients get much "
   "more noise). Real scanners adjust the dose per patient (automatic exposure control).",
   "<b>Our fix:</b> calibrate the dose <b>per patient</b> so the added liver noise = 48.2 HU, the median of real Mayo "
   "quarter-dose scans. Result: 45.9-51.9 HU for every patient.")
img(S + "f_noise.png", width=W * 0.9)
p("Why it matters: if training noise does not match real low-dose noise, the fine-tune learns the wrong noise, and the "
  "Mayo image quality would drop. Because we matched it, Mayo PSNR stayed at 29.41 dB.")
h2("Hour 2 self-test")
bl("Why did CT-Mamba lose tumours? Explain using the wavelet AND the loss.",
   "Name the 3 training changes in the final model and the reason for each.",
   "Why was the hybrid dropped? (Give the honest reason: size + cost + it doesn't fix the cause.)",
   "Why did the refiner lose to the fine-tune even with the same data and loss?",
   "Why did the 2.5D refiner get the best PSNR but a worse Dice?",
   "Why did we need per-patient noise calibration?",
   "Is the tumour mask used at test time? (No, and why that matters.)")
story.append(PageBreak())

# ---------------- HOUR 3 ----------------
h1("HOUR 3 - Correlating the design with the results")
h2("3.1 The full results (fresh test set: 10 unseen patients, 240 tumours)")
table([["Input", "Mayo PSNR", "LiTS PSNR", "Found /240", "Small /137", "FP / pt", "Dice"],
       ["Normal dose", "-", "-", "132", "39", "0.8", "0.349"],
       ["Quarter dose", "24.47", "23.98", "124", "34", "1.0", "0.330"],
       ["CT-Mamba", "29.42", "29.96", "116", "36", "0.8", "0.260"],
       ["CTformer", "28.56", "28.77", "125", "38", "1.0", "0.323"],
       ["CoreDiff", "29.28", "29.60", "122", "40", "0.9", "0.297"],
       ["C. 2D refiner", "29.42", "31.00", "124", "36", "1.0", "0.322"],
       ["D. 2.5D refiner", "29.64", "31.62", "122", "36", "1.0", "0.321"],
       ["E. Edge model", "29.41", "31.23", "132", "43", "1.1", "0.333"],
       ["<b>B. Ours (final)</b>", "29.41", "31.22", "<b>132</b>", "<b>43</b>", "1.1", "<b>0.334</b>"]],
      [3.6 * cm] + [(W - 3.6 * cm) / 6] * 6, hl=[9])
h2("3.2 Which design choice caused which number")
table([["Result", "Caused by", "Why"],
       ["Dice 0.260 -> 0.334 (+28 %, p < 10<super>-17</super>)", "Tumour-weighted loss + tumour-centred patches",
        "Erasing tumours is now expensive in training, so the network keeps them."],
       ["132/240 found = normal dose", "Same", "Tumours that CT-Mamba smoothed below the detector's threshold now survive."],
       ["43 small found (normal dose 39)", "30 % tumour-centred patches + dilated mask",
        "Likely: small tumours were the ones being erased; now they are over-represented in training. Denoising also lowers "
        "the noise around them, so a few that the detector missed even at normal dose become visible."],
       ["LiTS PSNR 29.96 -> 31.22", "50 % LiTS data + calibrated simulation",
        "The network now also learned liver-CT noise from a different scanner population (domain adaptation)."],
       ["Mayo PSNR kept (29.41 vs 29.42)", "50 % Mayo in every batch + starting from CT-Mamba weights",
        "No forgetting of the original task. Same network, so the same ceiling."],
       ["FP 0.8 -> 1.1 per patient", "Side effect of the weighted loss",
        "The network keeps more small bright spots, and a few are not tumours. This is our trade-off -> Future scope."],
       ["Refiners/edge did not beat B", "Architecture add-ons on a frozen backbone; edge loss on noisy targets",
        "The lever is the objective, not network size."]],
      [4.3 * cm, 4.5 * cm, W - 8.8 * cm])
story.append(PageBreak())
h2("3.3 The key plot: image score is not tumour score")
img(S + "f_psnr_dice.png", width=W * 0.95, cap="Figure 6. Every input on the fresh test set. If PSNR predicted diagnosis, "
    "the dots would form a rising line. They don't: CT-Mamba (blue) is high on PSNR and lowest on Dice; the 2.5D "
    "refiner has the highest PSNR but not the highest Dice. Ours (orange) is the only one high on both.")
p("<b>How to explain the plot in one breath:</b> 'Moving right means a cleaner image; moving up means better tumour "
  "detection. The published models move right but drop down. Our training moves right <i>and</i> stays up, close to "
  "the normal-dose line.'")
h2("3.4 Seeing it")
img(P + "small_tumour.png", cap="Figure 7. A 9.4 mm tumour (yellow outline). CT-Mamba and CoreDiff blur its edge, CTformer "
    "adds grid artefacts, ours ('control') keeps the edge and the liver texture.")
story.append(PageBreak())
h2("3.5 Statistics: how sure are we?")
table([["Ours minus ...", "Dice difference", "p", "Verdict (rule: p < 0.05 AND CI excludes 0)"],
       ["CT-Mamba", "+0.074 [0.056, 0.093]", "3.6e-18", "significant"],
       ["CoreDiff", "+0.037", "1e-8", "significant"],
       ["2D refiner / 2.5D refiner", "+0.012 / +0.012", "0.004 / 0.002", "significant"],
       ["CTformer", "+0.011 [-0.0000006, 0.023]", "0.042", "borderline (CI touches 0)"],
       ["Quarter dose", "+0.004", "0.84", "not significant"],
       ["Normal dose", "-0.015 [-0.031, 0.001]", "0.0045", "not significant = statistically the same as full dose"]],
      [4 * cm, 4.6 * cm, 2.4 * cm, W - 11 * cm])
p("Second test set (20 other patients, 106 tumours): ours Dice 0.417 = normal dose 0.417; 71 found vs 70. "
  "The result repeats on new patients.")
h2("3.6 Know your weak spots (say them before she asks)")
table([["Weak spot", "Honest answer"],
       ["'Better than full dose?'", "Not in Dice (statistically the same). Small tumours: 43 vs 39, a count on one set. "
        "Say 'matches full dose at a quarter of the radiation'."],
       ["'Beats CTformer?'", "Higher Dice (0.334 vs 0.323) and +2.5 dB PSNR, but the Dice gap is borderline (p 0.042, CI touches 0)."],
       ["False positives", "1.1 per patient, slightly the most. The price of keeping faint spots. Listed as future work."],
       ["Simulated low dose on LiTS", "True; calibrated per patient to real Mayo noise. Real paired low-dose tumour data does not exist publicly."],
       ["One detector, one run", "Frozen nnU-Net is a fixed judge for everyone (fair), but a radiologist study is future work."],
       ["3 LiTS training masks were flipped", "Found and fixed after training; test patients all verified aligned."]],
      [4.2 * cm, W - 4.2 * cm])
h2("3.7 Mock questions (practise the answers out loud)")
for q, a in [
    ("Did you change the architecture?", "No, on purpose. We tried architecture changes (hybrid attention, refiners) and "
     "they cost more without helping. The problem was in the objective, so we changed the training. Bonus: zero extra "
     "cost at test time, and any CT-Mamba user can apply it."),
    ("Why does a better PSNR not mean better tumour detection?", "PSNR averages over all pixels. A small tumour is a few "
     "dozen pixels, so erasing it barely moves PSNR, but it decides the diagnosis."),
    ("Why weight 5 and dilation 3?", "Weight 5 makes the tumour about 17 % of a patch's loss instead of ~4 %, enough to "
     "matter without swamping the image term; 3 px dilation covers the blurred edge. Both were fixed before testing, not tuned on test patients."),
    ("Why 50/50 Mayo/LiTS?", "Mayo keeps the real low-dose noise and the original quality (Mayo PSNR unchanged); LiTS "
     "brings the tumours."),
    ("Why fine-tune instead of training from scratch?", "It keeps what CT-Mamba learned about CT noise, and it takes 11 hours on a "
     "GPU slice instead of days on a full A100."),
    ("Why Mamba at all?", "Global context at linear cost; the best published image scores, which we reproduced exactly."),
    ("How do you know it's not luck?", "Pre-registered rules, paired Wilcoxon + 10,000-sample bootstrap, and a second test set "
     "with different patients giving the same picture.")]:
    story.append(KeepTogether([Paragraph("<b>Q: " + q + "</b>", st["b"]), Paragraph("A: " + a, st["bl"])]))
callout("<b>Final 10 minutes:</b> close everything, and explain Figure 3 (the idea tree) and Figure 6 (PSNR vs Dice) "
        "to a teammate. If you can do those two figures well, you understand the project.")


def footer(c, d):
    c.setFont("DV", 8); c.setFillColor(colors.HexColor("#888"))
    c.drawRightString(A4[0] - 1.8 * cm, 1.0 * cm, f"LDCT study guide  |  page {d.page}")


SimpleDocTemplate(OUT, pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.6 * cm,
                  bottomMargin=1.6 * cm, title="LDCT architecture study guide").build(story, onFirstPage=footer, onLaterPages=footer)
print("done")
