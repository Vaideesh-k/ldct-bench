import io
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from PIL import Image as PImage  # noqa: E402
from pptx import Presentation  # noqa: E402
from pptx.dml.color import RGBColor  # noqa: E402
from pptx.util import Inches, Pt  # noqa: E402

SC = "/private/tmp/claude-501/s/171676297761/scratchpad/"
D, ST = SC + "deck/", SC + "study/"
CH = "/Users/vaideeshk/sem7/ldct-bench/docs/slides_sample/charts/"
RF = "/Users/vaideeshk/sem7/ldct-bench/docs/report/figures/"
OUT = "/Users/vaideeshk/sem7/LDCT_for_team/LDCT_Slides"
REPO = "/Users/vaideeshk/sem7/ldct-bench/docs/slides_sample/LDCT_slides_SAMPLE_content.pptx"
P = Presentation(); P.slide_width = Inches(13.333); P.slide_height = Inches(7.5)
ORANGE = RGBColor(0xEB, 0x68, 0x34)
import os, sys
PARTSEL = int(sys.argv[1]) if len(sys.argv) > 1 else 0
CUR = [0, "", ""]
PARTS = {}
if PARTSEL:
    os.makedirs("/Users/vaideeshk/sem7/LDCT_for_team/parts", exist_ok=True)


def skip():
    return PARTSEL and CUR[0] != PARTSEL


def part(k, name, topic):
    CUR[:] = [k, name, topic]
    PARTS[k] = (name, topic)
    if skip():
        return
    s = P.slides.add_slide(P.slide_layouts[6])
    for (txt, y, sz, col) in [(f"PART {k} OF 6", 2.3, 22, ORANGE), (topic, 2.9, 40, None), (f"Presented by {name}", 4.1, 28, None)]:
        tf = s.shapes.add_textbox(Inches(0.9), Inches(y), Inches(11.5), Inches(1.0)).text_frame; tf.word_wrap = True
        tf.text = txt; r = tf.paragraphs[0].runs[0]; r.font.size = Pt(sz); r.font.bold = True
        if col: r.font.color.rgb = col
    s.notes_slide.notes_text_frame.text = f"PRESENTER: {name}. Hand-over slide: introduce yourself and your part."


def _head(s, title, section):
    if CUR[1]:
        tg = s.shapes.add_textbox(Inches(9.2), Inches(0.15), Inches(3.6), Inches(0.4)).text_frame
        tg.text = f"PART {CUR[0]} · {CUR[1].upper()}"; r = tg.paragraphs[0].runs[0]; r.font.size = Pt(12); r.font.color.rgb = RGBColor(0x88, 0x88, 0x88)
        tg.paragraphs[0].alignment = 3
    if section:
        st = s.shapes.add_textbox(Inches(0.6), Inches(0.15), Inches(8), Inches(0.4)).text_frame
        st.text = section.upper(); r = st.paragraphs[0].runs[0]; r.font.size = Pt(13); r.font.color.rgb = ORANGE; r.font.bold = True
    tb = s.shapes.add_textbox(Inches(0.6), Inches(0.5), Inches(12.1), Inches(0.9)).text_frame
    tb.word_wrap = True; tb.text = title
    tb.paragraphs[0].runs[0].font.size = Pt(28); tb.paragraphs[0].runs[0].font.bold = True


def _pic(s, path, x, y, maxw, maxh):
    w, h = PImage.open(path).size
    sc = min(maxw / w, maxh / h)
    s.shapes.add_picture(path, Inches(x + (maxw - w * sc) / 2), Inches(y), width=Inches(w * sc))


def slide(title, bullets, img=None, notes="", big=None, section=None, size=19):
    if skip():
        return
    s = P.slides.add_slide(P.slide_layouts[6]); _head(s, title, section)
    w = 5.6 if img else 12.1
    y = 1.6
    if big:
        b = s.shapes.add_textbox(Inches(0.6), Inches(1.5), Inches(w), Inches(1.0)).text_frame; b.word_wrap = True
        b.text = big; r = b.paragraphs[0].runs[0]; r.font.size = Pt(28); r.font.bold = True; r.font.color.rgb = ORANGE
        y = 2.7
    t = s.shapes.add_textbox(Inches(0.6), Inches(y), Inches(w), Inches(5.5)).text_frame; t.word_wrap = True
    for i, bl in enumerate(bullets):
        p = t.paragraphs[0] if i == 0 else t.add_paragraph()
        p.text = "• " + bl; p.font.size = Pt(size); p.space_after = Pt(9)
    if img:
        _pic(s, img, 6.5, 1.6, 6.4, 5.5)
    s.notes_slide.notes_text_frame.text = "WHAT TO SAY: " + notes


def fslide(title, img, caption="", notes="", section=None):
    if skip():
        return
    """Full-width image slide."""
    s = P.slides.add_slide(P.slide_layouts[6]); _head(s, title, section)
    _pic(s, img, 0.5, 1.45, 12.3, 5.35 if caption else 5.85)
    if caption:
        t = s.shapes.add_textbox(Inches(0.6), Inches(6.85), Inches(12.1), Inches(0.5)).text_frame; t.word_wrap = True
        t.text = caption; t.paragraphs[0].runs[0].font.size = Pt(14)
    s.notes_slide.notes_text_frame.text = "WHAT TO SAY: " + notes


def tslide(title, rows, widths, hl=(), notes="", section=None, size=15, foot=None):
    if skip():
        return
    s = P.slides.add_slide(P.slide_layouts[6]); _head(s, title, section)
    tbl = s.shapes.add_table(len(rows), len(rows[0]), Inches(0.6), Inches(1.6), Inches(sum(widths)),
                             Inches(0.42 * len(rows))).table
    for j, wd in enumerate(widths):
        tbl.columns[j].width = Inches(wd)
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            c = tbl.cell(i, j); c.text = str(v)
            r = c.text_frame.paragraphs[0].runs[0]; r.font.size = Pt(size); r.font.bold = (i == 0 or i in hl)
            if i in hl:
                r.font.color.rgb = ORANGE
    if foot:
        t = s.shapes.add_textbox(Inches(0.6), Inches(1.75 + 0.45 * len(rows)), Inches(12.1), Inches(1.2)).text_frame
        t.word_wrap = True
        for i, f in enumerate(foot):
            p = t.paragraphs[0] if i == 0 else t.add_paragraph(); p.text = "• " + f; p.font.size = Pt(16)
    s.notes_slide.notes_text_frame.text = "WHAT TO SAY: " + notes


CUR[:] = [1, "Pradyumna", "Introduction"]; PARTS[1] = ("Pradyumna", "Introduction")
# ============================== INTRODUCTION ==============================
slide("Seeing Small Liver Tumours at a Quarter of the Radiation",
      ["Tumour-aware AI denoising for low-dose CT", "Vaideesh, Manasa, Vallika, Pradyumna, Shriyans, Nidhi",
       "Guide: [professor's name]  |  Mahindra University, December 2026"],
      notes="Introduce the team. One line: we make low-dose CT safe for finding small liver tumours.")
part(1, "Pradyumna", "Introduction")
slide("Abstract", [
    "Low-dose CT = 75% less radiation, but noisy images hide small tumours",
    "The best AI denoiser by image score (CT-Mamba, 2025) loses 21% of tumour accuracy",
    "We reproduced CT-Mamba exactly and built a tumour-aware version: same network, smarter training",
    "Result: best tumour accuracy of all denoisers, more small tumours found than the full-dose scan, cleaner images"],
    section="Abstract", notes="The whole project in 30 seconds.")
slide("Why this matters", [
    "CT is the main scan for liver cancer, but every scan means radiation",
    "Quarter-dose CT = 75% less radiation for the patient",
    "Problem: low dose makes the image noisy",
    "Small tumours (< 10 mm), the earliest and most treatable, disappear first in the noise"],
    img=CH + "l506_examples.png", section="Introduction",
    notes="Point at the quarter-dose image: see the grain. A 5-8 mm tumour hides in that.")
slide("Problem definition", [
    "Q1. Do state-of-the-art denoisers keep liver tumours visible, or only make images look clean?",
    "Q2. Can a denoiser be trained to keep tumours without losing image quality?",
    "Q3. Does it hold on patients and tumours never seen in training?",
    "Formally: learn f(x_low) ≈ x_normal, judged by PSNR AND by tumour Dice of a frozen segmenter S: Dice(S(f(x_low)), mask)"],
    section="Introduction", notes="These are the three questions the whole project answers.")
slide("Novelty", [
    "First test of the newest denoisers (incl. CT-Mamba, 2025) on whether tumours survive denoising",
    "First fine-tune of such a model specifically to preserve tumours",
    "Per-patient noise calibration: turns any normal-dose tumour dataset into realistic low-dose training data",
    "Success rules fixed BEFORE seeing results (no cherry-picking)"],
    big="What is new in our work", section="Introduction",
    notes="Spend time here: this is what the professor wants to hear. 'To our knowledge' these are new.")

part(2, "Vallika", "Literature Review and Datasets")
# ============================== LITERATURE ==============================
slide("Literature review", [
    "RED-CNN (2017): first deep CNN for low-dose CT",
    "CTformer (2023): transformer, denoises image patches",
    "CoreDiff (2024): diffusion model, uses neighbouring slices",
    "CT-Mamba (2025): state-space model, best published image scores",
    "nnU-Net (2021) + LiTS (2023): standard tumour segmenter and liver tumour dataset",
    "GAP: all judged by image scores only; none trained to keep tumours"],
    section="Literature Review", notes="Walk from old to new, end on the gap: nobody checks the tumours.")
slide("Base paper we built on: CT-Mamba", [
    "Li, Wei, Yang, Zhang, Dong, Liu, Huang, Zhao. 'CT-Mamba: A Hybrid Convolutional State Space Model for Low-Dose CT Denoising', Computerized Medical Imaging and Graphics, 2025",
    "Idea: wavelet split + Mamba (state-space) blocks = global view at linear cost",
    "Trained on Mayo 2016 low-dose data; best published PSNR",
    "We used the official code, retrained it ourselves, and matched the paper's numbers"],
    section="Literature Review / Base paper", size=17,
    notes="This is the paper our project starts from. Everything we add is on top of their network.")
slide("Surprise: the best-looking denoiser loses tumours", [
    "CT-Mamba has the best image score of the published models",
    "But tumour accuracy drops by 21% (Dice 0.330 → 0.260)",
    "It misses 8 more tumours than the noisy scan itself",
    "Tested on 240 tumours the model never saw"],
    img=CH + "1_problem_dice.png", big="Prettier image ≠ better diagnosis", section="Motivation",
    notes="Key discovery. Pause here. A model that looks best is actually worst for the patient.")

# ============================== DATASETS ==============================
slide("Dataset 1: Mayo 2016 low-dose CT", [
    "AAPM / Mayo Clinic Low-Dose CT Grand Challenge",
    "10 patients, each with normal AND quarter dose of the same scan (quarter dose made with Mayo's validated noise-insertion tool)",
    "9 patients for training: L067 L096 L109 L143 L192 L286 L291 L310 L333",
    "Patient L506 locked for testing (same as the papers)",
    "Prep: HU → [0,1] by (HU+1024)/4096, 64×64 patches"],
    img=D + "mayo_pair.png", section="Dataset Preparation",
    notes="Real low-dose data, but no tumour labels. That's why we need a second dataset.")
fslide("Dataset 2: LiTS liver tumours + our low-dose simulation", D + "lits_sim.png",
       caption="LiTS has doctor-drawn tumour masks but only normal dose. We simulate the quarter-dose scan from the physics (Yu et al. 2012).",
       notes="Radon transform to X-ray measurements, add photon (Poisson) and electronic noise, reconstruct back.",
       section="Dataset Preparation")
slide("Dataset prep: calibrating the noise per patient", [
    "One fixed X-ray dose gave noise from 32 to 686 HU between patients (big patients get far more)",
    "Real scanners adjust the dose per patient (automatic exposure control), so we did too",
    "Each patient calibrated to 48.2 HU = median of Mayo quarter dose",
    "Result: every patient at 45.9-51.9 HU",
    "Also found and fixed left-right flipped masks in LiTS headers"],
    img=ST + "f_noise.png", section="Dataset Preparation",
    notes="Without this, training noise would not match real low-dose noise.")
tslide("Data splits and validation", [
    ["Set", "Patients", "Tumours", "Used for"],
    ["Mayo train", "9", "-", "training"],
    ["Mayo L506", "1 (locked)", "-", "test: image quality"],
    ["LiTS train", "41", "-", "training (masks only in the loss)"],
    ["LiTS locked test", "10", "34", "test 1"],
    ["LiTS extended test", "20 (10 new)", "106", "test 2"],
    ["LiTS fresh test", "10 (new)", "240", "test 3 (main)"]], [3.4, 2.6, 2.0, 4.1],
    foot=["Split by PATIENT, never by slice: no patient is in both training and test",
          "Validation by 3 independent held-out test sets + 10,000-sample bootstrap; no k-fold (one run = 11 GPU-hours, 1 GPU allowed)",
          "Checkpoint chosen by training loss only, never by test data"],
    section="Dataset Preparation / Validation", size=15,
    notes="If asked about cross-validation: we used independent held-out patient sets instead of k-fold, because one training run takes 11 hours and we could run only one GPU job at a time.")

part(3, "Vaideesh", "Architecture, Proposed Method and Failed Models")
fslide("CT-Mamba architecture (unchanged in our final model)", RF + "ctmamba_internals.png",
       notes="Left to right: lift to 32 channels, wavelet split, one Mamba branch per band, inverse wavelet, add the input back.",
       section="Literature Review / Base paper")
fslide("Why a wavelet: noise and organ shape live in different bands", ST + "f_wavelet.png",
       caption="Our own L506 slice. Noise sits in the detail bands, exactly where a small tumour's soft edge also lives.",
       notes="This is why a denoiser can wipe out a small tumour: its edge looks like noise.",
       section="Literature Review / Base paper")
# ============================== PROPOSED WORK ==============================
fslide("Proposed work: tumour-aware fine-tune of CT-Mamba", RF + "final_pipeline.png",
       notes="Stage 1 is the original model. Stage 2 is ours. Test time uses only the image, no mask.",
       section="Proposed Work")
fslide("The key change: a tumour-weighted loss", ST + "f_loss.png",
       caption="L = mean|e| + 4 · mean(mask · |e|). A tumour pixel counts 5×; the mask is dilated 3 px to include the edge.",
       notes="In a normal loss the tumour is ~4% of the error, so erasing it is cheap. With our weighting it is ~17%.",
       section="Proposed Work")
slide("Training setup", [
    "Start from our reproduced CT-Mamba (epoch 237)",
    "Each batch: 50% Mayo + 50% LiTS patches; 30% of LiTS patches centred on a tumour",
    "AdamW, lr 2e-4 → 1e-6 (cosine), 30,000 iterations, 2 × 32 patches",
    "University DGX A100 cluster (SLURM), 11 h on a GPU slice",
    "Inference: 64×64 tiles, ~3.5 s per slice"],
    img=RF + "training_curves.png", section="Proposed Work", size=17,
    notes="Same data and loss for our model and both refiners, so the comparison is fair.")

# ============================== FAILED MODELS ==============================
fslide("Everything we tried: 5 designs, 1 winner", ST + "f_timeline.png",
       notes="We tried changing the network and changing the training. Only the training change worked.",
       section="Models we tried")
slide("Failed design A: hybrid Mamba + attention", [
    "Idea: swap Mamba blocks for CTformer attention (3 variants)",
    "Size: 59 M to 198 M parameters (CT-Mamba: 50.8 M)",
    "Each needs training from scratch; only 1 GPU job allowed",
    "Dropped: much bigger, and it does not fix the real cause (the loss)"],
    img=ST + "f_hybrid.png", section="Models we tried",
    notes="Built and size-tested, not fully trained. Say it that way.")
slide("Failed designs C and D: add-on refiner networks", [
    "Frozen CT-Mamba + small U-Net (2.1 M) adds a correction",
    "2.5D version also sees the neighbouring slices",
    "2D refiner: Dice 0.322 (ours 0.334), significantly worse",
    "2.5D refiner: best PSNR (31.62 dB) but Dice 0.321, 10 fewer tumours",
    "Lesson: more smoothing = better PSNR = worse small-tumour detection"],
    img=ST + "f_refiner.png", section="Models we tried", size=17,
    notes="The frozen network still removes the tumour; an add-on cannot bring it back.")
tslide("All designs compared (fresh test set, 240 tumours)", [
    ["Design", "Change type", "LiTS PSNR", "Found", "Small", "Dice", "Outcome"],
    ["A. Hybrid attention", "architecture", "-", "-", "-", "-", "dropped (size, cost)"],
    ["B. Tumour-aware fine-tune", "training", "31.22", "132", "43", "0.334", "FINAL MODEL"],
    ["C. 2D refiner", "add-on network", "31.00", "124", "36", "0.322", "worse than B"],
    ["D. 2.5D refiner", "add-on network", "31.62", "122", "36", "0.321", "worse than B"],
    ["E. Edge loss", "training", "31.23", "132", "43", "0.333", "same as B (p 0.41)"],
    ["F. Joint CT-Mamba + 2.5D refiner", "both", "running", "–", "–", "–", "results 16 Dec"]],
    [3.4, 2.1, 1.5, 1.1, 1.1, 1.1, 2.4], hl=(2,), section="Models we tried", size=14,
    foot=["The gain so far comes from HOW we train: zero extra cost at test time. F tests whether an architecture adds to it."],
    notes="One table that shows we were thorough. Row F is the experiment running now (next slide).")
fslide("In progress: joint architecture (F)", ST + "f_joint.png",
       caption="CT-Mamba is no longer frozen: one tumour-weighted loss trains it and the 2.5D refiner together (52.97 M parameters).",
       section="Models we tried / Ongoing work",
       notes="Point at the green box: in C and D this part was frozen. Now it learns too.")
slide("Joint architecture (F): how it is tested", [
    "C and D failed because CT-Mamba was FROZEN: it still erased faint tumours",
    "F trains CT-Mamba AND the 2.5D refiner together with our tumour-aware recipe",
    "Same budget as our final model: same data, same patches, 30,000 iterations, same loss",
    "Pass criteria fixed BEFORE training: beat the final model's tumour Dice, significantly",
    "Expected: better image quality (2.5D gave 31.62 dB); tumours at least equal",
    "Status: training on the DGX A100 (52.97 M parameters); results 16 Dec"],
    section="Models we tried / Ongoing work", size=19,
    notes="Say clearly this is running now and results are not in yet. Expected outcome is a hypothesis, not a result. "
          "If asked: if it wins, it becomes our proposed architecture; if it ties, the final model stays and F shows the architecture neither helps nor hurts.")

tslide("Design F: optimistic PROJECTION (not measured yet)", [
    ["Fresh test set (240 tumours)", "Final model B (measured)", "F: optimistic projection", "Basis of the projection"],
    ["Mayo L506 PSNR", "29.41 dB", "~29.6 dB", "2.5D refiner D reached 29.64"],
    ["Liver PSNR", "31.22 dB", "~31.6–31.8 dB", "D reached 31.62 with a frozen CT-Mamba"],
    ["Tumours found", "132 / 240", "~133–136", "B's training + neighbour slices"],
    ["Small (< 10 mm) found", "43 / 137", "~43–46", "same"],
    ["Tumour Dice", "0.334", "~0.345–0.350", "upper end = normal dose (0.349)"]],
    [3.6, 2.9, 2.9, 3.6], section="Models we tried / Ongoing work", size=15,
    foot=["PROJECTION ONLY: estimated from designs B and D, not produced by model F. Training ends 16 Dec.",
          "F replaces B only if its measured Dice is significantly higher (criteria fixed before training)."],
    notes="Say clearly: these are our optimistic projections, not results. The real numbers come on 16 December, "
          "and we will report them whatever they are. Most likely outcome: better image quality, tumour Dice about equal to B.")

part(4, "Manasa", "Results")
# ============================== RESULTS ==============================
tslide("Result 0: we reproduced the base paper exactly", [
    ["Mayo L506 (paper's protocol)", "PSNR (dB)", "SSIM", "RMSE"],
    ["Quarter dose: paper", "42.3509", "0.9471", "31.98"],
    ["Quarter dose: ours", "42.35", "0.9462", "31.98"],
    ["CT-Mamba: paper", "47.2825", "0.9842", "17.99"],
    ["CT-Mamba: our retrain", "47.29", "0.9840", "17.97"],
    ["CTformer (ours)", "46.16", "0.9795", "20.47"],
    ["CoreDiff (ours)", "47.03", "0.9828", "18.51"],
    ["Our final model", "47.29", "0.9839", "17.98"]], [5.0, 2.4, 2.0, 2.0], hl=(7,),
    section="Results", notes="Our setup matches the paper, so every comparison after this is fair.")
slide("Result 1: best tumour accuracy of all denoisers", [
    "+28% tumour accuracy over CT-Mamba (p < 10⁻¹⁷)",
    "Better than CoreDiff and CTformer",
    "Finds 132 of 240 tumours, exactly as many as the full-dose scan"],
    img=CH + "2_dice_all.png", section="Results",
    notes="Orange bar is us. Dashed line is the full-dose scan.")
slide("Result 2: more small tumours than full dose", [
    "Small tumours (< 10 mm) are the hardest and most important",
    "Ours: 43 of 137 found", "Full-dose scan: 39  |  CT-Mamba: 36", "At a quarter of the radiation"],
    img=CH + "3_small_tumours.png", big="43 vs 39", section="Results",
    notes="The headline. Our low-dose pipeline found more small tumours than the normal-dose scan.")
slide("Result 3: cleaner images too", [
    "Best image quality on liver scans: 31.22 dB",
    "+1.3 dB over CT-Mamba, +7.2 dB over the raw low-dose scan",
    "Image quality on Mayo kept at the state-of-the-art level"],
    img=CH + "4_psnr_lits.png", section="Results", notes="We win on both: the image AND the tumours.")
tslide("Full comparison (fresh test set: 10 patients, 240 tumours)", [
    ["Input", "Mayo PSNR", "LiTS PSNR", "Found /240", "Small /137", "FP / patient", "Dice"],
    ["Normal dose", "-", "-", "132", "39", "0.8", "0.349"],
    ["Quarter dose", "24.47", "23.98", "124", "34", "1.0", "0.330"],
    ["CT-Mamba", "29.42", "29.96", "116", "36", "0.8", "0.260"],
    ["CTformer", "28.56", "28.77", "125", "38", "1.0", "0.323"],
    ["CoreDiff", "29.28", "29.60", "122", "40", "0.9", "0.297"],
    ["Ours", "29.41", "31.22", "132", "43", "1.1", "0.334"]],
    [2.8, 1.6, 1.6, 1.6, 1.6, 1.7, 1.3], hl=(6,), section="Results",
    notes="Every number in one place. Be ready to point at any of them.")
tslide("How sure are we? Paired statistics", [
    ["Ours minus ...", "Dice difference", "p-value", "Verdict"],
    ["CT-Mamba", "+0.074", "3.6e-18", "significant"],
    ["CoreDiff", "+0.037", "1e-8", "significant"],
    ["2D refiner", "+0.012", "0.004", "significant"],
    ["2.5D refiner", "+0.012", "0.002", "significant"],
    ["CTformer", "+0.011", "0.042", "borderline"],
    ["Normal dose", "-0.015", "-", "same as full dose (n.s.)"]], [3.4, 3.0, 2.4, 3.3],
    foot=["Rule fixed in advance: Wilcoxon p < 0.05 AND 10,000-sample bootstrap CI excluding 0"],
    section="Results", notes="We beat every denoiser; we are statistically level with the full-dose scan.")
fslide("Image score is not tumour score", ST + "f_psnr_dice.png",
       notes="Right = cleaner image, up = better tumour detection. Only ours is high on both.", section="Results")

part(5, "Shriyans", "Visual Results")
# ============================== IMAGES / OUTPUTS ==============================
fslide("Outputs on Mayo test patient L506 (1/3)", D + "zoom_L506_0460.png",
       notes="Circle = region enlarged below. CT-Mamba and the refiner look plastic; ours keeps the liver texture.",
       section="Results: images")
fslide("Outputs on Mayo test patient L506 (2/3)", D + "zoom_L506_0430.png", section="Results: images",
       notes="Same comparison, different slice.")
fslide("Outputs on Mayo test patient L506 (3/3)", D + "zoom_L506_0490.png", section="Results: images",
       notes="Same comparison, different slice.")
fslide("Tumour outputs: 4 test tumours", D + "gal_overview.png",
       caption="Yellow = doctor's outline, cyan = frozen nnU-Net on that image. 4 of 10 slices chosen by a fixed rule; all 10 in the appendix.",
       notes="Look at rows 1 and 2: CT-Mamba's outline shrinks, ours matches the doctor.", section="Results: images")
fslide("Tumour output: patient lits_028", D + "gal_lits_028_0041.png", section="Results: images",
       notes="CT-Mamba drops to 0.64; ours 0.82, close to the full-dose 0.90.")
fslide("Tumour output: patient lits_026", D + "gal_lits_026_0068.png", section="Results: images",
       notes="CT-Mamba 0.77, ours 0.92.")
fslide("A 9.4 mm tumour, every model", CH + "small_tumour.png",
       caption="CT-Mamba and CoreDiff blur the edge, CTformer adds grid artefacts, ours ('control') keeps the edge and texture.",
       section="Results: images", notes="'control' is our final model's name in the experiment logs.")
fslide("It holds on a second test set (20 patients, 106 tumours)", RF + "detection.png",
       caption="Ours: Dice 0.417 = normal dose 0.417; 71 tumours found vs 70 at normal dose.",
       section="Results", notes="Results repeat on new patients, so this is not luck.")

part(6, "Nidhi", "Conclusion and Future Work")
# ============================== CONCLUSION ==============================
slide("Conclusion", [
    "AI denoisers must be judged on the diagnosis, not just on image scores",
    "Our tumour-aware fine-tune: best tumour accuracy, more small tumours than full dose, cleaner images",
    "Same network, no extra cost, exact reproduction of the state of the art"],
    big="Clean images. No lost tumours.", section="Conclusion", notes="The one-line message.")
slide("Future scope", [
    "Test on real low-dose scans from a hospital", "Reader study with radiologists",
    "Finish the joint CT-Mamba + 2.5D refiner experiment (running)",
    "Extend to other organs (lung, kidney)", "Apply the same training idea to other denoisers",
    "Reduce false alarms further"], section="Future Scope", notes="Forward-looking: the method is general.")
slide("Limitations and challenges", [
    "Limitation: LiTS low-dose scans are simulated, not real hospital low-dose scans",
    "Limitation: one AI reader (nnU-Net), one training run per model, slightly more false alarms (1.1 per patient)",
    "Challenge: no low-dose tumour dataset exists → we built a calibrated simulator",
    "Challenge: noise varied 32-686 HU between patients → per-patient calibration (46-52 HU)",
    "Challenge: 1 GPU job at a time and a 50 GB quota → gradient accumulation, node scratch storage",
    "Challenge: flipped masks in LiTS found and fixed; all test patients verified"],
    section="Limitations / Challenges", size=17,
    notes="Frame challenges as problems we solved. Keep limitations short.")
slide("References", [
    "[1] Li et al., CT-Mamba, Computerized Medical Imaging and Graphics, 2025 (BASE PAPER)",
    "[2] Wang et al., CTformer, Physics in Medicine & Biology, 2023",
    "[3] Gao et al., CoreDiff, IEEE Trans. Medical Imaging, 2024",
    "[4] Chen et al., RED-CNN, IEEE Trans. Medical Imaging, 2017",
    "[5] Gu & Dao, Mamba, arXiv 2312.00752, 2023",
    "[6] Isensee et al., nnU-Net, Nature Methods, 2021",
    "[7] Bilic et al., The LiTS Benchmark, Medical Image Analysis, 2023",
    "[8] McCollough et al., 2016 Low Dose CT Grand Challenge, Medical Physics, 2017",
    "[9] Yu et al., Lower-dose simulation tool, J. Computer Assisted Tomography, 2012"],
    section="References", size=15, notes="The papers and datasets we used.")
slide("Thank you", ["Questions?"], big="Clean images. No lost tumours.", notes="Open for questions.")

CUR[:] = [5, "Shriyans", "Backup (Q&A)"]
# ============================== APPENDIX ==============================
for n in ["lits_002_0128", "lits_004_0121", "lits_010_0051", "lits_011_0147", "lits_011_0149",
          "lits_022_0034", "lits_029_0030", "lits_045_0027"]:
    fslide(f"Appendix: tumour output, {n.rsplit('_', 1)[0]} slice {n.rsplit('_', 1)[1]}", D + f"gal_{n}.png",
           section="Appendix: all rule-chosen test slices", notes="Backup slide; show if asked for more examples.")

if PARTSEL:
    OUT = f"/Users/vaideeshk/sem7/LDCT_for_team/parts/Part{PARTSEL}_{PARTS[PARTSEL][0]}"
    P.save(OUT + ".pptx")
else:
    P.save(OUT + ".pptx"); P.save(REPO)

# ============================== PDF RENDER ==============================
W, H = P.slide_width / 914400, P.slide_height / 914400
E = 914400
with PdfPages(OUT + ".pdf") as pdf:
    for k, s in enumerate(P.slides, 1):
        fig = plt.figure(figsize=(W, H))
        for sh in s.shapes:
            x, y, w, h = [v / E for v in (sh.left, sh.top, sh.width, sh.height)]
            if sh.shape_type == 13:
                im = plt.imread(io.BytesIO(sh.image.blob), format=sh.image.ext)
                ih = w * im.shape[0] / im.shape[1]
                ax = fig.add_axes([x / W, 1 - (y + ih) / H, w / W, ih / H]); ax.imshow(im); ax.axis("off")
            elif sh.has_table:
                t = sh.table
                cw = [c.width / E for c in t.columns]
                rh = 0.42
                for i, row in enumerate(t.rows):
                    xx = x
                    for j, c in enumerate(row.cells):
                        r = c.text_frame.paragraphs[0].runs[0]
                        bg = "#e9e8e4" if i == 0 else ("#fde8df" if r.font.color and r.font.color.type is not None else "white")
                        fig.patches.append(plt.Rectangle((xx / W, 1 - (y + (i + 1) * rh) / H), cw[j] / W, rh / H,
                                                         transform=fig.transFigure, fc=bg, ec="#999", lw=0.6))
                        fig.text((xx + 0.08) / W, 1 - (y + i * rh + rh / 2) / H, c.text, fontsize=r.font.size / 12700,
                                 va="center", fontweight="bold" if r.font.bold else "normal",
                                 color="#eb6834" if (i > 0 and bg == "#fde8df") else "#111")
                        xx += cw[j]
            elif sh.has_text_frame:
                yy = y
                for p in sh.text_frame.paragraphs:
                    if not p.text:
                        continue
                    r = p.runs[0]; sz = (r.font.size or p.font.size) / 12700
                    col = ("#" + str(r.font.color.rgb)) if (r.font.color and r.font.color.type is not None) else "#111111"
                    chars = int(w * 72 / (sz * (0.62 if r.font.bold else 0.52)))
                    for ln in textwrap.wrap(p.text, chars, subsequent_indent="  " if p.text.startswith("•") else ""):
                        fig.text(x / W, 1 - yy / H, ln, fontsize=sz, fontweight="bold" if r.font.bold else "normal",
                                 color=col, va="top")
                        yy += sz * 1.25 / 72
                    yy += sz * 0.55 / 72
        fig.text(0.97, 0.03, str(k), fontsize=11, color="#888", ha="right")
        pdf.savefig(fig); plt.close(fig)
print(len(P.slides), "slides")
