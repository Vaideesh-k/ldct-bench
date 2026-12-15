"""Per-person speaker scripts for the LDCT deck (58 slides). Output: one combined PDF + one PDF per person."""
import sys
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak

OUT = sys.argv[1]
ss = getSampleStyleSheet()
H1 = ParagraphStyle("h1", parent=ss["Heading1"], fontSize=18, spaceAfter=4, textColor=colors.HexColor("#1F3A5F"))
SUB = ParagraphStyle("sub", parent=ss["Normal"], fontSize=10, textColor=colors.HexColor("#555555"), spaceAfter=8)
B = ParagraphStyle("b", parent=ss["Normal"], fontSize=10.5, leading=14.5)
SL = ParagraphStyle("sl", parent=B, fontName="Helvetica-Bold", fontSize=10)
TIP = ParagraphStyle("tip", parent=B, fontSize=9.5, textColor=colors.HexColor("#7A4B00"))
W = A4[0] - 3.6 * cm

P = {}  # person -> (part title, total time, [(slide no, title, time, script, tip)], handover)

P["Pradyumna"] = ("Part 1 · Introduction", "about 3 min", [
 (1, "Title", "15 s",
  "Good morning. Our project is <b>Seeing Small Liver Tumours at a Quarter of the Radiation</b>: tumour-aware AI "
  "denoising for low-dose CT. We are Vaideesh, Manasa, Vallika, Pradyumna, Shriyans and Nidhi, under the guidance of "
  "[professor's name].", ""),
 (2, "Part 1 divider", "5 s", "I'll start with the introduction: why this problem matters and what is new in our work.", ""),
 (3, "Abstract", "35 s",
  "Here is the whole project in thirty seconds. A low-dose CT scan uses 75 percent less radiation, but the image is "
  "noisy, and small tumours hide in that noise. AI denoisers clean the image, but we found that the best one by image "
  "score, CT-Mamba from 2025, actually <b>loses 21 percent of tumour accuracy</b>. We reproduced CT-Mamba exactly and "
  "built a tumour-aware version: same network, smarter training. It gives the best tumour accuracy of all denoisers, "
  "finds more small tumours than the full-dose scan, and still gives cleaner images.", ""),
 (4, "Why this matters", "35 s",
  "CT is the main scan for liver cancer, but every scan exposes the patient to radiation, and many patients are scanned "
  "again and again. A quarter-dose scan cuts that radiation by 75 percent. The problem is noise. "
  "<i>[Point at the quarter-dose image.]</i> You can see the grain here. A tumour of 5 to 8 millimetres can hide in "
  "it, and these small tumours are exactly the earliest and most treatable ones.", "Point at the noisy image."),
 (5, "Problem definition", "40 s",
  "Our project answers three questions. One: do state-of-the-art denoisers keep liver tumours visible, or do they only "
  "make the image look clean? Two: can a denoiser be trained to keep tumours without losing image quality? Three: does "
  "that hold on patients and tumours never seen in training? Formally, we learn a function f that maps the low-dose "
  "image to the normal-dose image, and we judge it on two things: image quality, PSNR, <b>and</b> tumour accuracy, the "
  "Dice score of a fixed tumour segmenter run on the denoised image.", "Dice = overlap between predicted and true tumour, 0 to 1."),
 (6, "Novelty", "45 s",
  "What is new in our work. To our knowledge, this is the first test of the newest denoisers, including CT-Mamba, on "
  "whether tumours survive denoising. It is the first fine-tune of such a model specifically to preserve tumours. We "
  "built a per-patient noise calibration that turns any normal-dose tumour dataset into realistic low-dose training "
  "data. And we fixed our success rules <b>before</b> seeing any result, so there is no cherry-picking.",
  "Slow down here; this is what the professor wants to hear. Say 'to our knowledge'."),
], "Next, Vallika will cover the existing literature and the datasets we used.")

P["Vallika"] = ("Part 2 · Literature review and datasets", "about 4 min", [
 (7, "Part 2 divider", "5 s", "Thank you, Pradyumna. I'll cover the related work, our base paper, and how we prepared the data.", ""),
 (8, "Literature review", "45 s",
  "Deep learning for low-dose CT started with RED-CNN in 2017, the first deep CNN for this task. CTformer in 2023 "
  "brought transformers, denoising image patches. CoreDiff in 2024 is a diffusion model that also uses neighbouring "
  "slices. And CT-Mamba in 2025 is a state-space model with the best published image scores. For tumours, nnU-Net is "
  "the standard segmenter and LiTS is the standard liver-tumour dataset. The <b>gap</b>: all these denoisers are judged "
  "only by image scores. None of them is checked, or trained, to keep tumours.", "End on the gap."),
 (9, "Base paper: CT-Mamba", "35 s",
  "Our base paper is CT-Mamba by Li and colleagues, published in Computerized Medical Imaging and Graphics in 2025. "
  "Its idea is to split the image with a wavelet and clean it with Mamba, or state-space, blocks, which see the whole "
  "image at linear cost. It was trained on the Mayo 2016 low-dose data and has the best published PSNR. We used the "
  "official code, retrained it ourselves, and matched the paper's numbers.", ""),
 (10, "Motivation", "40 s",
  "And here is the surprise that started our project. CT-Mamba has the best image score, but its tumour accuracy drops "
  "by 21 percent, from a Dice of 0.330 on the noisy scan to 0.260 after denoising. It misses 8 more tumours than the "
  "noisy scan itself. That is on 240 tumours the model never saw. <i>[Pause.]</i> So a prettier image is not a better "
  "diagnosis.", "Key discovery. Pause after the last sentence."),
 (11, "Dataset 1: Mayo 2016", "35 s",
  "Our first dataset is the AAPM Mayo Clinic Low-Dose CT Grand Challenge. It has 10 patients, each with a normal-dose "
  "and a quarter-dose version of the same scan. We train on 9 patients and keep patient L506 locked for testing, the "
  "same as the published papers. We convert Hounsfield units to the range 0 to 1 and train on 64 by 64 patches. This "
  "is real low-dose data, but it has no tumour labels, so we need a second dataset.", ""),
 (12, "Dataset 2: LiTS + simulation", "35 s",
  "The second dataset is LiTS. It has tumour outlines drawn by doctors, but only normal-dose scans. So we simulate the "
  "quarter-dose scan from the physics, following Yu and colleagues, 2012: we convert the image into X-ray measurements, "
  "add photon and electronic noise, and reconstruct it back.", ""),
 (13, "Noise calibration", "40 s",
  "One fixed X-ray dose gave noise anywhere from 32 to 686 HU between patients, because large patients get much more "
  "noise. Real scanners adjust the dose for each patient, so we did the same: each patient is calibrated to 48.2 HU, "
  "the median noise of the Mayo quarter-dose scans. Every patient ended up between 45.9 and 51.9 HU. While doing this "
  "we also found and fixed tumour masks in LiTS that were flipped left to right.", ""),
 (14, "Data splits and validation", "40 s",
  "This table shows all our data. We split by <b>patient</b>, never by slice, so no patient is in both training and "
  "test. Our main test set is the fresh set: 10 new patients and 240 tumours. We also have a locked 10-patient set and "
  "an extended 20-patient set. Instead of k-fold cross-validation we used three independent held-out test sets plus a "
  "10,000-sample bootstrap, because one training run takes 11 GPU-hours and we could run one GPU job at a time. And the "
  "checkpoint is chosen by training loss only, never by test data.",
  "If asked about cross-validation: use the 11 GPU-hours, one GPU job reason."),
], "Now Vaideesh will explain the architecture and our proposed method.")

P["Vaideesh"] = ("Part 3 · Architecture, proposed method and failed models", "about 6 min", [
 (15, "Part 3 divider", "5 s", "Thank you, Vallika. I'll explain how the base network works, what we changed, and what we tried that did not work.", ""),
 (16, "CT-Mamba architecture", "40 s",
  "CT-Mamba works in five steps. <i>[Left to right.]</i> It lifts the image to 32 channels; splits it with a wavelet "
  "into four frequency bands; cleans each band with its own Mamba branch; puts the bands back together with the inverse "
  "wavelet; and adds the input back, so the network learns a correction. In our final model this network is "
  "<b>unchanged</b>: 50.8 million parameters.", "Walk the diagram left to right."),
 (17, "Why a wavelet", "35 s",
  "This is our own slice from patient L506. The organs sit in the low-frequency band; the noise sits in the three "
  "detail bands. That is why CT-Mamba denoises so well. But the soft edge of a small tumour is also high-frequency, so "
  "to the network it looks like noise, and it gets removed.", "This explains slide 10: why the best denoiser loses tumours."),
 (18, "Proposed work", "30 s",
  "So our proposal: keep CT-Mamba's network exactly. Stage 1 is the original trained model. Stage 2 is ours: we "
  "continue training it with a tumour-aware recipe. At test time only the image goes in; no mask is ever needed.", ""),
 (19, "Tumour-weighted loss", "40 s",
  "The key change is the loss. In a normal loss, a small tumour is about 4 percent of a patch's error, so erasing it "
  "costs the network almost nothing. We add a second term: four times the error inside the tumour mask. So a tumour "
  "pixel counts five times, and the tumour's share of the error rises to about 17 percent. The mask is dilated by 3 "
  "pixels to include the edge, and it is used only in training.", "Formula: L = mean|e| + 4 · mean(mask · |e|)."),
 (20, "Training setup", "35 s",
  "We start from our reproduced CT-Mamba, epoch 237. Each batch is half Mayo patches, to keep image quality, and half "
  "LiTS patches with matched noise, 30 percent of them centred on a tumour. AdamW, learning rate 2e-4 down to 1e-6 on "
  "a cosine schedule, 30,000 iterations. It takes 11 hours on the university A100, and inference is about 3.5 seconds "
  "per slice.", ""),
 (21, "Everything we tried", "20 s",
  "We tried five designs. Some changed the network, some changed the training. So far, only the training change has "
  "worked.", ""),
 (22, "Failed design A: hybrid", "30 s",
  "Design A swapped Mamba blocks for CTformer attention, in three variants of 59 to 198 million parameters. We built "
  "and size-tested them, but did <b>not</b> fully train them: each would need training from scratch with one GPU, and "
  "they do not fix the real cause, which is the loss.", "Say 'built and size-tested, not fully trained'."),
 (23, "Failed designs C and D: refiners", "40 s",
  "Designs C and D froze CT-Mamba and added a small 2.1-million-parameter U-Net to correct its output. D also sees "
  "the neighbouring slices. They used the same data, loss and budget as ours. The 2D refiner got Dice 0.322 against our "
  "0.334, which is significantly worse. The 2.5D refiner had the best PSNR, 31.62 dB, but Dice 0.321 and 10 fewer "
  "tumours. The lesson: the frozen network still erases the tumour, and an add-on cannot bring it back. More smoothing "
  "gives better PSNR but worse small-tumour detection.", ""),
 (24, "All designs compared", "35 s",
  "Here is everything in one table, on the fresh test set of 240 tumours. B, our tumour-aware fine-tune, is the final "
  "model. The refiners C and D are worse. E, an edge loss, is the same as B, p equals 0.41. So the gain so far comes from "
  "<b>how</b> we train, at zero extra cost at test time. Row F is a new architecture we are testing right now.", ""),
 (25, "In progress: joint architecture F", "30 s",
  "<i>[Point at the green box.]</i> In C and D this part, CT-Mamba, was frozen. In F it is not: one tumour-weighted loss "
  "trains CT-Mamba and the 2.5D refiner together. That is 52.97 million parameters.", ""),
 (26, "How F is tested", "35 s",
  "C and D failed because CT-Mamba was frozen. F gives the architecture the same tumour-aware training. It has exactly "
  "the same budget as our final model: same data, same patches, 30,000 iterations, same loss. We wrote the pass "
  "criteria <b>before</b> training: F must beat our final model's tumour Dice significantly. We expect better image "
  "quality, and tumours at least equal. It is training on the DGX now; results come on 16 December.", ""),
 (27, "Design F: optimistic projection", "40 s",
  "These are our <b>optimistic projections</b> for F, <b>not results</b>. They are estimated from designs B and D: "
  "better image quality from the neighbouring slices, and tumour accuracy up to the normal-dose level, 0.349, if it "
  "goes well. F replaces B only if its measured Dice is significantly higher. The measured numbers come on 16 "
  "December.",
  "Never say F 'got' these numbers. If the measured result has arrived, it replaces this slide."),
], "Now Manasa will show the results we have measured.")

P["Manasa"] = ("Part 4 · Results", "about 4 min", [
 (28, "Part 4 divider", "5 s", "Thank you, Vaideesh. I'll present our measured results.", ""),
 (29, "Result 0: reproduction", "40 s",
  "First, we reproduced the base paper exactly. On Mayo patient L506 with the paper's protocol, the paper reports "
  "47.28 dB PSNR for CT-Mamba; our retrain gets 47.29, with SSIM and RMSE matching too. Our quarter-dose input matches "
  "the paper's as well. Our final model keeps that level: 47.29 dB. So our setup matches the paper, and every "
  "comparison after this is fair.", ""),
 (30, "Result 1: tumour accuracy", "40 s",
  "Our main result. Our model has the best tumour accuracy of all denoisers: 28 percent better than CT-Mamba, with p "
  "below 10 to the minus 17. It is also better than CoreDiff and CTformer. And it finds 132 of the 240 tumours, exactly "
  "as many as the full-dose scan. <i>[The orange bar is ours; the dashed line is the full-dose scan.]</i>", ""),
 (31, "Result 2: small tumours", "35 s",
  "Small tumours, under 10 millimetres, are the hardest and the most important. Our model finds 43 of 137. The full-dose "
  "scan finds 39, and CT-Mamba 36. So our low-dose pipeline found <b>more</b> small tumours than the normal-dose scan, "
  "at a quarter of the radiation.", "This is the headline. Pause on 43 vs 39."),
 (32, "Result 3: cleaner images", "30 s",
  "And the images are cleaner too. Ours has the best image quality on liver scans, 31.22 dB: 1.3 dB over CT-Mamba and "
  "7.2 dB over the raw low-dose scan. On Mayo, image quality stays at the state-of-the-art level. We win on both: the "
  "image and the tumours.", ""),
 (33, "Full comparison", "40 s",
  "Here is every number in one place, on the fresh test set. Normal dose gets Dice 0.349; quarter dose 0.330; "
  "CT-Mamba drops to 0.260; CTformer 0.323; CoreDiff 0.297; and ours 0.334, the best of all denoisers, with the highest "
  "liver PSNR and the most small tumours. The one cost is slightly more false positives: 1.1 per patient.",
  "Be ready to point at any number. Mention FP honestly."),
 (34, "Paired statistics", "40 s",
  "How sure are we? We compared every tumour in pairs. The rule, fixed in advance: Wilcoxon p below 0.05 <b>and</b> a "
  "10,000-sample bootstrap confidence interval that excludes zero. We are significantly better than CT-Mamba, "
  "CoreDiff and both refiners. Against CTformer the gain is borderline, p 0.042. And against the normal-dose scan the "
  "difference is not significant: statistically we are level with full dose.", ""),
 (35, "Image score is not tumour score", "30 s",
  "This plot sums it up. Right means a cleaner image; up means better tumour detection. The other denoisers trade one "
  "for the other. Only ours is high on both.", ""),
], "Now Shriyans will show what these numbers look like on actual images.")

P["Shriyans"] = ("Part 5 · Visual results (+ appendix)", "about 4 min", [
 (36, "Part 5 divider", "5 s", "Thank you, Manasa. I'll show what the models actually output.", ""),
 (37, "Mayo L506 (1/3)", "35 s",
  "This is Mayo test patient L506. The circle marks the region enlarged below. Look at the liver: CT-Mamba and the "
  "refiner look smooth and plastic, while ours keeps the liver texture.", "Point at the circle, then the zoom."),
 (38, "Mayo L506 (2/3)", "10 s", "The same comparison on a different slice: same pattern.", ""),
 (39, "Mayo L506 (3/3)", "10 s", "And a third slice. Again ours keeps the texture.", ""),
 (40, "Tumour outputs: 4 tumours", "40 s",
  "Now tumours. Yellow is the doctor's outline; cyan is what the frozen nnU-Net finds on each image. These 4 slices "
  "were chosen by a fixed rule, not hand-picked, and all 10 are in the appendix. Look at rows 1 and 2: CT-Mamba's "
  "outline shrinks, while ours matches the doctor's.", "Say 'chosen by a fixed rule'."),
 (41, "Patient lits_028", "20 s",
  "Patient lits_028: CT-Mamba drops to a Dice of 0.64. Ours gets 0.82, close to the full-dose 0.90.", ""),
 (42, "Patient lits_026", "15 s", "Patient lits_026: CT-Mamba 0.77, ours 0.92.", ""),
 (43, "A 9.4 mm tumour", "35 s",
  "Here is one small tumour, 9.4 millimetres, through every model. CT-Mamba and CoreDiff blur its edge. CTformer adds "
  "grid artefacts. Ours, labelled 'control', keeps the edge and texture.",
  "'control' is our final model's name in the experiment logs."),
 (44, "Second test set", "35 s",
  "And it holds on a second test set of 20 patients and 106 tumours. Our Dice is 0.417, the same as the normal-dose "
  "scan, and we find 71 tumours against 70 at normal dose. The results repeat on new patients, so this is not luck.", ""),
 ("51–58", "Appendix (backup only)", "–",
  "Do not present these. If someone asks for more examples, jump here: 'These are all ten test slices chosen by the "
  "same fixed rule.' Point at the cyan outline against the yellow one.", "They sit after the Thank-you slide."),
], "Finally, Nidhi will conclude and talk about future work.")

P["Nidhi"] = ("Part 6 · Conclusion and future work", "about 3 min", [
 (45, "Part 6 divider", "5 s", "Thank you, Shriyans. To conclude.", ""),
 (46, "Conclusion", "40 s",
  "Our message: <b>clean images, no lost tumours.</b> AI denoisers must be judged on the diagnosis, not just on image "
  "scores; the best-looking model was the worst for tumours. Our tumour-aware fine-tune gives the best tumour accuracy, "
  "finds more small tumours than full dose, and gives cleaner images. And it uses the same network, at no extra cost, "
  "on an exact reproduction of the state of the art.", ""),
 (47, "Future scope", "40 s",
  "Next steps. Test on real low-dose scans from a hospital, and run a reader study with radiologists. Finish the joint "
  "CT-Mamba plus 2.5D refiner experiment, which is running now. Extend to other organs such as lung and kidney. Apply "
  "the same training idea to other denoisers, since the method is general. And reduce false alarms further.", ""),
 (48, "Limitations and challenges", "50 s",
  "Our limitations: the LiTS low-dose scans are simulated, not real hospital scans; we used one AI reader, nnU-Net, "
  "and one training run per model; and we have slightly more false alarms, 1.1 per patient. The challenges we solved: "
  "no low-dose tumour dataset existed, so we built a calibrated simulator; noise varied from 32 to 686 HU between "
  "patients, so we calibrated each patient to 46 to 52 HU; we had one GPU job and a 50 GB quota, so we used gradient "
  "accumulation and node scratch storage; and we found and fixed flipped masks in LiTS.",
  "Keep limitations short; frame challenges as problems we solved."),
 (49, "References", "10 s", "These are the papers and datasets we used; our base paper is CT-Mamba, reference 1.", ""),
 (50, "Thank you", "5 s", "Thank you. We are happy to take questions.", ""),
], "")

ORDER = ["Pradyumna", "Vallika", "Vaideesh", "Manasa", "Shriyans", "Nidhi"]


def person_story(name, first=True):
    part, total, rows, handover = P[name]
    s = [Paragraph(f"{name}: {part}", H1),
         Paragraph(f"Slides {rows[0][0]}–{rows[-1][0] if isinstance(rows[-1][0], int) else rows[-2][0]} · speaking time {total}. "
                   "Read it aloud twice; then speak from the slide, not the page.", SUB)]
    data = [[Paragraph("<b>Slide</b>", B), Paragraph("<b>What to say</b>", B)]]
    for no, title, t, say, tip in rows:
        cell = [Paragraph(say, B)]
        if tip:
            cell.append(Spacer(1, 3)); cell.append(Paragraph("Tip: " + tip, TIP))
        data.append([Paragraph(f"{no}<br/><font size=8.5>{title}<br/>{t}</font>", SL), cell])
    if handover:
        data.append([Paragraph("Hand over", SL), Paragraph(f"<i>\"{handover}\"</i>", B)])
    tb = Table(data, colWidths=[3.2 * cm, W - 3.2 * cm], repeatRows=1)
    tb.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"),
                            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DCE6F2")),
                            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F6F8FB")]),
                            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#B8C4D4")),
                            ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    s.append(tb)
    return s


def build(path, names, cover=False):
    doc = SimpleDocTemplate(path, pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.6 * cm, bottomMargin=1.6 * cm,
                            title="LDCT presentation: speaker scripts")
    story = []
    if cover:
        story += [Paragraph("Speaker scripts: Seeing Small Liver Tumours at a Quarter of the Radiation", H1),
                  Paragraph("One script per presenter, slide by slide, matched to LDCT_Slides.pptx (58 slides). "
                            "Total speaking time about 24 minutes. Each part ends with a hand-over line to the next speaker.", SUB)]
        ov = [["Part", "Presenter", "Slides", "Time"]] + [[P[n][0].split(" · ")[0], n,
              f"{P[n][2][0][0]}–{[r[0] for r in P[n][2] if isinstance(r[0], int)][-1]}", P[n][1]] for n in ORDER]
        t = Table(ov, colWidths=[3 * cm, 4 * cm, 3 * cm, 4 * cm])
        t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.grey), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DCE6F2"))]))
        story += [t, Spacer(1, 10),
                  Paragraph("<b>Numbers everyone should know:</b> fresh test set 10 patients, 240 tumours (137 under 10 mm). "
                            "Ours: Dice 0.334, 132 found, 43 small, liver PSNR 31.22 dB. Normal dose: 0.349, 132, 39. "
                            "CT-Mamba: 0.260, 116, 36. Design F (joint model) is still being measured; its numbers on slide 27 "
                            "are projections, not results.", B),
                  PageBreak()]
    for i, n in enumerate(names):
        if i: story.append(PageBreak())
        story += person_story(n)
    doc.build(story)


import os
build(os.path.join(OUT, "LDCT_Speaker_Scripts.pdf"), ORDER, cover=True)
for i, n in enumerate(ORDER, 1):
    build(os.path.join(OUT, f"Script_Part{i}_{n}.pdf"), [n])
print("ok")
