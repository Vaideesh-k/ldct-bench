"""3-hour study guide for Part 3 of the LDCT talk (Vaideesh): architecture, proposed method, failed models, ongoing F."""
exec(open("/private/tmp/claude-501/s/171676297761/scratchpad/study/guide.py").read().split("# ---------------- COVER")[0])
from reportlab.platypus import KeepTogether  # noqa: E402,F811

OUT = "/Users/vaideeshk/sem7/LDCT_for_team/Part3_Vaideesh_Study_Guide.pdf"


def qa(q, a):
    story.append(KeepTogether([Paragraph("<b>Q: " + q + "</b>", st["b"]), Paragraph("A: " + a, st["bl"])]))


def selftest(*qs):
    callout("<b>Self-test (say the answers out loud, no peeking):</b><br/>" +
            "<br/>".join(f"{i + 1}. {q}" for i, q in enumerate(qs)), BLUE, "#eaf2fc")


# ======================================================== COVER
h0("Part 3: Architecture, Proposed Method<br/>and Failed Models")
p("<b>Presenter: Vaideesh.</b> This is the hardest part of the talk: you explain <i>how the base network works</i>, "
  "<i>what we changed and why</i>, and <i>what we tried that did not work</i>. This guide takes 3 hours. "
  "Read it in order; each hour ends with a self-test.")
callout("<b>Your part in one sentence.</b> CT-Mamba removes noise by cleaning the wavelet detail bands, and a small "
        "tumour's edge lives in exactly those bands, so it gets erased. We fixed that by changing <b>how CT-Mamba is "
        "trained</b> (tumour-rich data and a loss that counts tumour pixels 5×), not the network. Bigger or extra "
        "networks did not beat it, and a new joint architecture (F) is being tested right now.")
h1("The 3-hour plan")
table([["When", "What", "Pages"],
       ["Hour 1 (0:00–1:00)", "The base network: CT-Mamba, the wavelet, Mamba and the Z-scan. Why it erases small tumours.", "Hour 1"],
       ["Hour 2 (1:00–2:00)", "Our method: the loss (with the 4 % → 17 % maths), the data mix, the training setup, and how each choice shows up in the results.", "Hour 2"],
       ["Hour 3 (2:00–3:00)", "Failed designs A, C, D, E; the comparison table; design F. Then the slide-by-slide script, likely questions, and a rehearsal.", "Hour 3"]],
      [3.4 * cm, W - 5.4 * cm, 2.0 * cm])
h1("Your 13 slides")
table([["#", "Slide", "Time", "Main point"],
       ["0", "Divider: Part 3", "10 s", "Introduce yourself and the part"],
       ["1", "CT-Mamba architecture", "1.5 min", "5 steps: features → wavelet → 4 Mamba branches → inverse wavelet → + input"],
       ["2", "Why a wavelet", "1 min", "Noise and a small tumour's edge share the detail bands"],
       ["3", "Proposed work: pipeline", "1 min", "Stage 1 = original CT-Mamba; Stage 2 = our fine-tune; test uses image only"],
       ["4", "The key change: tumour-weighted loss", "1.5 min", "4 % of the loss → 17 %"],
       ["5", "Training setup", "1 min", "Numbers: 50/50 data, 30 % centred, 30k iterations, 11 h"],
       ["6", "Everything we tried", "45 s", "5 designs, 1 winner"],
       ["7", "Failed design A: hybrid", "45 s", "Built + size-tested, not fully trained (say it that way)"],
       ["8", "Failed C and D: refiners", "1 min", "Frozen CT-Mamba still erases the tumour"],
       ["9", "All designs compared", "1 min", "Table; F is running"],
       ["10", "In progress: joint architecture F", "45 s", "CT-Mamba now trained too"],
       ["11", "F: how it is tested", "45 s", "Same budget, criteria fixed before training, results 16 Dec"],
       ["12", "F: optimistic PROJECTION", "45 s", "Projected ranges, clearly NOT measured; real numbers 16 Dec"]],
      [1.0 * cm, 5.0 * cm, 1.7 * cm, W - 7.7 * cm])
p("Total: about 12–13 minutes. If you are given less time, shorten slides 6, 7, 11 and 12 first.")
story.append(Spacer(1, 10))

# ======================================================== HOUR 1
h1("Hour 1 · The base network: CT-Mamba (0:00–1:00)")
h2("0:00–0:10 · Where your part sits in the story")
bl("Parts 1–2 (Pradyumna, Vallika) say: low-dose CT is noisy; denoisers are judged by PSNR; we found the best one "
   "(CT-Mamba) makes tumours <b>harder</b> to find than the noisy scan itself (Dice 0.260 vs 0.330 on 240 tumours).",
   "<b>You</b> explain <b>why</b> that happens (the architecture) and <b>how we fixed it</b> (the training), and what else we tried.",
   "Part 4 (Manasa) then shows the numbers of the fixed model.")
p("So your first job is to make the audience understand the network well enough that the fix feels obvious.")

h2("0:10–0:35 · Slide 1: the CT-Mamba architecture")
img(R + "ctmamba_internals.png", W, "The slide's figure: top = the whole network; bottom = one MSC-Mamba block.")
p("CT-Mamba (Li et al., <i>Computerized Medical Imaging and Graphics</i>, 2025) is our base paper. It has 50.8 M "
  "parameters and works on 64 × 64 patches. Learn it as <b>five steps</b>:")
table([["Step", "Name", "What it does (say it like this)"],
       ["1", "PFEN (feature extraction)", "A few 3×3 convolutions turn the 1-channel image into 32 feature channels."],
       ["2", "Haar wavelet split (DWT)", "Splits the features into 4 half-size bands: cA = organ shapes (low frequency); cH, cV, cD = horizontal, vertical, diagonal edges <b>and most of the noise</b>."],
       ["3", "Four MSC-Mamba branches", "Each band is cleaned by its own multi-scale Mamba network (3 scales). The low-frequency branch also has an FFT branch and a ResNet-10 branch; the detail branches share information through small U-Nets."],
       ["4", "Inverse wavelet (IDWT)", "Puts the 4 cleaned bands back into one full-size feature map."],
       ["5", "PFFN + residual", "Back to 1 channel, then <b>add the input image</b>. So the network learns a <i>correction</i> (mostly: minus the noise), not the whole image."]],
      [1.4 * cm, 4.0 * cm, W - 5.4 * cm])
h2("What is Mamba, in plain words?")
p("Mamba (Gu and Dao) is a <b>state-space model</b>. It reads a sequence one token at a time and carries a small "
  "memory (16 numbers per channel in CT-Mamba). Gates that depend on the input decide what to remember and what to "
  "forget. Result: every pixel gets information from all earlier pixels, like a transformer, but the cost grows "
  "<b>linearly</b> with the number of pixels instead of quadratically. That is why it can look at a whole patch cheaply.")
p("An image is 2D but Mamba reads 1D, so the pixels must be put in an order. CT-Mamba uses a <b>Z-order (Morton) "
  "curve</b>, which keeps nearby pixels close in the sequence, and runs four scans (Z-order, transposed Z-order and both "
  "reversed) and adds them. The scan tables are fixed to 64 × 64 patches, so whole 512 × 512 slices are denoised in "
  "overlapping 64 × 64 tiles (stride 32, overlaps averaged).")
img(S + "f_scan.png", W * 0.8, "Row-by-row scanning separates vertical neighbours; the Z-order scan keeps them close.")
p("<b>How it was trained originally:</b> 'Deep NPS' loss = 100 × L1 + a noise-power-spectrum term (so leftover noise "
  "has natural texture) + a perceptual term from a frozen ResNet-50. 250 epochs. <b>Not one term mentions tumours.</b> "
  "We reproduced it exactly: 47.29 dB on the paper's own protocol vs 47.28 dB in the paper (best checkpoint epoch 237).")

h2("0:35–0:50 · Slide 2: why a wavelet, and why it hurts small tumours")
img(S + "f_wavelet.png", W, "Our own L506 slice split into the four bands.")
p("Look at the figure: the organs are in cA; the grain is in cH, cV and cD. That is why CT-Mamba denoises so well: it "
  "can clean the detail bands hard while leaving the organ shapes alone.")
callout("<b>The key insight of your whole part.</b> A small, faint tumour has a soft edge. A soft edge is "
        "<b>high-frequency</b> information, so it lives in the <b>same detail bands as the noise</b>. A network trained "
        "only to make the image match pixel by pixel (where a tiny tumour is ~4 % of a patch) learns that wiping the "
        "detail bands is almost free, and the small tumour goes with the noise. That is the mechanism behind "
        "CT-Mamba's low tumour Dice (0.260 vs 0.330 for the noisy input).")
p("Say it simply: <i>'The wavelet is why CT-Mamba is so good at removing noise, and also why it removes small tumours: "
  "to the network, a faint tumour edge looks like noise.'</i>")

h2("0:50–1:00 · Self-test")
selftest("Name the five steps of CT-Mamba in order.",
         "Which wavelet bands carry the noise? Which carry the organ shape?",
         "Why does Mamba need a scan order, and why Z-order?",
         "Why can CT-Mamba only take 64 × 64 inputs, and how is a full slice denoised?",
         "Explain in two sentences why CT-Mamba erases small tumours.",
         "What was CT-Mamba's original loss, and what is missing from it?")
story.append(PageBreak())

# ======================================================== HOUR 2
h1("Hour 2 · Our method and why each choice (1:00–2:00)")
h2("1:00–1:10 · Slide 3: the pipeline")
img(R + "final_pipeline.png", W, "Stage 1 = the original CT-Mamba training (reproduced). Stage 2 = our tumour-aware fine-tune.")
bl("<b>Stage 1</b>: CT-Mamba trained exactly as in the paper on Mayo (9 patients; L506 locked for testing).",
   "<b>Stage 2 (ours)</b>: start from that checkpoint and keep training with a new recipe. The <b>network is unchanged</b>: "
   "same 50.8 M parameters, same layers, same speed at test time (~3.5 s per slice).",
   "<b>At test time only the image goes in.</b> The tumour mask is never an input; it is only used inside the training loss.")
callout("If anyone asks 'so what did you change?': <b>what the network sees</b> (tumour-rich data) and <b>what it is "
        "punished for</b> (losing tumour pixels). Not its layers.")

h2("1:10–1:35 · Slide 4: the tumour-weighted loss (learn the maths)")
img(S + "f_loss.png", W, "A patch with a 7 mm tumour, its mask dilated by 3 px, and the per-pixel weight (1 outside, 5 inside).")
p("The loss, with e = prediction − normal-dose target, and m = tumour mask (1 on tumour + 3-pixel border, 0 elsewhere):")
callout("<b>L = mean|e| + 4 · mean(m · |e|)</b><br/>So a pixel outside the tumour counts 1×, and a pixel on the tumour "
        "or its edge counts 1 + 4 = <b>5×</b>.", BLUE, "#eaf2fc")
h2("Where do '4 %' and '17 %' come from? (be able to do this on the board)")
p("Suppose the tumour plus its border is a fraction f = 0.04 (4 %) of the patch, and the error is the same size e "
  "everywhere.")
bl("Plain L1: the tumour's share of the loss = f = <b>4 %</b>. Erasing it is almost free.",
   "Weighted: total = e·(1 + 4f); the tumour part = e·f + 4·e·f = 5·e·f. Share = 5f / (1 + 4f) = 0.20 / 1.16 = <b>17 %</b>.",
   "So the network can no longer 'buy' a smoother image by sacrificing the tumour.")
h2("Why each detail")
table([["Choice", "Why"],
       ["Weight 5 (not 2, not 50)", "Big enough that a small tumour matters (4 % → 17 %), small enough that the rest of the image still dominates, so image quality is kept. Fixed in advance, not tuned on test data."],
       ["Mask dilated by 3 px", "Blurring destroys the <b>edge</b> first; the dilation puts the edge inside the weighted region."],
       ["L1 (absolute error), not L2", "L1 is the main term of CT-Mamba's own loss and is less dominated by a few large errors."],
       ["Mayo patches get plain L1", "Mayo has no tumour labels; m = 0 there, so the loss is the ordinary L1."],
       ["Mask only in the loss", "So the model works on any scan at test time without needing to know where tumours are. (Otherwise it would be cheating.)"],
       ["Dropped the NPS / ResNet-50 terms", "The fine-tune uses only this loss; those loss-side networks are not trained (they are not part of the denoiser)."]],
      [4.2 * cm, W - 4.2 * cm])

h2("1:35–1:50 · Slide 5: training setup")
img(R + "training_curves.png", W * 0.85, "Training curves of the fine-tune.")
table([["Setting", "Value", "Why"],
       ["Start from", "Reproduced CT-Mamba (epoch 237)", "Keep everything it already knows; only teach it tumours"],
       ["Data mix", "50 % Mayo + 50 % LiTS per batch", "LiTS teaches tumours; Mayo keeps the original image quality (no forgetting)"],
       ["Tumour-centred", "30 % of LiTS patches centred on a tumour", "A random 64×64 patch rarely contains a tumour"],
       ["LiTS low dose", "Our simulation, calibrated per patient to 48.2 HU", "Same noise level as Mayo quarter dose (fixed exposure gave 32–686 HU)"],
       ["Optimiser", "AdamW, lr 2e-4 → 1e-6 cosine, 30,000 iterations", "Gentle fine-tune, not training from scratch"],
       ["Batch", "64 patches of 64×64 (2 × 32, gradient accumulation)", "64 did not fit in 20 GB; accumulation gives the same step"],
       ["Checkpoint", "Lowest training-loss window: iteration 28,000", "Fixed rule; test data never chooses it"],
       ["Hardware / time", "DGX A100 slice, ~11 h", "Only 1 GPU job allowed at a time"]],
      [2.8 * cm, 6.2 * cm, W - 9.0 * cm])

h2("1:50–1:55 · How each choice shows up in the results (correlation)")
table([["Choice", "Effect in the results (fresh set, 240 tumours)"],
       ["Tumour-weighted loss + tumour patches", "Dice 0.260 (CT-Mamba) → <b>0.334</b> (+28 %, p 3.6e-18); tumours found 116 → <b>132</b> (= normal dose)"],
       ["Dilated mask (edges)", "Small tumours (< 10 mm) found: 36 → <b>43</b>, more than normal dose (39)"],
       ["LiTS data with matched noise", "Liver PSNR 29.96 → <b>31.22 dB</b> (best of all denoisers)"],
       ["Keeping 50 % Mayo", "Mayo L506 unchanged: <b>29.41</b> vs 29.42 dB (SSIM 0.8775 vs 0.8776)"],
       ["The cost", "Slightly more false alarms: 1.1 per patient vs 0.8"]],
      [5.0 * cm, W - 5.0 * cm])

h2("1:55–2:00 · Self-test")
selftest("Write the loss from memory. Why is a tumour pixel worth 5×?",
         "Derive 4 % → 17 % on paper.",
         "Why is the mask dilated? Why is it never an input?",
         "Why keep half the batch from Mayo? What would happen without it?",
         "Why fine-tune from epoch 237 instead of training from scratch?",
         "Which result does each of the three changes explain?")
story.append(PageBreak())

# ======================================================== HOUR 3
h1("Hour 3 · Failed designs, design F, and delivery (2:00–3:00)")
h2("2:00–2:05 · Slide 6: everything we tried")
img(S + "f_timeline.png", W, "Five designs after the main finding; B became the final model.")
p("The message: we tried <b>changing the network</b> (A, C, D) and <b>changing the training</b> (B, E). "
  "The training change B is what worked.")

h2("2:05–2:15 · Slide 7: design A, hybrid Mamba + attention")
img(S + "f_hybrid.png", W, "Three ways to put CTformer's attention into CT-Mamba.")
bl("<b>Idea:</b> attention lets every pixel see every other pixel exactly, which might model tumour shape better than "
   "directional Mamba scans. (It was designed before the tumour results came in.)",
   "<b>Three variants:</b> attention in the low-frequency branch; at the coarsest scale; in parallel with every Mamba "
   "block. Sizes: 59.4 M, 197.9 M and 61.7 M parameters (CT-Mamba 50.8 M).",
   "<b>Status (say it exactly like this):</b> 'built and size-tested, <b>not fully trained</b>'. Each needs training from "
   "scratch (CT-Mamba itself took 250 epochs), the cluster allowed one GPU job at a time, and it does not attack the "
   "real cause (the loss and data).")

h2("2:15–2:30 · Slide 8: designs C and D, add-on refiners")
img(S + "f_refiner.png", W, "Frozen CT-Mamba + a 2.1 M-parameter U-Net that adds a correction.")
bl("<b>Idea:</b> keep CT-Mamba <b>frozen</b> (so image quality cannot drop) and add a small U-Net that sees the noisy "
   "slice plus CT-Mamba's output and adds back what was lost. Its last layer starts at zero, so untrained it equals CT-Mamba.",
   "<b>D (2.5D)</b> also sees the slices above and below (z−1, z, z+1): a tumour continues across slices, noise does not.",
   "<b>Same recipe as B</b>: same data, same tumour-centred patches, same loss, 30,000 iterations, same pixels per step "
   "(16 × 128² = 64 × 64²). So they were <b>not</b> trained less.")
table([["Fresh set", "Mayo PSNR", "LiTS PSNR", "Found /240", "Small /137", "Dice"],
       ["B. final model", "29.41", "31.22", "132", "43", "0.334"],
       ["C. 2D refiner", "29.42", "31.00", "124", "36", "0.322"],
       ["D. 2.5D refiner", "<b>29.64</b>", "<b>31.62</b>", "122", "36", "0.321"]],
      [3.6 * cm] + [(W - 3.6 * cm) / 5] * 5, hl=[1])
callout("<b>Why they lost:</b> CT-Mamba is frozen, so its 50.8 M parameters still treat a faint tumour as noise and "
        "smooth it away. A 2.1 M add-on can only patch the output afterwards. B changes the big network itself, so it "
        "stops erasing the tumour in the first place.<br/><b>Why D has the best PSNR but worse Dice:</b> averaging "
        "three slices removes more noise but also averages away a small tumour that is in only one or two slices. More "
        "smoothing = higher PSNR = worse small-tumour detection. On the 20-patient set D is significantly below B "
        "(Dice −0.046, p &lt; 1e-4).")
img(S + "f_psnr_dice.png", W * 0.75, "PSNR vs tumour Dice: the smoothest models score high PSNR but lose tumours.")

h2("2:30–2:35 · Design E (edge loss) and Slide 9: the comparison table")
p("<b>E</b> = B's exact setup + a tumour-weighted L1 on image gradients (to punish blurred edges directly). Result: "
  "identical to B (Dice 0.333 vs 0.334, difference −0.0002, p 0.41). The dilated mask of B already covers the edge.")
table([["Design", "Change", "LiTS PSNR", "Found", "Small", "Dice", "Outcome"],
       ["A. Hybrid attention", "network", "–", "–", "–", "–", "dropped (size, cost)"],
       ["B. Tumour-aware fine-tune", "training", "31.22", "132", "43", "0.334", "FINAL MODEL"],
       ["C. 2D refiner", "add-on", "31.00", "124", "36", "0.322", "worse than B"],
       ["D. 2.5D refiner", "add-on", "31.62", "122", "36", "0.321", "worse than B"],
       ["E. Edge loss", "training", "31.23", "132", "43", "0.333", "same as B"],
       ["F. Joint CT-Mamba + 2.5D", "both", "running", "–", "–", "–", "results 16 Dec"]],
      [3.6 * cm, 1.9 * cm, 2.0 * cm, 1.6 * cm, 1.6 * cm, 1.6 * cm, W - 12.3 * cm], hl=[2])

h2("2:35–2:40 · Slides 10–12: design F (in progress) and its projection")
img(S + "f_joint.png", W, "Design F: CT-Mamba is no longer frozen; both parts are trained together.")
bl("<b>Idea:</b> C and D failed because CT-Mamba was frozen. F joins CT-Mamba and the 2.5D refiner into one network and "
   "trains <b>both</b> with our recipe: CT-Mamba can learn to keep tumours (like B) and the refiner can add the "
   "neighbour-slice detail (which gave D the best PSNR). 52.97 M trainable parameters.",
   "<b>Fair test:</b> exactly B's budget: same starting weights, same data and the exact same patches, 30,000 "
   "iterations, same loss, same checkpoint rule.",
   "<b>Criteria fixed before training</b> (written in the repo before it started): F replaces B only if its tumour Dice "
   "is <b>significantly</b> higher than B's (Wilcoxon p &lt; 0.05 and bootstrap CI excluding 0), it beats every "
   "baseline, and it keeps Mayo quality.",
   "<b>Status:</b> training on the DGX; results due 16 Dec.")
h2("Slide 12: the optimistic projection (how to present it)")
table([["Fresh set (240 tumours)", "B (measured)", "F (projection)", "Where the projection comes from"],
       ["Mayo L506 PSNR", "29.41 dB", "~29.6 dB", "2.5D refiner D measured 29.64"],
       ["Liver PSNR", "31.22 dB", "~31.6–31.8 dB", "D measured 31.62 even with CT-Mamba frozen"],
       ["Tumours found", "132 / 240", "~133–136", "B's training plus neighbour slices"],
       ["Small (< 10 mm) found", "43 / 137", "~43–46", "same"],
       ["Tumour Dice", "0.334", "~0.345–0.350", "upper end = normal dose (0.349)"]],
      [4.0 * cm, 2.6 * cm, 3.0 * cm, W - 9.6 * cm])
callout("<b>Say it like this:</b> 'These are our <b>optimistic projections</b>, not results. They are estimated from "
        "two designs we did measure: B for tumours and D for image quality. The real numbers come on 16 December, and "
        "we fixed the pass criteria before training, so we'll report whatever comes out.'<br/>"
        "<b>Never</b> call them results or say F 'got' these numbers. <b>The honest most-likely outcome</b> (if asked): "
        "better image quality than B, tumour Dice about equal to B. A tie is still useful: it shows the architecture "
        "improves the image without losing tumours.")

h2("2:40–2:50 · Slide-by-slide script (what to say)")
script = [
    ("Divider", "I'm Vaideesh. I'll explain how the base network works, what we changed, and what we tried that didn't work."),
    ("1 Architecture", "CT-Mamba works in five steps: lift the image to 32 channels, split it with a wavelet into four bands, clean each band with its own Mamba network, put the bands back together, and add the input back, so it learns a correction."),
    ("2 Wavelet", "The organs sit in the low-frequency band; the noise sits in the three detail bands. That's why it denoises so well. But a small tumour's soft edge is also high-frequency, so to the network it looks like noise, and it gets removed."),
    ("3 Pipeline", "We keep CT-Mamba's network exactly. We start from the trained model and continue training with a new recipe. At test time, only the image goes in."),
    ("4 Loss", "In a normal loss a small tumour is about 4 % of a patch, so erasing it is cheap. We make tumour pixels and their edge count 5 times, which raises the tumour's share to about 17 %. The mask is only used in training."),
    ("5 Setup", "Half of each batch is Mayo, to keep image quality; half is liver-tumour scans with matched noise, 30 % centred on a tumour. 30,000 iterations, about 11 hours on the university A100."),
    ("6 Tried", "We tried changing the network and changing the training. Only the training change worked."),
    ("7 Hybrid", "We built three attention hybrids, 59 to 198 million parameters. We size-tested them but didn't fully train them: they need training from scratch and don't fix the real cause, the loss."),
    ("8 Refiners", "We froze CT-Mamba and added a small network to put the tumour back. Same data, loss and budget as ours. It lost: the frozen network still erases the tumour, and an add-on can't fully bring it back. The 2.5D one had the best PSNR but found 10 fewer tumours."),
    ("9 Table", "So far the gain comes from how we train, at zero extra cost. Row F is a new architecture we're testing now."),
    ("10 F", "F unfreezes CT-Mamba and trains it together with the 2.5D refiner, so the architecture gets the same tumour-aware training."),
    ("11 F test", "Same budget as our final model, and we wrote the pass criteria before training. Results come on 16 December."),
    ("12 Projection", "These are our optimistic projections for F, not results: better image quality from the neighbour slices, and tumour accuracy up to normal-dose level if it goes well. The measured numbers come on 16 December. Now Manasa will show the results we have measured.")]
table([["Slide", "Say"]] + [[a, b] for a, b in script], [2.4 * cm, W - 2.4 * cm])

h2("2:50–2:55 · Questions you are likely to get")
qa("Isn't this just more training? Of course training more helps.",
   "No. The refiners got exactly the same data, loss, patches and number of pixels, and still lost. The original "
   "CT-Mamba was already fully trained (250 epochs); what changed is <i>what</i> it learns from and what the loss "
   "punishes, not how long.")
qa("Where is the novelty if the network is the same?",
   "Three things: (1) we showed the best published denoiser hurts tumour detection, which nobody had measured; (2) a "
   "calibrated simulator plus a tumour-based evaluation to measure it; (3) a training fix at zero extra test cost. "
   "Changing the loss is a recognised kind of contribution: CT-Mamba's own NPS loss is one. And F tests an architecture.")
qa("Why didn't you fully train the hybrid?",
   "Each variant needs training from scratch (CT-Mamba took 250 epochs on a full A100), the cluster allowed one GPU job "
   "at a time, and the refiner results already showed that adding network capacity doesn't fix a loss that ignores tumours.")
qa("Doesn't the model need the tumour mask at test time?",
   "No. The mask is used only inside the training loss. At test time only the noisy image goes in.")
qa("Why does the 2.5D refiner have the best PSNR but worse tumours?",
   "Averaging neighbouring slices removes more noise but also smooths away a small tumour that exists in only one or "
   "two slices. PSNR rewards smoothness; tumour detection punishes it.")
qa("Why 5× and 3 pixels? Did you tune them on the test set?",
   "No: they were fixed before training. 5× makes a small tumour ~17 % of the loss without letting it dominate; 3 px "
   "covers the edge that blurring destroys. The checkpoint is chosen by training loss only.")
qa("Why 64 × 64 patches?",
   "CT-Mamba's scan tables are fixed to 64 × 64. Full slices are done in overlapping tiles, stride 32, averaged.")
qa("What are F's results?",
   "It's still training; results are due 16 December. Slide 12 shows our optimistic projection, not a result. We "
   "fixed the success criteria before it started, so whatever comes out, we'll report it honestly.")
qa("Where do the projected numbers come from?",
   "From designs we measured: D (2.5D refiner) gave 29.64 dB on Mayo and 31.62 dB on the liver with CT-Mamba frozen, "
   "so unfreezing it should do at least as well on image quality; B gave 132 tumours and Dice 0.334, and adding the "
   "neighbour slices could push towards the normal-dose Dice of 0.349. The most likely real outcome is a Dice about "
   "equal to B.")
qa("How do you know it's not luck?",
   "The improvement over CT-Mamba is p = 3.6 × 10⁻¹⁸ on 240 tumours with a 10,000-sample bootstrap, and it repeats on "
   "a second independent set of 20 patients. (Statistics details are in Manasa's part.)")

h2("2:55–3:00 · Rehearsal")
callout("Close this PDF. Open your 13 slides and present them out loud with a timer, aiming for 12–13 minutes. Then "
        "answer three of the questions above without looking. If you stumble on the loss maths or the refiner "
        "argument, re-read those two sections: they are the ones the professor is most likely to push on.")
h2("Numbers to memorise (only these)")
table([["What", "Number"],
       ["CT-Mamba parameters", "50.8 M (unchanged in ours)"],
       ["Loss", "mean|e| + 4·mean(m·|e|) → tumour 5×; share 4 % → 17 %"],
       ["Data", "50 % Mayo / 50 % LiTS, 30 % tumour-centred"],
       ["Training", "30,000 iterations, lr 2e-4 → 1e-6, ~11 h, best at 28,000"],
       ["Dice", "CT-Mamba 0.260 → ours 0.334 (+28 %); normal dose 0.349"],
       ["Found", "ours 132/240 = normal dose; small 43 vs 39 (normal dose)"],
       ["PSNR", "LiTS 31.22 dB (best denoiser); Mayo 29.41 vs 29.42"],
       ["Refiners", "2.1 M params; C Dice 0.322; D Dice 0.321, PSNR 31.62"],
       ["Hybrid", "59.4 / 197.9 / 61.7 M, not fully trained"],
       ["F", "52.97 M, running, results 16 Dec. Projection only: ~29.6 / ~31.6–31.8 dB, ~133–136 found, ~43–46 small, Dice ~0.345–0.350"]],
      [4.5 * cm, W - 4.5 * cm])


def footer(c, d):
    c.setFont("DV", 8); c.setFillColor(colors.HexColor("#888"))
    c.drawRightString(A4[0] - 1.8 * cm, 1.0 * cm, f"Part 3 study guide (Vaideesh)  |  page {d.page}")


SimpleDocTemplate(OUT, pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.6 * cm,
                  bottomMargin=1.6 * cm, title="Part 3 study guide").build(story, onFirstPage=footer, onLaterPages=footer)
print("done", OUT)
