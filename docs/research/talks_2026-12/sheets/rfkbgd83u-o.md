# Sheet: rfkbgd83u-o

STATE: complete. Transcript read whole (1,728 lines). Paper fetched as PDF, converted with pdftotext -layout, read END TO END (2,109 lines, pages 1-30). Identity verified on the arXiv abstract page.

## 1. The talk
1. Id: rfkbgd83u-o. Title: 'S36 | Representation-Space MMD for Diffusion Language Models'. Channel: 'Discrete Diffusion Reading Group'.
2. Speaker as heard: "Dmitri", research scientist at Yandex Research (0:17-0:24); he says he is not first author (0:21-0:25); a second voice asks questions (host, unnamed).
3. Length: last caption timestamp 1:08:33 (transcript line 1728). Upload date: not stated in transcript, not found.

## 2. The paper
1. Title: 'Representation-Space MMD for Diffusion Language Models'.
2. Authors: Ilya Drobyshevskiy*, Ilia Sudakov*, Maksim Semenov, Denis Kuznedelev, Maksim Ignatov, Pavel Temirchev, Nikita Balagansky, Viacheslav Meshchaninov, Nikita Gushchin, Dmitry Baranchuk (*equal contribution) (paper.txt lines 9-13).
3. Affiliations: Yandex Research, HSE University, Applied AI Institute, AXXX, T-Tech, Constructor University (paper.txt line 13).
4. arXiv:2610.06648 [cs.CL], v1, 5 Oct 2026. Preprint / tech report. Abstract page https://arxiv.org/abs/2610.06648 (title and author list verified there). PDF: https://arxiv.org/pdf/2610.06648. Code: github.com/yandex-research/dlm-mmd.
5. How read: `curl -L -o` the PDF into papers/2610.06648.pdf, `pdftotext -layout` to papers/2610.06648.txt, then read_file in pages to the last line (2,109). Full text read; nothing skipped.

## 3. The idea in plain words
1. Post-train a pretrained diffusion LM by distribution matching, not cross-entropy.
2. The loss is squared MMD between generated and reference sequences.
3. It is computed on intermediate hidden states of the frozen pretrained DLM itself, on clean inputs.
4. Per-token contextual features give many observations per sequence from one forward pass; an RBF kernel between token features, averaged over positions, is a valid kernel on sequences.
5. Discrete models need REINFORCE (sampling is not differentiable); continuous models backprop straight through the latents.

## 4. TRAINING
1. Setup: always post-training from a pretrained DLM (paper.txt lines 186-189). Objective: Eq. 3, conditional MMD with one reference and B generated samples (lines 267-279).
2. Discrete: one denoiser forward pass predicts masked positions; B sequences are drawn independently from those token probabilities; no extra forward passes (lines 304-307).
3. Gradient: REINFORCE with grouped leave-one-out baseline; reward = negative MMD of a batch of B samples; G groups per reference and corrupted state (Eq. 8-9, lines 308-324).
4. Two discrete instantiations: MDLM-MMD (masked tokens, S = masked positions only, lines 326-328) and DMax-MMD (hybrid masked-uniform; MMD replaces both the masked loss and the prediction loss that conditions on the model's OWN token predictions; per block, lines 328-332).
5. Self-conditioning: YES. DMax's prediction loss feeds the model its own predictions (lines 329-331). ELF flow matching uses self-conditioning natively (lines 113-116). Bootstrapping: preliminary SC passes with no grad, count drawn uniformly from {0..n-1}, then one differentiable MMD pass (lines 366-371, Alg. 1 lines 1756-1766).
6. Teacher forcing: the denoiser losses are trained on truth; the MMD reward is computed on the model's own samples (on-policy draws). Both coexist.
7. Continuous: ELF-MMD = one-step generator from Gaussian noise to clean latents (Eq. 10); features from the frozen ELF at t=1 with SC=x (Eq. 11); gradients flow through extractor inputs (lines 337-347). Decoder fine-tuning (cross-entropy to tokens) runs alongside, batch +20% (App. B.2, lines 1043-1047).

## 5. INFERENCE
1. Discrete: each model keeps its original sampler unchanged (lines 332-333). Masked models use confidence-threshold decoding, which "adaptively determines how many tokens are revealed per step" (lines 103-104); threshold swept to trade accuracy vs steps (lines 483-486).
2. DMax: first masked prediction, then iterative refinement of its own output (transcript 38:43-38:52; paper lines 329-331). Soft Parallel Decoding, block 32, max 2048 tokens (lines 553-554).
3. Continuous: K self-conditioning refinement steps at t=0 (Eq. 12), noise fixed or resampled (resample_z true only for TinyGSM, Table 6 line 1709), final decode pass at t=1; K+1 evaluations total (lines 356-364, Alg. 2).
4. Optional IRD: distill the K-step teacher trajectory into one step, MSE on final prediction (Eq. 13-14, lines 1016-1041). Consistency/FMLM-star distillation tried: "did not observe noticeable improvements" (lines 1036-1038).
5. Early stop rule: only the confidence threshold inside decoding. No stop rule for the refinement loop itself.

## 6. THE LOOP
1. Loops present: (a) DMax refinement at inference; (b) ELF self-conditioning refinement (Eq. 12); (c) REINFORCE group draws at training.
2. NEW each turn: the previous prediction fed back as SC input, plus optionally a fresh noise draw (Eq. 12 line 361-362). More compute = more refinement steps.
3. Paper measures: bootstrapping ablation - one preliminary SC step already improves the trade-off (T5) and GSM8K accuracy; GPT-2 results mixed (Fig. 10, lines 1280-1332). IRD cuts few-step perplexity by ~30/~10 points at 4 steps (lines 469-471). Group size: G 1 to 2 is the biggest jump, G=4 default (lines 1232-1239).
4. The paper proves no theorem about the loop; all evidence is measured ablations and benchmarks.

## 7. EARLY ERRORS
1. DMax is trained explicitly as a self-corrector: MMD supervises "refinement of the model's own token predictions" (lines 79-81, 543-545). Later steps repair earlier ones by construction.
2. Uniform diffusion "allow[s] earlier predictions to be revised" throughout denoising (lines 105-107).
3. Evidence repair works: TPF rises 10.3-16.5% at similar or higher accuracy after DMax-MMD (lines 557-560). No dedicated analysis of error propagation: not stated.

## 8. COST
1. 16B scale: DMax-Math-MMD and DMax-Coder-MMD from released 16B DMax checkpoints (LLaDA2.0-Mini tuned, lines 540-545).
2. 400 optimizer steps; ~13 min (Math) and ~19 min (Coder) on 8x H100 = ~1.7 and ~2.5 GPU-hours per run, training only (lines 546-548). The talk said "20 minutes on a single host" (39:58-40:03); the paper's numbers are the printed ones.
3. Academic scale schedules (Tables 5-6): MDLM-MMD 3,250 steps OWT / 7,000 TinyGSM, batch 512, AdamW; ELF-MMD 10,000/9,000/7,000 steps + IRD 5,500/6,000/20,000 steps, Muon. GPU hours for these: not stated.
4. Per-loss sample cost: B=2-4, G=2-8, one reference per condition; at most a handful of sequences per update (Tables 5-7). Inference vs autoregressive: never directly compared to an AR model; TPF (tokens per forward) is the parallelism metric (line 555).

## 9. KEY NUMBERS
1. MDLM-MMD on OpenWebText, generative PPL at matched entropy: 43.50 / 26.84 / 21.46 at 8/16/32 steps vs IDLM 56.20 / 33.77 / 29.30 = ~17-21% lower (Table 2, paper.txt lines 1517 and 1513; text lines 401-403). Untrained MDLM: 282.47 / 127.31 / 73.63 (line 1509).
2. DMax 16B, math (Table 1, lines 584-585): GSM8K 92.1 acc, TPF 5.48 to 6.15; MATH500 75.4 to 76.0, TPF 5.94 to 6.84; Minerva-Algebra 91.5 to 92.1, TPF 7.03 to 8.19; ASDIV 92.5 to 92.9, TPF 5.62 to 6.20. Text: TPF +10.3-16.5% (lines 557-558).
3. DMax 16B, code (Table 1, lines 586-587): HumanEval-Instruct pass@1 83.5 to 85.9 (+2.4 pp), TPF 7.36 to 8.07; MBPP-Instruct 79.2 to 83.0 (+3.8 pp), TPF 5.86 to 6.10 (text lines 559-560).
4. TinyGSM (discrete): "~54% accuracy at ~49 steps" (line 486).
5. ELF-MMD on GSM8K (Table 4, lines 1581-1582): ELF-MMD 14.21 / 27.49 / 34.16 / 35.24 at 4/8/16/64 steps; +IRD 20.76 / 32.46 / 35.62 / 36.30. Baselines: ELF 5.99 / 13.84 / 23.26 / 31.63; ELF-PD 15.95 / 23.52 / 27.16 / 28.48 (lines 1578-1579). Highest: 36.3 at 64 steps (line 528-529).
6. Budget hyperparameters: sigma = 160/90 (MDLM OWT/TinyGSM), 50/180/3330 (ELF T5/GPT-2/TinyGSM), 10/16 (DMax math/coder); feature layer 4/7, 6, 10 (Tables 5-7, lines 1683-1734).

## 10. JUDGING
1. The metric (training loss): squared MMD (Gretton) with a Gaussian RBF kernel k(a,b)=exp(-||a-b||^2/(2 sigma^2)) (lines 119-127).
2. The space: intermediate hidden states of the FROZEN PRETRAINED DLM ITSELF, extracted from clean text. Embedding model per experiment: MDLM feature extractor at layer 4 (OWT) or 7 (TinyGSM); frozen ELF network at t=1 with SC=x at layer 6; DMax at layer 10 (Tables 5-7). Conditional TinyGSM continuous latents come from GPT-2 Small final layer (lines 488-489); OWT latents from T5-small or GPT-2 Large final layers (lines 405-406).
3. The sequence kernel (Eq. 4, lines 235-242): kappa(x,x') = (1/|S||S'|) * sum_ij k(phi_i(x), phi_j(x')) - the average of pairwise token-level RBF similarities over scored positions; positive semi-definite (inner product of kernel mean embeddings). MMD estimated unbiasedly: same-sequence token pairs excluded (b != b', lines 256-259); one reference + B>=2 generated (Eq. 6); repulsion term (generated-generated) mandatory - with B=1, attraction-only collapses (lines 264-266).
4. Judge model for evaluation: generative perplexity under pretrained GPT-2 Large, plus average unigram entropy, with the DATA entropy H ~ 5.43 as the reference point, "rather than treating higher entropy as uniformly better" (lines 390-392, 465). Task metrics: GSM8K accuracy, pass@k (Fig. 11), accuracy and TPF on DMax benchmarks.
5. Why token-space (n-gram-style) MMD misjudges diffusion LMs: the phrase "n-gram" never appears in this paper (searched) - what follows is the paper's own evidence plus marked inference. (a) Context-free comparisons rank last: token-identity embeddings "depend only on token identity and do not capture the surrounding context" and lose to AR features and to diffusion features (C.2.1 lines 1157-1160; results lines 1209-1211); surface statistics cannot see sequence-level sense. (b) A linear kernel only matches feature MEANS and is not characteristic - zero MMD would not mean equal distributions (lines 122-124); feature regression (MSE to reference features) is likewise weak and collapses on continuous models (lines 623-627, 1067). (c) The discrete token-space MMD baseline D-MMD (Hoogeboom et al.) posts LOWER generative PPL than everyone (17.2 at 16 steps) but at entropy 5.00-5.05 versus data 5.43 - the authors gray-flag those rows as "entropy substantially different from the data entropy", i.e. diversity collapsed, metric gamed (Table 2 lines 1497-1503). INFERENCE (mine, not the paper's words): an n-gram MMD scores surface overlap, so it rewards a few-step DLM that matches token statistics while turning incoherent, and the paper's fix is to judge in a contextual semantic space at matched entropy.
6. Models measured and their numbers: MDLM-MMD (item 1 above), DMax-Math/Coder-MMD 16B (item 2-3), ELF-MMD and ELF-MMD+IRD (item 5), plus ELF*-MMD and FMLM+-MMD (Table 4 lines 1583-1586: ELF*-MMD beats ELF* at every budget, e.g. 35.07 vs 33.59 at 64 steps; FMLM+-MMD 33.36 vs FMLM+ 32.37 at 64).
7. The paper never evaluates MMD as a standalone scorer/judge of finished samples; it is only a training objective. Not stated otherwise.

## 11. LIMITATIONS
1. Performance depends on the RBF bandwidth and the representation space; "representation design a natural direction for further exploration" (lines 636-640). Sigma spans 10 to 3330 across setups (Tables 5-7) - it does not transfer.
2. Attraction-only and feature-regression losses "both lead to collapse" on continuous models; they "substantially worsen" the discrete trade-off (lines 1059-1067).
3. Train-inference mismatch for iterative refinement; mitigated by bootstrapping, and one bootstrap step helps while more is mixed (lines 1019, 1278-1332).
4. Speaker-only claims (not printed in the paper): MMD-in-isolation degrades after some training steps, so step count must be controlled (transcript 58:19-58:41); strong initialization required, "not good idea to train it from scratch" (1:00:09-1:00:21); perplexity metrics are not respected by the community (1:05:06-1:05:11).
5. Discrete score-distillation attempts failed for the team before this work (transcript 14:26-15:26). D-MMD and TokenDrift baselines had no released code - their numbers taken from the original papers (lines 1365-1368).

## 12. FOR OUR DESIGN
1. Verdict: SUPPORTS, with one scoped caveat.
2. The claim: "a loop whose every turn brings NEW information improves a code-writing model like ours, and the model can stop early when confident."
3. Loop half SUPPORTS: DMax-MMD trains refinement on the model's own predictions - each turn's new input IS the previous turn's output - and gains TPF 10.3-16.5% at similar or higher accuracy (Table 1 lines 584-587, text 557-560). ELF-MMD's SC refinement loop plus one bootstrap step improves accuracy at every budget (Table 4 lines 1581-1582; Fig. 10 line 1280-1281). New information per turn = previous prediction fed back + optional fresh noise draw (Eq. 12, lines 356-364).
4. Early-stop half SUPPORTS as a mechanism: confidence-threshold decoding adaptively reveals tokens and its threshold sweeps give the accuracy-TPF trade-off (lines 103-104, 483-486, 1343).
5. Caveat (why not unconditional support): the paper never selects among COMPLETE alternative outputs by self-confidence; its best-of-n evidence is pass@k scored by true answers (Fig. 11, lines 532-536). Our setup already measured that self-confidence cannot pick better drafts (our brief, item 6) and that best-of-25 loses to the argmax walk (item 5) - on that specific use the paper is UNTESTED, not supportive.
6. Net: the loop-with-new-information claim is supported by Table 1 + Table 4; confidence-as-selector-across-drafts remains untested by this paper. Accuracy gains at 16B are real but modest (+2.4/+3.8 pp code) - this is a polish objective, not a rescue.

## 13. THE CHEAPEST TEST (and: could this metric judge OUR writer without an answer key?)
1. Test: MMD-as-judge on the 25 whole-page redraws we already have (our brief, item 5). Decode each draft to text, run the frozen Qwen2.5-Coder-1.5B body once per page (middle-layer hidden states, 1,024 tokens), compute the paper's token-level RBF kernel (Eq. 4) and score each draft by its conditional MMD to the reference page's features - exactly the paper's one-reference conditional setting (Eq. 6, lines 267-279).
2. Read-out: does the lowest-MMD draft beat the argmax walk (20.28 by answer key) toward the oracle best-of-25 (16.15)? No training, existing artifacts only.
3. Without an answer key: YES with a reference text - the paper's conditional MMD needs one reference sequence, not a pass/fail key, so a teacher page (or any accepted page) works and no code execution is needed. With ZERO references it degrades to a plausibility judge against a corpus bank; the paper offers no evidence that MMD detects wrong-but-fluent code (it never tests MMD as a scorer), so that variant is UNTESTED, and sigma would need a sweep (paper sigma range 10-3330, Tables 5-7).
4. Cost on the 12 GB card: zero training. 26 forward passes of a frozen 1.5B body in fp16 (~3 GB weights) on 1,024-token pages plus trivial kernel sums = minutes of GPU. NOT RUN NOW: the GPU is running the live training job (hard limit); queue it for when the card frees, or accept a slow CPU fallback.
5. Honest label: per-draft MMD selection is OUR extrapolation of a training objective into a scorer; the paper supports the space and kernel choice, not the selection use.

## 14. QUOTES
1. "These conditional estimates guide iterative sampling, but do not necessarily yield high-quality samples in a few steps." - paper.txt lines 42-43.
2. "confidence-threshold decoding (Wu et al., 2026), which adaptively determines how many tokens are revealed per step" - paper.txt lines 103-104.
3. "we just replaced cross entropy with MMD" - transcript 39:32.
4. "with only 400 updates which took about 20 minutes on a single host" - transcript 39:58 (paper prints 13/19 min on 8x H100, lines 546-547).
5. "Gray marks results from the original papers with entropy substantially different from the data entropy." - paper.txt lines 1497-1498.
6. "both lead to collapse" - paper.txt line 1067.
7. "performance depends on choices such as the RBF bandwidth and the representation space used for distribution matching" - paper.txt lines 636-637.
8. "community doesn't respect this metrics" - transcript 1:05:08.

## 15. NOT STATED / NOT READ / UNVERIFIED
1. "n-gram MMD" never appears in the paper (searched the full text). My section 10.5 inference about n-gram judges is marked as inference; D-MMD's actual kernel (n-gram or not) is not stated in this paper and its paper (arXiv 2603.20155) was NOT read.
2. Discrepancy left open: the talk claims ~46% at 16 steps for the continuous model on TinyGSM/GSM8K (47:55-48:06); the paper's printed Table 4 value is 35.62 at 16 steps for ELF-MMD+IRD. The 46% figure appears only as an unprintable curve reading in Fig. 3. Talk numbers 54% @ 49 steps and TPF gains verified; the 46% is unverified.
3. GPU hours for MDLM-MMD and ELF-MMD training: not stated (only DMax timings printed).
4. How the sigma values were chosen (selection procedure): not stated.
5. MMD as a standalone scorer of finished samples: never evaluated in the paper - our section 13 test is extrapolation.
6. Talk upload date: not found. Talk speaker names beyond "Dmitri" (captions garble): first authors are Drobyshevskiy and Sudakov per the paper.
7. Caption garbles resolved against the paper: "D Max"=DMax (arXiv 2604.08302), "Lada 2 Mini"=LLaDA2.0-Mini, "elf"=ELF (arXiv 2605.10938), "Tiny GSM"=TinyGSM, "after aggressive"=autoregressive, "MDLM/MGLM"=MDLM.
8. Our-model numbers in sections 12-13 come from the task brief (our measurements), not from the paper.
