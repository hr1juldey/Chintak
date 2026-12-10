# Sheet: 1XCH-mqKC6A
STATE: complete. Transcript read whole (1,121 lines). Paper fetched as PDF, converted with pdftotext -layout, read end to end (papers/2607.00714.txt, 1,722 lines, pages 1-430, 431-860, 861-1290, 1291-1722). Identity checked on arxiv.org/abs/2607.00714 (title, authors, id).

## 1. The talk
1. id: 1XCH-mqKC6A; channel: Discrete Diffusion Reading Group; 26th session ("0:00").
2. Title: "S26 | Self-conditioned Flow Map Language Models via Fixed-point Flows".
3. Speakers as heard: Jaehoon Yoo (KAIST PhD student, "0:23") and Wonjun — paper spells him Wonjung Kim (transcript "0:29"; paper.txt lines 8-9).
4. Length: last transcript timestamp 45:33; YouTube lengthSeconds 2737 (45:37).
5. Upload date: 2026-08-17 (YouTube watch page metadata, curl 2026-12-10).

## 2. The paper
1. Title: "Self-conditioned Flow Map Language Models via Fixed-point Flows" (arXiv:2607.00714, cs.CL, v2 1 Oct 2026; v1 1 Jul 2026).
2. Authors: Jaehoon Yoo, Wonjung Kim, Floor Eijkelboom, Chanhyuk Lee, Nicholas M. Boffi, Seunghoon Hong, Jinwoo Kim; KAIST, U. Amsterdam, CMU (paper.txt lines 6-11; abs page).
3. Link: https://arxiv.org/abs/2607.00714; code: github.com/Ugness/self-conditioned-fmlm (paper.txt line 66).
4. Read as pdf text, end to end, 1,722 lines.

## 3. The idea in plain words
1. Self-conditioned flow LMs feed the model its own previous clean-text prediction back as an extra input.
2. The paper shows this feedback is a fixed-point iteration on the prediction, at a frozen flow state.
3. Iterating converges to a fixed point; the fixed point is a better denoising estimate.
4. Distill the converged loop into one forward pass (CDEQ), giving a self-conditioning-free flow model ELF*.
5. Distill flow time into a flow map; FMLM* then generates in 1-4 steps with the self-conditioning gains kept.

## 4. TRAINING
1. Flow LM over continuous embeddings of tokens: stochastic interpolant It = (1-t)x0 + t x1 (paper.txt line 153); denoiser Dt(x) = E[x1 | It = x], velocity from (Dt(x)-x)/(1-t) (lines 173-175); square-loss regression to clean x1 (eq 4, lines 178-180); cross-entropy variants transfer (lines 182-183).
2. Self-conditioning IS in training: loss Lµ with a training-time distribution µ of the conditioning z (eq 6, lines 214-217). Common choice: 50% z = 0, 50% z = sg(D̂t(It, 0)) — the model's own prediction under stop-gradient (eq 7, lines 226-233). So: fed back form = the clean-data prediction; frequency = half the examples.
3. The deployed teacher ELF follows its original recipe otherwise (paper.txt lines 1357-1360); ELF's own self-conditioning probability is not restated here — not stated beyond the 1/2-1/2 default of eq (7).
4. Feedback vs teacher forcing: at inference the loop feeds only the model's own output (ẑti+1 = D̂ti(x̂ti, ẑti), ẑ0 = 0, eq 9, lines 250-254); the loss target is always the clean truth x1 (lines 230-232). Proposition 3.1: if z carries no extra information about x1 given It, the Bayes-optimal prediction is the same with or without z (lines 240-243) — self-conditioning helps only an imperfect model (lines 245-247).
5. Flow-map training (FMLM*): semigroup loss + diagonal anchor to D* (eq 26, lines 440-445); diagonal s = t with probability 0.4 offline, 0.5 online; 1/32 of off-diagonal examples fixed at (s, t) = (0, 1) (lines 1398-1399).

## 5. INFERENCE
1. Self-conditioned sampling keeps two states: flow x̂ and estimate ẑ; each flow step does one denoiser call with the carried ẑ, and the new prediction becomes the next step's input (eq 9, paper.txt lines 250-254).
2. Re-framed: conventional self-conditioned generation is warm-start sampling = ONE fixed-point iteration per flow step, initialized with the previous step's prediction (lines 364-365; talk "44:40").
3. ELF*: one forward pass per flow step, self-conditioning input fixed to 0, CDEQ student predicts the fixed point directly (lines 1378-1379).
4. FMLM*: 1, 2, or 4 flow-map steps (Table 1, lines 575-583); 8 steps for the frontier plot (Figure 5, lines 610-625); 2- and 4-step numbers use γ-sampling with γ = 0.75 and 1.0 (lines 1420-1422).
5. Early stop or confidence rule: NONE. Iterations run to a fixed count; the only stopping rule is theoretical, Prop A.5: j ≥ log(|z0−z*|/ε)/log(1/η) iterations suffice for tolerance ε (lines 1135-1140) — never instantiated at inference.

## 6. THE LOOP
1. What is fed back: the previous denoising estimate z (the model's predicted clean x1 in embedding space), as an extra conditioning input to the same frozen model, at fixed x and t (eq 10, paper.txt lines 265-269; talk "11:48").
2. Form: the raw prediction vector, stop-gradient when fed back during training (lines 226-227).
3. Training uses it: yes — half of examples (eq 7 weights 1/2 + 1/2, lines 228-231).
4. New per turn: NO new noise, NO new data — x and t are fixed ("14:34"); the only new thing is the previous output as input, i.e., extra compute re-reading its own guess.
5. Iterations run: convergence analysis 200 damped Picard iterations, damping α = 0.3, z0 = 0, reference z* = z200 (lines 1331-1336). Sampling sweeps: 1 to 5 iterations (Table 2), 100-iteration warm/cold comparison (Figure 3). CDEQ distillation target: 20 Anderson-accelerated iterations, z20 as z* (lines 1368-1370). Online FMLM* budget K ∈ {1, 2, 4, 8, 16} teacher evaluations from z0 = 0, all K counted including the first zero-conditioning one (lines 1410-1414).
6. GAIN PER EXTRA ITERATION, every number (Table 2, lines 1433-1440; warm-start ODE sampling, ELF 32 steps, LangFlow 64 steps, γ = 0 / temperature 1.0):
   6a. ELF gPPL by #FPIs 1→2→3→4→5: 101.19, 66.50, 56.67, 50.25, 46.31; per-turn deltas −34.69, −9.83, −6.42, −3.94. Entropy 5.51, 5.42, 5.37, 5.33, 5.31.
   6b. LangFlow gPPL 1→5: 77.26, 57.99, 52.63, 49.37, 47.27; deltas −19.27, −5.36, −3.26, −2.10. Entropy 5.49, 5.42, 5.40, 5.38, 5.36.
   6c. Shape: the first extra turn gives ~2/3 of the total gain on ELF (101.19→66.50 of the fall to 46.31); gain decays roughly geometrically, matching the η^j contraction bound (Prop 3.3, lines 295-306).
7. SATURATION: gains shrink by 5 iterations; the paper's distillation sweep gives the later points (Table 3, lines 1465-1477). One-step gPPL of online FMLM* by budget K=1→2→4→8→16: 176.31, 141.97, 123.28, 117.89, 116.63 (offline 113.91); deltas −34.34, −18.69, −5.39, −1.26. Text: "Increasing the number of FPIs improves gPPL up to 8 FPIs. With 16 FPIs ... improves only slightly ... and worsens for four-step generation" (lines 1447-1458): four-step gPPL 120.35, 89.32, 81.27, 80.26, 82.50 — worse at K=16 than K=8. Training time 18h, 18h, 20h, 23h, 32h, offline 82h.
8. ZERO ITERATIONS (no feedback pass): the budget-K=1 column is exactly one evaluation with zero conditioning (lines 1410-1414) — the loop-free model. It is the worst column everywhere: online FMLM* one-step gPPL 176.31 vs 117.89 at K=8 (Table 3); ELF sampling one iteration gPPL 101.19 vs 46.31 at five (Table 2). So the loop without any feedback turn costs ~1.5x gPPL in both roles.
9. Warm vs cold start: warm (1 iteration) beats cold (1 iteration); with 100 iterations the frontiers coincide for both models (Figure 3, lines 552-561; talk "18:58"). Warm start's role is only to find the fixed point with fewer evaluations (lines 555-561).
10. Theory: under contraction factor η, unique fixed point, exponential convergence, error at iteration j ≤ first-prediction error + (η−η^j)/(1−η)·|z1−z0| (Prop 3.3, lines 295-306); contractivity is assumed, argued approximately from the loss in A.2 (lines 850-861), and empirically supported by the decay in Figure 2(a) (lines 538-544).
11. Caveat stated in talk Q&A only: on CoBIT the fixed point showed entropy collapse; warm and cold fixed points are in practice NOT identical ("38:13", "44:02") — neither claim is in the paper text.

## 7. EARLY ERRORS
1. Yes, at a frozen state: iterating repairs earlier mistakes. Qualitative demo at t = 0.25: j=1 "they to change" → j=2 "they can change"; "the counselors and so like" → "the counselors and the vendors"; j=3 "send customers" → "call people", "the vendors" → "the staff" (D.1, Figure 6, lines 1490-1516).
2. Quantitatively: gPPL falls with iterations while entropy stays near data entropy (Figure 2b,c; Table 2).
3. The error bound says iteration cannot hurt under contraction: distance to the Bayes target is bounded by the first prediction's error plus a term that decays with j (Prop 3.3 eq 11-12, lines 299-306).
4. No repair ACROSS flow steps is claimed; and the fixed point can be a bad one — talk-only CoBIT entropy-collapse observation ("38:13").

## 8. COST
1. Parameters: ELF-B backbone, student initialized from teacher, GPT-2 Large used as the text encoder/decoder source; exact parameter count not stated in this paper (lines 1352-1366).
2. Training: 5 epochs, global batch 512, 8 NVIDIA B200 GPUs, Muon optimizer peak LR 0.002, EMA 0.9999 (lines 1415-1418).
3. Wall-clock: offline route 82 h vs online route 23 h at K=8 FPIs (Table 3, line 1477; also line 631); K=1: 18h, K=16: 32h.
4. Inference: FMLM* 1-4 flow-map steps; teacher ELF needs 32 steps to reach the same frontier and is much worse at 8 steps (Figure 5, lines 610-625); analysis sampling used 32 steps (ELF) / 64 steps (LangFlow) (lines 508-509).
5. vs autoregressive: no latency numbers given; gPPL comparison to AR only via talk slide reference to CoBIT's frontier ("7:58") — not in this paper.

## 9. KEY NUMBERS (all pins from paper unless noted)
1. Data entropy 5.44 nats; judge GPT-2 Large; 256 samples (analysis), 1024 (distillation); sequence length 1024 (lines 466-472).
2. ELF gPPL 101.19 → 46.31 over FPIs 1→5 at 32 sampling steps (Table 2, line 1436).
3. LangFlow gPPL 77.26 → 47.27 over FPIs 1→5 at 64 steps (Table 2, line 1439).
4. FMLM* offline: 1 step gPPL 113.91 / entropy 5.37; 2 steps 93.66 / 5.46; 4 steps 73.86 / 5.35 (Table 1, lines 575-583). Online (K=8): 117.89, 98.96, 80.26.
5. Best entropy-preserving baselines: FMLM ESD 2-step 108.91 / 5.15, 4-step 77.08 / 5.27 (Table 1, lines 578-583).
6. Best gPPL in Table 1 is FMLM ESD one-step 5.33 — with entropy 0.26 nats, i.e., collapsed (line 575-577): why gPPL alone misjudges.
7. Training time 82 h offline vs 23 h online (Table 3, line 1477); talk said 24 h ("31:37") — paper says 23.
8. Talk numbers now verified or corrected: "100 to 46" = 101.19→46.31 ✓; "77 to 47" = 77.26→47.27 ✓; talk's sweep "{2,3,5,9,17}, saturates ~9" garbled — paper: {2,4,8,16}, best at 8 (Table 3); talk's "112" one-step gPPL — paper: 113.91 offline / 117.89 online.
9. 200 damped Picard iterations (α=0.3) to approximate z* (lines 1331-1336); 100-iteration warm/cold experiment (lines 1342-1344); 20 Anderson iterations for CDEQ targets (line 1369).

## 10. JUDGING
1. Metric: generative perplexity (gPPL) under pretrained GPT-2 Large, plus average per-sample unigram entropy; a model counts as strong only at low gPPL AND entropy near 5.44 nats (lines 466-472).
2. Judge model: GPT-2 Large (line 469). No human or LLM-as-judge.
3. Misjudging shown in their own table: FMLM ESD one-step gPPL 5.33 looks best-in-table but its entropy is 0.26 nats vs data 5.44 (Table 1, lines 575-577) — degenerate repetition wins gPPL. Hence the entropy co requirement.
4. Frontier curves per sampling parameter (γ for ELF, softmax temperature for LangFlow) follow Pynadath et al. 2025 (lines 535-536).
5. Talk Q&A adds (not in paper): MAUVE can differ wildly at equal gPPL/entropy ("40:52"-"41:18"); speakers agree it is a limitation ("41:24").

## 11. LIMITATIONS
1. Flow-map learning needs a separate teacher; self-distillation from data supervision left to future work (conclusion, lines 678-681).
2. Evaluation limited to text; other modalities open (lines 681-682).
3. Contractivity is an assumption, proven only approximately from the loss (A.2, lines 850-861); "not always guaranteed" for a learned denoiser (lines 286-289).
4. Deterministic flow map loses stochastic-sampling benefits the teacher may get from SDE sampling (talk open question, "33:12"-"33:47").
5. Talk-only statements (not in paper): CoBIT fixed point collapses entropy, so fixed-point iteration count may need per-model tuning ("38:13"-"39:03"); distillation tried only on ELF teacher, LangFlow/CoBIT pending ("39:36"-"39:52"); warm and cold fixed points differ in practice ("44:02").

## 12. FOR OUR DESIGN
1. Verdict: SUPPORTS the first half, UNTESTED the second half. Overall for the graded claim: SUPPORTS (half), with the early-stop half unproven by this paper.
2. Claim half 1 — "a loop whose every turn brings NEW information improves a code-writing model": SUPPORTED for loops that feed the model its own previous prediction back. Measured per-turn gains: ELF gPPL −34.69, −9.83, −6.42, −3.94 across turns 1→5 (Table 2, lines 1433-1440); zero-turn (K=1, no feedback) is the worst column everywhere (Table 3 line 1468; Table 2 line 1436). Caution: what is new per turn is only the model's own corrected output at a FIXED state — no fresh noise or data — so "new information" here means new compute + self-correction, and Proposition 3.1 says the loop helps ONLY because the model is imperfect (lines 234-247). Our body is imperfect exactly this way (21/100 own codes, 82/100 teacher-conditioned), so the mechanism should transfer in kind.
3. Claim half 2 — "the model can stop early when confident": UNTESTED. No confidence-based stopping exists in the paper; iterations run to a fixed count (section 5, lines 1410-1414). The only early-stop rule is theoretical and needs the contraction factor η (Prop A.5, lines 1135-1140), which is never estimated. What the paper DOES give is the empirical stopping point: gains saturate by ~3-5 sampling iterations (Table 2) and ~8 distillation iterations (Table 3), and more can hurt (four-step gPPL 80.26 at K=8 vs 82.50 at K=16).
4. Second caveat for us: a converged loop is not automatically good — talk-only CoBIT entropy collapse ("38:13"), and even here the fixed point is only as good as the teacher's contraction basin. Our own coarse codes are 5/100 vs teacher, so our loop could converge to its own attractor, not the teacher's; the paper never tests distilling from a weak model to recover a strong one.
5. Pins for the verdict: Table 2 (paper.txt lines 1433-1440), Table 3 (lines 1461-1477), Prop 3.1 (lines 240-247), Prop A.5 (lines 1135-1140), talk "38:13".

## 13. THE CHEAPEST TEST
1. No training, well under one hour on the 12 GB card (frozen Qwen2.5-Coder-1.5B, inference only).
2. Test: at a fixed conditioning state, feed the model its own prediction back a second time. Concretely: take 50 held-out pages; let the body write levels 28-40 as today (pass 1, its argmax walk); then run pass 2 with the SAME conditioning plus pass-1's written codes re-fed as an extra conditioning signal where the architecture allows (our body already conditions on codes written so far — reuse that slot); measure exact-code match to the teacher's codes per pass.
3. Read-out mirrors the paper: gain per extra pass should be big at pass 2 and shrink geometrically (Table 2's −34.69, −9.83, −6.42, −3.94 pattern); if pass 2 adds nothing, the ELF-style loop does not transfer to our setup.
4. Secondary check (costs a few more minutes): K = 1, 2, 3, 5 passes on 10 pages to locate OUR saturation point — the paper's is 3-5 sampling iterations, 8 distillation iterations.
5. Skip anything needing gradient flow or the fixed-point distillation targets (Anderson/Picard with damping) — that is training-adjacent and out of the hour.

## 14. QUOTES
1. "flow language models with self-conditioning perform a fixed-point iteration that improves generation through iterative refinement" — abstract, paper.txt lines 25-26.
2. "A common choice of µ is the mixture of delta peaks at zero z = 0 and the model's own denoising prediction z = sg( D̂t (It , 0))" — lines 226-227.
3. "the Bayes-optimal prediction of x1 given an interpolant It is specified by the ideal denoiser ... regardless of z" — lines 234-237.
4. "conventional self-conditioned generation in (9) as warm-start sampling that approximates fixed points with a single iteration" — lines 364-365.
5. "Increasing the number of FPIs improves gPPL up to 8 FPIs." — lines 1447-1448.
6. "With 16 FPIs, however, gPPL improves only slightly ... and worsens for four-step generation" — lines 1448-1458.
7. "We regard a model as strong only when its generations attain low gPPL while remaining close to the data entropy of 5.44 nats" — lines 469-471.
8. "We do not train a new model here and D hat T is frozen during the inference" — talk, "14:54".

## 15. NOT STATED / NOT READ / UNVERIFIED
1. Parameter count and training token count of teacher/student: not stated in this paper (ELF-B details live in Hu et al. 2026, arXiv:2605.10938 — not read).
2. ELF's own self-conditioning training probability as shipped: not restated here; only eq (7)'s 1/2-1/2 default.
3. Latency or wall-clock per generated sequence vs autoregressive: not stated.
4. CoBIT/CoDi entropy collapse and warm≠cold fixed points in practice: talk Q&A only ("38:13", "44:02"); not in the paper — unverified.
5. MAUVE or any human eval: not used; audience-raised concern unanswered in the paper.
6. Convergence plot's exact decay rates (only the figure, no table of |zj−z*| values): read from figure captions, not exact numbers.
7. Talk's garbled sweep "{2,3,5,9,17}" superseded by paper Table 3 {1,2,4,8,16}; the talk's "24 hours" corrected to 23 h (line 1477).
