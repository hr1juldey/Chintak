<!-- Checked by the lead agent on 9 December 2026, 16:41 IST, with its own eyes in the paper's text:
Algorithm 1 (at most 48 steps; entropy budget 0.1; stopping threshold 0.005; temperature 0.8 to 0.4);
Table 2 (the same four numbers and a canvas of 256 tokens); Section 4 (the noise level t drawn uniformly from
0 to 1, each canvas token noised with probability t, cross-entropy on the true canvas); Section 3.2 (the
self-conditioning signal feeds the model's previous predictions back into itself); Section 5 (the online teacher,
the entropy collapse after SFT, adaptive stopping); Section 8 (50 percent of the data-points carry a
self-conditioning state). Everything else below is the reader's report with its section and page numbers;
what was not read is listed in Section 11. -->

# DiffusionGemma: how it is trained, and what it says about a model fed its own codes

Read-only research note. No model or data was downloaded. No credential was read.

## 0. What was read

1. Paper: "DiffusionGemma Technical Report", DiffusionGemma Team, Google DeepMind.
2. Link: https://arxiv.org/abs/2608.00146 . Only one version exists: v1, submitted 31 Jul 2026.
3. Read end to end: abstract, Sections 1 to 11, references, Appendices A to G. Last page is page 55.
4. Read twice: the arXiv HTML (all 990 lines) and the PDF text (all 55 pages).
5. Tables 3 and 4 were checked on the rendered pages, cell by cell.
6. Secondary papers for Part D are listed in Section 4, each with what was and was not read.

## 1. The training recipe, step by step

1. Start: the final, public, post-trained weights of Gemma 4 26B A4B (Section 1, page 3).
2. No pretraining from scratch. "Bypassed" is the word in Figure 2 (page 2).
3. Same transformer weights for two jobs: a causal encoder for the history, a bidirectional decoder for the block (Section 3.1, page 8).
4. A block is called a canvas. It is 256 tokens (Table 2, page 3).
5. New part: a self-conditioning feed-forward block of 7.8M parameters (Table 1, page 3). How it is initialised: not stated.
6. Stage 1 is supervised fine-tuning, SFT (Section 4, page 12).
7. Stage 2 is "sampler distillation and reinforcement learning", SDRL, one joint online stage (Section 5, pages 13 to 15).
8. The paper says other work uses a "decoupled, multi-stage pipeline"; it does not (Section 5, page 13).

SFT loss:

9. For one canvas, sample a noise level t from Unif[0, 1] (Section 4, page 12).
10. Noise each token in the canvas with probability t. A noised token becomes a uniform random vocabulary token (Section 4, page 12; Equation 1, page 6).
11. Loss is cross-entropy between the prediction and the true canvas, over all 256 positions (Equation 11, page 12).
12. The prompt and earlier canvases go in clean, through the encoder KV cache (Section 4, page 12).
13. A block-diagonal attention mask: bidirectional inside one canvas, no attention to other denoising canvases (Section 4, page 12).

SDRL loss:

14. Initialised from the SFT weights (Section 5, "Training setup", page 14).
15. The model "acts as an online teacher that generates denoising trajectories" (Section 5, page 14).
16. The sampler used for those trajectories has a high maximum number of steps and mild temperature annealing. The numbers: not stated.
17. One gradient update serves two goals: maximise reward, and distil that high-step output into the few-step regime (Section 5, page 13).
18. The data distribution is adapted from the Gemma 4 RL recipe (Section 5, page 14).
19. The reward function, the RL algorithm, the KL term, the batch size, the learning rate, the number of steps: not stated.
20. I searched the full PDF: no "reward model", no "GRPO" as a method, no "PPO" as a method, no "verifier".

The open-source SFT recipe (Section 8, page 23):

21. The loss is the sum of two terms (Equation 13, page 23).
22. Term one: the encoder predicts the next token on all tokens of the sequence, a standard cross-entropy (Section 8, page 23).
23. Term two: pick one canvas at random; the decoder predicts it from the noisy state (Section 8, page 23).
24. "for 50% of the data-points in a batch, the decoder is also conditioned on a self-conditioning state" from a previous forward pass (Section 8, page 23).
25. The other 50% have that signal set to zero (Section 8, page 23).
26. Whether the main run also used the encoder term: not stated. Section 4 shows only the denoising loss.

## 2. How the input is corrupted, and why

1. The noise is multinomial, not masking: a noised token is replaced by a uniform random token (Section 3.2, page 9; Section 4, page 12).
2. The fraction noised is t, drawn uniformly from 0 to 1 for each canvas (Section 4, page 12).
3. So the model is trained at every corruption level, from one token in a hundred to every token (my reading of point 2).
4. The loss is on every position, clean, noised or not (Equation 11, page 12).
5. The context is clean during SFT: "previous (uncorrupted) tokens" (Section 4, page 12).
6. Self-conditioning feeds the model's previous prediction back as an extra input (Section 3.2, page 9).

Why it matters for a model that reads its own output:

7. The paper gives two reasons, and neither is stated as "train-test mismatch".
8. Reason one: the reverse step is factorised, so one token cannot see what the others choose at the same step. This "can occasionally introduce local inconsistencies" (Section 2.1.2, page 7).
9. The fix named for that: self-conditioning and entropy-bounded sampling (Section 2.1.2, page 7).
10. Reason two: at the first step the canvas is pure random tokens, so training on uniform noise matches the start of inference (Section 3.2, page 8). This is my inference from the text, not a sentence in the paper.
11. Self-conditioning is itself a form of reading its own output: half the batch sees a prediction from a previous pass (Section 8, page 23).
12. After SFT, with the default 48-step sampler, the cause is "the SFT model frequently degenerating into repetitive token loops in this restricted-step regime" (Section 5, page 15).
13. In a loop "its predictive entropy collapses", which stops the sampler too early (Section 5, page 15).
14. SDRL is what fixed that: the model generates its own full trajectories during training (Section 5, page 14; Appendix B, page 41).
15. So SFT alone was not enough for free-running use. SFT plus training on its own trajectories was.
16. The paper never says the SFT input noise stands in for the model's own errors. That link is not stated.

## 3. The mix of autoregressive and diffusion

1. Structure: the encoder is causal and autoregressive across canvases; the decoder is bidirectional inside a canvas (Section 3.1, page 8).
2. The paper calls this "a structural blend of diffusion and AR generation" (Section 3.1, page 8).
3. Earlier canvases are frozen: "tokens from previously generated canvases are permanently frozen" (Section 3.2, page 9).
4. Inside the current canvas, accepted tokens can still be revised (Section 3.2, page 9).
5. Loss mix in the open-source recipe: encoder cross-entropy plus decoder denoising loss, summed with equal weight (Equation 13, page 23).
6. The loss is a sum, so the weights are 1 and 1 (my reading of Equation 13).
7. A ratio of AR data to diffusion data, or a schedule that changes the mix: not stated.
8. The same weights still run as a pure autoregressive model (Section 3.5, page 12).
9. Result of keeping AR ability: Table 3, page 21 (thinking mode):

| Benchmark | Diffusion mode | AR mode, same weights | Gemma 4 baseline |
|---|---|---|---|
| AIME 2026 | 69.1 | 84.2 | 88.3 |
| GPQA Diamond | 73.2 | 79.8 | 82.3 |
| LiveCodeBench-V6 | 69.1 | 71.4 | 77.1 |
| Codeforces ELO | 1429 | 1569 | 1718 |
| HumanEval | 94.5 | 98.2 | 98.8 |

10. AR mode scores "land squarely between" diffusion mode and the baseline (Section 3.5, page 12).
    My count from Table 3: true on 19 of 20 rows. The exception is IFEval, where AR mode scores 97.2 against 97.4 in diffusion mode.
11. What the mix buys, in the paper's words: "a path toward hybrid diffusion-AR decoding" (Abstract, page 1).
12. An ablation with the AR loss removed: not stated.

## 4. Data and compute

1. Total training tokens: "fewer than 10% of the starting AR model’s total training token budget" (Abstract, page 1).
2. The absolute number of tokens: not stated.
3. I read the Gemma 4 report (arXiv:2607.02770v2, Section 2.4 and Section 3). It gives no token count either. So the 10% cannot be turned into a number.
4. Training steps for SFT: not stated. For SDRL: not stated. Figure 8 uses buckets of 200 steps but gives no total.
5. Chips used for training: not stated. No "TPU" in the DiffusionGemma paper as a real hit.
6. Training time: not stated.
7. Learning rate, batch size, optimiser for the main run: not stated.
8. SDRL data: the Gemma 4 RL data distribution, adapted; thinking and non-thinking; helpfulness, maths, coding, instruction following (Section 5, page 14).
9. Model: 25.2B total, 3.85B activated per token (Table 1, page 3).
10. Experts: 8 active of 128, plus 1 shared (Table 1, page 3).
11. Vocabulary: 262k tokens (Table 1 caption, page 3).

Compute that is stated, for the released downstream recipes (Table 7, page 42):

| Item | Sudoku, LoRA | Sudoku, full | PubMedQA, LoRA |
|---|---|---|---|
| LoRA rank | 8 | none | 4 |
| Canvas size | 256 | 256 | 128 |
| Batch size | 2 | 8 | 2 |
| Peak learning rate | 3e-4 | 1.125e-4 | 1.0e-4 |
| Training steps | 8,000 | 2,000 | 2,000 |
| Optimiser | Adam | Adafactor | Adam |
| Warmup | 400 | 100 | 100 |
| Hardware | 2 x A100 80GB | 8 x A100 80GB | 2 x A100 80GB |

12. The Table 7 caption says both LoRA recipes "train for 2,000 steps". The table body says 8,000 for Sudoku. The paper contradicts itself there.
13. Sudoku LoRA tunes 8M parameters (Appendix C, page 42).

Inference hardware, which is stated:

14. One NVIDIA H100 in FP8 for DiffusionGemma and Gemma 4 (Table 3 caption, page 21).

## 5. Inference

1. Maximum 48 denoising steps per canvas (Table 2, page 3; Algorithm 1, page 10).
2. Step size is 1/48 (Algorithm 1, page 10).
3. The canvas starts as uniformly random tokens (Algorithm 1, page 10).
4. Each step: one decoder pass gives a probability for every position (Equation 5, page 9).
5. Temperature is annealed linearly from 0.8 to 0.4 (Algorithm 1, page 10).
6. Tokens are ranked by entropy, lowest first (Algorithm 1, page 10).
7. Keep the lowest-entropy tokens while their summed entropy stays under 0.1 (Algorithm 1, page 10).
8. Every other position is thrown away and refilled with a fresh random token (Algorithm 1, page 10).
9. So the remasking rule is: renoise every position that is not confident enough.
10. A kept token is the sampled token, not the argmax (Algorithm 1, line 23, page 10).
11. Early stop needs two conditions at once: mean entropy over the canvas at or below 0.005, and the argmax unchanged from the previous step (Section 3.3, page 11).
12. On a stop, or after 48 steps, the answer is the argmax sequence (Algorithm 1, page 10).
13. Average steps in practice: about 12 (Table 2 caption, page 3; Section 3.3, page 11).
14. The paper says that is "a 4× reduction in overall latency" against always using 48 (Section 3.3, page 11).
15. Code needs fewer steps than prose (Section 3.3, page 11).
16. Effective steps per benchmark, thinking mode (Table 4, page 22): GSM8K 9.1; HumanEval 9.4; Natural2Code 10.5; Codeforces 17.1; GPQA Diamond 15.1.
    My arithmetic from the 15 rows: mean 12.36 in thinking mode, 12.43 without thinking.
    Check that the table is read right: total tokens divided by end-to-end time gives the stated tokens per second on 15 of 15 rows, within 3 percent.
17. Structured outputs converge in 2 to 3 steps (Section 9.3, page 26).

## 6. Results against the autoregressive Gemma of the same size

Same weights size, same device: Table 3, page 21. Thinking mode. Gemma 4 is shown with multi-token prediction.

| Benchmark | DiffusionGemma | Gemma 4 26B A4B | Gap |
|---|---|---|---|
| AIME 2026 | 69.1 | 88.3 | -19.2 |
| GPQA Diamond | 73.2 | 82.3 | -9.1 |
| Putnam | 67.4 | 81.0 | -13.6 |
| BigBench EH | 47.6 | 64.8 | -17.2 |
| MMMU Pro | 54.3 | 73.8 | -19.5 |
| MGSM | 84.8 | 92.9 | -8.1 |
| Tau2 Telecom | 28.1 | 43.0 | -14.9 |
| LiveCodeBench-V6 | 69.1 | 77.1 | -8.0 |
| Codeforces ELO | 1429 | 1718 | -289 |
| BigCodeBench | 46.0 | 50.2 | -4.2 |
| HumanEval | 94.5 | 98.8 | -4.3 |
| Natural2Code | 94.0 | 96.3 | -2.3 |
| GSM8K | 96.3 | 96.7 | -0.4 |
| IFEval | 97.4 | 98.7 | -1.3 |
| MMLU-Pro | 77.6 | 82.6 | -5.0 |

Speed, same table:

| Metric | DiffusionGemma | Gemma 4 with MTP | Gemma 4 plain |
|---|---|---|---|
| Output tokens per second | 1479 | 303 | 204 |
| Tokens per forward pass | 19.74 | 1.40 | 1.00 |
| Average total tokens | 4,001 | 7,207 | 5,184 |

1. DiffusionGemma is lower on all 19 of the 0 to 100 scores, and on Codeforces, so 20 of 20 benchmark rows (my count from Table 3, page 21).
2. Mean of those 19 scores: 72.79 against 81.63. Gap 8.84 points (my arithmetic from Table 3; the paper gives no mean).
3. On the five coding benchmarks: 76.92 against 82.38, a gap of 5.46 (my arithmetic from Table 3).
4. Speed ratio: 1479 / 303 = 4.88 (my arithmetic from Table 3).
5. The paper's own figure: 1456 TPS, which is "a 7.1× improvement" over plain AR at 204 TPS and "a 4.8× improvement" over MTP at 303 TPS (Section 6, page 18).
6. 1456 and 1479 are different averages of the same model (Section 6, page 18; Table 3, page 21).
7. Each diffusion step costs 13.56 ms against 3.2x fewer tokens for AR steps (Section 6, pages 16 and 18).
8. DiffusionGemma writes far less: 4,001 tokens against 7,207 for Gemma 4 (Table 3, page 21). My arithmetic: Gemma 4 writes 1.80 times as many.

Training stages, same model:

9. SDRL adds 10 points on the mean of GPQA-Diamond and LiveCodeBench-v6, and multiplies tokens per forward pass by 4, from 5 to nearly 20 (Section 5, page 15).
10. Final outputs are "nearly 2× shorter than the SFT checkpoint" (Section 5, page 15).
11. DiffusionGemma needs "less than 5% of the total forward passes used by the Gemma 4 AR baseline" (Section 5, page 15).
12. After SFT, quality keeps rising with the step cap up to 192. After SDRL it rises up to 48 and then flattens (Section 5, page 15).

Downstream fine-tuning:

13. Sudoku: 0.00% before, 84.40% after LoRA; steps 40.65 before, 10.72 after (Table 5, page 22).
14. PubMedQA: accuracy 75.6 to 76.62; BLEU 10.76 to 20.67 (Table 6, page 42).

## 7. Calibration, confidence, mismatch, long generations

1. The word family "calibrat-" appears only about compute: "dynamically calibrated to suit varied operational constraints" (Section 9.2, page 26). It is not about probability.
2. No expected calibration error. No reliability diagram. "Overconfident": not in the paper.
3. "Exposure bias": not in the paper. "Scheduled sampling": not in the paper.
4. "Train-test mismatch": not in the paper.

What the paper does show about confidence:

5. The sampler uses entropy as its confidence signal (Algorithm 1, page 10).
6. Entropy can lie. After SFT the model repeats a token, and "its predictive entropy collapses" (Section 5, page 15).
7. A collapsed entropy triggers the early stop on wrong text (Section 5, page 15).
8. So in this model low entropy did not always mean correct.
9. SDRL lowers entropy: "the SD·RL objective systematically reduces the predictive entropy of the model" (Section 5, page 14).
10. That lower entropy makes the adaptive stop fire earlier, which shortens training trajectories over time (Section 5, page 14).

Long generations:

11. After SFT, thinking was weak. The model was "often collapsing into stuttering or cycles" (Section 4, page 12).
12. Extended SFT is needed before thinking works (Figure 6 caption, page 13).
13. In few steps after SFT, "generation quality collapses" (Section 5, page 13).
14. SDRL removed most loops. Some remain: "endlessly repeating a common token" (Section 10, page 26).
15. The remaining stutter is "a direct consequence of operating in an ultra-low latency regime" (Section 10, page 27).
16. Earlier canvases are frozen, so an error in one canvas cannot be fixed in the next (Section 3.2, page 9). The paper does not discuss the consequence.
17. The model became very short. It "precludes the model from leveraging the quality improvements typically unlocked by longer, more elaborate reasoning" (Section 10, page 26).
18. On MMMU-Pro thinking scores below non-thinking, 54.3 against 66.0, from a missing closing thought tag (Section 10, page 27).

## 8. Limitations and negative results in the paper

1. It is below its AR starting point on every benchmark (Section 10, page 26; Table 3, page 21).
2. Stated causes: warm start from AR weights; "a comparatively short SFT phase due to compute budget constraints"; an online method aimed at latency; design choices inherited from the AR model (Section 10, page 26).
3. Very concise outputs, which forfeit the gain from long reasoning (Section 10, page 26).
4. Rare token stutter (Section 10, page 27).
5. Missing closing thought tags on multimodal tasks. This "was identified too late in the pipeline to apply a fix for this release" (Section 10, page 27).
6. Speed wins only up to about 32 concurrent users; above that AR wins (Section 10, page 27; Figure 12, page 18).
7. SFT checkpoint fails in few steps: loops, empty answers (Section 5, page 15; Figures 16 and 17, pages 40 and 41).
8. SFT checkpoint in Table 5: 0.00% on Sudoku before fine-tuning (Table 5, page 22).
9. SFT checkpoint alone has low tokens per forward pass: 5, against nearly 20 after SDRL (Section 5, page 15).
10. A caveat about a competitor's speed, from Appendix E (page 46). Mercury 2 was timed through the public OpenRouter API.
    Some outputs ran to 50,000 tokens "at extremely high speeds". The authors say this gives "a slightly favorable bias to our generation speed estimates".
    Those outputs are "corrupted outputs where the model gets stuck in a thinking loop". This does not touch DiffusionGemma's own measurements.
11. Things tried and dropped: none are reported as such.
12. Ablations on noise type, loss weights, or the AR term: not stated.
13. Release: "experimental", Apache 2.0 (Section 1, page 4).

## 9. Evidence on fixing a generator trained on the teacher's history

Each line: the fix, the source, what it measured, and how close it is to this system.

(a) Train on corrupted inputs

1. DiffusionGemma itself: noise level uniform from 0 to 1, each token noised with probability t (Section 4, page 12).
2. LLaDA, arXiv:2502.09992v3, Section 2.2: mask each token with probability t, t uniform from 0 to 1.
3. LLaDA trained from scratch on 2.3T tokens (Section 2.2). It is not a small fine-tune.
4. No paper here isolates "uniform t" from the rest, so its own effect is not measured.
5. One data point against relying on it: DiffusionGemma after SFT loops in few steps; the loops went away only with SDRL (Section 5, page 15).

(b) Scheduled sampling

6. Source: Bengio, Vinyals, Jaitly, Shazeer, "Scheduled Sampling for Sequence Prediction with Recurrent Neural Networks", NeurIPS 2015, arXiv:1506.03099v3.
7. Method, Section 2.4: for each token, flip a coin. Use the true previous token with probability q, the model's own token otherwise. Lower q over training.
8. Image captioning, Table 1: BLEU-4 28.8 with teacher forcing, 30.6 with scheduled sampling. Gain 1.8.
9. Parsing, Table 2: F1 86.54 against 88.08. Gain 1.54.
10. Speech, Table 3, is the result that matters here. Columns are "Next Step FER" and "Decoding FER", in percent.
    Teacher forcing ("Baseline LSTM"): 15.0 and 46.0. Always Sampling: 34.6 and 35.8.
    Scheduled Sampling 1 (keep rate 0.25 to 0): 34.3 and 34.5. Scheduled Sampling 2 (0.5 to 0): 34.1 and 35.0.
    Scheduled Sampling 3 (0.9 to 0.5): 19.8 and 42.0. The schedule was linear over ten epochs, then held (Section 4.3).
11. So the teacher-forced model was best on the next-step test and worst at real decoding (Table 3).
    Sampling-based training cut decoding error from 46.0 to between 34.5 and 42.0.
12. Always sampling from the start failed on captioning: BLEU-4 11.2 (Table 1). On speech it did as well as the schedule.
    The paper says that is specific to that dataset (Section 4.3). So the size of the gain is task-specific.
13. Flipping the coin once per sequence, not once per token: "the results were much worse" (Footnote 2, Section 2.4).
14. Gradient is not passed through the model's own token (Section 2.4).
15. Against: Schmidt et al., "Generalization in Generation", arXiv:1910.00292v2, Table 1. Language modelling, test NLL: 53.01 plain, 52.60 with scheduled sampling at keep rate 0.99. Gain 0.41 nats.
16. Same table: the gain shrinks as the model's own context is used more. Keep 0.95 gives 52.69; keep 0.90 gives 52.89.
17. That paper's measure is likelihood on true text, not free generation. The paper itself says the effect was never separated from log-likelihood (Section 1).
18. It also calls scheduled sampling a method that "violates the underlying learning framework" (Section 3).
19. Scope limit: 2015, LSTMs, three small tasks. Not tested on transformers or on code.

Why the mismatch matters at all:

20. Arora et al., "Why Exposure Bias Matters", arXiv:2204.01171v3, Table 1. GPT-2, WikiText-103. Excess errors from accumulation: greedy 60.96%, beam 69.72%, temperature 1.2 sampling 24.75%.
21. Same paper, Section 7.2: perplexity "fails to account for the error accumulation due to exposure bias".
22. Scope limit: it changed the decoding, not the training.

(c) Sample several, pick by score

23. Wang et al., "Self-Consistency", arXiv:2203.11171v4, Table 1. PaLM-540B, GSM8K: greedy 56.5; majority vote 74.4; vote weighted by the model's score 74.1.
24. Choosing one answer by its score ("weighted average") gave 56.3, or 22.1 if length-normalised (Table 1). Worse than greedy.
25. The paper's reason, Footnote 2: "the language model is not well calibrated and thus cannot distinguish well between correct solutions and wrong solutions".
26. Beam search got worse with more beams: AQuA 23.6 down to 10.2 (Table 6, UL2-20B).
27. Scope limit: voting needs a short fixed answer. A code page has none.

(d) Reinforcement or preference training on own rollouts

28. DiffusionGemma: SDRL trains on the model's own trajectories and removed the SFT loops (Section 5, pages 14 and 15; Appendix B).
29. Measured: 10 points on two benchmarks; tokens per forward pass 5 to nearly 20 (Section 5, page 15).
30. Cost: quality below the AR base, and much shorter outputs (Section 10, page 26).
31. The SDRL recipe is not reproducible from the paper: no reward, algorithm or hyperparameters (Section 5).
32. Yuan et al., "Scaling Relationship on Learning Mathematical Reasoning", arXiv:2308.01825v2, Table 1. Rejection sampling fine-tuning.
33. Method, Section 3.3: sample from the SFT model, keep only paths with the right answer, checked in Python, then fine-tune.
34. GSM8K, LLaMA-7B: 35.9 after SFT, 41.7 after RFT. Gain 5.8.
35. LLaMA-33B: 54.6 against 54.5. No gain (Table 1 and the text under it).
36. Limit for this system: RFT keeps only correct paths. It does not teach recovery from a wrong prefix.

(e) Does the model know when it is wrong?

37. Guo et al., "On Calibration of Modern Neural Networks", arXiv:1706.04599v2, Table 1. ResNet 110 on CIFAR-100: error 16.53% before, 1.26% after temperature scaling.
38. Method, Section 4.2: one scalar on the logits, fitted on held-out data. "temperature scaling does not affect the model’s accuracy".
39. Cause it gives, Section 3: networks "overfit to NLL without overfitting to the 0/1 loss".
40. Limit, Section 4: it assumes train, validation and test share one distribution.
41. Kadavath et al., "Language Models (Mostly) Know What They Know", arXiv:2207.05221, Section 4.1. "Zero-shot, P(True) is poorly calibrated, and typically it lies close to 50%".
42. Same section: "samples from smaller models are universally easier to categorize as correct or incorrect".
43. Same paper, Section 6: "calibration tends to improve with model size/capability and with additional few-shot examples". Its smallest model is 800M; the strong results are for 52B (Section 1.2).
44. So a 1.5B model is not expected to know when it is wrong without help.

## 10. What this means for the owner's system

1. His numbers came from the task text. I did not open his code or his logs.
2. His training uses the teacher's codes below level k, with some levels replaced by random codes (task text).
3. DiffusionGemma's SFT does the same kind of thing: true data, part of it replaced by random tokens, loss on the truth (Section 4).
4. So "add noise to the input" is a change he already has. The paper gives no measurement that this knob alone fixes free-running output.
5. Three things in DiffusionGemma are absent from his training, as described.

Difference one: the context is revisable.

6. DIFFERENCE 2. DiffusionGemma can revise any token inside the current canvas (Section 3.2, page 9).
7. His model commits level by level, 28 to 40, and each level feeds the next. That is 13 levels (my count from the task text).
8. In his design a wrong coarse level is the context for every finer level. That is the exposure-bias setting (Arora et al., Section 4).

Difference two: training on its own trajectories.

9. DIFFERENCE 1. DiffusionGemma's SFT-only model looped and stopped early (Section 5, page 15).
10. The fix was to train on what the model itself wrote (Section 5, page 14).
11. His model never sees its own codes in training (task text).

Difference three: confidence is used, and was wrong before training.

12. DIFFERENCE 3. The sampler keeps low-entropy codes and renoises the rest (Algorithm 1).
13. Entropy lied after SFT and was reliable after SDRL (Section 5, pages 14 and 15).
14. His report of "every identifier wrong" and "the fine levels add noise" fits a model reading contexts it never trained on. That is my reading of his description, not a measurement.

Ariyan's word:

15. "Miscalibrated" is the right word in the sense of Guo et al. and Kadavath et al.: confidence does not track correctness.
16. The DiffusionGemma paper does not use that word and reports no calibration number.
17. It is not proven for his model. He has no calibration measurement yet.

Change 1, best evidence and cheapest: feed the model its own codes in training.

18. Source: Scheduled Sampling, Section 2.4 and Table 3 (arXiv:1506.03099v3).
19. Per level, flip a coin. With probability q give the teacher's codes below k; otherwise give the model's own predicted codes.
20. Lower q from 1 toward 0 during training. Use inverse sigmoid decay (Section 2.4; used in Sections 4.1 and 4.2).
21. Flip the coin per level, not per hole (Footnote 2).
22. Do not pass gradient through the model's own codes (Section 2.4).
23. Keep the loss on the true codes. That is what makes it cheap: no new data, no reward.
24. Against: Schmidt et al. Table 1 found only 0.41 nats on likelihood. Judge it by free-running exact match, not by teacher-forced nats.
25. A 0.745 nat gain measured with teacher codes may not move. That is the point of Scheduled Sampling Table 3.

Change 2: measure calibration, then act on it.

26. Source: Guo et al., Section 2 and Section 4.2 (arXiv:1706.04599v2).
27. Bin his codes by model probability. Plot accuracy against confidence per bin. Compute expected calibration error.
28. Do it two ways: with teacher codes in the input, and with his own codes.
29. If the two curves differ, that is the mismatch measured on his model.
30. If confidence is too high, fit one temperature per level on held-out pages (Guo et al., Section 4.2).

Change 3, larger: train on own rollouts with a checkable reward.

31. Source: DiffusionGemma Section 5; RFT Table 1 (arXiv:2308.01825v2).
32. For code the check is free: does the page compile, do the tests pass.
33. RFT gave +5.8 points on a 7B model and nothing on 33B (Table 1).
34. DiffusionGemma's version needed a stage the paper does not describe in enough detail to copy (Section 5).
35. Rank this after 1 and 2. It costs sampling and a verifier.

What not to expect:

36. Voting or best-of-n by the model's own score: the score was not able to pick the right answer (Wang et al., Table 1 and Footnote 2).
37. Best-of-n with a real verifier is a different method. None of the papers read here measures it for code.

## 11. Unread or unverified

1. The DiffusionGemma SDRL objective: no equation in the paper. Reward, algorithm and hyperparameters: not stated.
2. Figures 5 to 10 were read as captions and text only. I did not read values off the plots.
3. Absolute training tokens, steps, chips and time for DiffusionGemma: not stated in the paper. Not recoverable from the Gemma 4 report either.
4. DiffusionGemma reference list: read in the HTML. The PDF copy was skimmed, not compared line by line.
5. The model card README returned only a banner. Not read.
6. LLaDA: I read Section 2 and Appendix B.3 to B.5 only. Not the main results tables.
7. LLaDA Appendix B.4 Table 8: the HTML flattened the rows in the wrong order. I used the PDF layout text instead and did not view the rendered page.
8. Scheduled Sampling: read end to end except the reference list. In its Table 3 the two schedule columns carry no header text.
   I read the start and end keep rates from the row order and from Section 4.3. The two error columns are headed "Next Step FER" and "Decoding FER".
9. Schmidt et al.: read Sections 1 to 7. The second author's name was cut in extraction.
10. Arora et al.: read Sections 3 to 5 and 7 to 9. Correlation values in Section 7.2 were stripped by the HTML and not recovered.
11. Guo et al.: read Sections 1 to 6. The typical error range stated in Section 5 was stripped; not used.
12. Kadavath et al.: read Sections 1 to 4 and 6. All values are in figures, which I did not read numerically. Version string not captured.
13. Wang et al.: read Section 2, 3.1, 3.3 to 3.5, 5, A.2. Not the main result tables 2 to 4.
14. RFT: read Section 3.3, the limitations and Appendix A.3.
15. Gemma 4 report: read Sections 2.4 to 3 only. Used only to confirm that no token count is given and to cross-check one table column.
16. Huszar's 2015 argument against scheduled sampling: known to me only through Schmidt et al.'s citation. Not read.
17. He et al. 2019, which says language models recover from their own errors: known only through Arora et al. and Schmidt et al. Not read.
18. Ranzato et al. 2016 on exposure bias: known only through the citations of others. Not read.
19. Three arXiv IDs I guessed from memory were wrong and are not used (1511.05493, 2507.15494, 2410.12637).
20. A possible failure mode of majority voting, a shared wrong answer winning, is known to me only from search snippets. Not used as evidence.
21. Nothing was checked on the owner's repository, logs or measurements. The numbers 0.745 nats, 1.3% chance, 21 of 100 tokens and 48 levels come from the task text.
22. Whether his disturbance uses the same rate at every level, and what rate: not verified. I did not read his code.
23. My differences (+1.8, +1.54, +0.41, +5.8) and my Table 3 and Table 4 means are arithmetic on numbers printed in the papers. They are not numbers the papers state.
24. The DiffusionGemma paper is one version, v1. Later versions may change numbers and section pages.
