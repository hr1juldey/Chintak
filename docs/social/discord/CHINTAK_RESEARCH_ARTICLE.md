# 62.47% was 37.4%: measuring a non-autoregressive code editor until its evals stopped lying

A research write-up of the Chintak campaign: a 64M non-autoregressive edit head trained over a frozen code trunk, on one RTX 3060, graded by real tests, and audited until every flattering number it produced was explained or discarded. All measurements are reproducible from the repository: `github.com/hr1juldey/Chintak`. Every number below names the file it came from.

## 1. Abstract

I trained a small non-autoregressive model to write repository-scale code edits as discrete codec tokens, with a frozen Qwen2.5-Coder-1.5B trunk providing latents and a 64M head doing all the writing. Teacher-forced evaluation reported 62.47% top-1 accuracy. A loss-mask audit showed 25.1 of those points were padding artifacts: fixed-length padded targets let the model score EOS-fill windows as correct content. The honest content score was 37.4%. Free rollouts then died almost immediately: 58 of 64 rollouts produce their first wrong code at position zero, and the mean survival fraction is 0.014% of the sequence. Corruption analysis shows the model is not fragile in the middle, only at the door: 4 corrupted prefix codes cost 1.3 points, 16 cost 2.6, 64 cost 13.6. Sampling partially opens the door: temperature 0.8 raises first-code accuracy from 9.4% to 25.0%, a 2.7x gain, while fully parallel decoding scores 0.43% against 5.6% sequential. A control arm using the trunk's own autoregressive fill-in-the-middle head scored 4.2%, so the small head is not the bottleneck; the paradigm is. A retrain with honest masking, input corruption, and first-code weighting is running now against pre-registered kill gates. This report documents the measurements, the failure modes, and what I think they mean for anyone evaluating generative models of code.

## 2. Background and claim

The mainstream way to generate code is autoregressive: one token, then the next, each conditioned on all the previous ones. There is a parallel research line, diffusion and masked language models (LLaDA, Dream, DiffuCoder, and the Next Concept Modeling work this project borrows its codec from), where the model predicts many positions at once and refines. The appeal for code is real: edits are mostly local, the surrounding file is known context, and an edit model that could plan a whole change before committing to it might beat a token-by-token typist at certain tasks.

The published positive results in this space are large-scale. DiffuCoder trains at 7B parameters. The NCM paper trains concept models over massive corpora. What I could not find in the literature was an honest small-scale replication: does this paradigm do anything useful at 64M trainable parameters, on one consumer GPU, on real repository edits graded by real tests? Most small-scale replications that exist are private, or they report only the metrics that make the run look alive.

So the claim I set out to test was narrow: a non-autoregressive head, small enough to train on a single RTX 3060 (12 GB), can learn to emit real code edits from real repositories, and I can measure its actual ability without lying to myself. The one-writer rule for the project: the non-autoregressive head is the only model allowed to produce code in evaluation. The trunk's native autoregressive head is a control arm, nothing else. If the diffusion-style head cannot do the job, the project should say so in numbers, not in adjectives.

## 3. System

The pipeline, end to end:

1. Mining. I cloned 2,101 public repositories (454 GB on disk) and extracted fix-style edit episodes from real commit pairs, yielding 17,784 episodes: 16,006 training, 1,778 validation (receipts: `docs/chronicle/003-the-machine-that-never-stops.md`, `docs/chronicle/004-the-454-gigabyte-lesson.md`, `results/g1c_nib_train_pl001.json`).
2. Codec. A residual vector-quantization codec compresses each roughly-48-token text window into one of 4,096 discrete codes, fp32, trained to round-trip source text (receipts: `results/g1a_codec.json`, `results/g1b_codec_train.json`). The stored corpus after compression is 163 MB, down from 454 GB.
3. Frozen trunk. Qwen2.5-Coder-1.5B, weights frozen, provides 16 latent vectors per window (2,048-dim, projected to 640 for the head).
4. Edit head. A 64M-parameter flat head reads the trunk latents plus previously generated codes and emits a distribution over all 4,096 codes for every target position.
5. Referee. Each episode carries a pytest suite; an edit counts only if the post-edit tests pass what the pre-edit tests failed. Fail-to-pass, the SWE-bench convention, not string similarity.

The architecture diagram:

![architecture](figures/F1_architecture.png)

The rejected arm is deliberate. The trunk has a perfectly good autoregressive head sitting right there, and using it would have produced better text immediately. The project's whole point is to measure the non-autoregressive writer, so the autoregressive head appears in this report only as a measured control.

## 4. The economics of small

One consumer GPU. The first full training run, pl001, ran 25,963 updates in 101,138 seconds: 28.1 hours (receipt: `results/g1c_nib_train_pl001.json`). The mining wave that built the corpus ran overnight on the same machine. The entire measurement campaign you are reading, including every diagnostic below, fits in a week of wall-clock on hardware that costs less than a phone.

![funnel](figures/F6_funnel.png)

I include the funnel because I think scale honesty cuts both ways. This is a small model on a small budget, and nothing here beats published large-scale results. What a small honest campaign can do is locate the failure modes precisely, because every measurement is cheap enough to repeat and audit. The 454 GB to 163 MB compression ratio is also the entire economic argument for token-level codecs over raw text in this setting: the training corpus of 17,784 full edit episodes fits in memory.

## 5. Measurement 1: the loss mask lied

The pl001 run's final teacher-forced evaluation: val top-1 62.47%, top-5 75.39%, cross-entropy 3.01 (receipt: `results/g1c_nib_train_pl001.json`). Those are the numbers the training dashboard showed while the loss fell for 28 hours.

The eval computes accuracy over every position of a fixed 800-code target. Episodes shorter than 800 codes are padded, and the pad positions are EOS-class codes. The mask I used counted them. So a model that learned "after the real content ends, keep predicting EOS" earned a percentage point for every padded window, and with a mean episode length far below the 800-code maximum, most of every batch was padding.

Re-scoring content positions only: 37.4% top-1. The gap, 25.1 points, is the freebie (receipt: `docs/chronicle/007-the-door.md`, the honest-mask re-evaluation).

![mask lie](figures/F2_mask_lie.png)

Three things follow, and I think the second is the one that matters for people who run engineering teams.

First, the obvious one: any fixed-length padded target with a sloppy mask will inflate teacher-forced accuracy, and the inflation is invisible in the loss curve. The training looked healthy because it was healthy; the metric was broken.

Second, the subtler one: the freebie is load-bearing for morale. A dashboard that says 62% funds another week of training. A dashboard that says 37% starts a different conversation. I only found the mask bug because I forced myself to run the free-decode evaluation, where the model writes with no teacher forcing at all. That scored 8.0% top-1, flat, after 28 hours of training (receipt: `results/g1c_nib_train_pl001.json`, `free_decode_top1`). A 62% teacher-forced model and an 8% free model cannot both be telling the truth. That contradiction is the diagnostic. If your eval and your deployment metric disagree by a factor of eight, one of them is lying, and you should find out which before you spend another GPU-week.

Third, decode-exact, the strict metric where an entire 800-code sequence must match: 1 of 1,778 validation episodes (receipt: same file, `decode_exact` 0.00056). One.

## 6. Measurement 2: rollouts die at the first code

Free decoding is where teacher forcing ends. The model writes code 1, then feeds its own prediction back as context, and writes code 2. On 64 held-out episodes the ledger reads: 58 of 64 rollouts emit their first wrong code at position 0. All 64 fall within the first decile of the sequence. Mean survival fraction is 0.014% (receipt: `results/rollout_diag.json`, ledger recomputed for this report; the first-error histogram is `[64, 0, 0, 0, 0, 0, 0, 0, 0, 0]`).

![first code wall](figures/F3_first_code_wall.png)

The natural guess is that errors compound: one wrong code derails the context and everything after degrades. I measured that directly by corrupting clean prefixes and re-scoring (receipt: `results/perturb_diag.json`). Corrupting 4 prefix codes costs 1.3 points of accuracy on the rest of the window. Corrupting 16 costs 2.6. Corrupting 64 costs 13.6. Errors do not snowball; the model is remarkably robust to garbage in its context. It simply cannot produce a correct first code.

That is a strange and useful result. The failure is not fragility, it is a cold-start problem. The distribution over the first code, given only context, is apparently nearly flat or habit-dominated (the most common filler code), while the conditional distributions deeper in are sharp. The sampling experiments in the next section support this reading: the correct first code is present in the distribution, just not at the argmax.

## 7. Measurement 3: decode modes and the sampling door

I ran the same checkpoint through four decode regimes (receipt: `results/decode_sweep.json`, `results/ar_control_diag.json`).

Parallel: predict all 800 positions with no feedback, the true diffusion-style read. 0.43% accuracy.
Sequential: feed each prediction back before the next. 5.6%.
Greedy first-code hit rate: 9.38%. With temperature 0.8 sampling over the first distribution: 25.0%, a 2.7x gain.
Autoregressive control, the trunk's own fill-in-the-middle head writing the same edits: 4.19% content accuracy, with 61 of its 64 rollouts also dying at position zero (receipt: `results/ar_control_diag.json`).

![decode modes](figures/F4_decode_modes.png)

Three readings. One, the model as trained is not a parallel generator; it was trained sequentially with teacher forcing, and the 13x gap between parallel and sequential decode is the training regime showing through, not a property of the architecture. Two, the autoregressive control scoring 4.2%, below the 5.6% of the non-autoregressive head in its own sequential mode, kills the cheap explanation that the small head is simply too small to write code. The 1.5B trunk with its native head does worse on this task. The task is hard and the paradigm, not the parameter count, is the wall. Three, sampling opens the first-code door by 2.7x, which means the information is in the model; greedy decoding is just reading the distribution at its mode, and the mode is a habit, not the answer.

An oracle diagnostic bounds how far decode tricks can go: an oracle selector over the same candidate set achieves a survival ratio of only 0.71x the real decoder's mean (receipt: `results/oracle_diag.json`, verdict field). The decode strategy is not the binding constraint either. The verdict I recorded at the time: head-bound, paradigm is the wall, scheduled sampling and reinforcement against the referee before anything else.

## 8. The honest retrain, in flight

The measurements above diagnosed three separate defects: a lying mask, a dead first-code door, and a training regime that only teaches sequential prediction. The retrain, pl003, addresses all three at once, and I registered its success criteria before starting it:

- honest mask: content positions only, no padding freebies
- input corruption 0.25: one in four context codes replaced, so the head trains to recover from imperfect context
- first-code loss weighted 4x, with 8 candidate codes sampled per episode at the first position
- warm start from the pl001 weights, fresh optimizer
- kill gates: honest val_top1 at or above 36%, first-code top-1 at or above 10% by the third evaluation, or the run terminates itself

The run is live as I write this. Evaluation 1, step 1250: honest 36.35%, first-code 6.24%, cross-entropy 4.22. Evaluation 2, step 2500: honest 36.66%, first-code 7.26% (receipt: `results/pl003_eval_history.jsonl`, updated as the run progresses).

![pl003 gates](figures/F5_pl003_gates.png)

Two evals in, the content gate is already cleared and the first-code needle is climbing at about one point per eval. If that pace holds, it will land near 8.3% at the gate and the run will kill itself, on schedule, having cost five hours instead of ten. If it accelerates, it clears. Either way the answer arrives tonight, and it arrives because the gate was written before the run started, not after I saw the numbers. I have been on the other side of that line, the one where you decide what counts as success after you know the score, and it is a good way to spend a month being wrong politely.

## 9. Discussion: the verifier is the hard problem

Strip away the architecture and this campaign is a story about measurement. Every genuinely useful result in it came from an instrument that could fail: the free-decode contradiction that exposed the mask, the rollout ledger that located the first-code wall to a single position, the corruption sweep that acquitted error compounding, the control arm that acquitted model size. Nothing useful came from the dashboard number.

For the engineers and engineering leaders reading: the loss-mask bug is not exotic. Any fixed-length padded target with a permissive mask produces it, in any modality. The training curve looks healthy, the checkpoint looks trained, and the freebie scales with the padding ratio, so shorter tasks inflate more. The audit that catches it is one line: score the content positions separately from the pad positions, and look at the gap. If your team runs any generative model against a padded fixed-shape target, that gap is a known unknown until you have measured it once.

The deeper lesson, which the Terminal-Bench and SWE-bench line of work keeps re-learning at industrial scale, is that the referee defines the task. My referee is pytest, fail-to-pass, deterministic. When the referee was the teacher-forced accuracy, the model was a 62% student. When the referee became actual decode-then-test, it was an 8% student, and the difference was not the model, it was the question. A model cannot exceed its referee, and it will always find the referee's blind spots, because gradient descent is exactly the process of finding them.

And the first-code wall is, I suspect, the general shape of the small-model diffusion-code problem. The published 7B-scale diffusion coders work. At 64M, the conditional code distributions inside a window are sharp, but the opening distribution is a habit. Sampling recovers a 2.7x improvement, which is real, and an oracle bound says decode tricks alone do not reach the fix. The retrain's corruption and first-code weighting is the training-side answer to a training-side defect. If it fails its gate tonight, the honest conclusion is that first-code calibration needs either scheduled sampling, reinforcement against the tests, or a bigger head, in that order, and the next run tests the first of those.

## 10. Artifacts

Repository: `github.com/hr1juldey/Chintak`. Clone it and every number above is in `results/` as JSON with the exact values, plus `docs/chronicle/` for the campaign narrative and `src/` and `scripts/` for the training and diagnostic code. Numeric receipts, one per claim:

- pl001 final eval, 62.47 / 75.39 / 3.01 / 8.0 / 1-in-1778: `results/g1c_nib_train_pl001.json`
- honest 37.4 and the 25.1-point freebie: `docs/chronicle/007-the-door.md`
- 58/64 first-code deaths, histogram, survival: `results/rollout_diag.json`
- corruption costs 1.3 / 2.6 / 13.6: `results/perturb_diag.json`
- decode modes 0.43 / 5.6 / 9.38 / 25.0: `results/decode_sweep.json`
- autoregressive control 4.19, 61/64 at position zero: `results/ar_control_diag.json`
- oracle verdict: `results/oracle_diag.json`
- retrain evals in flight: `results/pl003_eval_history.jsonl`
- mining wave, codec legs, corpus counts: `results/overnight_report.md`, `docs/chronicle/003..005`

## 11. References

1. H. Kumbong, I. S. Khare, et al. Next Concept Modeling. arXiv:2610.14162. The codec and corruption scheme this project builds on.
2. S. Gong et al. DiffuCoder. ICLR 2026. Diffusion-style code generation at 7B scale; the AR-ness measurements there motivated my first-code instrumentation.
3. S. Nie et al. LLaDA. arXiv:2502.09992. Masked diffusion language modeling.
4. A. Gupta, N. Mishra, et al. SpecRef. arXiv:2606.27474. Independent findings on post-processing breaking code evals, at workshop scale.
5. M. A. Merrill, I. Bercovich, et al. Terminal-Bench. arXiv:2601.11868. "The verifier is the hard problem," at industrial scale.
6. J. Yang et al. SWE-bench. arXiv:2310.06770. The fail-to-pass referee convention.
7. NVIDIA Nemotron Labs. Dory1.0-4B. arXiv:2611.03998. A looped recurrent alternative for the trunk, candidate for the next rung.

---

Figures in this pack: `figures/F1_architecture.png`, `F2_mask_lie.png`, `F3_first_code_wall.png`, `F4_decode_modes.png`, `F5_pl003_gates.png`, `F6_funnel.png`, regenerated by `scripts/discord_figs.py`, which prints every value it plots.
