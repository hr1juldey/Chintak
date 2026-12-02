# Chintak: measurements of a 64M non-autoregressive code-editing head trained on a single 12 GB GPU

We train a small non-autoregressive model to emit repository-scale code edits as discrete codec tokens, with a frozen Qwen2.5-Coder-1.5B trunk providing latents and a 64M-parameter head performing all generation. This report documents the training evaluation, a loss-mask audit, rollout and perturbation diagnostics, decode-regime comparisons against an autoregressive control, and a retrain running under pre-registered termination criteria. All measurements are reproducible from the public repository (github.com/hr1juldey/Chintak); Section 8 lists the artifact for every number reported here.

## 1. Introduction

Non-autoregressive generation for code is validated in the literature at large scale: DiffuCoder [2] trains at 7B parameters, and the codec-based Next Concept Modeling line [1] trains concept models over large corpora. We could find no published small-scale replication reporting whether the paradigm produces usable code edits at consumer-GPU scale under strict evaluation. Small-scale studies that exist tend to report only the metrics under which the run appears healthy.

We report one. The system trains on a single RTX 3060 (12 GB) and is graded by pytest suites extracted from the same repositories the edits come from: an edit is correct only if the post-edit tests pass tests that failed before the edit, the fail-to-pass convention of SWE-bench [6].

Contributions:

- A loss-mask audit showing that fixed-length padded targets inflate teacher-forced top-1 accuracy by 25.1 points in our setting (62.47% masked vs 37.4% content-only, n=1,778 validation episodes).
- A rollout study locating the dominant failure mode to a single position: 58 of 64 free rollouts produce their first incorrect code at position 0; all 64 fail within the first decile.
- A perturbation study showing error recovery is not the bottleneck: corrupting 64 of 800 prefix codes costs 13.6 points, while 4 cost 1.3.
- A decode-regime comparison including an autoregressive control (trunk fill-in-the-middle, 4.19% content accuracy) that rules out head capacity as the binding constraint, and an oracle bound (0.71x) ruling out decode strategy.
- A retrain running under termination criteria registered before launch: honest masking, 0.25 input corruption, 4x first-code loss weighting.

## 2. Related work

Next Concept Modeling [1] provides the residual codec and corruption scheme we adapt. DiffuCoder [2] and LLaDA [3] establish diffusion-style code and text generation at 7B-8B scale; DiffuCoder's AR-ness measurements motivated our first-position instrumentation. SpecRef [4] independently documents evaluation fragility in code generation, including post-processing invalidating measured scores. Terminal-Bench [5] and SWE-bench [6] establish the verifier-first evaluation doctrine we follow: the referee, not a similarity metric, defines the task. Dory1.0-4B [7] is a looped-recurrent architecture candidate for a future trunk. None of these works report measurements at our scale; conversely, our measurements do not extrapolate to theirs.

## 3. System

Table 1 summarizes the system.

```
Table 1: system configuration.
component            value
trainable head       64M parameters
trunk                Qwen2.5-Coder-1.5B, weights frozen
codec                residual vector quantization, 4096 codes, fp32
corpus               2,101 public repositories, 454 GB cloned
episodes             17,784 (16,006 train / 1,778 validation)
target length        800 codes per episode (fixed, padded)
referee              pytest, fail-to-pass
hardware             one RTX 3060, 12 GB
first run (pl001)    25,963 updates, 101,138 s (28.1 h)
```

The pipeline has five stages. Mining extracts fix-style edit episodes from real commit pairs of 2,101 public repositories (454 GB on disk), yielding 17,784 episodes of 16,006 train and 1,778 validation [artifacts: results/overnight_report.md, docs/chronicle/003-005]. A residual vector-quantization codec compresses each approximately 48-token text window into one of 4,096 discrete codes at fp32 [artifact: results/g1b_codec_train.json]. The stored corpus is 163 MB. The frozen trunk provides 16 latent vectors per window, projected to 640 dimensions for the head. The head emits a distribution over the 4,096 codes for every target position. Every episode carries a pytest suite; correctness requires fail-to-pass.

The stored corpus compresses 454 GB of repositories to 163 MB, which is the practical case for codec-level representations at this scale: the full episode corpus fits in memory. Figure 6 shows the compression funnel. The full training run completed in 28.1 hours on the same GPU that built the corpus; the diagnostic campaign reported in Sections 4-5 ran within one week of wall-clock on this hardware.

![Figure 6](figures/F6_funnel.png)

One design constraint is deliberate: the trunk's native autoregressive head is excluded from generation and appears only as a measured control arm (Section 5.3). The project's premise is to measure the non-autoregressive writer itself, so the stronger baseline is used for comparison rather than production. Figure 1 shows the pipeline.

![Figure 1](figures/F1_architecture.png)

## 4. Evaluation methodology

We define the metrics before reporting them. Unless stated otherwise, n = 1,778 validation episodes.

- **teacher-forced top-1 (masked)**: fraction of all 800 target positions where the argmax code equals the target, evaluated with gold context, counting padded positions.
- **content top-1**: the same quantity restricted to positions before the episode's content length. Positions beyond content length are EOS-class padding introduced by the fixed target length.
- **free rollout**: the model decodes from position 0 with no gold context, feeding each prediction back as input. **first-error position** is the index of the first incorrect code. **survival fraction** is the fraction of the 800 positions decoded before the first error.
- **first-code hit rate**: fraction of episodes (n=64 held-out) where position 0 is decoded correctly from context only, under a specified decode regime.
- **recovery delta**: in the perturbation study (n=32 windows per setting), the drop in content top-1 on a clean window when k of its prefix codes are replaced with random codes.

The mask audit in Section 5.1 is the procedure that separates masked from content top-1.

## 5. Results

### 5.1 The padding artifact

Table 2 reports the pl001 final evaluation under three conditions.

```
Table 2: pl001 final evaluation, n=1,778 validation episodes.
condition                  top-1 (%)   top-5 (%)   cross-entropy
teacher-forced, masked     62.47       75.39       3.01
content positions only     37.4        -           -
free decode                8.0         -           -
```

[artifact: results/g1c_nib_train_pl001.json; content re-score: docs/chronicle/007-the-door.md]

The mechanism is arithmetic, not learned behavior. Episodes shorter than the 800-code target are padded with EOS-class codes. The training mask counted these positions, so predicting EOS after content ends earned credit at every padded position. With mean episode content far below 800 codes, the majority of scored positions in a batch were padding. Re-scoring content positions only gives 37.4%, a 25.1-point difference attributable to the mask rather than the model.

The contradiction between 62.47% teacher-forced and 8.0% free-decode top-1 is the diagnostic that motivated the audit: the two conditions cannot both measure generation. Decode-exact, requiring all 800 positions correct, is 1 of 1,778 episodes (0.056%).

Figure 2 shows the masked and content scores side by side.

![Figure 2](figures/F2_mask_lie.png)

### 5.2 Free rollouts fail at position 0

Table 3 reports the rollout study.

```
Table 3: free rollouts, n=64 held-out episodes.
quantity                        value
first error at position 0       58/64
first error within first decile 64/64
mean survival fraction          0.000137
perfect rollouts                0
```

[artifact: results/rollout_diag.json; values recomputed from the per-episode ledger for this report]

The natural hypothesis is error compounding: one wrong code corrupts the context and downstream accuracy degrades progressively. The perturbation study rejects this. Table 4 gives the cost of corrupting clean prefixes.

```
Table 4: perturbation recovery, n=32 windows per setting.
corrupted prefix codes (k)   accuracy drop (points)
4                            1.3
16                           2.6
64                           13.6
```

[artifact: results/perturb_diag.json]

Corrupting 16 of 800 prefix codes costs 2.6 points. The model is robust to damaged context. The failure is concentrated at the opening position: given context only, the distribution over the first code is dominated by a high-frequency filler code, while conditional distributions deeper in the window are sharp. Section 5.3 tests this reading directly.

Figure 3 shows both results.

![Figure 3](figures/F3_first_code_wall.png)

### 5.3 Decode regimes and the sampling door

Table 5 compares decode regimes on the same checkpoint, n=64 held-out episodes.

```
Table 5: decode regimes, pl001 checkpoint.
regime                                accuracy (%)
parallel, no feedback                 0.43
sequential, self-feedback             5.62
trunk AR FIM control                  4.19
first-code hit, greedy                9.38
first-code hit, T=0.8                 25.00
```

[artifacts: results/decode_sweep.json, results/ar_control_diag.json]

Three results. First, the 13x gap between parallel and sequential decode reflects the training regime: the head was trained with teacher forcing in sequence, not as a parallel infiller, and the training condition shows through at decode time. Second, temperature 0.8 sampling raises the first-code hit rate from 9.38% to 25.00%, a 2.7x gain. The correct first code is present in the distribution; the argmax is a high-prior code, not the conditional answer. Third, the autoregressive control rules out head capacity: the 1.5B trunk with its native fill-in-the-middle head scores 4.19% content accuracy on the same episodes, below the 64M head's 5.62% sequential mode, and 61 of its 64 rollouts also fail at position 0. The task, not the parameter count, is the constraint.

Figure 4 shows the comparison.

![Figure 4](figures/F4_decode_modes.png)

### 5.4 Oracle bound

An oracle selector over the sampled candidate set achieves a survival ratio of 0.71x the real decoder's mean (n=64) [artifact: results/oracle_diag.json]. Decode-side selection improvements are therefore bounded well below the fix required; the recorded verdict at measurement time was that the paradigm, not the decoder, is the wall, and that scheduled sampling and reinforcement against the referee are the indicated next interventions, in that order.

### 5.5 Retrain under pre-registered termination criteria

The retrain (pl003) addresses the three measured defects simultaneously: the mask (content positions only), the opening distribution (4x loss weighting on the first code, 8 candidates sampled), and context robustness (0.25 corruption of input codes). It warm-starts from pl001 weights with a fresh optimizer. The termination criteria were registered before launch: content top-1 at or above 36% and first-code hit rate at or above 10% by the third evaluation, else the run terminates itself.

Table 6 reports the completed evaluations.

```
Table 6: pl003 evaluations; the run terminated itself at evaluation 3 as registered.
eval    step    content top-1 (%)   first-code (%)   cross-entropy
1       1250    36.35               6.24             4.22
2       2500    36.66               7.26             4.20
3       3750    36.96               6.07             4.19
gate    -       >= 36.0 (met)       >= 10.0 (not met)
```

[artifact: results/pl003_eval_history.jsonl]

The content criterion was met with monotonic improvement (36.35, 36.66, 36.96). The first-code criterion was not: 6.24, 7.26, 6.07 shows no trend, and the spread is consistent with noise around 6.5 rather than a climb that ran out of steps. The run terminated at evaluation 3, having consumed 42% of its 9,000-update budget. The reading is direct: the three corrections move masked-loss and mid-window accuracy but not the opening position. The head improves at predicting codes given gold context; writing the first code given only context is a different skill, and the loss as constructed does not buy it. This negative result fixes the direction of the next intervention — training under self-generated context rather than further re-weighting of the current loss.

Figure 5 shows both metrics against the gates.

![Figure 5](figures/F5_pl003_gates.png)

## 6. Discussion

The measurements carry one general lesson beyond this system. Any fixed-length padded target with a permissive mask produces the inflation in Table 2, in any modality, and the inflation scales with the padding ratio: shorter tasks inflate more. The training loss curve is unaffected, so the artifact is invisible without a separate audit. The audit is a re-score of content positions against pad positions, a one-pass computation. We recommend it as a standing check wherever generative models are trained against padded fixed-shape targets.

The referee result generalizes further. With teacher-forced accuracy as the referee, the model is a 62% student; with decode-then-test, 8%. The model did not change between measurements; the question did. A model optimizes against whatever verifies it, which is the argument for making the verifier the task itself, as the fail-to-pass line of work argues at industrial scale [5] [6].

On the first-code result: at 64M parameters, conditional code distributions within a window are sharp, but the opening distribution given context only is prior-dominated. Sampling recovers 2.7x of the opening accuracy and is bounded by the oracle at 0.71x, so decode-side fixes alone do not close the gap. The retrain's corruption and first-code weighting are training-side interventions against a training-side defect. If the gate terminates the run, the indicated sequence is scheduled sampling, then reinforcement against the pytest referee, which is RL with verifiable rewards in its strictest form; recent single-GPU RLVR results [8] make that run feasible on this hardware.

## 7. Limitations

The evidence is limited to one trunk (Qwen2.5-Coder-1.5B), one codec, and one corpus build; rollout and decode diagnostics use n=64 held-out episodes and the perturbation study n=32 windows per setting, so single-position counts carry binomial uncertainty of roughly +/-6 points at 95% confidence. Training results are single-run, without seed variance. The content re-score of pl001 is derived from the stored evaluation and chronicle rather than re-executed for this report. The retrain terminated at evaluation 3 under its registered criteria; its table reports the completed values. Nothing here extrapolates to the 7B+ scale at which the paradigm is published.

## 8. Reproducibility

Repository: github.com/hr1juldey/Chintak. Every number in this report is a value in one of the following artifacts, all committed:

```
Table 7: artifact index.
claim                                              artifact
pl001 metrics (62.47 / 75.39 / 3.01 / 8.0 / 1/1778) results/g1c_nib_train_pl001.json
content re-score (37.4) and mask audit             docs/chronicle/007-the-door.md
rollout study (58/64, histogram, survival)         results/rollout_diag.json
perturbation study (1.3 / 2.6 / 13.6)              results/perturb_diag.json
decode regimes (0.43 / 5.62 / 9.38 / 25.0)         results/decode_sweep.json
AR control (4.19, 61/64)                           results/ar_control_diag.json
oracle bound (0.71x)                               results/oracle_diag.json
retrain evaluations (Table 6)                      results/pl003_eval_history.jsonl
corpus construction                                results/overnight_report.md,
                                                   docs/chronicle/003-005
figure generation (prints every plotted value)     scripts/discord_figs.py
```

## 9. References

[1] H. Kumbong, I. S. Khare, et al. Next Concept Modeling. arXiv:2610.14162.
[2] S. Gong et al. DiffuCoder. ICLR 2026.
[3] S. Nie et al. LLaDA. arXiv:2502.09992.
[4] A. Gupta, N. Mishra, et al. SpecRef. arXiv:2606.27474.
[5] M. A. Merrill, I. Bercovich, et al. Terminal-Bench. arXiv:2601.11868.
[6] J. Yang et al. SWE-bench. arXiv:2310.06770.
[7] NVIDIA Nemotron Labs. Dory1.0-4B. arXiv:2611.03998.
[8] PocketRL: Training a 7B Language Model with Reinforcement Learning on One RTX 5090. arXiv:2611.37942.
