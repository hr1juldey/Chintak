# LFM3 technical report: what it says about building a code writer

Source: the LFM3 technical report (arXiv 2612.00514v1, Liquid AI, 30 November 2026, 88 pages).
Written for: Chintak's writer (a frozen Qwen2.5-Coder-1.5B body, a rank-64 LoRA and a code head,
which must write the codebook's codes level by level).

This is my own words. The paper's text is not reproduced; its numbers are cited by table.
The paper itself stays on disk (`cache/papers/`, not in git).

## 0. How it was read

1. First read: straight through, notes pinned to text line numbers.
2. Second read: confirm or correct every fact; pull the method out in order.
3. Printed pages: the tables and equations that would be quoted, read through a vision tool.
4. Third read: a fact ledger, one line per number with its line.
5. Fourth read: the row-preserving text extraction, adversarial. For each takeaway: the lines
   that carry it, and what the paper does not show.

Rules that were kept:
- A table is read from rows, never from the column-by-column print.
- Every number is checked against the text layer. On a difference the text layer wins.
- No number is taken from a shrunk page with my own eyes (three were wrong that way; see 11).

## 1. What the paper is

1. Six models of about 2 billion parameters, all grown from one backbone.
2. The six: a text model (1.73B), a vision model (1.92B), an audio and speech model (2B),
   an audio-visual model (2.17B), and two "decision" models (1.92B and 2.17B).
3. The backbone saw 22 trillion tokens. The text model has a 256K context.
4. The weights are open (LFM Open License v1.0).
5. The backbone is 24 layers: 13 gated short convolutions, 5 sliding-window attention layers
   (window 256), 6 global attention layers. Only a quarter of the layers keep a growing cache.
6. A decision model answers a named question from a state in ONE forward pass, with
   probabilities and no token generation. The paper says plainly: not meant for chat, and not
   recommended for agentic coding or multi-step reasoning.

## 2. How they build: a search with a hard budget

```
  candidate designs
        |
        v
  compile each one to the devices it must run on
        |
        v
  measure speed and peak memory        <-- a number, on the real device
        |
        v
  drop the ones over budget
        |
        v
  train the rest at SMALL scale         <-- cheap, same recipe
        |
        v
  score downstream, keep the best, change the design, go round again
```

The lesson is the order: measure the cheap number first, spend the big training only on what
survived, and always with a score at the end.

## 3. The text model's training line, printed whole

Four stages. Each row is the checkpoint handed to the next stage.

```
  base -> supervised -> mixed RL -> distillation from teachers -> agentic RL -> released
```

Average over 29 scores (Table 12 and Table 33):

```
  supervised             30.08
  mixed RL               43.37
  distillation           46.69
  agentic RL             49.37
```

What each stage is:
1. Supervised: two phases. First broad (1.31 trillion tokens), then a small clean mix.
2. Mixed RL: single-turn tasks from 11 domains, each with its own automatic checker.
3. Distillation: the student writes, then matches a specialist teacher's token distribution.
   Six teachers, each trained with RL from the mixed-RL checkpoint. No task reward in this stage.
4. Agentic RL: multi-turn environments, one reward for the whole episode.

Three things the full rows show that the averages hide:

A. A stage can also LOWER a score.

```
                             supervised  mixed RL  distill  agentic
  hard programming contests     12.58      6.29     30.54    31.74
  long-document reading         47.77     60.55     67.47    65.56
```

Mixed RL halved the contest score. Distillation repaired it. The last stage took 1.9 off
long-document reading. They print it, so it can be seen.

B. A score travels with a length.

```
  mean response length, one math exam   12,254 -> 12,498 -> 20,439 -> 19,619 tokens
  score on that exam                     41.33 -> 50.89 -> 69.67 -> 73.67
```

Distillation made answers about 30 percent longer (the student copies its math teacher's longer
reasoning). Mixed RL made them about 10 percent shorter (it paid a small bonus for brevity).

C. What distillation gave (Table 11), student against its teacher:

```
  tool use          65.12 -> 70.40   (teacher 69.16)
  code              39.34 -> 50.59   (teacher 51.12)
  math              70.45 -> 75.24   (teacher 75.60)
  long context      56.38 -> 60.90   (teacher 64.02)
  agentic work      49.40 -> 53.97   (teacher 54.53)
  office workflows  14.18 -> 26.66   (teacher 26.04)
```

## 4. The findings that bear on a code writer

Each one is graded:
- PROVEN THERE: their own table shows it.
- PRACTICE THERE: they did it, with no side-by-side comparison.
- HYPOTHESIS: my link to our case, not tested anywhere.

### 4.1 A code system must be judged by a predictor trained on it. PROVEN THERE

Their speech codec splits one 80 ms frame into 12 codes. The codebooks are flat: 12 parallel
groups, 2,016 values each, no depth order.

It rebuilds speech WORSE than the best rival (Table 52, LibriSpeech test-clean):
speech quality 2.640 against 2.942; character error 0.89 against 0.76. The rival is best on
seven of eight test sets.

It generates speech BEST (Table 7). Each speech model: the same 1.7B backbone plus a six-layer
decoder; the same 101,000 hours; the same 350,000 steps; identical batches and ordering; scored
under three generation seeds; then repeated with a second backbone, with the same result.

```
  test set          flat codec          residual design it replaced
                    score  error        score  error
  LibriSpeech EN     3.31    3.15        2.89    6.27
  Seed-TTS EN        3.39    3.50        2.98    6.15
  Seed-TTS ZH        3.01    1.19        2.53    2.12
  FLEURS DE          3.20    5.30        2.78    6.14
  FLEURS FR          3.12    6.91        2.67    8.73
  FLEURS ZH          3.02    8.82        2.53    8.35
  FLEURS JA          3.05    7.29        2.49    6.27
  FLEURS KO          2.97    8.36        2.54    9.81
```

The residual design was compared with 12 of its 32 codebooks, with its first codebook upweighted.

Their sentence: a faithful reconstruction does not guarantee that a language model can easily
predict a codec's tokens.

How the codes are predicted: a model is trained by HIDING a random subset of codes and making
it recover them. At use, all codes of a frame start hidden; three passes fill them, four
positions a pass, and each pass sees what the earlier passes wrote.

Why they left the residual design: speed. A serial decoder would need 12 steps per frame.
The paper does NOT say the residual design is harder to learn.

### 4.2 Print every stage whole, gains and losses. PROVEN THERE

Section 3, part A. One table, every stage in a row, the same benchmarks each time.

### 4.3 A gain can live in one mode only. PROVEN THERE

The vision model, same checkpoints, with and without a reasoning mode (Tables 44 to 46):

```
                         mid-training   supervised   RL + distilled
  with reasoning              60.1          67.6         71.4
  without reasoning           60.1          60.9         62.1
```

Without the reasoning mode: perception is flat (68.8, 69.0, 68.9) and embodied reasoning goes
DOWN (63.8, 56.9, 57.9). The paper's own conclusion: most of the post-training gain comes
through reasoning.

### 4.4 A fix has a dose. PROVEN THERE (one stop point), PRACTICE (the ramps)

1. Loop removal: looping answers fell from 20.5 percent to 0.4 percent. Training was stopped
   once the preferred tokens won on 35 percent of the pairs, because training past that point
   made the model loop MORE.
2. The brevity bonus starts at step 400, and its weight is ramped from 0 to 0.02 over 100 steps.
3. One average answer on a hard math exam fell from 31,561 to 12,254 tokens.

### 4.5 Dense output: all weights. Text output: a small adapter. PRACTICE THERE

Three robot models from one vision-language checkpoint (Table 29, Appendix I). The authors call
this section case studies, not controlled benchmarks, with one training configuration each.

```
  model        output per step          what was trained        examples   time
  planner      a thought + one call     LoRA, rank 32           18,300     n/a
  navigator    5 tokens                 all weights + new ones  75,000     380 ms
  arm          8 x 32 numbers           all weights + 45M head  436,000    49 ms
```

1. The planner reached 92 percent of its scripted teacher on held-out tasks, 88 percent on an
   arm it never saw.
2. The navigator decides in five tokens: a first cell to reach, a destination cell, and three
   residual codes that decode to ten waypoints (each codebook 256 rows by 30 columns). The
   tokens sit in unused vocabulary rows; no layer is added.
3. The navigator: 2.8 million decisions, 72 GPU-hours, general data mixed in at 22 percent.
   Success 53.1 percent against 44.9 for a 4B reference model, under a strict protocol (no
   sliding along walls, stop only on the agent's own decision). The paper says this setting
   describes their model and does not rank the two.
4. A better label-maker was worth 11.5 points on one navigation benchmark and nothing on another.
5. This interface is not theirs: they adopted the LightNav-0 interface and fitted their own
   codebooks.

### 4.6 A loop that gets new information, and a watcher that stops it. PRACTICE + ONE MEASUREMENT

```
   instruction
       |
       v
  +---------+    one thought    +----------+   status, checks,
  | look    |------------------>| one call |---- new image -----+
  | image   |<------------------| per turn |                    |
  +---------+      turn k+1     +----------+                    |
       ^                                                   executes in
       |___________________________________________________ the world
                                                             |
   while a skill runs: frames at 2.5 per second -> a small watcher
   "is it going as planned?"  no  ->  cancel, and the planner decides again
```

1. Every turn brings something the planner did not have: a new image and a result with checks.
2. The watcher is a rank-64 adapter on a decision model. 43,700 rows, labelled automatically by
   the simulator. 0.2 GPU-hours. Threshold 0.8, chosen on held-out episodes.
3. With the watcher, success on disturbed episodes went from 8 of 20 to 18 of 20, and from
   3 of 18 to 13 of 18.
4. In the main evaluation the planner was given a simpler signal: a holding flag that turns on
   when the gripper is told to close but its fingers stall open.
5. The paper has no loop that reads the same input twice. That case is not tested there.

### 4.7 Small rules, each stated in the paper

1. All RL stages use one objective; a stage differs by which components are switched on.
2. A new part is warmed up alone on its own data before all weights are trained together.
3. Single-modality data does not teach combinations of modalities (they had to build
   cross-modal data for the omni model).
4. Prompts are filtered for correctness before RL; reward functions were revised when wrong.
5. An environment only adds training data. Rollouts are a large part of the cost.
6. Teachers trained with RL only were more stable than SFT followed by RL.
7. Specialists beat one combined model on its own field; the combined model wins across fields.

## 5. Their code system beside ours

```
  THEIRS                                OURS (codebook 2.0)
  12 codes per 80 ms frame              48 levels per page
  12 parallel groups, flat              strictly residual: level k sits on 1..k-1
  2,016 values per code                 4,096 values per code
  a few codes a step                    21,493 code positions on a full page:
                                          1,668 in levels 1 to 27
                                          419, 524, 655, 819 in levels 28 to 31
                                          1,024 in each of the top 17 levels
  predictor: 1.7B + 6-layer decoder,    predictor: frozen 1.5B body + LoRA 64 + head
    all of it trained                     = 80,347,136 trained parameters
  chosen by: a predictor trained on it   chosen by: rebuilding the page (99.3 percent)
```

What is measured on our side:
1. Rebuilding: the codebook rebuilds its exams at 99.30, 98.69 and 99.67 percent.
2. Writing: the writer's own codes equal the codebook's on 5.5 of 100 (5.494 percent at step
   10,000 of the control run, `runs/checks/control2/judge.jsonl`).
3. Given: with the true codes below, level 32 is read at 85.43; from its own codes, 56.35
   (map of 9 December), and 50.33 in the leg's last reading.
4. Standing on its own codes for 500 steps of lessons: free writing 23.19 against 21.29, a weak
   rise (chronicle 018).

HYPOTHESIS (not in the paper, not tested here): our deep code system is harder to write than a
flat one. The paper left the residual design for speed, not for learning.

## 6. Their loop beside ours

```
  THEIRS                                 OURS (the judge's walk)
  write one call                         write level 28..40, each on its own codes
  look at something NEW                  look at the same page
  a result with checks                   nothing new
  a watcher can cancel and re-plan       no watcher
  8/20 -> 18/20 disturbed                21.47 -> 21.50 in four rounds (flat)
```

Measured on our side:
1. Level 32 is right on 50.33 percent from its own codes. The levels above stand on it.
2. Four rounds of rewriting the same levels with the same input: 21.47, 21.48, 21.48, 21.50.
3. Tries move the number; nothing can pick the good try. The plain body writing text, 25 tries:
   26.45 against 20.99 for one try, blind pick 0.80 under. The writer through codes, gentle
   draw: 23.96 against 20.28, blind pick 20.77 (chronicle 017). The gain exists, the chooser
   does not.

HYPOTHESIS: a rewrite helps only when something new enters (a verdict, a redone level, new input).
Their loop has that by construction. Ours has none of it.

## 7. What it means for us, ranked by how well it is evidenced

1. Test the code system by training a predictor on it. PROVEN THERE.
   Their number: the worse rebuilder generated best (3.31 against 2.89 quality).
   Our number: chosen for 99.3 rebuilding; writes 5.5 of 100.
   Gap: our codebook never sat the exam that decides their choice.

2. Read every stage whole, and read the losses. PROVEN THERE.
   Their number: one stage halved a score (12.58 to 6.29) and the table shows it.
   Our number: the control's free writing 21.29, 19.78, 21.00, 20.28 over 3,000 steps.
   Gap: we read gains; a stage that lowers something is not printed beside it.

3. Ask of every gain which mode it lives in. PROVEN THERE.
   Their number: with the mode off, 60.1 to 62.1.
   Our number: one try 20.28, best of the tries 23.96, blind pick 20.77.
   Gap: our gain lives in a mode we cannot switch on.

4. Ramp a new term in, and stop it at a measured dose. PROVEN THERE.
   Their number: stopped at 35 percent; ramp over 100 steps.
   Our number: weight 1.0 fell 8.16 points; 0.5 rose 2.51; 0.25 rose 3.68.
   Gap: we stepped the dose; we did not ramp it inside a run.

5. Train the code predictor by hiding codes. PRACTICE THERE (their production codec).
   Their number: 12 of 12 codes recovered from hidden; three passes.
   Our number: the lesson hides one hole in the top levels and feeds the true codes below.
   Gap: the writer never meets its own codes below except in one eighth of lessons (Check 7).

6. A cheap checker with free labels and a held-out threshold. ONE MEASUREMENT THERE.
   Their number: 0.2 GPU-hours, 43,700 rows; 8/20 to 18/20.
   Our number: level 32 at 50.33 from own codes; no per-level confidence exists.
   Gap: "own code equals the teacher's code" is a free label on every held-out page.

7. All weights for dense output. PRACTICE THERE, a case study.
   Their number: five tokens or 256 numbers a step, on 2.8 million examples.
   Our number: 21,493 positions a page through 80 million trained parameters.
   Gap: not comparable. The paper never trains a frozen trunk through an adapter to write codes.

## 8. Candidates for what to engineer next

Not a plan. Each is one decision for the owner. No code is written for any of them.

1. A learnability exam for the code system.
   What: train a small predictor on a code system at small scale, same data, same steps,
   identical batches; score how many codes it gets right. Run it on our codebook as it is.
   Why: item 1 above. It tells whether 5.5 of 100 is the code system's fault or the writer's.
   Cost: small; the proxy is not the full model.
   Pass means: the proxy writes well above 5.5, so the writer is at fault.
   Fail means: the code system itself resists prediction, and no writer recipe will fix it.

2. Hiding lessons on codes.
   What: hide a random subset of codes across the top levels; the body fills them; a few passes,
   each seeing what was written. One switch, off by default.
   Why: item 5. It makes "standing on codes already written" the ordinary lesson, not one
   eighth of them.

3. A per-level confidence read.
   What: a small readout trained on the free labels (own code equal to the teacher's or not),
   threshold chosen on held-out pages. Keep the levels it trusts; redo the rest.
   Why: items 3 and 6. It is the missing chooser, and it gives a rewrite something new to act on.

4. Ramp, do not step.
   What: any new loss term starts at zero and climbs to its dose inside the run.
   Why: item 4 and our 1.0 collapse.

5. One table for every check.
   What: every check prints the same rows as the control, with the losses.
   Why: item 2.

## 9. What the paper does not contain

1. A frozen trunk trained through an adapter to write long code sequences.
2. A side-by-side of an adapter against a full fine-tune on one dense task.
3. A loop that re-reads the same input.
4. Evidence that a residual codebook is harder to learn than a flat one (the switch was for speed).
5. A controlled benchmark for the robot models (the authors say so).

## 10. Falsifiers not yet run here

1. Item 1 of section 8: a proxy predictor on our codebook. Not built.
2. Item 2 of section 8: hiding lessons. Not built.
3. Item 3 of section 8: a per-level readout. Not built. Its labels exist on every judged page.
4. Check 7 over a longer leg: 500 steps gave a weak rise; 1,000 and more are unread.
5. The map on the leg's weights at step 10,500: not run.

## 11. Corrections made while reading

1. Three numbers of Table 29 read from a shrunk page with my own eyes were wrong:
   the arm head is 45M (I had 65M); the navigator takes 380 ms (I had 980); the arm 49 ms (40).
2. One quoted sentence had lost a word: "easily".
3. A vision tool read two cells of one share table wrong (logic 8 percent, knowledge 7 percent).
4. One cell of my stage notes (vision, supervised, no reasoning, perception: 69.0).
5. Our own count: I had told the owner "49,152 codes a page". A full page holds 21,493 code
   positions (sum of the level sizes in `runs/codec_v2/config.json`); each takes one of 4,096
   values. The wrong figure was 48 times 1,024.

## 12. Where the tables stand

1 to 5: the model list, the chosen designs, the backbone's settings, edge speed.
6 to 8: codec speed, codec generation (7), the backbone used for speech.
9: supervised training. 10: RL settings. 11: distillation against teachers. 12: all text scores.
13 to 15: vision results and edge speed. 16 to 18: audio and omni data.
19 to 28: omni, decision and quantization tables.
29 to 31: the three robot models. 32 to 34: RL data shares, per-stage scores, lengths.
35 to 41: data mixtures and settings. 42 to 46: every vision score by stage.
47 to 50: decision models, serving speed, combined against specialists.
51 to 52: the codec's build and its rebuilding scores.

## 13. Sources the paper points to, worth reading next

1. LightNav-0 (arXiv 2608.30935): the residual-code navigation interface.
2. MaskGIT (Chang and others, CVPR 2022) and MAR (Li and others, NeurIPS 2024): filling hidden codes.
3. Finite scalar quantization (Mentzer and others, ICLR 2024): flat codebooks without collapse.
4. In-place tokenizer expansion (arXiv 2607.15232): new tokens in unused vocabulary rows.
5. Nemotron-Cascade 2 (arXiv 2603.19220) and MiMo-V2-Flash (arXiv 2601.02780): distillation on
   the student's own outputs.
6. DAPO (arXiv 2503.14476): the brevity bonus and the overlong punishment.
