# NCM attribution: what proves that the concept layer is the part that helps

2026-12-05. Owner's question after the call with Aryan: with a frozen body, a writer and NCM in
the middle, what measurable thing shows that any gain comes from NCM and not from extra training,
a bigger head, or memorised data? Research only. Nothing here is started.

How each claim is known: [paper] read in the source; [measured] our own run; [hypothesis] to test.

## 1. Why the writer cannot write today [measured]

- The only writer built so far was for codebook v1 (48-token windows, 9 levels, 200 codes). On
  2026-12-03 it scored 0 of 64 script tasks, 20 and 45 on text, 84 and 83 on tool tasks.
- No writer exists for codebook v2. The plan puts it after the dictionary.
- The dictionary sets a hard ceiling. Codebook v2 at 11:40 on 2026-12-05: 81.4 percent of Python
  tokens right, 1.7 percent of pages exact (4 of 230, some of them not code), real code pages about 0.
- [paper] The NCM codec family is weakest on exact strings. Issue 17 of the NCM repository: pipe and
  JSON-like targets survive the round trip 8 percent of the time against 99.9 for prose. Paper,
  Section 2: "a single token error can alter meaning, prevent code from running."
- Consequence: a writer on top of a lossy dictionary cannot beat the dictionary. The ceiling must be
  measured before any writer is trained (section 3, L0).

## 2. How the writer is trained (plan, not started)

1. Freeze one codebook version. A writer cannot learn a dictionary that keeps changing.
2. Borrow weights, owner's decision: the writer starts from the body's top layers. Its output layer
   is a tied distance classifier over the codebook [paper: `_TiedCodebookHead`].
3. A separate study read on 2026-12-04 and not re-read today ("Dead Weights") found that a head
   which bypasses the body's LM head loses the body's output prior. To re-verify before relying on it.
4. Objective [paper]: given the codes of the context pages, predict the codes of the next page one
   level at a time, all codes of a level in parallel. Training is one forward pass over all levels,
   teacher forced, cross-entropy over codes.
5. Conditioning [paper, Fig. 13 and the repository]: corrupt the conditioning with mean 0.5,
   decreasing over levels; at inference use soft expected embeddings at coarse levels.
6. [hypothesis] Then feed the writer its own codes back, from mild to heavy corruption, so it learns
   to repair its own mistakes.
7. Then the edit task: issue text plus old file to new file, judged by fail-to-pass tests.

## 3. The measurement ladder

| Level | What is measured | Needs a writer | What it tells |
|---|---|---|---|
| L0 | Round trip of the reference solution: encode, decode, run its tests | no | the ceiling any writer can reach on this codebook |
| L1 | Code accuracy per level, teacher forced | yes | where in the hierarchy the writer fails |
| L2 | Prompt to writer to readout to code, run tests | yes | the claim itself |

L0 is cheap and decisive: about a hundred HumanEval+ reference solutions that fit one page, pushed
through the codebook from an hourly checkpoint, on CPU, read only. If L0 is low, no writer can be
good, and the fix is in the dictionary (an exact last level), not in the writer.

## 4. The arms: what is compared with what

Every arm has the same frozen body, the same training files, the same number of training tokens and
the same evaluation. The concept layer is the only difference between A1 and A2.

- A0. The body alone, with its own head, as shipped. The reference line.
- A1. A head of the same size and the same training, with no concept layer. The control.
- A2. Ours: body, concept codes, writer, readout.
- A2'. A2 with an exact last level (raw token ids), if L0 shows the lossy ceiling matters.
- A3. A2 decoded level by level but code by code, to isolate what parallel writing buys.

Attribution is A2 minus A1. A2 minus A0 is the product number, not the proof.

## 5. The benchmarks, fixed before any training

| Purpose | Benchmark | Metric | Why it is trusted |
|---|---|---|---|
| Function from a description | HumanEval+ and MBPP+ (EvalPlus) | pass@1, pass@10 | [paper] the original tests are thin: with about 80 times more tests, models lost 10 to 29 points |
| Harder, unseen problems | LiveCodeBench, problems dated after the cutoff | pass@1 | [paper] every problem carries a release date, so unseen means unseen |
| Edits, the goal of the project | SWE-rebench V2, Python tasks, split by repository | resolved rate | fresh pull requests, tests decide |
| Speed | the same card, the same prompts | forward passes per page, tokens a second, quality at equal time | [paper] NCM never claimed a speed win; we measure instead of assume |
| Learning | all of the above against training tokens | pass@1 per billion tokens | shows whether the concept layer learns faster per token |

## 6. Rules that keep the comparison honest

1. Same body, data, token budget and decoding budget for every arm.
2. Test tasks are never trained on. Split by repository. Date window after the cutoff.
3. Contamination scan: 13-gram overlap between test texts and the training corpus.
4. Three seeds per arm. Mean and spread. Paired bootstrap on per-task outcomes.
5. The threshold is written down before training. NCM counts as helping when A2 minus A1 is at
   least the agreed points with the interval excluding zero, or when quality is equal with at least
   1.5 times fewer forward passes.
6. Early stopping on a validation split that is not the test split.
7. Training data repeats stay under four epochs. [paper, Muennighoff et al.] up to four epochs of
   repeats are nearly as good as fresh data, after that returns decay. Today's Rust repeats, two to
   three passes, are inside that range.
8. Loss is never the evidence. Only executed tasks are. [paper, issue 16 of the NCM repository]
   codebook restarts made reconstruction and utilisation great and generation worse.

## 7. Where NCM should be expected to win, and where not

[paper, Tables 2 and 3, equal size] Sudoku: NCM 99.5 against AR 14.6. Summarisation ROUGE-L: 28.0
against 24.4. Translation BLEU: 22.6 against 25.2. The advantage depends on the task: structure and
constraints help, local left-to-right work does not.

[hypothesis] For code: edits in several places that must stay consistent, infilling, renames and
refactors across a file. A plain function from a docstring is the AR home ground: expect a tie or a
loss there.

So the claim to test is narrow: better on structured edits at equal budget, equal elsewhere, with
fewer sequential steps. Not "a better coder".

## 8. How others justified a new component

- NCM: an equal-size AR transformer trained from scratch on the same data, on three tasks, with the
  losses stated where AR won.
- DiffuCoder: compared against its own autoregressive starting model, Qwen2.5-Coder-7B (HumanEval
  67.1 against 61.6) after 130 billion code tokens, plus two new behaviour measures.
- Dream-Coder: 21.4 percent pass@1 on LiveCodeBench, plus three generation patterns its training
  produces on its own, plus released recipes.
- EvalPlus, LiveCodeBench, Muennighoff: method papers that earned their place by showing that the
  old measurement was wrong (weak tests, contamination, repeated data).
- Common shape: one control that differs in a single thing, one held-out execution benchmark, one
  number that would have failed if the idea were wrong.

## 9. Not measured yet

- L0 on any codebook v2 checkpoint.
- Whether Qwen3.6 tokenises our pages to the same token ids as Qwen2.5-Coder.
- Whether an exact last level can be added to codebook v2 without retraining it.
- The writer's own numbers, all of them.
- The "Dead Weights" finding, to be re-read from its source.
