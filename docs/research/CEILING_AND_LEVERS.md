# The ceiling on exact code, and what could break it

Written Saturday 5 December 2026, 17:40 IST, for the owner's question: prose comes back 99.9 percent
whole through the NCM codec and JSON-like text 8 percent; how did normal language models get past
that, and can we. Everything here is either a cited fact, a number from our own files, or a design
that has not been measured. The three kinds are labelled.

## 1. What the 7 to 9 percent measures

- It is the share of whole 1,024-token sequences that survive a round trip: page in, codes, page
  out, every token equal. Source: issue 17 of the NCM repository, quoted in
  `NCM_ATTRIBUTION_PROTOCOL.md`.
- Turned into a per-token rate it is 99.75 percent (0.08 to the power 1/1024). Prose at 99.9 percent
  whole is 99.90 percent per token. Computed.
- Our codebook v1 stopped at 99.74 percent tokens right on its own validation pages. At that rate a
  1,024-token page survives 6.95 times in 100. Computed, assuming errors fall at random.
- Where our v2 loses today: nine of ten wrong tokens are names. Progress tracker, section 18.

So the ceiling is not "code is hard to understand". It is "rare names are hard to store exactly in a
finite dictionary". Prose wins because prose repeats; identifiers do not.

## 2. Why normal language models never met this ceiling

They never took this test. Three differences, all documented:

1. **No bottleneck between decision and output.** A language model writes one token at a time, each
   conditioned on everything before it. There is no dictionary in between that must carry the name.
2. **Judged by running, with retries.** Codex, 2021 (Chen et al.): GPT-3, trained on text, solved
   about 0 of HumanEval. After 100 billion tokens of Python, Codex-12B solved 28.8 percent with one
   try and 72.3 percent with 100 tries and the unit tests as the judge. The retry loop was part of
   the result from the first day.
3. **Enormous code data.** Qwen2.5-Coder was trained on over 5.5 trillion tokens (technical report,
   arXiv 2409.12186). The NCM paper's tokenizer saw 61.7 billion. Our dictionary has seen 0.66 billion.

At today's speed, 11,000 tokens a second, 61.7 billion tokens is about 65 days on this card. Computed.

## 3. Two different ceilings in our case

- **Ceiling A, the dictionary's exactness.** More tokens moves us toward the paper's level, which is
  the same ceiling. A bigger codebook (8,192 or 16,384 codes per level against our 4,096) might raise
  it: the paper used 8,192 for its one-billion-token language model, and we have no measurement for
  code. A bet, not a fact. It needs a second card, because it is a new dictionary, not a patch.
- **Ceiling B, the rule that the whole page must come back exact from the dictionary alone.** This
  rule is ours, not nature's. The product never needs it: an edit needs the changed lines right, and
  the rest of the file is copied by engineering.

Ceiling B is the one worth breaking.

## 4. Three ways to break ceiling B (designs, none measured)

1. **A last token pass by the body.** The frozen body reads the dictionary's page and corrects the
   few wrong names through its own output layer, like a spell-checker for code. It follows the
   owner's borrowed-body decision and the lesson never to bypass the body's output layer.
2. **A way out for names.** Where the readout is unsure, the writer writes that one token through
   the body's output layer instead of a code. Nine of ten errors are names, so this aims at the leak.
3. **The execution loop.** Run the tests. If they fail, show the failure and write the codes again.
   This is the lever that took Codex from 29 to 72. It needs the writer first.

What these do not fix: a writer that cannot choose good codes at all. The v1 head solved 0 of 9 exam
tasks. That risk is separate and still unmeasured for codebook v2.

## 5. The situation in one line

The dictionary does not have to be perfect. It has to be good enough that the body and the tests can
finish the job. The next measurement should say exactly that: known-good solutions through the
dictionary, then the body's correction pass, then the tests. That is step L0 of
`NCM_ATTRIBUTION_PROTOCOL.md`, with one correction pass added.

## 6. The correction loop (owner's idea, Saturday 5 December 2026, 17:50 IST)

The owner asked for a system like exception handling in a program: if a name is wrong, loop through
a looped transformer, get it corrected, project again, and give output only when everything is
right. His ruler of 4 December already allows this: it measures the end state of a fix, not what the
dictionary alone produces.

The loop, cheapest check first:

1. **Write.** The writer writes the codes; the readout projects the page.
2. **Check.** a. The readout's own doubt at each position, already computed. b. The frozen body
   scores each name; a name it finds very unlikely is a suspect. One body pass. c. A linter:
   undefined names, milliseconds. d. The tests: run them, the final judge.
3. **Repair.** Only suspect positions are rewritten, through the body's own output layer. Nothing
   else is touched.
4. **Loop** back to the check. Stop when clean or after a fixed number of rounds.
5. **Otherwise** say so and mark the positions. Never guess silently.

Two loops nest: the paper's writer loops over the 32 levels; this loop goes around that, over
corrections.

The danger, from the same ruler: a repair that touches a right token is a corruption. So the loop
needs a measured false-alarm rate, and the number to beat is "right tokens broken per wrong token
fixed".

Exists today: the readout with its confidence, the frozen body, free linters, SWE-rebench tests.
Missing: the writer, the repair step, and every measurement of it. The first measurement needs no
graphics card: take today's readout pages, let the body rescore each position, count wrong-to-right
and right-to-wrong. About an hour on the processor. Not started; owner's word.

## 7. A stale clock in the MLflow page (found 17:50 IST, fixed 17:57 IST)

The run page showed 11.67 hours. Each stop closes the run and stamps an end time; the resume at 11:42
reopened the same run and kept logging into it, but the old end time stayed. True elapsed at 17:49:
17.8 hours. The page's own code shows a duration only when both times exist, so an empty end time
would have shown a blank, not a live number. Fix, at the owner's request: the end time of the one
running row was moved to "now" (a verified copy of the database taken first, the file held for
4 milliseconds, the trainer kept writing). `scripts/mlflow_clock.py`, run by cron every five minutes,
keeps doing that for any running run whose end time is more than four minutes old, and never touches
a finished run. Three tests in `tests/test_mlflow_clock.py`.
