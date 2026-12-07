# 05z. CEILING_AND_LEVERS.md (108 ln, 5 Dec 2026 17:40) and CODEBOOK_LEVEL_ANALYSIS.md (217 ln, 6 Dec 2026 01:10), first-hand

## CEILING_AND_LEVERS (line refs = the file)
- What the 7 to 9 percent measures (L8-20): the share of whole 1,024-token sequences that survive a round
  trip through the NCM codec (issue 17 of the NCM repository); per token 99.75%. Prose at 99.9% whole is
  99.90% a token. Our v1 stopped at 99.74% tokens right: 6.95 pages in 100 survive. "So the ceiling is not
  'code is hard to understand'. It is 'rare names are hard to store exactly in a finite dictionary'. Prose
  wins because prose repeats; identifiers do not." Nine of ten wrong tokens are names.
- Why normal language models never met it (L22-35): (1) no bottleneck between decision and output; (2) judged
  by running, with retries: Codex-12B solved 28.8% of HumanEval in one try and 72.3% with 100 tries and the
  unit tests as judge; (3) enormous code data: Qwen2.5-Coder over 5.5 trillion tokens, the NCM tokenizer
  61.7 billion, ours 0.66 billion at the time (61.7 billion is about 65 days at 11,000 tokens a second).
- Two ceilings (L37-47): A, the dictionary's exactness (more tokens, or a bigger codebook: a bet); B, "the
  rule that the whole page must come back exact from the dictionary alone. This rule is ours, not nature's.
  The product never needs it: an edit needs the changed lines right, and the rest of the file is copied by
  engineering." "Ceiling B is the one worth breaking."
- Three ways to break ceiling B, designs, none measured (L49-60): 1. a LAST TOKEN PASS by the body ("like a
  spell-checker for code"); 2. A WAY OUT FOR NAMES: where the readout is unsure, that one token is written
  through the body's own output layer instead of a code; 3. THE EXECUTION LOOP: run the tests; if they
  fail, show the failure and write the codes again ("the lever that took Codex from 29 to 72").
- In one line (L62-67): "The dictionary does not have to be perfect. It has to be good enough that the body
  and the tests can finish the job."
- 6. The correction loop, the owner's idea of Saturday 5 December 17:50 (L69-97): "a system like exception
  handling in a program: if a name is wrong, loop through a looped transformer, get it corrected, project
  again, and give output only when everything is right."
  1. Write: the writer writes the codes; the readout projects the page.
  2. Check, cheapest first: a. the readout's own doubt at each position; b. the frozen body scores each
     name (one body pass); c. a linter for undefined names (milliseconds); d. the tests (the final judge).
  3. Repair: only suspect positions are rewritten, through the body's own output layer. Nothing else moves.
  4. Loop back to the check. Stop when clean or after a fixed number of rounds.
  5. Otherwise say so and mark the positions. Never guess silently.
  "Two loops nest: the paper's writer loops over the 32 levels; this loop goes around that, over
  corrections." The danger: "a repair that touches a right token is a corruption"; the number to beat is
  "right tokens broken per wrong token fixed".

## CODEBOOK_LEVEL_ANALYSIS (line refs = the file; measured on checkpoint 106,705, processor only)
- The pull in our code (L10-29): the push reaches the encoder through the straight-through line; the band
  adds beta * mean((z_hat_i - z)^2) at EVERY level with the same coefficient beta / 32 (beta = 0.25); each
  code is the running mean of the vectors that chose it, memory 100 calls (decay 0.99) = 3.1 updates.
- What the levels carry (L31-53): level 1 (1 code) carries 27.7% of the page's encoder energy; levels 2 to
  8 (18 codes) 0.5%; levels 9 to 24 (831 codes) 4.2%; levels 25 to 31 (3,234 codes) 20.9%; level 32 (1,024
  codes) 23.3%. Tokens right lost if switched off: levels 2 to 8 0.04 points, 9 to 24 0.84, 25 to 31
  14.45. "The 23 middle levels take 76.7 percent of the band and carry 4.7 percent of the energy, worth
  0.9 points of tokens right. The 8 fine levels take 19.9 percent of the band and carry 44.2 percent, worth
  about 15 points."
- Forces on the encoder (L55-65): push 0.040 to 0.052, band 0.00063: "64 to 83 times weaker than the push,
  and slightly opposed to it"; equal strength would need beta 16 to 21.
- A faster dictionary would not help (L67-84): one k-means step per level leaves the final unexplained energy
  worse (24.58 against 21.66%): "the EMA dictionary already holds the encoder's information about as well
  as 4,096 codes a level can; the mismatch there is the capacity of the codebook, not lag."
- The arms (L95-106): control +0.160 exam and +0.0057 drift; freeze +0.112 and -0.0009; pull 8 +0.157 and
  +0.0017. The fixed rule (cut three quarters of the drift) chose freeze.
- 10 to 11 (L139-217): proportional pull raises the drift reading at twice the control's rate but improves
  the final reconstruction most; "uniform plus a proportional extra" is the shape it suggests. The blend
  test: the fine-only arm (pull 20 on levels 25 to 32) at 72 updates passes all three lines (reading falls,
  leftover falls 0.25 points, exam rises in all three languages: Python +0.076, C +0.129, Rust +0.054).
  "Without a strong pull on level 1 the short arms gain little: level 1's pull looks like the fast
  ingredient and the fine levels' pull like the slow one."
- The dictionary is the limit (L204-208): tokens right through the raw encoder rose 1.8 to 3.1 points in 11
  hours, through the codes 0.1 to 1.05; the gap between what the encoder carries and what the codes carry
  grew: "the dictionary is the limit, measured, not guessed."

## For the architecture page
- The owner's correction loop is the second of the two nested loops the inference animation must show: the
  level loop (one pass a level) inside the correction loop (write, check by doubt, body, linter, tests,
  repair suspects only, again; never guess silently).
- Level 1 is one code for the whole page and carries 27.7% of the energy: a true "gist". The fine levels
  carry the page's detail: the pyramid is "blurred copy -> sharp page", not "plan -> detail".
- The codebook's ceiling is a capacity limit on names; the proposal must route names through the body where
  the readout is unsure (a way out for names), not hope for a perfect dictionary.
