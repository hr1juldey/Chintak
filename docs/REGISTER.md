# THE REGISTER: every question already answered. Read it before you propose a test.

Built 13 Dec 2026 10:47 IST by `scripts/register_build.py`. Do not edit by hand:
add the line to that script and rebuild.

THE RULE (the owner, 12 Dec 2026): after any context loss, read this before designing or running any
test. A new test names the line here it is nearest to, and says why it is not that line. A test keeps
the name of its question. A reading that cannot move the product is called a side reading.

Where the names point: ONE_PAGE is `docs/design/ONE_PAGE_FOR_THE_ROAD_2026-12-11.md`; PREDICTOR_LADDER_RESULTS is `docs/research/PREDICTOR_LADDER_RESULTS_2026-12-12.md`; LEDGER is `docs/design/LEDGER_2026-12-12.md`; FAILURE_LOG is `docs/research/FAILURE_LOG.md`; CHECKPOINT is
`docs/design/CHECKPOINT_2026-12-12.md`; MORNING_REPORT_2026-12-08 is `docs/handoff/MORNING_REPORT_2026-12-08.md`.

## 1. Answered. The reader: codebook and readout

1. 26 Nov: Does the paper's model run here?
   Answer: Yes. ROUGE-L 29.58 against their 29.57.  Where: docs/gates/GATES.md
2. Nov: Does the paper's news codebook work on code?
   Answer: No. Replaced by our own.  Where: FAILURE_LOG F1
3. 3 Dec: Codebook v2 exam: code in, code back?
   Answer: Python 99.30, C 98.69, Rust 99.68 of 100 tokens exact.  Where: docs/design/CODEBOOK_V2.md
4. 4 Dec: Codebook v1 on edits: round trip and ceiling?
   Answer: 53 of 100 gold edits exact; ceiling about 90.5 with the corrected recipe.  Where: FAILURE_LOG D7, D8, D9
5. 5 Dec: What is wrong in a nearly perfect page?
   Answer: Nine of ten wrong tokens are names.  Where: docs/research/CEILING_AND_LEVERS.md
6. 11 Dec: True codes through level 32 alone, through all 40?
   Answer: 85.43 of 100 tokens; all 40 read 99.  Where: ONE_PAGE item 34
7. 11 Dec: What does one wrong sketch code cost?
   Answer: About 0.8 points. 25 wrong of 100 read 64.93.  Where: ONE_PAGE, 11 Dec 11:10

## 2. Answered. The plain text road, token by token

1. 3 Dec: A plain text model on 49 real tasks, with the verifier?
   Answer: 0 of 49 pass, both protocols. 6 of 100 outputs parse as code.  Where: memory of 3 Dec 15:20, fair LM reference
2. 4 Dec: The plain comparison baseline.
   Answer: Built. Four defects at its first launch. Its result is not in the log.  Where: FAILURE_LOG F35
3. 8 Dec: The text path, taught (T1).
   Answer: One token in five. Ruled outside the system.  Where: docs/design/LEDGER_2026-12-12.md
4. 9 Dec: The plain body alone on the judge's 256-token holes?
   Answer: 13.13 of 100. The same body through codes: 21.29.  Where: docs/research/MAP_CHECK_2026-12-09.md
5. 10 Dec: Plain body in small holes, 25 tries (Test P).
   Answer: A better draft exists on 154 of 216. It cannot pick: 36.3 against 38.6.  Where: ONE_PAGE item 7
6. 11 Dec: Plain body in 256-token holes, one try and 25 tries.
   Answer: One try 20.99 on 18 holes; best of 25: 26.45. Confidence and agreement pick nothing (20.18, 19.21).  Where: ONE_PAGE item 28
7. 11 Dec: A text draft laid under the writer?
   Answer: 11.33. Not a sketch.  Where: ONE_PAGE, 11 Dec 11:10

## 3. Answered. The writers after the codebook (each line says which writer)

8. 29 Nov: First nib, taught by SFT.
   Answer: It learned to copy. 0 of 9 tasks.  Where: FAILURE_LOG F17; chronicle 001
9. 29 Nov: Three models, three zeros.
   Answer: The harness, not the models.  Where: FAILURE_LOG F19, F20; chronicle 002
10. 4 Dec: The second design (END marker, nib head).
   Answer: Collapses of its own.  Where: FAILURE_LOG F23, F24, F25
11. 8 Dec: Soft vectors against decoded text for handing codes to the body?
   Answer: Text ahead: level 32 at 14.14 against a floor of 1.28.  Where: skill chintak-writer, rules, item 11
12. 9 Dec: Can the head hold pages it is shown?
   Answer: 8 pages after about 40 passes.  Where: docs/research/MEMORISE_CHECK_2026-12-09.md
13. 9 Dec: Writer of record, step 11,000, free writing on judge holes.
   Answer: 21.19 of 100. Gain 0.774. Level 32: 50.89.  Where: PREDICTOR_LADDER_RESULTS section 1
14. 10 Dec: The writer's own coarse codes against the teacher's.
   Answer: 5 of 100 equal.  Where: ONE_PAGE item 1
15. 10 Dec: More steps of the same lesson (the control).
   Answer: Flat: 21 to 20.  Where: ONE_PAGE item 2
16. 10 Dec: One lesson a page (Check 3).
   Answer: 21 to 23. The gate was 8 points: fail.  Where: ONE_PAGE item 3
17. 10 Dec: The sketch taught alone (Check 5).
   Answer: Fail. Free writing fell 21 to 12.  Where: ONE_PAGE item 4
18. 10 Dec: Noise on its own codes (Check 4).
   Answer: 21.29, 20.35, 19.66, 19.21: fail.  Where: ONE_PAGE item 5
19. 10 Dec: The writer draws 25 tries (Test C).
   Answer: 0 of 600 beat the first answer. Best 16.15 against 20.28.  Where: ONE_PAGE item 6
20. 11 Dec: The writer draws at 1.0, 0.75, 0.5, 0.25.
   Answer: Best of 25: 16.15, 19.74, 22.79, 23.96. A blind pick gains at most 0.49.  Where: ONE_PAGE section F
21. 11 Dec: The loop given its own last text.
   Answer: 21.47, 21.48, 21.48, 21.50: flat.  Where: ONE_PAGE, 11 Dec 11:10
22. 11 Dec: The writer's fine levels on a true sketch.
   Answer: 81.72: its finishing costs 3.71.  Where: ONE_PAGE item 34
23. 12 Dec: Small fresh nets with the coarse codes handed (r1, r1g, r1b, r2).
   Answer: No gate fired. Level 32: 47.8 to 57.3. Free writing 25.3 to 26.7. Finest four levels 0.6 to 7.3. Still rising. Taught Python pages only.  Where: PREDICTOR_LADDER_RESULTS
24. 12 Dec: B: from nothing, no true code handed (b2).
   Answer: 1.58 of 100 tokens on 48 unseen holes; 0 of 48 exact. 3.01 of 100 on 54 untaught lessons. 1,046 steps.  Where: runs/e2e/b2/summary.json
25. 12 Dec: Eight lessons shown about a hundred times (overfit1).
   Answer: Not held: loss 9.71 to 4.47; 0.99 of 100 on judge holes.  Where: runs/e2e/overfit1/summary.json
26. 12 Dec: One lesson, 300 steps (overfit2).
   Answer: Ended by hand as a repeat of the 9 Dec memorisation test. No reading.  Where: docs/design/CHECKPOINT_2026-12-12.md
27. 12 Dec: A plain text road as a new road?
   Answer: Already run: 3 Dec, 8 Dec, 11 Dec (the lines above). Not new.  Where: CHECKPOINT section F
28. 8 Dec: Holes exact by size, first sample (the writer of its first night; 16 to 256 tokens).
   Answer: 39, 25, 15, 8 and 3 of 100 holes exact. The teacher-forced rate is flat at every size (83 to 90): the fall is compounding alone. A median real edit (49 tokens): about one hole in five. Tokens right 60.7 at 16-token holes, 50.7 at 32, 34.9 at 64.  Where: MORNING_REPORT_2026-12-08 item 36
29. 8 Dec: Is the true token of a wrong hole token elsewhere on the same page? (the pointer's ceiling)
   Answer: Yes, for 81 of 100 wrong tokens. A perfect pointer lifts tokens right to about 90 at 16, 32 and 64-token holes.  Where: MORNING_REPORT_2026-12-08 item 37
30. 12 Dec: The writer that writes CODES, read by hole size (16 to 256 tokens). Gate 1 of the plan of 12 Dec.
   Answer: FAIL. Tokens right 22.14, 22.40, 21.09, 20.83, 20.85 at 16, 32, 64, 128, 256: flat, a smaller hole does not help it. The text writer of 8 Dec read 60.7, 50.7, 34.9 at 16, 32, 64. Control at 256: 20.85 against 21.19 on record.  Where: docs/research/CODES_BY_HOLE_SIZE_2026-12-12.md
31. 12 Dec: Is the fast attention kernel in use in our trainers?
   Answer: On this card (an RTX 3060, torch 2.15, CUDA 13.2) it is on by default and works: an attention of 1,024 units with its backward allocated 10 MiB. The big body's loader switches it off for the whole process (scripts/writer_exp/body.py:46), so the old writer and the body experiments ran without it. The printer loads only the codebook, so it keeps it. Whether a custom kernel helps the training is NOT answered: no profile of a printer step exists yet.  Where: docs/design/CUSTOM_KERNELS_2026-12-12.md
32. 12 Dec: Does a trainer here run the Next Concept Modeling paper's training recipe as written?
   Answer: No. The nearest has the paper's shape (built from nothing, a distance head over the frozen codebook, attention inside one level, teacher forcing, AdamW 0.9 and 0.95, clip 1.0, peak 3e-4 falling to a tenth) and none of its teaching: no code corruption, 13 levels asked (28 to 40) and only the hole's units, 3.5M or 25.8M parameters against 88 to 120M, 16,000 or 32,000 pages seen against 10.24M at the paper's smallest, 6,240 clean local pages, weight decay 0 against 0.1, no dropout against 0.1, warm-up 100 against 500 to 1,000, no compile, a hard walk against soft decisions.  Where: docs/design/PRINTER_AGAINST_THE_PAPER_2026-12-12.md
33. 3 Dec: Can this machine run a real task's tests, fail on the base code and pass on the gold fix? (our own mined tasks, not SWE-rebench)
   Answer: Yes. Verifier v10 judged 17,309 mined episodes (403 passing gold at the first 949). The judge was shown to fail on the base and pass the gold on the 49 load-bearing. A task's 16 tests ran in 51 seconds. An agent passed 1 of 5 (click 1551, 11 turns). pl006 with 4 tries: 1 of 28 parsed and passed. The agent harness gym/pi_harness holds 781 jobs of 3 and 4 Dec (glm-5.3-flash 680, nib-codes 42, dory 26, trunk-base 23). Lines 397 to 452.  Where: docs/chronicle/009-self-conditioning-judged-at-the-end.md

## 4. Answered. What the paper itself did

34. 3 Dec: What is the paper's predictor?
   Answer: No ready-made model. A small net, 88 to 120M, built from nothing, head tied to the codebook.  Where: docs/research/lit/ncm_verified_read.md
35. 12 Dec: Teaching size: the paper against ours.
   Answer: Its smallest saw 10.24 million examples; our largest 32,000. 320 times more.  Where: LEDGER section 6
36. 12 Dec: The printer on the card with the live gym: does it run end to end, and at what pace? (the smoke)
   Answer: Yes. 12 steps; an edit of its file taken at the next window; both phases entered by the door; ended complete. 1.09 pages a second at the smoke's size (8 pages an update, compile off, 85.6M parameters). At that pace the paper's smallest teaching takes 109 days, 500,000 pages 5.3 days, and our largest run so far (32,000 pages) 8 hours. Its learning numbers are no reading: 96 pages seen, the needle 0.45 to 0.79 of 100.  Where: runs/printer_smoke/summary.json
37. 12 Dec: A build green on its own tests: what do adversarial tests find on it, and do its tests catch a wrong printer?
   Answer: More than ten faults that an unattended run could have met, each fixed with its test kept (an alarm sent back to its first rung by a window without an exam; a warm-up the file named and nothing read; a metric nobody writes; a phase marked entered while its settings were refused; an example file reporting lessons it could not serve). Then five wrong copies of the printer: five of five turned tests red, the unbroken copy green first. The one copy that gives the same numbers was seen only by the two tests that watch the head's calls. The check found a fault of its own: the count of asked units was cut at every chunk's edge (4 at one chunk size, 6 at another).  Where: tests/mutation_check.py; tests/test_printer_adversarial.py
38. 12 Dec: The pace by batch, by update size and by compile (the probe on the card: the owner's 'probe 15 mins or more').
   Answer: Eight short runs at the paper's model size, the same 96 pages each. The compile is the one cheap gain: 1.2187 pages a second against 1.0488, 16 percent, no more memory, the same loss to a part in a thousand. The batch is not a lever: 12 a batch gains about one percent, 16 dies on memory at its second step, 32 at once. The update size does not change the training pace. The card's fastest matrix product measured at 22.8 to 24.8 trillion a second; a page counted at 13.13 trillion for the generator with 48 levels. So this model cannot pass 1.74 to 1.89 pages a second here, and no kernel multiplies it. At the best setting a day buys 105,296 pages, the paper's smallest teaching 97.2 days, 500,000 pages 4.75 days. Levels 33 to 48 hold three quarters of the work and none of the sketch: asked for levels 1 to 32 only, a page would cost 34 to 53 percent (an estimate: the encoder's share of a step is not measured). The reading is in the kernels note's second reading; the probe's own rows and logs are in runs/printer_probe/.  Where: docs/design/CUSTOM_KERNELS_2026-12-12.md
39. 13 Dec: Can a run start from B (the sketch alone, levels 1 to 32) and switch to A (every level) online, by its file, with no stop? (the owner, 12 Dec, 23:35)
   Answer: Yes: built, tested, and proven on the card. The setting is signals.ce_codes.top_level: 32 the sketch alone, 48 every level, not written every level (the paper's way). A phase raises it through the same door as a fix. A hand edit must go in the ENTERED phase's own table: elsewhere the door refuses it and says so, because the phase's setting would win. The exam walks every level whatever the lesson asks (the coarse levels never look at the fine ones), so the needle is one quantity on both sides. On the card, under a compiled run of 12 updates: the lesson asked levels 1 to 32, a phase's budget switched it to 48 at step 8, exit 0, card memory unchanged. B trains at 4.231 pages a second against 1.2187 for every level. In B the hole's tokens read low: the fine levels are not taught yet.  Where: tests/test_printer_integration.py

## 5. Open. Asked, never answered. A new proposal may live only here.

1. Is this method exact on code at the paper's size of teaching? Nobody has published it.
2. Several samples with the TESTS choosing, then training on the keepers (the plan's third rung): read once on 3 Dec for one plain model (pl006, 4 tries: 1 of 28 parsed and passed). Never for a writer in the system, and never with training on the keepers.
3. The SWE-rebench-V2 container set on this machine (the owner's chosen test of 5 Dec): never pulled here, and Kolkata's K1 never reported. Is it needed, now that our own 625 judged episodes are here?
4. The paper's soft blend on today's 32-level writer, read on its own. Planned in week one for the old four-level head; a reading was not found.
5. Does the paper's recipe, run as written, write the sketch of unseen code (80 of 100 codes at levels 1 to 32)? The smoke of 12 Dec gives no reading: 96 pages. At the best pace measured on this card (the probe of 12 Dec, the compile on) the paper's smallest teaching is 97 days of card, and two or three days buy 211,000 or 316,000 pages. The size and the days are the owner's to say. The owner said them (12 Dec, 23:35): one full week, B for the first two or three days, then A (configs/gym.week_2026-12-13.toml). Until that run gives a number: open.

## 6. Every failure and defect on record (from the failure log's own headings)

- F1 — News-codebook on code: the vocabulary transfer assumption
- F2 — `parse_hunks` silently dropped hunks at file boundaries (deepest bug)
- F3 — The 0.0/50 retraction chain (three bugs stacked)
- F4 — The fake capacity arm (our most instructive mistake)
- F5 — The 144M explosion, misdiagnosed for a day
- F6 — Numbers-law violations (two, both mine)
- F7 — The parse-rate ghost (noise read as signal)
- F8 — Curve fits as false confidence
- F9 — Trainer edits landed with syntax checks only (user-caught)
- F10 — Accumulation ≠ codebook fix (external review catch)
- F11 — The gate was miscalibrated from birth
- F12 — Window size inherited, never measured against the task unit
- D1 — Small-batch codebook collapse in NCM-style tokenizers
- D2 — Error mass is the rare-token tail
- D3 — Domain shift is reversed, not present
- D4 — Contamination is present but tiny
- D5 — Corpus hygiene
- D6 — Leg 2: corrected batch statistics double the codebook and add +19pt
- F14 — Successive legs overwrite the shared results filename
- F15 — GPU preflight threshold below the machine's idle baseline
- D7 — Leg 3: the corrected recipe's ceiling is ~90.5%
- D8 — Retention text-only: 53% of gold edits round-trip perfectly
- F16 — retention harness reassembly tail bug (biased D8 downward)
- D9 — full retention (Option B): gate PASS on the honest ruler; the raw
- F17 — SFT trained a copier: unshifted gold as AR input (2026-11-29)
- F19 — Task-blind trainer: instructions loaded, then dropped (2026-11-29)
- F20 — Impossible ruler: decode_exact demands 800-code perfection (2026-11-29)
- F21 — Unbounded mining clones: the disk disaster (2026-11-30)
- F22 — The freebie mask: half the exam was free points (2026-12-01)
- F23 — Nib head lost to the nearest random direction (2026-12-04)
- F24 — Embedding hub: END was 0.94 along the mean direction (2026-12-04)
- F25 — END learned, then lost every 200 steps (2026-12-04)
- F26 — Night-chain supervisor bugs found only when the stages ran (2026-12-04)
- F27 — The teacher died silently; one worker killed by a work-dir race (2026-12-04)
- F28 — A fuzzy patch doubled the key-export escaping (2026-12-04)
- F29 — Teacher-forced accuracy is not generation (2026-12-04)
- F30 — A passphrase prompt froze a worker in state T (2026-12-04)
- F31 — An agent's `git stash` reached the main repository (2026-12-04)
- F32 — One model for tool, path and text collapsed to the marginal tool (2026-12-04)
- F33 — An edit with an empty anchor reported success (2026-12-04)
- F34 — The server ran out of memory at 12k tokens: the LM head was computing logits nobody read (2026-12-04)
- F35 — The normal baseline had never run once: four defects, one of them silent (2026-12-04)

## 7. The chronicle, one line a day (its files, in order)

- 001-the-copier: We trained a model for eleven and a half hours and it looked excellent. (2026-11-28/29 · F17 in the ledger · the run: g1c-nib-1128-19)
- 002-three-zeros: The second training leg launched clean. The F17 fix was in. The loss fell (2026-11-29 · F19 and F20 in the ledger · the run: g1c-nib-11)
- 003-the-machine-that-never-stops: The third leg is training as I write this. The eval at 19:08 read (2026-11-29, evening · the commits: 954877e and after)
- 004-the-454-gigabyte-lesson: Entry 003 ended with a machine that never stops: prepare episodes on one (2026-11-30, morning · F21 in the ledger · the run: pl001, fi)
- 005-the-day-the-power-cut-twice: The same day the storage law was written, the grid did its own (2026-11-30, afternoon · the run: pl001, relaunched three tim)
- 006-the-two-curves: Run: pl001 (g1c-nib-1130-1508), 17,309 episodes, 25,963 updates, 28.1 h (Date: 2026-12-01)
- 007-the-door: Probes: divergence ledger, position-0, recovery, text decode, oracle (Date: 2026-12-01 (evening, 19:30 to 23:30))
- 008-the-gate-that-fired: ``` (pl003 killed itself at 14:54, exactly as registered.)
- 009-self-conditioning-judged-at-the-end: EVAL 4 (step 4000, eps 0.5): content 0.3601 (gate 0.36, MET) | first_code 0.0652 (gate 0.10, MISSED) (```)
- 010-the-number-was-about-the-harness: | model | how it was measured | result | what the number actually measured | (Three models, three zeros, and none of the zeros was the mod)
- 011-the-end-marker-was-never-alone: learned to behave like an agent and not to write one correct edit. The (One night, one chain, seven training runs. Six were discarde)
- 012-one-width-and-one-matrix-read-from-both-sides: file in `docs/`, the NCM paper whole, the FLUNG study, the failure ledger, (One morning was spent reading before anything was drawn: eve)
- 013-the-gate-that-said-it-had: dictionary nor the GPU. Monday night the codebook stopped at step 275,359, (The day was spent preparing, on the owner's word, what needs)
- 014-the-stop-that-was-not-a-collapse: underperform frequency-only at 2,160 lessons — text ahead on every (One evening read the probe; one night built the road. P1's t)
- 015-its-own-first-level: step 10,000, and the day was spent reading it instead of resuming it. The (The writer's first night had stopped by itself at 11:55:44, )
- 016-thirty-repeats-one-refill-and-the-rules-written-first: morning went to finding why. The control died thirty repeats in, at (Two runs stopped themselves on rows they had already served,)
- 017-the-sketch-is-the-whole-game: word: no new model code. Two teaching checks failed by their own rules. Six (One night was spent measuring with what already existed, on )
- 018-the-nineteen-were-batch-shape-and-the-leg-ran-blind: smoke crashed and was fixed. The trust rule failed at 81 of 100 and stopped (An afternoon of Check 7, the writer's own codes in its lesso)
- 019-the-loss-of-every-lesson-by-kind: writer's training loss flat: at matched difficulty the control run read (An evening of one small log. The reading after the papers ha)
- 020-the-ladder-that-answered-a-narrower-question: runs could not answer. The plan was written the night before, with its (A morning of four small runs and one question from the owner)

## 8. Every result and design page (its title)

### research/
- R/BODY_PLAN_HYBRID_NCM_LOOP_DIFFUSION.md: The body plan: hybrid agent, NCM head, looping, diffusion head
- R/CEILING_AND_LEVERS.md: The ceiling on exact code, and what could break it
- R/CODEBOOK_LEVEL_ANALYSIS.md: Codebook v2: what each of the 32 levels carries, and where the pull goes
- R/CODEBOOK_THREE_QUESTIONS.md: Codebook: three questions
- R/CODES_BY_HOLE_SIZE_2026-12-12.md: The code writer by hole size (Gate 1 of the plan of 12 Dec 2026)
- R/CURVE_FIT_TO_TUESDAY_NIGHT.md: Curve fit to Tuesday night: where exact page reconstruction is heading
- R/CURVE_FIT_WRITER_NIGHT1_2026-12-09.md: Where the first night writer is heading: the curve fit (9 December 2026)
- R/DECISION_TREES_PL003.md: DECISION TREES, pre-registered 2026-12-01 23:00
- R/DIFFUSION_GEMMA_TRAINING_2026-12-09.md: DiffusionGemma: how it is trained, and what it says about a model fed its own codes
- R/DORY_4B_BODY_ASSESSMENT.md: Dory 4B as Chintak Body — Feasibility Assessment
- R/END_PRODUCT_PATH.md: The end product, from the customer backwards: possible, and by which road
- R/EPIPLEXITY_STUDY_2026-12-11.md: Epiplexity: what it says about our data stream
- R/FAILURE_LOG.md: LNCM Failure Log — the chronicle of what we did wrong and what it taught us
- R/FLUNG_LANGUAGE_FLOW_STUDY.md: FLUNG language flow study: "Towards Training Your Language Flow Model from Scratch" (arXiv 2612.0600
- R/GENERATED_PROBLEMS_AND_JUDGES.md: Generated problems with a judge: what exists for training a code writer
- R/GOALS_AND_SEAMS_2026-12-08.md: Four questions after the writer failed: what the code and the stored papers say
- R/HYBRIDAGENT_VS_NCM.md: HybridAgent against our body problem
- R/JUMP_RESEARCH.md: JUMP_RESEARCH: techniques for the 8 -> 85 rollout jump
- R/LFM3_TECH_REPORT_STUDY_2026-12-11.md: LFM3 technical report: what it says about building a code writer
- R/LOOP_GATE_2026-12-08.md: The repair loop's gate, measured on release v2.0 (8 December 2026, 00:00 IST)
- R/MAP_CHECK_2026-12-09.md: Check 1, THE MAP: where the writing dies (9 December 2026, 19:58 to 20:25)
- R/MEMORISE_CHECK_2026-12-09.md: Check 2, memorise: can the head hold 8 pages? (9 December 2026)
- R/MOLT_STUDY.md: MoLT study — Mixture-of-Loops Transformer (arXiv:2611.34923)
- R/NCM_ATTRIBUTION_PROTOCOL.md: NCM attribution: what proves that the concept layer is the part that helps
- R/NCM_DEEP_DIVE.md: NCM deep dive: four levels, and what it changes for Chintak
- R/NCM_OUTSIDE_TESTS_VIDEO.md: NCM outside tests: one creator's DGX Spark measurements
- R/NCM_SCALE_AND_LADDER.md: NCM at function scale, and a learn-to-code ladder
- R/NEXT_ARCHITECTURE_PROPOSAL.md: 13. THE PROPOSAL, closed to the shape (owner's rule, 7 Dec 2026: "matrix dimensions have to be coher
- R/PREDICTOR_LADDER_RESULTS_2026-12-12.md: The predictor ladder: four small runs beside the writer
- R/PROMOTION_CONTRACT.md: PROMOTION CONTRACT — rung 1 → rung 2 (pre-registered 2026-11-30)
- R/RECONSTRUCTION_SAMPLES_2026_12_06.md: Reconstruction samples: the 21:23 exam of 6 December 2026 (checkpoint step 172,352)
- R/SERVING_LATENCY_SHEET.md: Serving the writer: where the time goes, and whether a custom engine is worth it
- R/SHOW_SAMPLE_READING_2026-12-09.md: What the body writes at step 10,000: the first --show sample (9 December 2026)
- R/STAGES_8_TO_10_OPERATIONAL.md: Stages 8 to 10 made operational: imperfect codes, tests as the teacher, rewards
- R/ULTRATERMINAL_STUDY.md: UltraTerminal + Inkling-2-Mini-pi-adapted study
- R/WHY_TEST_2026-12-09.md: The why test, step 10,000 (9 December 2026, 16:47)

### design/
- D/ARCHITECTURE_SURGERY.md: The surgical architecture — writer + nib (v1, 2026-11-26)
- D/AST_REPRESENTATION.md: AST representation analysis (2026-11-26) — what happens to tokens, relations, code
- D/CHECKPOINT_2026-12-12.md: CHECKPOINT: 12 Dec 2026, 18:25 IST, written before the context is cleaned
- D/CODEBOOK_V2.md: Codebook v2: design gate (one page)
- D/CUSTOM_KERNELS_2026-12-12.md: Custom kernels for the training of the codes: what is saved, and what is still to measure
- D/DATA_AND_STORAGE_PLAN.md: Data and storage plan, for codebook v2 and the runs after it
- D/E2E_NO_HELP_PLAN_2026-12-12.md: B: the end-to-end proof, nothing handed, with the instruction
- D/EDIT_ENV_SWE_REBENCH_V2.md: The edit environment: SWE-rebench V2 (owner's decision, Saturday 5 December 2026, 08:55 IST)
- D/FEEDER_INTERLEAVE.md: Plan: feed the three languages interleaved (Saturday 5 December 2026, 10:30 IST)
- D/FIRST_TESTS_ROAD2_ROAD3_PLAN_2026-12-11.md: FIRST TESTS OF ROAD 2 AND ROAD 3: THE PLAN ON PAPER
- D/GYM_DESIGN.md: Chintak gym design v0.1 — code evolution from real repos (2026-11-26)
- D/GYM_SKILL_SYSTEM.md: The Gym as a System of Skills — design from the present-day context
- D/HARNESS_CONTROL_PLANE.md: Harness control plane (2026-11-26) — external research integrated, 3060-scaled
- D/KIND_LOSS_PLAN_2026-12-11.md: Plan: the loss of every lesson, by kind
- D/LEDGER_2026-12-12.md: The ledger for the decision: planned, passed, failed, never tried
- D/NCM_HEAD_PLACEMENT.md: Placing the NCM head on a frozen body: normal LLM, looping LLM, block-diffusion LLM
- D/ONE_PAGE_FOR_THE_ROAD_2026-12-11.md: ONE PAGE FOR THE ROAD DECISION
- D/OWN_CODES_PLAN_2026-12-11.md: The writer's own codes in its lessons (Check 7, OWN): the plan
- D/PREDICTOR_LADDER_PLAN_2026-12-11.md: The Predictor Ladder: a plan
- D/PRINTER_AGAINST_THE_PAPER_2026-12-12.md: The printer against the paper: what is here, what is missing
- D/SHOW_FLAG_2026-12-09.md: The debugging flag `--show`: NCM codes as Python, C and Rust text
- D/TRAINING_PIPELINE_V2.md: Codebook v2 training pipeline
- D/WRITER_NEXT_PLAN_2026-12-08.md: The write side after probe P1 (night of 8 December 2026)
- D/WRITER_NIGHT_RUN_2026-12-09.md: The first night of the TEXT path (contract, written before anything ran; 8 December 2026, 22:30)
- D/WRITER_RECIPE_PLAN_2026-12-09.md: Writer recipe plan: a body that copies, obeys, then writes (9 December 2026)
- D/WRITE_FEED_PLAN_2026-12-08.md: The feeding pipeline for the write side (plan v2, 8 December 2026, 19:40)

### gates/
- G/GATES.md: Chintak gate ladder — the deterministic gates we must pass (v1.1)
- G/RETENTION_GATE.md: RETENTION GATE (Phase B) — pre-registered 2026-11-28 11:39 IST

### handoff/
- handoff/FAILURE_PLAN_2026-12-08.md: The failure plan (Tuesday 8 December 2026, 08:40 IST)
- handoff/KOLKATA_ARCHITECTURE_BRIEF.md: Research brief: the rest of the model (the writer and everything around it)
- handoff/KOLKATA_CODEBOOK_SPEC.md: Specification for the second codebook on the Kolkata card
- handoff/MORNING_REPORT_2026-12-08.md: Morning report, Tuesday 2026-12-08 (written overnight; the writer section is filled when the run end
- handoff/MORNING_RUNBOOK_2026-12-08.md: Morning runbook, Tuesday 2026-12-08: the stop, then the ladder without the dictionary
- handoff/PLAN_APPEND_48.md: Plan: 48 levels on the trained weights, with the fine pull at 20
- handoff/PRINTER_WEEK_2026-12-13.md: The printer's first week: B for three days, then A
- handoff/TUESDAY_NIGHT_CHECKLIST.md: Tuesday night: the stop, the reading, the hand-over
- handoff/WRITER_EXPERIMENT_V2.md: Writer experiment W1 on the 24 GB ROCm card: the operator's document
- handoff/WRITER_EXP_DESIGN.md: Writer experiment W1: design, with every shape traced to the code
- handoff/WRITER_NIGHT1_RESULT_2026-12-09.md: The writer's first night, the result (9 December 2026)


## 9. Every run folder on disk (name, date of its last write)

- runs/checks (11 Dec): control, control2, early, early_smoke, kinds1100, lottery_025, lottery_075, lottery_control, lottery_gentle, lottery_onepass, lottery_onepass_gentle, memorise, memorise45, noise, noise_smoke, onepass, onepass2, onepass2_smoke, onepass_smoke, own, own_judge10500, own_smoke, own_smoke_crash1, release_gate, sketch, sketch_smoke
- runs/codec (12 Dec): 
- runs/codec_retention (28 Nov): 
- runs/codec_v2 (12 Dec): eval_sets
- runs/codec_v2_ab (12 Dec): append48, blend45, commit, control, freeze, mini, mini24, smoke
- runs/codec_v2_smoke (05 Dec): 
- runs/e2e (12 Dec): b1, b2, cache, overfit1, overfit2, smoke1, smoke2, smoke3
- runs/exam_by_size (12 Dec): s128, s16, s256, s32, s64
- runs/exports (05 Dec): codebook
- runs/func (12 Dec): cache, verify
- runs/nib (13 Dec): 
- runs/nib_night (12 Dec): ar-sft.smoke, cd-l6.seed0, logs, nib-l.seed0, nib-s.seed0, receipts, relog, rounds
- runs/nib_pl003 (12 Dec): 
- runs/nib_pl004 (12 Dec): 
- runs/nib_pl005 (02 Dec): 
- runs/nib_pl006 (12 Dec): 
- runs/nib_pl007 (03 Dec): 
- runs/nib_probe (12 Dec): 
- runs/overnight (04 Dec): .pytest_cache, audit, certbot-task, tests, work
- runs/p1_smoke_soft (13 Dec): 
- runs/p1_smoke_text (13 Dec): 
- runs/p1_soft (13 Dec): 
- runs/p1_soft_freq (13 Dec): 
- runs/p1_text_freq (13 Dec): 
- runs/p1_text_freq_crashed_2053 (08 Dec): 
- runs/predictor (12 Dec): cache, r1, r1b, r1g, r2, smoke
- runs/prep (11 Dec): stop_2026-12-08, talks
- runs/printer (13 Dec): week_b_then_a
- runs/printer_probe (12 Dec): accum8x32, m12, m12_compile, m16, m16_compile, m32, m8, m8_compile
- runs/printer_smoke (13 Dec): baseline
- runs/t1_dry (13 Dec): 
- runs/t1_smoke (13 Dec): 
- runs/t1_think (13 Dec): 
- runs/writer_show (09 Dec): ckpt, examples
- runs/writer_smoke (09 Dec): ckpt
- runs/writer_smoke_crash1 (09 Dec): ckpt
- runs/writer_v1 (09 Dec): ckpt
- runs/writer_v3 (08 Dec): curve_a, curve_b, overfit_a, overfit_b, plumbing, stage5


## 10. Commits a day since the campaign began

28 Nov 13; 29 Nov 19; 30 Nov 10; 01 Dec 27; 02 Dec 51; 03 Dec 73; 04 Dec 57; 05 Dec 31; 06 Dec 25; 07 Dec 17; 08 Dec 35; 09 Dec 47; 10 Dec 21; 11 Dec 39; 12 Dec 65; 13 Dec 8

