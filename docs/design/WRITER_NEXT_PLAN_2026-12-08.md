# The write side after probe P1 (night of 8 December 2026)

Status: a proposal. Nothing in section 4 is built. The owner's order (21:50): "First you observe what
happens from this test ... write the plan according to which one wins or which one fails or if both of them
underperform ... then simplify the plan and you show it to me then build."

## 1. What P1 measured

Frozen body Qwen2.5-Coder-1.5B, LoRA rank 64, a new head (6,488,064 parameters), a 256-token hole in a page,
the body sees the page around the hole and the true codes of the levels before k inside the hole, and answers
the codes of level k. Two ways of handing the codes so far: SOFT (a projection of the cumulative latent, NCM's
way) and TEXT (the tokens the codes decode to). 2,160 lessons each (26 minutes), 576 pages taught, judged on
48 pages never taught, all 48 levels, teacher forcing.

| reading, 48 pages never taught | soft | text | floor: know only the frequencies |
|---|---|---|---|
| codes right, levels 1 to 31 (50,352 units) | 0.49 % | 1.23 % | 0.58 % |
| codes right, levels 32 to 48 (208,896 units) | 48.96 % | 49.63 % | 48.80 % |
| loss of the true code, levels 1 to 31 (mean over levels) | 7.078 | 7.065 | 5.757 |
| loss of the true code, levels 32 to 48 | 3.608 | 3.515 | 3.501 |
| gain over frequency-only, all levels (nats) | -0.891 | -0.850 | 0 |
| levels of 48 with a gain over frequency-only | 2 | 8 | |
| right where the most frequent code is wrong, levels 1 to 31 | 0.03 % | 0.85 % | 0 |
| right where the most frequent code is wrong, levels 32 to 48 | 1.69 % | 2.97 % | 0 |
| level 32 alone: codes right (floor 1.28 %) | 4.58 % | 14.14 % | 1.28 % |
| level 32 alone: loss (frequency-only 6.26) | 6.37 | 5.77 | 6.26 |
| training loss, first to last | 6.62 to 5.03 | 8.53 to 4.95 | 4.96 |

Files: `runs/prep/p1_soft_freq_rejudge.json`, `runs/prep/p1_text_freq.json`; tools `scripts/writer_exp/p1_codes.py`
(the judge with the loss and the hard units, `--judge-only`), `scratch/p1_marginal.json` (the frequency-only
loss a level).

## 2. The outcome, and what it says

1. Both ways underperform on the coarse levels: on new pages both are worse than "know only the frequencies"
   by 1.3 nats. The loss on the taught pages (4.95, 5.03) sits at the frequency-only loss (4.96): the two
   arms memorised the 576 teaching pages (each seen 3.75 times) and guess with false confidence elsewhere.
2. Both ways sit on the floor at levels 40 to 48 (54.96 against 54.96 at level 40; 75.18 against 75.19 at 48).
3. One real signal: level 32, the first full-resolution level. TEXT gets 14.14 % against a floor of 1.28 %
   (SOFT 4.58 %) and is the only level with a gain over frequency-only (+0.49 nats). There the body reads a
   damaged text (levels 1 to 31 decode to 88.57 % of the tokens) and says what is wrong with each token.
4. TEXT is ahead of SOFT on every count: a little everywhere, eleven times the floor at level 32.
5. NOT established: whether level 32's 14 % is reading or a lookup ("this token usually takes this code").
   The control is step 1 below.
6. NOT a verdict on the road: 2,160 lessons on 576 pages cannot teach a new head a 4,096-way task. It is a
   verdict on the budget and on re-using 576 pages.

## 3. What the plan keeps and what it drops

Keeps: the body in the system (it produces the codebook's codes); LoRA rank 64; the judge with the gain over
frequency-only and the hard units; the feed plan v2 with tonight's rulings (one lesson one weight; real-commit
rows up to four passes).
Drops from the first long run: the SOFT way (kept as a later arm), and levels 1 to 30 (they need their own
lesson: a sketch of a whole hole given an instruction, where top-1 against 4,096 sketches is a blind ruler).
Starts from: the TEXT way, levels 28 to 40, where the decoded text is readable (Stage 0: level 28 38.76 %,
level 31 65.79 %, level 32 88.57 % of tokens).

## 4. The steps, each with its rule fixed before it runs

1. THE LOOKUP CONTROL (processor, about 10 minutes). From the 576 teaching pages build, for level 32, the
   table "decoded token, the code it takes most often"; score it on the 48 judged pages.
   Rule: table at or above 14 % means the body's 14 % is a lookup, not reading: the lesson must carry
   something a table cannot know (the instruction, the fix-by-force form). Table well under 14 % means the
   body reads: go on.
2. THE CEILING OF A READ-OUT (card, about 30 minutes). On the TEXT way, levels 31 to 36: cache the body's
   states for the hole units of the teaching pages, train the head alone to convergence (no body pass a
   step), read new pages.
   Rule: 30 % or more at level 32 on new pages means the body already carries the information and the
   26-minute recipe was the limit. Near 14 % or under means the body itself must move: a longer run is the
   only test.
3. THE FEED PIPELINE, stages S1 to S6 of `WRITE_FEED_PLAN_2026-12-08.md` (processor, about 4 hours), on the
   owner's go: fresh pages every lesson is the cure for point 1 of section 2.
4. THE FIRST LONG RUN (card, about 4 hours): TEXT way, levels 28 to 40, 25,000 lessons, fresh pages,
   difficulty 0, judged every 5,000 lessons with the gain over frequency-only and the hard units.
   Rule: pass = the gain is above 0 on levels 28 to 36 and the hard-unit accuracy rises at every reading.
   Fail = the gain is still 0 or under after 25,000 lessons: the lesson changes, not the body.

## 5. What waits for the owner

1. TEXT as the base road for now, SOFT kept as a later arm.
2. The go for steps 1 and 2 (40 minutes, of which 30 on the card).
3. The go for step 3 after steps 1 and 2 are read. Step 4 waits for step 3.
4. Still open from 19:49: how a language whose stock thins gives up its share.
