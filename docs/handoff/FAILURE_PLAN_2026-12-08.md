# The failure plan (Tuesday 8 December 2026, 08:40 IST)

Owner's question this morning: "Did we plan for these kinds of situations?" The honest answer was: we planned
that a gate can fail, not what happens when it does. This page closes that. One block a stage. No stage gets
GPU hours before its cheap test passes. A failed gate costs its line's fallback, never "more steps".

## The rules, from the two failures of the night

1. CHEAP TEST FIRST. Hours are measured (a 2-minute plumbing run) and learnability is measured (a 10-minute
   head) before any long run. The night's 13 hours was 85, and nobody had run the 2 minutes against it.
2. EVERY GATE MUST BE ABLE TO FAIL, and is tested on a case where it must fail. The writer's gate printed True
   for a writer that wrote nothing right.
3. THE ERROR POPULATION DECIDES. The anatomy had said 87 to 92 percent identifiers since 6 December. The loop
   was still built to fix 9 of 10 wrong tokens. Read the anatomy before designing the stage.
4. A KILL CRITERION IS WRITTEN BEFORE THE RUN: the number, the hours, and what is retired if it is not met.
5. A TRIGGER FOLLOWS EVERY LONG RUN. The writer ended at 06:14 and the GPU sat idle until 08:02.
6. ONE GPU JOB AT A TIME. Two jobs on the card on 7 December at 23:51: the second died for memory.
7. SUBSETS AT RANDOM. The first 64 C pages of the set carry 37 wrong tokens a page against 13 over the 256.

## Stage 5, the writer (the stage in trouble)

- Gate: on the authored span of held-out pages, the writer's tokens right at least half the dictionary's
  (99.8 there). Measured on the span, never on the whole page.
- Cheap tests, in this order, all before one long run:
  a. memorise one page (7 min): 100 steps, batch 1. Passes when training accuracy climbs past 15 percent.
     MEASURED 08:15 to 08:33: 27.7 percent at step 100 (clip 1), 21 percent at step 60 with clip 10. PASSES:
     the path can fit; its fault is not a dead gradient.
  b. the ceiling of a direct head (10 min, g2_direct_head.py): a small network a level reads the coarser codes
     and predicts the next. MEASURED 08:33 to 08:38 on 180 training and 96 held-out pages (a lower bound: four
     epochs at the full levels). Held-out, by level group:
     - coarse geometric, levels 0 to 23: 2 to 7 percent against a prior of 0.6 to 9. The coarse code is
       CONTENT: not a function of the unit's coarse input. Only a model that has read the page can guess it,
       and it is a guess: generation, not transcription.
     - levels 24 to 31 (the fine geometric): rising from 6.9 to 43.9 percent, the prior under 2.
     - the 16 full levels, 32 to 47: 55.6 percent in all, and the prior alone is 52.0. Levels 32 to 35 learn
       from their input (16 to 20 percent against 2 to 7); levels 36 to 47 equal their prior (50 to 79 percent
       of the units take one code there).
     The night's writer, teacher forced on held-out pages, read 17.7 percent at the geometric levels and 4.6 at
     the full levels. So at the full levels it sits twelve times under a plain network that has only learned
     the marginal: THE FAULT IS THE HEAD'S STARTING POINT, not a dead path. The fix under test from 08:41: the
     head's bias starts at each level's log code frequency (bias_to_prior, 200 pages) and its temperature at 3.
  THE CONSEQUENCE FOR THE METRIC: from here the writer is judged in two halves. WRITE is the 32 geometric
  codes: content, generated, judged like language (loss on held-out coarse codes, then sample quality), never
  by exact match to a hidden span. TRANSCRIBE is the 16 full codes given the coarse ones: a function to get
  right, judged by accuracy against the dictionary's own codes, target 95 percent or more.
  c. a 30-minute curve: 60 steps of 8 pages at the chosen learning rate, held-out span accuracy every 20 steps.
     Passes only if the held-out number has LEFT ZERO by step 60.
- Kill criterion: held-out span accuracy under 2 percent after 3 GPU-hours at the best configuration, or two
  failed 30-minute curves in a row. Then the code-writing writer of this form is retired as the product's
  write path and the ruling goes to the owner with the ceiling table.
- Cost cap: 3 hours an attempt, 3 attempts (9 GPU-hours) before the ruling. Never 85.
- Fallbacks, in order, each chosen by a measurement already in hand:
  1. ceiling HIGH at the fine levels (the codes are a function of the coarser codes): a direct head a level
     for the 16 full-page levels, the body kept for the 32 geometric levels only. 16 small networks, no
     level pass through the body at the fine levels: about 16 body passes a page instead of 48 (3 times
     faster).
  2. ceiling LOW at every level: the dictionary's codes are not learnable from their input. Then codes are a
     read-side representation only. The write path becomes the body's own head (names and all, as the plan's
     own rule says) and the codebook compresses what the body wrote.
  3. either way, names never travel as codes at the positions the dictionary doubts (false-fix under 0.003
     there): the body's head writes them.

## Stage 4, the plan head

- Gate: tool right 84 of 100, file right 83 of 100 on held-out click turns (the bar v1 measured).
- Cheap test first (20 min): cache the body's states for 200 turns, then a linear probe for the file and the
  tool. Passes when the probe beats chance by 10 times. If the frozen states do not carry the file, no head
  on them will: the plan head then reads the file text itself.
- Hours: measured, not estimated. 1.7 s a turn is 4.4 hours for the 9,323 turns: the cache is the stage's
  real cost and is built once.
- Kill criterion: probe under 10 times chance after the 20 minutes.

## Stage 6, the controls (the from-scratch 768 writer and the body's top 4 layers)

- Gate: stage 5 writes held-out spans better than both controls at equal wall-clock.
- Cheap test first: none needed beyond stage 5's. They run only when stage 5 has passed its own gate.
- Fallback: if the from-scratch writer matches the body's writer, the body is not the value and stage 7
  (LoRA) is skipped.

## Stage 7, LoRA on the writer

- Gate: better than stage 5 at free decode.
- Cheap test first (20 min): one rank on 1,000 pages. Kill if it does not beat stage 5's teacher-forced
  accuracy on the same pages.

## Stage 8, imperfect codes

- Gate: free decode keeps at least half of the teacher-forced rate.
- Cheap test first: the same corruption on the stage 5 checkpoint (10 min), before training on it.

## Stage 9, tests as the teacher (RFT), and stage 10, rewards

- Gate 9: the door opens in 30 percent of samples or more before it starts. Gate 10: more edits pass at the
  same budget and length does not grow.
- Rule already in the plan and kept: rewards come only after the writer succeeds sometimes. With the writer
  at zero, stages 9 and 10 do not start. Their 2 to 4 days are not on the calendar until stage 5 passes.
- Kill criterion 9: under 10 percent of samples passing after the first day.

## The date (the adapter, Monday 14 December)

- The 14 December date holds for what the read path can ship today: the dictionary reads a 1,024-token page
  at 99.30 / 98.69 / 99.67 tokens right and is on the Hub, reproduced on a second machine.
- The date does NOT hold for the edit product while the writer is at zero. The honest sequence: ceiling test
  (this morning), the writer's fallback (today, 3 GPU-hours), stage 4 (today, after it), then the ruling on
  whether an adapter on 14 December edits code or only reads it.
