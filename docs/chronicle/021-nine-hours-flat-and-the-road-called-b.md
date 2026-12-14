# 021 — Nine Hours Flat, and the Road Called B

## 2026-12-14, 09:26 – 19:25 IST

A day of four knobs and one number that would not move. The owner's rule
from the night before was simple: an hour without learning is nothing,
two and a half hours is a signal. The signal was on for nine. The ladder of
fixes that had been written in advance was spent, one rung ruled out by his
own word. What was left was a question nobody had measured, and he chose to
measure it rather than wait. This entry is written before the test runs, at
his word, so that the choice and its reason survive whatever the test says.

### The question and the model

The week's question: can a small network, built from nothing, write the
sketch of code it has never seen, well enough that the reader spells the
hole back? The bar is 80 of 100 coarse codes right. The network has
85,581,360 parameters. Its head is tied to the frozen codebook. Its exam
hands it nothing: it walks all 48 levels over the judge pages' holes with
its own codes feeding the next level, and a code is right when it equals
the codebook's.

### The day's four knobs

| the hour | the change | the step it was taken at |
|---|---|---|
| 01:41 | the weight line: every level the same weight (`alpha` 1.0) | 46,200 |
| 09:26 | the forcing: floors 1 to 18 only, the class asked nothing above | 62,900 |
| 09:51 | the rate doubled (`lr_scale` 2.0), after a slip that had dropped it for 25 minutes | 65,900 |
| 11:14 | the own lesson raised to one micro-batch in four | 75,300 |
| 15:03 | the own lesson switched off, by the harm rule (floors 2 to 18 down in two of three windows) | 103,100 |

Each went in through the door while the run kept going. Each was read by the
one tool on the printer's own codes.

### What the floors said

A floor is UP or DOWN only when its change beats three times its own wobble.
All readings are the tool's, on the forced floors 1 to 18 unless said.

| the hour | the window | up | down |
|---|---|---|---|
| 11:05 | 120 exams | 0 | 1, 4, 5, 10, 15, 16, 17, 18 |
| 13:35 | 175 exams | 4 | none |
| 15:00 | 175 / 401 exams | none / none | 4, 7, 9 / 7, 8 |
| 18:40 | 620 exams (since the forcing began) | 16 | 1, 4, 7, 9, 10 |
| 18:04 | 170 exams (since the own lesson went off) | 4 | none |
| 18:55 | 36 exams | none | none |
| 18:57 | 288 exams (230,400 pages) | 7, 16 | 2, 3 |

The needle, the mean over the 32 coarse levels, stood at 1.66 at step
130,200. Its best is 3.36, at step 36,600, the first exam after the phase
that teaches on the printer's own codes began. Floors 1 to 10 read about 28
of 100 on the printer's own codes at 18:40, floors 11 to 18 about 14, floors
27 to 32 under 1. The training loss went from 3.11 at 15:04 to 2.97 at
18:40: the model learns something, slowly.

The floors fell when the forcing began, and then held. Nothing climbed. The
floors that fell hardest through the evening, 20 to 32, are the ones the
forcing stopped asking for: the price of the forcing, not a new fault.

### A number that was false, and was withdrawn

Three times that day the owner was told "the classroom holds: about 31 of
100 with the truth under, while the exam on the printer's own codes falls."
It was the exam read a second time. A scratch script carried the label
"the class reading, of 100 codes right with the truth under" over a table
of `level_k_codes_right_percent`, which are the exam's own per-floor
readings. The trainer's docstring says what the exam is: "with nothing
handed, its own codes feeding the next level." The run holds no classroom
reading at all. The same slip had been caught and withdrawn at 01:40 that
night, and was repeated at 11:05 because the label on the script was
believed instead of the code that computed the number.

The lesson is old and cost a day: the meaning of a number comes from the
code that produces it, never from the words printed above it.

### The ladder was spent

The cascade written on 12 December held four fixes. Two were in: the weight
line and the doubled rate. One the owner had ruled out in the morning ("the
halving, the normaling, those things are not needed"). One was already at
its lowest value: the corruption of the teacher's codes stood at 0.1 and 0.0.
By the owner's own ruling of the cascade (tell for a while; when it is flat
for long, apply the prepared fixes and watch; when those fail, tell again;
stopping is the last resort), there was no prepared fix left to apply. The
plan's next station was the backstop: on Wednesday at 21:30 the third phase,
all 48 levels, would enter by itself. That station was written assuming the
floors would be climbing by then.

### The one thing not yet measured

The model ate 8 pages a step, all of them at once on a 12 GB card. The
paper's smallest teaching is 256 pages a step and 10,240,000 pages in all.
At step 128,700 the printer had seen 1,029,600 pages, a tenth of the paper's
smallest, in meals one thirty-second the size. The trainer had always been
able to take a bigger meal: pages per update and pages at once are two
flags, and the loop adds the gradients of the micro-batches with the weight
one over the pages. No run had ever used it above eight. No sweep had been
run on pages per update. It was a hypothesis, and it was said to be one.

### The three roads, and the choice

At about 18:50 the owner was given the readings, the false number, the spent
ladder and three roads:

- A. Hold the plan's letter until Wednesday morning: a day and a half of the
  card, to learn whether the climb comes late.
- B. Stop, save, and relaunch the same weights with 64 pages a step, to
  learn whether the cause is the food.
- C. Pull the rate back to single: the cheapest turn, and the one least
  likely to be the cause.

His words, verbatim, in order:

> "Can we merge the pull request at this point of time? Is it possible? Then
> all these after merging already we have we are around 6.39 p.m. in the
> evening and nothing has improved so far. It is almost flat. If the coarser
> codes are not at all improving and they should actually be the first place
> where it should have improved. If they are not at all improving then we
> have to think about what we planned earlier and what should be done means
> according to the plan"

> "B"

> "Please record and chronicle that I chose B because of these situations so
> that later we can actually publish about this"

> "I choose B, you merge the pull request, you stop the training for a while
> safely, and then you implement the path of B, test the path of B, and then
> you go forward. I think it might work out"

### The test, written before it runs

What changes: one thing. The meal. The weights, the lesson, the phase, the
rate (6.0e-4), the corruption, the exam, the judge pages: all as they were.

How it is read: at EQUAL PAGES. A design of "equal steps, eight times the
food" was first drawn and rejected before anything was written down: the
last 3,600 steps at 8 pages showed nothing, and eight times nothing is
nothing. The fair comparison is the first 3,600 steps at 64 pages against
the last 28,800 steps at 8 pages. Either way the model sees about 230,000
pages. If the meal is the cause, the same food in fewer, larger meals moves
the floors where the small meals did not.

The baseline, taken at 18:55 and 18:57 before the stop, by the one tool:

- the last 36 exams (3,600 steps): no forced floor up, none down.
- the last 288 exams (230,400 pages): floors 7 and 16 up, floors 2 and 3
  down, every other forced floor flat. The needle 1.76.

The rule, fixed now: over the test's first 36 exams, learning means at least
one forced floor up and more up than down; not learning means two or more
down, or none up and one down; no verdict means none up and none down. The
asymmetry is said plainly: a "yes" within four hours is strong evidence that
the meal matters; a "no" within four hours is weak evidence against it, so
the test runs on through the night, where 64 pages a step buys in twelve
hours what the old meal bought in two and a half days. If nothing has moved
by morning, the food is cleared as the cause, and the question moves to the
needle itself: can any model reach 80 of 100 on a hole it cannot see?

What it costs: a step goes from 0.51 seconds to about four, the exam from
every 51 seconds to about every seven minutes, and one relaunch, three
minutes, right after a save.

### What the test said

Not yet known at the time of writing. The reading will be appended with its
own hour, in the order it came.

**19:23 to 19:33, the stop and the relaunch.** The run went on to step 133,400
on the old meal while the record was written, and was stopped six seconds after
the trainer's own save line of 19:23:00, the checkpoint three seconds old. The
baselines were taken again at that exact step. Over the last 36 exams (3,600
steps at 8 pages): floor 3 down, no forced floor up. Over the last 288 exams
(230,400 pages): floors 7, 15, 16, 17 and 18 up, floor 2 down. So the old meal,
in its last three hours and a half, read five forced floors up and one down:
not nothing, and the number the test at 64 pages is judged against.

The card's own test ran on a copy of the checkpoint between the stop and the
relaunch: resumed at 133,400, two updates of 64 pages each counted, the card at
7.2 GB, exit 0, and the copies removed. It had been given the bare config file,
without the run's overlay, so it read the old lesson of 32 levels; that is why
its two updates took 28 seconds. The relaunch read the live lesson exactly: the
weight line, floors 1 to 18, the rate doubled, own lessons none.

Relaunched at 19:26:40 from 133,400. The tracker reopened the run of 11:03 by
its id: the seventh launch on one line, and every setting rode on the first row.
The first window of the new meal: 100 steps in 306 seconds, 3.06 seconds a step,
6,400 pages counted in a hundred steps, the card at 6.5 GB, the training loss
2.81 against 2.98 on the last window of the old meal. Twenty one pages a second
either way: the card was already full at eight pages a step. The meal changes
how often the weights move for the same food, not how much food an hour brings.
At this pace the 36th exam of the test falls at about 22:31, and the four-hour
look at 23:45 will have about fifty.

**22:15, the reading at 32 exams, and the end.** The lesson's loss fell from
2.98 to 2.17 in 3,200 steps, 27 percent; the old meal had fallen 4 percent in
25,000. The exam on the printer's own codes went the other way: over the 32
exams since the relaunch, eight forced floors down (4, 7, 8, 10, 11, 15, 16,
17), none up; before the meal change the same number of pages had read five up
and one down. The needle 1.58. By the rule fixed above this is "not learning",
and the mechanism was visible in the config's own words: the lesson shows the
true codes below, the exam shows nothing, and a lesson learned faster leans
harder on what the exam takes away. The owner's word at 22:20: "end it".
Stopped at 22:29:03 from the save of 22:18:52 (step 136,700), relaunched at
22:29:06 with 8 pages a step (pull request 12). Ten minutes of work lost.

The owner's second thought that night, not an order: "only focusing on initial
levels is also doing harm ... the upper levels are not being drained, they are
frozen, they are degrading ... if others have done something and we are not
doing that, there is a problem."

**What the paper does, read that night.** Two things the week's phase B had set
aside, each in the paper's own sentences. It trains "on all levels in one
forward pass" (section 3.4): no level is ever frozen. And its "Conditioning
Corruption" (section 3.4 and Appendix F.3): a fraction of the conditioning
codes replaced by other codes of the same level, the labels kept clean, with
"a linearly decreasing corruption rate across levels", the selected recipe at
a mean rate of 0.50; "moderate corruption greatly improves generation quality".
Phase B ran at 0.1 falling to 0.0, a tenth of that, by its own design ("the
clean conditioning of the first phase"). F.3 names the week's wall in its first
sentence: "During training, NCM uses teacher forcing and conditions on clean
input codes; during inference, it conditions on its own generated codes. This
difference creates opportunities for errors to accumulate across levels." And
it names the own-codes lesson as its future work: "Corruption based on the
model's actual errors may better match inference conditions; we leave this to
future work." The paper's ablation of corruption is an 88.6M transformer, the
printer's size, 10,000 steps of 1,024 sequences, on 128-token stories with a
12-level tokenizer. It judges generation by the perplexity of the generated
text under another model and by its entropy, never by exact agreement with one
encoding. The week's needle, codes equal to the codebook's on a hole the model
cannot see, is this project's own invention, and no paper claims it.
