# 022. The paper's recipe, whole, from zero

Night of 14 December 2026. The owner's words, verbatim:

> "Build a pull request where we follow the paper fully and see what happens. Currently, whatever is running is
> running partially or fully because if we are not following the paper's recipe, we have to follow it as PR the
> paper says, not in a different way. Data is ours, recipe is theirs, that is the thing. I know it will take huge
> amount of time, but currently we are going nowhere. At least we will go somewhere. So your point 11 and 13 to 15
> is what we will be doing. Stop the training. Anyways, the training will not do anything at this point of time"
>
> "And this will run cleanly ... because we have tried to train but nothing happened. So this has to run in a clean
> way, proper way from start"
>
> "to make it to make it properly you build it in a PR branch and commit it after testing and everything and launch
> ab initio properly"

## Why

The week (chronicles 019 to 021) ran the paper's trainer with the paper's recipe set aside: levels frozen at 18,
the conditioning clean, the rate doubled, an alarm ladder on top. Every knob turned was a tuning around that. At
22:20 Road B was ended: in 3,200 updates of 64 pages the lesson's loss fell 27 percent and the exam on the
printer's own codes fell on eight forced floors. The lesson shows the true codes below; the exam shows nothing; a
lesson learned faster leans harder on what the exam takes away. The paper has a section named for that wall
("Conditioning Corruption", 3.4 and F.3) and it trains "on all levels in one forward pass". Neither was in the week.

The owner's second thought that night, the one this answers: "only focusing on initial levels is also doing harm ...
if others have done something and we are not doing that, there is a problem."

Asked whether the week's printer had learned anything worth carrying: it had. Shown the true codes below, its loss
went from 6.15 nats a code to about 2.75. Alone, levels 1 to 8 at about 3 codes in 10 against a blind guesser's 0
to 4 in 100; 9 to 18 about 1 to 2 in 10; 19 to 36 at the blind floor; 37 to 48 equal to the most-common-code
guesser. The hole spelled at 4 tokens in 100. A fact about a small printer, not a starting point: the owner ruled
that the new run starts from zero.

## What

A fresh printer of the paper's size (85,581,360 parameters, 12 blocks of width 768, its head tied to codebook
v2.0), on our pages with our holes, taught exactly as the paper's Table 6 teaches OpenWebText: every level in one
pass, α = 0, the conditioning codes corrupted at 0.9 at level 1 falling to 0.1 at level 48 (a mean of 0.50, the
paper's recipe), peak rate 3e-4 with a warm-up of 500 and a fall to the floor of 3e-5 across 250,000 updates,
AdamW (0.9, 0.95) with weight decay 0.1 and clip 1, a global batch of 256 sequences of 1,024 tokens an update
(eight on the card at a time, gradients added), BF16 and torch.compile, seed 42. No phase gate that ends anything,
no alarm, no forcing, no doubled rate, no own lessons. Each line beside the paper's table is in
`docs/design/PAPER_RECIPE_RUN_2026-12-14.md`; a test holds the numbers to the configuration, the trainer's defaults
and the launch flags.

Judged as the paper judges, on the hole the reader spells from the printer's own codes: ROUGE-L against the true
hole on tokens (its conditional measure), and the spelled text's perplexity under a language model that is not
ours (its Gen. PPL), with the true text's own perplexity beside it as its Data row, because a low perplexity alone
also belongs to repetitive text: a fresh model's garbage read 2.4 under GPT-2 before the first step. The judge's
language model is GPT-2, small: the paper's family, and the only model in the local cache that is not ours. The
week's needle stays on the row as a side reading; it is this project's own invention.

## The rule of reading, fixed here before the first step

An exam every 50 updates. Stations at 500 (the end of the warm-up), 2,500, 5,000, 10,000 (where the paper reads its
corruption ablation) and every 10,000 after. At each station the mean of its three exams against the three before:

- learning: ROUGE-L up and the perplexity down;
- the week's wall again: the lesson's loss down and ROUGE-L flat or down, at two stations in a row;
- nothing yet: both flat, before 5,000. No verdict before 5,000.

Nothing in the configuration is touched while it runs. No number stops it; the trainer's own safety (a loss that
is not a number) and the owner's word are the only stops. One lever at a time: this run is the baseline for the
paper's own future work, the own-codes lesson, as a second run against it.

## What would count as something

Not the product. A replication, at the paper's size and on code, of its claim that conditioning corruption is what
lets a small printer stand on its own codes; and a baseline with the paper's judge for the second run. Both are
honest only if the rule above is kept.

## Time

From the card smoke before the launch: two updates of 256 pages with three exams and the judge in 410 seconds,
the compile inside; 8 pages fit on the card at once; the peak 10,191 of 12,288 MiB. The steady seconds an update
takes the run's own first windows will say; by arithmetic on the smoke, the station of 500 updates in 8 to 28
hours and 10,000 in 7 to 24 days. The paper's whole budget, 64 million pages, is about 150 days on this card: the
stations are the horizon.

## The night of 14 to 15 December: three attempts lost at the end of their first window

Found at 08:02 on 15 December, on the owner's question "what is running". The first window takes 2 hours 43
minutes (9,792 seconds of training for 50 updates of 256 pages: 1.31 pages a second). Three times the run reached
its first exam at update 50, wrote its row, and died before its first save; the nurse started it from zero again
each time, at 03:30:01 and 06:15:01; nothing was kept. The trainer's own words: "THE JUDGE: a hole could not be
read by its language model: AcceleratorError: CUDA error: device-side assert triggered", then the save at the
window's end raised the same sticky error and the process exited.

The fault was in the judge, built on 14 December, not in the training. The judge cuts the spelled text to
2,048 tokens before GPT-2 reads it; GPT-2's window is 1,024. A fresh printer spells a short text, so the first
exam passed; at update 50 its spelled text crossed 1,024 of GPT-2's tokens, the position lookup went out of
range, and a card's assert is sticky: every call after it fails, whatever catches the exception. The judge's
promise, "a failing model never stops the training", was true of every error but this one.

The repair (branch `judge-window`): the judge cuts the text to the model's own window, by its own hand and not
the tokenizer's; a token beyond the vocabulary is refused on the processor before any model is asked; and the
judge's model lives on the processor for good, where a failure is an exception and nothing else. Three tests
written first and seen red; wrong copies m58 to m60 caught. The readings of perplexity before the fault stand:
the step-0 numbers were real readings of a short text. The third attempt was stopped by hand at 08:05:57, before
its appointed death at about 09:00, and the run started from zero again on the repaired code.
