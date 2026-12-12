This morning a small network beat my language model writer. The network has 3.5 million parameters. It never sees the page as text. It reads the page's coarse codes and predicts the finer codes, and a separate readout turns those codes back into words. On that path it names the level 32 codes better than the writer, 55.45 against 50.89, and it fills the hole with more of the right words, 26.69 percent of the tokens against 21.19. It had trained for thirty minutes.

That was not the finding. The finding came an hour later, when I was asked what my exam hands the model for free. This post is the whole of it: the result, the blind spot, and nine things a week of this taught me that I would now write into any coarse to fine project.

## What was being tested

The writer is a normal open language model with a small adapter, taught to write a page's codes level by level, the way a next concept model does. A hole of 256 tokens sits in the page, and the writer writes its codes from level 28 to 40.

After a week the open question was plain. Is the language body the part that matters for those levels, or would any small network do, given the coarse codes?

So I built a ladder. Four small networks that work on codes alone: they never read the page as text and never write a word. The smallest has 3.5 million parameters. The plan, the reading rule and four predictions were written the night before any test. The code was built tests first and broken on purpose 48 times: 44 planted faults caught at once, 3 deaf checks repaired, 1 survivor that is equivalent by reasoning. Four runs, 115 minutes of card, judged on the writer's own 48 pages.

## The result

![The predictor ladder](https://raw.githubusercontent.com/hr1juldey/Chintak/main/docs/social/figures/010_ladder.png)

The long small run sits above the writer on codes by the low bound of its spread, 53.72 against 50.89. The network seven times bigger reads 57.31.

1. Length moves the small network: +7.63 points of codes and +0.761 nats for twice the steps.
2. Size moves it at equal steps: +9.48 points and +0.459 nats for seven times the parameters, at three and a half times the minutes.
3. Nothing much was memorised. Held-out pages read within 0.01 nats of trained pages in the small runs.
4. On probability quality the small networks are under the writer. And the writer's whole lead there sits in levels 37 to 40, where the writer itself does no better than guessing the most frequent code.

All four predictions missed. I had the small network above 70 on codes at 2,000 steps. It read 47.83. I had the hardest levels at 28 to 31. They were 37 to 40. I had Python as the costliest language. It is every predictor's best.

## The question the runs could not answer

At about 11:00 came this: you are handing the coarser codes to it. Did you build a system that can write the coarse codes, or is that already solved?

Neither.

![What the exam hands for free](https://raw.githubusercontent.com/hr1juldey/Chintak/main/docs/social/figures/010_exam.png)

In every test, the true codes of levels 1 to 27 are handed to the model. The writer's exam has had that shape since 9 December. It was copied so that two models could be compared fairly, and the fairness is real. It also means the ladder answers only one question: given the true coarse codes, can a small network do the writer's job?

Whether any model can write a hole from nothing, coarse levels first, has never been asked on this project.

## Nine things the week taught

1. The sketch is the whole game. Hand the readout the true coarse codes and nothing else: 85.43. Let the writer add its own fine levels: 81.72. The finishing takes away.
2. Teaching the sketch levels directly wrecked the writing. Free writing fell from 21.29 to 12.47. The paper's own noise recipe failed its gate as well.
3. Trying again is dead. At a gentle draw the best of 25 beats the first answer by 2.5 points, and no picker without the answer key finds it. At a harsher draw the best of 25 is below the first answer.
4. Given the sketch, the body is not the bottleneck. A 3.5 million parameter network that works on codes alone does the fine levels better than a language model.
5. So the open problem has its name. The sketch has no author. Levels 1 to 27 are the whole question.
6. An exam copied for fairness carries the blind spot of the thing it was copied from. List what the exam hands for free before the first run.
7. Write the predictions first. All four missed, and the misses are the most useful thing the morning produced.
8. A rule that lives in a tool's code and not in its words will drift. At 11:00 my report tool printed "the body is not the missing part". Two of the four runs sat above the writer. The rule's letter said something else. Fixed in five minutes, nothing built on the wrong line.
9. Arm the launch before you run out of budget. The card sat idle from 01:13 to 09:04 because the agent ran out of tool calls before touching it, and no job was set to wake it. The machine was fine.

## What happens next

The end to end proof with nothing handed, given only the instruction. The rule and the predictions are already written, before any number.

## Scope, said plainly

One writer, one checkpoint, three languages. The ladder is four runs of one small code each, judged on 48 pages. None of this is a claim about frontier models, and none of it is a product.

## Where the numbers live

- Every table of the ladder, made by the report tool: `docs/research/PREDICTOR_LADDER_RESULTS_2026-12-12.md`
- The morning as it happened: `docs/chronicle/020-the-ladder-that-answered-a-narrower-question.md`
- The plan, its predictions and what came of them: `docs/design/PREDICTOR_LADDER_PLAN_2026-12-11.md`, sections 12 and 13
- The sketch numbers and the draw curve: `docs/design/ONE_PAGE_FOR_THE_ROAD_2026-12-11.md`

All of it is public in [hr1juldey/Chintak](https://github.com/hr1juldey/Chintak). Work in progress, not a product.
