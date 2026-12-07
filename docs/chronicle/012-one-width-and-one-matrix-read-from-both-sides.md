# 012 — one width, and one matrix read from both sides

## 2026-12-06, 23:45 – 2026-12-07, 10:40 IST

One morning was spent reading before anything was drawn: every research
file in `docs/`, the NCM paper whole, the FLUNG study, the failure ledger,
the chronicles. Then the owner set the rule for the next model, in one
sentence: "matrix dimensions have to be coherent, weight transfers and
projection transfers have to make sense." The result is one page that
proposes the next architecture with every tensor's shape and every
borrowed weight named. Nothing in it has been trained.

| | at 23:45 on Sunday | at 10:40 on Monday |
|---|---|---|
| read research | two studies and the weekend's notes | every file under `docs/` that carries a fact: 46 sheets, 2 from delegates, 44 first-hand |
| readers | 12 dispatched in two batches | 10 dead on HTTP 429 within a minute; not sent again; read by hand, a slice a sheet |
| the next model | three sketches that did not agree: a writer from scratch at 768, a graft of the body's top layers, a looped body | one design: the body is the writer, one width (1,536), one matrix read from both sides |
| new weights | 29.2M in the heads alone | 0.86M in the writer, 2.4M in the plan: 3.2M |
| what an edit costs | hours guessed | seconds computed from shapes: 0.46 s for 49 tokens, 1.52 s for 171, 8.93 s for a page |
| pages | `ARCHITECTURE.html`: the model as it is | `NEXT_ARCHITECTURE.html`: the proposal, with two looping pictures |

## The order of the morning

- **23:49, Sunday.** The progress tool learned to project to a target
  time (`abc022b`); the curve to Tuesday night and the stop checklist were
  written (`b7aa636`). A saturation rule was offered and is still waiting
  for a word.
- **08:45.** The 08:26 exam: 98.91 / 98.38 / 99.44 tokens right in Python,
  C and Rust. Posted to the room as #102 at 08:51 (`0fb7f0e`).
- **09:00.** The page was asked for, in the owner's words: one HTML page
  proposing the possible architectures, an inference section and a
  training section, each a looping picture with tokens in and the answer
  out; training in stages, every stage on the 3060, the XTX for scale-up
  only. Then the correction, at once: read everything first.
- **09:02.** Twelve readers went out. Ten came back dead within the
  minute: the provider's rate limit, four of them after forty seconds.
  The two that lived delivered. The other ten batches were read by hand.
- **09:50.** The coherence rule arrived while the ceiling notes were being
  pinned. The design was closed to the shape before any drawing: one
  width wherever a transformer lives; the codebook's 384 reached by one
  matrix, read from each side; every borrowed weight an exact tensor of
  the body. Every number computed by a tool, never fitted by hand.
- **10:30.** The page built and checked in a browser at 1280 and at 780
  pixels: both pictures loop, pause when off the screen, step by hand,
  fall back for reduced motion and for no scripting; every table fits its
  box.

## What the proposal is, so the next entry can contradict it

1. The frozen body reads the context once and keeps its keys and values.
2. Each of the 48 levels places its unit tokens after the context and
   passes them through the body's own 28 layers. That pass is the loop.
3. A unit token is the pooled reconstruction carried from 384 to 1,536 by
   one matrix, plus a level tag.
4. The body's last state at each unit is scored against that level's
   4,096 codes with the transpose of the same matrix: no weight is
   resized, none is copied from the codebook.
5. The body's own output layer is the token head: no new weights.
6. The plan is a tool and three pointers into what the body read. The
   span fixes the end, so no code has to mean stop.
7. The from-scratch writer at 768 and a copy of the body's top 4 layers
   stay as controls. They decide whether the whole body is worth its
   seconds: 2.7 hours for both.

## What is measured, what is computed, what is not built

- **Measured on this machine:** the codebook at 98.91 / 98.38 / 99.44; the
  trainer at 8.33 GB; the plan heads at 84 and 83 of 100 with 166M; the
  old head's first-code deaths, 58 of 64; the dry run of the repair loop,
  a fix rate of 0.31 against a gate of 0.5; the corpus, 96% of it with an
  empty canvas and 160 of 17,934 episodes with trustworthy labels.
- **Computed, not measured:** every second and every byte on the page, at
  8 TFLOP/s; a span of 128 tokens touches 2,747 of 21,493 units and
  costs 1.14 s of writing; 20,000 pages take 12.8 h to train.
- **Not built:** the bridge matrix, the level tags, the code head, the
  pointers, the loop. The page says so in its last line.

## Lessons

- A delegation into a rate limit dies in a minute and costs an hour. When
  the second reader fails the same way, read by hand.
- A rule in a stylesheet beats an attribute on the element every time. A
  `visibility: hidden` in the page's style silenced the picture's unit
  squares although the script set them visible; the attribute lost.
- The patcher that tolerates a fuzzy match will take the nearest similar
  line. Two lines that ended in the same class, two hundred lines apart,
  were swapped twice before the context was widened to three lines.
- The page-shot tool needs Chrome, and this machine has none. The browser
  tool with a device-metrics override does the same job and reports the
  document's own widths.
