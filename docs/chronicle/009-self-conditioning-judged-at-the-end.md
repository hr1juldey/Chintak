# 009 — self-conditioning, judged at the end

## 2026-12-02, 21:58 IST — pl004 killed at eval 4, as registered

```
EVAL 4 (step 4000, eps 0.5): content 0.3601 (gate 0.36, MET) | first_code 0.0652 (gate 0.10, MISSED)
KILL GATE at eval 4: content 0.360 vs 0.36 | first_code 0.065 vs 0.1
PL004_DONE rc=2
```

| eval | step | eps | content | first-code | free-decode |
|---|---|---|---|---|---|
| 1 | 1000 | 0.20 | 37.34 | 6.47 | 7.91 |
| 2 | 2000 | 0.40 | 36.54 | 6.75 | 6.37 |
| 3 | 3000 | 0.50 | 36.07 | 7.14 | 8.12 |
| 4 | 4000 | 0.50 | 36.01 | **6.52** | 6.50 |

## What it showed

Self-conditioning (scheduled sampling with the head's own T0.8/K16 samples,
eps ramping 0 -> 0.5) did not open the teacher-forced door. The three
monotonic first-code rises through eval 3 (6.47, 6.75, 7.14) broke at eval 4
(6.52) - they were noise, as the 1-in-6 caveat said. Content paid a real,
decelerating bill (37.34 -> 36.01, -1.3) and finished 0.01 above its gate.

The judging-time law was honoured: one judgment at 100% of budget. The
verdict stands as registered.

## The measurement that matches the mechanism

The gate metric is teacher-forced (gold context). The intervention trains
self-context. Pre-declared before eval 3: a self-fed first-code sweep
(diagnose_decode_sweep, 64 held-out episodes, greedy + best-of-K x
temperature) on pl004's best vs pl003's best, same instrument, same seed.

Branch rule (pre-registered 20:47, before the verdict):
- pl004 self-fed >= pl003 self-fed + 5 pts -> self-conditioning ships in
  the graft recipe; pl005 warm-starts from pl004.
- otherwise -> pl003-best recipe (self-conditioning dropped: costs content,
  buys nothing measurable); pl005 warm-starts from pl003.

_(sweep results and the branch taken: appended below at ~23:00)_

## pl005 — re-projection head (pre-registered, launches ~23:15)

Mechanism: position 0 has no code context; its only input is the 16 trunk
latents through ONE projection. The door fails exactly there. MoLT
(arXiv:2611.34923) Table 2: independent projections of the encoder source
beat one shared projection in 6/6 matched comparisons. V=4 views (view 0 =
the trained task_proj, views 1-3 fresh), every existing token position
unchanged, V=1 proven bit-identical to the committed head on the pl003
checkpoint (forward, no-target, generate, sample). Same judging law: evals
1-3 observation only; judgment at eval 4 = 100% of budget; same bars;
self-fed sweep at the end. Commit 6aa3229 (code), 738156b (guard).

_(pl005 evals and sweep: appended below before morning)_
