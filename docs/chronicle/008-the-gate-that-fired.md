# 008 — the gate that fired

## 2026-12-02, 14:54 IST

pl003 killed itself at 14:54, exactly as registered.

```
EVAL 3: content 0.3696 (gate 0.36, MET) | first_code 0.0607 (gate 0.10, MISSED)
KILL GATE at eval 3: content 0.370 vs 0.36 | first_code 0.061 vs 0.1
PL003_DONE rc=2
```

Three evaluations: first_code 6.24, 7.26, 6.07. No trend. The spread is noise
around 6.5. Content climbed monotonically (36.35, 36.66, 36.96) while the
opening position stayed exactly where the diagnostics put it.

## What the death purchased

The pre-registered question was: do honest masking + 4x first-code weight +
0.25 corruption open the door? The answer is measured: no. Three flat points
at 42% of budget is a dead direction, not a slow one. The corrections buy
masked-loss and mid-window accuracy. The first code is a different skill:
writing given only context, not predicting given gold context. The loss as
constructed does not buy it.

## The judging-time question

The run was judged at 42% of its budget. Was that too early? For a
loss-weighting tweak whose effect shows within one eval cycle — no. Three
evals with a flat needle is a verdict. But the next intervention is a
different class: it changes the training DISTRIBUTION, and its effect needs
the full ramp before it can be read. Judging it mid-ramp would be the real
too-early error. So the next run pre-registers its single judgment at 100% of
budget.

## pl004 — self-conditioned training (launched 15:38, pre-registered)

The oracle's fix order was scheduled sampling first. The rollout condition is
that the head reads its own outputs, but training only ever fed it gold. The
parallel-safe scheduled-sampling step: pass 1 (no grad) samples codes from
the head's own distribution at the deployment sampler (T=0.8, K=16 — the
measured 25% first-code configuration); a ramping fraction eps 0 -> 0.5 over
2,500 updates replaces input codes with those samples; pass 2 is the standard
loss on the self-contaminated context. Uniform random corruption drops to
0.10: a random code carries no sequence meaning, so it trains recovery from
nonsense; a self-sampled code is a plausible mistake — the thing the head
must actually write through.

- Warm start: runs/nib_pl003/best.pt (pl003 artifacts untouched).
- 4,000 updates, bs 4, accum 2, lr 1e-4, eval every 1,000.
- Evals 1-3 are OBSERVATION ONLY (eps is at 40%/80%/100% of ramp).
- Single judgment at eval 4 = step 4,000 = 100% of budget:
  content >= 0.36, first_code > 0.10. Same bar as pl003, judged at the end.
- Launch: scripts/launch_pl004_tmux.sh (tmux pl004, reboot_guard swapped to
  pl004; commit a425101).
- Smoke passed before launch: 3 steps on CUDA, warm-start intact
  (first_code 6.47 at 3 updates), 6/6 unit checks on the sampler logic.

If pl004 clears first_code >= 0.10, the next arm is RFT against the pytest
referee (the single-GPU recipe from PocketRL). If it does not, the head track
escalates to the rung-2 graft with the door still closed and the measurement
banked.

Artifacts: results/pl003_eval_history.jsonl (3 evals, public receipt),
runs/nib_pl003/{best,killed}.pt, article Section 5.5 patched with the
completed verdict (Table 6 + Figure 5 regenerated), thread re-split to 15
messages.
