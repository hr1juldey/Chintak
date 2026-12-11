# Check 7, the judge-only smoke read (11 Dec 2026, 13:41:46 to 14:01:57 IST)

Source: runs/checks/own_smoke/judge.jsonl (one row, step 10000) and its launch.log; exit 0.
A fresh verified copy of runs/writer_v1/ckpt/state.pt (copy.txt in the run folder).
Flags: --judge-only --own-frac 0.125 --own-reward calib. Code da96449.

THE JUDGE'S OWN READING, unchanged from the control at step 10000:
  free 21.29 against teacher 99.22; gain 0.745 nats; level 32 49.4;
  own codes equal to the teacher's 5.494 percent.

THE OWN BLOCK:
  trust        81.09 of 100 units equal.  The rule said 99.  NOT TRUSTED.
  ceiling      99.02 (its own level 28, the teacher's codes from 29 to 40).
  calibration  144 lessons; g_teacher 8.572135; g_reward 73.221382;
               weight 0.117071; R_mean 21.44.
  lessons_own  0 (a judge-only pass teaches nothing).

WHAT FOLLOWED: the chain's gate held. Stage 2, the leg to step 10,500, was NOT launched.

WHAT THE FAILED RULE MEASURED: the lesson's forward is given the hole as tokens. The judge's
walk is given the hole as the raw sum of latents. That difference is the trainer's existing way
(found in the tests at 12:42 and kept: every lesson since the start is built so, the control's
too). The rule of 99 assumed one road. Which levels hold the 19 units in 100 is not in the row.

NOT MOVED: the rule stays as written. Whether the leg runs is the owner's decision.

SMALL FAULT IN THE ROW: own.weight and own.base read 0.0 because the block was written before
the calibration ran inside the same judge. The measured values are in own.calibration.
