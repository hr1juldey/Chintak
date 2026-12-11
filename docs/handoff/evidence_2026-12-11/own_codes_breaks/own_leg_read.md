# Check 7, chain 2: the reading of the leg at step 10,500 (11 December 2026)

Everything here is read from the files in this folder. The checkpoints are not
committed; every run worked on a copy.

## What ran

| when | what | record |
|---|---|---|
| 15:21:35 to 15:43:57 | the judge-only smoke with the roads block | `own_smoke_roads.judge.jsonl` |
| 15:44:50 to 16:32:56 | the leg: own lessons, share 0.125, weight from the measurement, steps 10,000 to 10,500 | `own_leg.launch.log`, `own_leg.train.log`, `own_leg.status.json` |
| 16:47:36 to 16:54:54 | a judge-only pass on a verified copy of the leg's saved weights | `own_judge10500.judge.jsonl`, `own_judge10500.launch.log`, `own_judge10500.copy.txt` |

The leg's launch line had no judge setting, and the trainer's judge stops (250,
500, 1,000, then every 1,000) leave the whole leg between two stops. So the leg
itself wrote no judge row. The third run above is the reading.

## The split of the 19 (stage one)

| road | of 100 |
|---|---|
| the walk against the single road (the trust) | 81.09 |
| the walk against the same road on the walk's batch shape | 100.0 |
| the single road against itself, again | 100.0 |

The single road's own page reads 21.18; the walk's reads 21.29. The weight
measured: 0.117058.

Read: the writer's own codes are the judge's codes. The 19 are codes whose
choice flips between a batch of four pages and a batch of one.

## The leg's numbers

Calibration at step 10,000, before any update: lessons 144, g_teacher 8.571938,
g_reward 73.232277, R_mean 21.44, weight 0.117051.

Last line: finished the planned steps; step 10,500; 42,110 lessons taught, 1,414
dropped. Exit 0.

## The reading at step 10,500, against the control

| reading | control, step 10,000 | leg, step 10,500 | control, step 11,000 |
|---|---|---|---|
| free writing (percent) | 21.29 | **23.19** | 19.78 |
| gain over frequency (nats) | 0.745 | **0.772** | 0.507 |
| level 32 right (percent) | 49.4 | **50.33** | 42.76 |
| own codes equal to the teacher's (percent) | 5.494 | **5.778** | not read |

Level gains of the leg, 28 to 40: 0.861, 1.103, 1.312, 1.63, 3.374, 1.095, 0.327,
minus 0.167, 0.106, minus 0.051, 0.181, 0.217, 0.04. Eleven of thirteen above zero.

## Verdict by the rules written first

- Rule told to the owner at 15:45: three points or more at 500 steps (24.3)
  alive; one to three weak; flat or down stop. The leg moved one point nine:
  **weak**.
- Plan section 6: the gain must stay within 0.10 nats of its start (0.745):
  0.772. Each judge above the one before: true so far. The pass (eight points at
  the last judge, 29.29) is not reached and was not tested.
- The prediction written before the run (fail, two chances in three) stands.

## Open

- The owner's decision on the leg: continue to 11,000 (the trainer's own judge
  stops there), stop, or read the map on the leg's weights.
- A resume re-measures the weight and the baseline at its starting step; neither
  is saved in the checkpoint.
- The exit 134 at the end of a judge-only pass (017) did not recur: this pass
  ended with exit 0.
